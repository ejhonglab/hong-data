"""Model data for the Models tab: the outputs of models of KCs (their spike counts to odors),
read where they are on tensor, from folders added in the Admin tab (`add`; the
``model_sources`` table), never copied or changed.

In such a folder, each ``params.csv`` (at any depth) is an experiment: a row per model, its
parameters (``tag`` and ``variant`` naming it, ``base`` the model it varies), and beside it a
``provenance.json`` (what made them: ``generated``, when; the script, its commits, and the
settings its models share). Each key of that is a parameter of each of its models too,
nested ones named by their path (``base->n_spikes_for_response``), a list as its JSON; a
parameter in both is the row's (its own, even if empty, over its experiment's). A nested key
under one of its models' names (its tag, variant or base: ``runs-><tag>->seconds``), in a dict
most of whose keys are such names, is of that model alone, named with `STAR` for the name
(``runs->*->seconds``: `own_params`). A ``provenance_<tag>.json`` beside them is the
provenance of the one model of that tag (a fit's: `fit_provenance`), shown with it. A model's
responses are its ``*_spike_counts.parquet`` files, KCs × odors, one per condition (``on``,
``acute_off``, ...), in its experiment's folder or a folder under it (not one with a
params.csv or provenance.json of its own, which are of other models): found by the model's
tag or variant in their names, as whole ``_``-separated parts (``<tag>_<condition>``, or
after its base, ``<base>_sp0.05_<tag>_<condition>``), the longest of them that is, and of
models named alike, the one whose base begins the name.

The table of models (`listing`) has a column per parameter: when ``generated`` first, then
those a folder is added with to put first, then the others, those in more of the files first
(ties in the order they first come), then those to put last; those it is added with to hide,
not at all. Folders are scanned again whenever their files change (`scan`, by their sizes and
times), so models added to them are shown as soon as the tab is opened again.

Spike count files of no model whose paths in the folder added match one of its ``skip``
patterns (as `fnmatch`'s, ``*`` matching across folders too) are known not to be models (e.g.
intermediate fits cached beside them): not listed as of no model, only counted (``skipped``).
A file of a model is its run whatever the patterns.

Models chosen in the Admin tab are baselines (`add_baseline`; the ``model_baselines`` table), shown
first in their own table (`baseline_listing`). Their files are imported when chosen (copied into the
data folder, so backups have them: `import_baseline`), and shown as imported, with how the files on
tensor they were imported from differ from them now (`drift`), each time they are listed or opened.
Each is listed with a few sentences in plain words of how its model was made (`baseline_summary`, from
`SUMMARIES`, kept in the repository by its experiment's folder and name), shown by its Summary button.
When imported, the ``fit_mb_model`` kwargs its model was made with are found (`model_kwargs`): those
its files record, and that function's defaults at the commit they say made it, to fill in the rest.

Collections of models are set in the repository (`COLLECTIONS`: each a title, a few sentences of what it is, and its
models by their experiment's folder on tensor, name and base, each with a few sentences of its own), and shown between
the baselines and every model, each in a table of its own (`collection_listing`). Their files are imported in the Admin
tab (`import_collection`), as a baseline's are, and shown as imported, with how tensor's differ; until then (and models
added to a collection since), they are read on tensor. Their runs' ids are of the collection (`COLLECTION_RUN`), whichever
they are read from, so they open with no folder of model data added.
"""
from __future__ import annotations

import ast
import base64
import csv
import datetime as dt
import fnmatch
import hashlib
import json
import math
import os
import re
import shutil
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from . import config, tensor
from .odormeta import OdorIndex
from .odors import OdorFormatError, parse_odor

PARAMS = "params.csv"
PROVENANCE = "provenance.json"
SUFFIX = "_spike_counts.parquet"
FIT_PROVENANCE = re.compile(r"provenance_(.+)\.json")  # beside a params.csv: of its model of that tag (a fit's)
GENERATED = "generated"  # provenance.json's key of when its models were made: the table's first column
SEP = "->"  # between the keys of a nested parameter's path
STAR = "*"  # in the path of a parameter of one model alone (`own_params`), for its name
# the lists a folder is added with, by default (comma-separated): of parameters (the table's
# columns) to hide, put first and last, and patterns of spike count files known not to be models
DEFAULTS = {"hidden": "n_kcs,n_glomeruli", "first": "base", "last": "tag,variant,rate_on,rate_off,source_table", "skip": ""}
LISTS = tuple(DEFAULTS)
MAX_ENTRIES = 100_000  # files and folders scanned in a folder at most (not one of a whole user's data)
N_SPIKES = "n_spikes_for_response"  # how many spikes are a response, of a model's parameters
BASELINE_RUN = "olfdb:baselines/"  # the start of the id of a run of a baseline's imported copy (`baseline_listing`): then <its id>/<its file>
PARTIAL = ".partial"  # a baseline's files being imported (`import_baseline`), until all are
JOB_RUN = "olfdb:runs/"  # the start of the id of the spike counts of a baseline run on datasets (model_runs.py): then <its id>/<its file>
JOB_VIEW = "view"  # in such a run's folder: its spike counts, with a params.csv and provenance.json, as an experiment of one model
# a fitted model's rebuild archive (pyolfsysm.rebuild's: its wiring, APL weights and fitted parameters), beside its
# experiment's params.csv: rebuild/<its tag>/rebuild.json, imported with it, and what a run of it is made from (model_runs.py)
ARCHIVES, ARCHIVE_JSON = "rebuild", "rebuild.json"
# how each baseline's model was made, in a few sentences (`baseline_summary`): {"summaries": {"<its experiment's folder>/<its name>": text}}
SUMMARIES = Path(__file__).with_name("baseline_summaries.json")
# how the reference baseline models were made, at length (`baseline_details`): Markdown, shown below the baselines' table, folded
DETAILS = Path(__file__).with_name("baseline_details.md")
# what each model parameter means, a sentence or two (`param_glossary`): {"params": {name: text}}, shown on hover over its column
GLOSSARY = Path(__file__).with_name("model_params.json")
# the collections of models (`collections_config`): {"collections": [{"key", "title", "description", "experiment", "models":
# [{"name", "base", "experiment", "summary"}]}]}
COLLECTIONS = Path(__file__).with_name("model_collections.json")
COLLECTION_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")  # (its copy's folder, and in its runs' ids)
COLLECTION_RUN = "olfdb:collections/"  # the start of the id of a run of a collection's model: then <its key>/<its experiment's folder's name>/<its file>
# where fit_mb_model was at a commit: al_analysis' mb_model.py until 2026-11-12 (after, it only forwards to olfsysm's),
# then olfsysm's pyolfsysm (`fit_mb_model_defaults`); both repositories public, read from GitHub's raw files
FIT_MB_MODEL = {"al_analysis": ("al_analysis/mb_model.py", "mb_model.py"), "olfsysm": ("pyolfsysm/mb_model.py",)}
RAW_URL = "https://raw.githubusercontent.com/ejhonglab/{repo}/{commit}/{path}"
# of a commit not on GitHub (rebased before it was pushed), the last one there to change a file before a time
COMMITS_URL = "https://api.github.com/repos/ejhonglab/{repo}/commits?path={path}&until={until}&per_page=1"
# provenance keys of the commits a model was made at (its own provenance_<tag>.json's first, then its experiment's)
COMMIT_KEYS = {"al_analysis": ("al_analysis_commit", f"model{SEP}al_analysis{SEP}git_hash"),
               "olfsysm": ("pyolfsysm_commit", "olfsysm_commit", f"model{SEP}olfsysm{SEP}checkout{SEP}git_hash",
                           f"model{SEP}olfsysm{SEP}build{SEP}git_hash")}
NOT_MODEL_KWARGS = {"make_plots", "silent"}  # fit_mb_model kwargs of its output alone, not of the model
# fit_mb_model kwargs renamed since models were made with them (`renamed_kwargs`): before olfsysm bde95cb, the connectome
# shuffle was shuffle_connectome_seed (None: none) and shuffle_apl_pairs; since, shuffle_connectome and shuffle_seed
OLD_SHUFFLE = ("shuffle_connectome_seed", "shuffle_apl_pairs")

_lock = threading.Lock()
_scans: dict[str, tuple[tuple, dict]] = {}  # folder on the server -> (its files' sizes and times, its scan)
_hashes: dict[str, tuple[int, int, str]] = {}  # file on the server -> (its size, time, SHA-256), as when last hashed (`_sha256`)
_defaults: dict[tuple, Optional[tuple[str, dict]]] = {}  # (repository, commit, when made) -> `fit_mb_model_defaults`' (None: not there)


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def parse_list(text: Any) -> list[str]:
    """A comma-separated list (of parameter names or patterns) as entered, without blanks or repeats."""
    return list(dict.fromkeys(p.strip() for p in str(text or "").split(",") if p.strip()))


# ------------------------------------------------------------------ folders added
def _source(row) -> dict:
    return {"id": row["id"], "path": row["path"], "created_at": row["created_at"], **{k: row[k] for k in LISTS}}


def sources(db) -> list[dict]:
    """The folders added, oldest first: ``id``, ``path`` (on tensor, from its top), ``created_at``
    and each of `LISTS` (as entered)."""
    with db.connect() as con:
        return [_source(r) for r in con.execute("SELECT * FROM model_sources ORDER BY id")]


def _lists(body: dict, old: Optional[dict] = None) -> dict:
    """Each of `LISTS` from a request (cleaned up), else as it was, else its default."""
    return {k: ",".join(parse_list(body[k])) if isinstance(body.get(k), str) else (old or DEFAULTS)[k] for k in LISTS}


def add(db, body: dict, root: Path) -> tuple[int, dict]:
    """Add a folder on tensor ({"path", and any of `LISTS`}): refused unless the server can read
    it and finds a params.csv in it. Returns (HTTP status, the folder added as in `sources`, with
    its ``scan`` summary; or {"error"})."""
    c = tensor.check_dir(str(body.get("path") or ""), root)
    if not c["ok"]:
        return 400, {"error": c["error"] or "no folder given"}
    lists = _lists(body)
    try:
        s = scan(root / c["path"])
    except ScanError as e:
        return 400, {"error": str(e)}
    if not s["experiments"]:
        return 400, {"error": f"no {PARAMS} in it, nor in the folders under it"}
    with db.connect() as con:
        if con.execute("SELECT 1 FROM model_sources WHERE path = ?", (c["path"],)).fetchone():
            return 409, {"error": f"{c['path']} was added already"}
        cur = con.execute(f"INSERT INTO model_sources (path, created_at, {', '.join(LISTS)}) VALUES (?, ?{', ?' * len(LISTS)})",
                          (c["path"], now(), *(lists[k] for k in LISTS)))
        row = con.execute("SELECT * FROM model_sources WHERE id = ?", (cur.lastrowid,)).fetchone()
    return 200, {**_source(row), "scan": summary(s, parse_list(lists["skip"]))}


def update(db, source_id: int, body: dict) -> tuple[int, dict]:
    """Change a folder's lists (any of `LISTS`)."""
    with db.connect() as con:
        row = con.execute("SELECT * FROM model_sources WHERE id = ?", (source_id,)).fetchone()
        if row is None:
            return 404, {"error": "no such folder of model data"}
        lists = _lists(body, _source(row))
        con.execute(f"UPDATE model_sources SET {', '.join(f'{k} = ?' for k in LISTS)} WHERE id = ?", (*(lists[k] for k in LISTS), source_id))
        row = con.execute("SELECT * FROM model_sources WHERE id = ?", (source_id,)).fetchone()
    return 200, _source(row)


def delete(db, source_id: int) -> bool:
    """Forget a folder (nothing on tensor is touched). False if there was none."""
    with db.connect() as con:
        return con.execute("DELETE FROM model_sources WHERE id = ?", (source_id,)).rowcount > 0


# ------------------------------------------------------------------ scanning a folder
class ScanError(Exception):
    pass


def _value(text: str) -> Any:
    """A params.csv cell as a value: None if empty, a bool for True / False, else a number if it
    is a finite one, else the text."""
    if text == "":
        return None
    if text in ("True", "False"):
        return text == "True"
    try:
        f = float(text)
    except ValueError:
        return text
    if not math.isfinite(f):
        return text
    return int(f) if f.is_integer() and text.lstrip("+-").isdigit() else f


def _json_value(v: Any) -> Any:
    """A provenance.json value as a cell: a list (or an empty object) as its JSON, a number not
    finite as its text."""
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    return v


def flatten(d: dict, prefix: str = "") -> dict:
    """A provenance.json's keys as parameters, nested ones by their path (`SEP` between)."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and v:
            out.update(flatten(v, f"{prefix}{k}{SEP}"))
        else:
            out[f"{prefix}{k}"] = _json_value(v)
    return out


def keyed_by_model(flat: dict, names: set[str]) -> dict[str, tuple[str, str]]:
    """Of an experiment's provenance.json parameters (`flatten`'s), those of one of its models
    alone: under a dict (not at the top) most of whose keys are of `names` (its models' tags,
    variants and bases), a key of them. Each as (that name, the parameter with `STAR` for it:
    ``runs-><tag>->seconds`` as ``runs->*->seconds``). (E9's ``scales``, keyed kc, bouton and
    both, is the experiment's, though bouton is a base of its.)"""
    children: dict[tuple, set] = {}
    split = {key: key.split(SEP) for key in flat}
    for parts in split.values():
        for i in range(1, len(parts)):
            children.setdefault(tuple(parts[:i]), set()).add(parts[i])
    keyed = {p for p, ch in children.items() if 2 * sum(c in names for c in ch) > len(ch)}
    out = {}
    for key, parts in split.items():
        i = next((i for i in range(1, len(parts)) if parts[i] in names and tuple(parts[:i]) in keyed), None)
        if i is not None:
            out[key] = (parts[i], SEP.join([*parts[:i], STAR, *parts[i + 1:]]))
    return out


def own_params(flat: dict, keyed: dict[str, tuple[str, str]], model: dict) -> dict:
    """Of an experiment's provenance.json parameters, those of one model alone (of `keyed`, as
    `keyed_by_model` gives them): under its tag, variant or base (of those in one dict, the
    first of them), named with `STAR` for it."""
    mine = [str(model[k]) for k in ("tag", "variant", "base") if model.get(k) is not None]
    out = {}
    for key, (name, star) in keyed.items():
        if name in mine and (star not in out or mine.index(name) < out[star][0]):
            out[star] = (mine.index(name), flat[key])
    return {k: v for k, (_, v) in out.items()}


def natural(s: str) -> list:
    """A sort key of text with its numbers in their order (E2 before E10)."""
    return [int(t) if t.isdigit() else t.casefold() for t in re.split(r"(\d+)", s)]


def _files(folder: Path) -> list[tuple[str, int, int]]:
    """The params.csv, provenance.json (and `FIT_PROVENANCE`) and spike count files under a
    folder: (path from it, size, time), in order. Raises ScanError if it has over `MAX_ENTRIES`."""
    out, n = [], 0
    for d, dirs, names in os.walk(folder, onerror=lambda e: None):
        dirs.sort()
        n += len(dirs) + len(names)
        if n > MAX_ENTRIES:
            raise ScanError(f"over {MAX_ENTRIES:,} files and folders in it: choose the folder of the model outputs alone")
        # (paths as strings: pathlib's, for each of thousands of files, took most of the time of each listing)
        rel = os.path.relpath(d, folder)
        prefix = "" if rel == "." else rel.replace(os.sep, "/") + "/"
        for name in sorted(names):
            if name in (PARAMS, PROVENANCE) or name.endswith(SUFFIX) or FIT_PROVENANCE.fullmatch(name):
                try:
                    st = os.stat(os.path.join(d, name))
                except OSError:
                    continue
                out.append((prefix + name, st.st_size, st.st_mtime_ns))
    return out


def scan(folder: Path) -> dict:
    """A folder's experiments and models (see the module's docstring), made again only when its
    files have changed.

    Returns:
        dict with ``experiments`` (``key``: its folder, from the one scanned ('' for it); ``params``:
        params.csv's columns; ``provenance``: provenance.json as it is, or None; ``flat``: it as
        parameters; ``shared``: those of all its models (not `own_params`); ``keys``: those shown
        (`own_params`' named so); ``fit_provenance``: the `FIT_PROVENANCE` files beside it;
        ``error``: why one of them could not be read, or None), ``models`` (``experiment``,
        ``row`` (its index in params.csv), ``params`` (its row, a value per column), ``own``
        (provenance.json's parameters of it alone, see `own_params`), ``fit_provenance`` (the
        name of the `FIT_PROVENANCE` file of its tag, or None), ``runs``
        (``file`` (from the folder scanned), ``label`` (its condition, after the folder under its
        experiment's it is in, if any), ``prefix`` (what its name has before the model's)),
        ``n_spikes`` ({``value``, ``from``}, or None: `n_spikes_for_response`)), ``keys``
        (``name``, ``files`` (of how many params.csv and provenance.json files)), in the order
        they first come), and ``unmatched`` (spike count files of no model).
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise ScanError(f"{folder} is not a folder the server can read")
    files = _files(folder)
    sig = tuple(files)
    with _lock:
        hit = _scans.get(str(folder))
    if hit and hit[0] == sig:
        return hit[1]
    out = _scan(folder, [f for f, _, _ in files])
    with _lock:
        _scans[str(folder)] = (sig, out)
    return out


def _scan(folder: Path, files: list[str]) -> dict:
    exp_dirs = sorted({"" if (d := str(Path(f).parent)) == "." else d for f in files if Path(f).name == PARAMS}, key=natural)
    experiments, models, counts, unmatched = [], [], {}, []

    def seen(keys) -> None:
        for k in keys:
            counts[k] = counts.get(k, 0) + 1

    def owner(f: str) -> Optional[str]:
        """The experiment a file is of: the nearest folder above it with a params.csv, unless one
        with a provenance.json alone (models of no params.csv) is nearer."""
        parts = Path(f).parent.parts
        for i in range(len(parts), -1, -1):
            d = "/".join(parts[:i])
            if d in own:
                return d if d in exp_set else None
        return None

    exp_set = set(exp_dirs)
    own = exp_set | {"" if (d := str(Path(f).parent)) == "." else d for f in files if Path(f).name == PROVENANCE}
    runs_of: dict[str, list[str]] = {}
    fits_of: dict[str, list[str]] = {}  # a folder's FIT_PROVENANCE files
    for f in files:
        if FIT_PROVENANCE.fullmatch(Path(f).name):
            fits_of.setdefault("" if (d := str(Path(f).parent)) == "." else d, []).append(Path(f).name)
    for f in files:
        if f.endswith(SUFFIX):
            e = owner(f)
            if e is None:
                unmatched.append(f)
            else:
                runs_of.setdefault(e, []).append(f)
    for key in exp_dirs:
        d = folder / key
        fits = fits_of.get(key, [])
        exp = {"key": key, "params": [], "provenance": None, "flat": {}, "shared": {}, "keys": [], "fit_provenance": fits, "error": None}
        rows = []
        try:
            with open(d / PARAMS, newline="", encoding="utf-8-sig") as fh:
                reader = csv.DictReader(fh)
                exp["params"] = [c for c in (reader.fieldnames or []) if c]
                rows = [{c: _value((r.get(c) or "").strip()) for c in exp["params"]} for r in reader]
        except (OSError, UnicodeDecodeError, csv.Error) as e:
            exp["error"] = f"{PARAMS} could not be read: {e}"
        seen(exp["params"])
        if (d / PROVENANCE).is_file():
            try:
                exp["provenance"] = json.loads((d / PROVENANCE).read_text(encoding="utf-8"))
                if not isinstance(exp["provenance"], dict):
                    raise ValueError("it is not a JSON object")
                exp["flat"] = flatten(exp["provenance"])
            except (OSError, UnicodeDecodeError, ValueError) as e:
                exp["provenance"], exp["error"] = None, f"{PROVENANCE} could not be read: {e}"
        names = {str(r[k]) for r in rows for k in ("tag", "variant", "base") if r.get(k) is not None}
        keyed = keyed_by_model(exp["flat"], names)
        owns = [own_params(exp["flat"], keyed, r) for r in rows]
        exp["shared"] = {k: v for k, v in exp["flat"].items() if k not in keyed}
        exp["keys"] = [*exp["shared"], *dict.fromkeys(k for o in owns for k in o)]
        if exp["provenance"] is not None:
            seen(exp["keys"])
        experiments.append(exp)
        first = len(models)
        for i, r in enumerate(rows):
            fit = f"provenance_{r['tag']}.json" if r.get("tag") is not None else None
            models.append({"experiment": key, "row": i, "params": r, "own": owns[i], "fit_provenance": fit if fit in fits else None,
                           "runs": [], "n_spikes": _n_spikes(r, exp)})
        for f in runs_of.get(key, []):
            hits = _match(f, key, models[first:])
            if not hits:
                unmatched.append(f)
            for m, run in hits:
                m["runs"].append(run)
    for m in models:
        # (those in its experiment's folder first; APL on first, in a folder too: read/on before read/acute_off)
        m["runs"].sort(key=lambda r: (r["label"].count("/"), r["label"].rpartition("/")[2] not in ("on", ""), r["label"]))
    order = {}
    for e in experiments:
        for k in [*e["params"], *e["keys"]]:
            order.setdefault(k, len(order))
    keys = [{"name": k, "files": counts[k]} for k in sorted(order, key=order.get)]
    return {"experiments": experiments, "models": models, "keys": keys, "unmatched": sorted(unmatched)}


def _n_spikes(params: dict, exp: dict) -> Optional[dict]:
    """How many spikes are a response of a model: its own, else its experiment's base's (as
    ``base->...``, ``bases-><its base>->...`` or ``variants-><its base, variant or tag>->...``)."""
    if params.get(N_SPIKES) is not None:
        return {"value": params[N_SPIKES], "from": f"{N_SPIKES} in {PARAMS}"}
    named = [params.get(k) for k in ("base", "variant", "tag") if params.get(k) is not None]
    for k in (f"base{SEP}{N_SPIKES}", f"bases{SEP}{params.get('base')}{SEP}{N_SPIKES}",
              *(f"variants{SEP}{n}{SEP}{N_SPIKES}" for n in named), N_SPIKES):
        v = exp["flat"].get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return {"value": v, "from": f"{k} in {PROVENANCE}"}
    return None


def _spans(stem: str, name: str) -> list[tuple[int, int]]:
    """Where `name` is in `stem` as whole '_'-separated parts."""
    out, i = [], stem.find(name)
    while name and i >= 0:
        j = i + len(name)
        if (i == 0 or stem[i - 1] == "_") and (j == len(stem) or stem[j] == "_"):
            out.append((i, j))
        i = stem.find(name, i + 1)
    return out


def _match(f: str, exp: str, models: list[dict]) -> list[tuple[dict, dict]]:
    """The models of an experiment a spike count file is of (see the module's docstring), each
    with the file as one of its runs; none if it names none of them."""
    rel = Path(f).relative_to(exp) if exp else Path(f)
    stem = rel.name[: -len(SUFFIX)]
    sub = rel.parent.as_posix()
    best, hits = None, []
    for m in models:
        p = m["params"]
        for name in dict.fromkeys(str(p[k]) for k in ("tag", "variant") if p.get(k) is not None):
            for i, j in _spans(stem, name):
                prefix, base = stem[:i].rstrip("_"), str(p.get("base") or "")
                score = (len(name), len(base) if base and (prefix == base or prefix.startswith(base + "_")) else 0, -i)
                cond = stem[j:].lstrip("_")
                run = {"file": f, "label": f"{sub}/{cond}" if sub != "." else cond, "prefix": prefix}
                if best is None or score > best:
                    best, hits = score, [(m, run)]
                elif score == best and all(h[0] is not m for h in hits):
                    hits.append((m, run))
    return hits


def skips(path: str, patterns) -> bool:
    """Whether a spike count file of no model (its path in the folder added) is known not to be one."""
    return any(fnmatch.fnmatchcase(path, p) for p in patterns)


def summary(s: dict, skip=()) -> dict:
    """How much a scan found: experiments, models, runs, spike count files of no model, and of
    those, how many `skip`'s patterns say are not models."""
    n = sum(skips(f, skip) for f in s["unmatched"])
    return {"experiments": len(s["experiments"]), "models": len(s["models"]),
            "runs": sum(len(m["runs"]) for m in s["models"]), "unmatched": len(s["unmatched"]) - n, "skipped": n}


# ------------------------------------------------------------------ the table
def columns(keys: list[dict], hidden: list[str], first: list[str], last: list[str]) -> list[str]:
    """The table's columns: `GENERATED`, `first`, the others (those in more files first, ties
    in the order they first come), `last`; but those `hidden`, and those no file has."""
    have = {k["name"] for k in keys}
    put = {GENERATED, *first, *last}
    rest = [k["name"] for k in sorted(keys, key=lambda k: -k["files"]) if k["name"] not in put]  # (sorted is stable)
    return [c for c in dict.fromkeys([GENERATED, *first, *rest, *last]) if c in have and c not in hidden]


def listing(db, root: Path) -> dict:
    """The Models tab's table: every model of every folder added.

    Returns:
        dict with ``sources`` (as `sources`, with ``ok``, ``error`` and the ``scan`` summary),
        ``columns`` (`columns`, of every folder's keys: their lists joined), ``experiments`` (key
        ``<source id>/<folder>`` -> ``source``, ``folder``, ``params``, ``flat`` (`scan`'s
        ``shared``: the parameters of all its models), ``error``), ``models`` (as `scan`'s,
        ``experiment`` that key, each run's ``id`` its file's path on tensor, from its top), and
        ``unmatched`` (paths on tensor too; but those its folder's patterns say are not models), and
        ``glossary`` (`param_glossary`'s).
    """
    out = {"sources": [], "experiments": {}, "models": [], "unmatched": []}
    keys: dict[str, int] = {}
    lists = {k: [] for k in LISTS}
    for src in sources(db):
        c = tensor.check_dir(src["path"], root)
        entry = {**src, "ok": False, "error": c["error"], "scan": None}
        out["sources"].append(entry)
        for k in LISTS:
            lists[k] += parse_list(src[k])
        if not c["ok"]:
            continue
        try:
            s = scan(root / c["path"])
        except ScanError as e:
            entry["error"] = str(e)
            continue
        skip = parse_list(src["skip"])
        entry.update(ok=True, scan=summary(s, skip))
        for k in s["keys"]:
            keys[k["name"]] = keys.get(k["name"], 0) + k["files"]
        for e in s["experiments"]:
            out["experiments"][f"{src['id']}/{e['key']}"] = _listed_experiment(src, e["key"], e)
        for m in s["models"]:
            out["models"].append(_listed_model(m, f"{src['id']}/{m['experiment']}", c["path"]))
        out["unmatched"] += [f"{c['path']}/{f}" for f in s["unmatched"] if not skips(f, skip)]
    out["columns"] = _columns(keys, lists)
    out["glossary"] = param_glossary()
    return out


def param_glossary() -> dict[str, str]:
    """What each model parameter means, by its name (`GLOSSARY`; empty if it cannot be read)."""
    try:
        params = json.loads(GLOSSARY.read_text())["params"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return {k: v for k, v in params.items() if isinstance(v, str)} if isinstance(params, dict) else {}


def _listed_experiment(src: Optional[dict], folder: str, e: dict) -> dict:
    return {"source": src["id"] if src else None, "folder": folder, "params": e["params"], "flat": e["shared"], "fit_provenance": e["fit_provenance"],
            "error": e["error"]}


def _listed_model(m: dict, key: str, path: str, sub: str = "") -> dict:
    """A model of `scan`'s as listed: of the experiment `key`, its runs' ids their files' paths
    on tensor (`path` that of the folder scanned, `sub` of it in the folder added)."""
    return {**m, "experiment": key, "runs": [{**r, "id": f"{path}/{r['file']}", "file": f"{sub}/{r['file']}" if sub else r["file"]}
                                             for r in m["runs"]]}


def _columns(keys: dict[str, int], lists: dict[str, list[str]]) -> list[str]:
    return columns([{"name": k, "files": n} for k, n in keys.items()],
                   set(lists["hidden"]), list(dict.fromkeys(lists["first"])), list(dict.fromkeys(lists["last"])))


# ------------------------------------------------------------------ baselines
def model_name(params: dict) -> Optional[str]:
    """What a model is called in its params.csv: its tag, else its variant (else None)."""
    v = next((params[k] for k in ("tag", "variant") if params.get(k) is not None), None)
    return None if v is None else str(v)


def _baseline(row) -> dict:
    return {k: row[k] for k in ("id", "experiment", "name", "base", "row", "created_at", "imported_at")}


def _baseline_rows(db) -> list[dict]:
    """The baselines with what their files were when imported (``files``: name -> {``size``,
    ``mtime_ns``, ``sha256``}, empty if never) and its fit_mb_model kwargs (``kwargs``: `model_kwargs`', None if
    not found)."""
    with db.connect() as con:
        rows = con.execute("SELECT * FROM model_baselines ORDER BY id").fetchall()
    return [{**_baseline(r), "files": json.loads(r["imported_json"])["files"] if r["imported_json"] else {},
             "kwargs": json.loads(r["kwargs_json"]) if r["kwargs_json"] else None} for r in rows]


def baselines(db) -> list[dict]:
    """The models chosen as baselines, in the order chosen: ``id``, ``experiment`` (its folder on
    tensor, from its top), ``name`` (`model_name`), ``base``, ``row`` (in its params.csv, when
    chosen or imported), ``created_at`` and ``imported_at`` (when its files were copied into
    the data folder, `import_baseline`; None if never)."""
    with db.connect() as con:
        return [_baseline(r) for r in con.execute("SELECT * FROM model_baselines ORDER BY id")]


def baseline_dir(baseline_id: int) -> Path:
    """Where a baseline's files are imported (`import_baseline`), laid out as its experiment's folder."""
    return config.MODEL_BASELINES_DIR / str(baseline_id)


def _source_of(path: str, srcs: list[dict]) -> Optional[dict]:
    """The folder added that a path on tensor is in (or is), the nearest it."""
    return max((s for s in srcs if path == s["path"] or path.startswith(s["path"] + "/")), key=lambda s: len(s["path"]), default=None)


def _base(params: dict) -> Optional[str]:
    return None if params.get("base") is None else str(params["base"])


def _find(models: list[dict], name: Optional[str], base: Optional[str], row: int) -> Optional[dict]:
    """Of an experiment's models, the one named `name`, of `base` if one is (as models of two
    bases may share a tag), and of those, the one in `row`, else the first; of no name, the one
    in `row`, if it has none."""
    named = [m for m in models if model_name(m["params"]) == name]
    named = [m for m in named if _base(m["params"]) == base] or named
    return next((m for m in named if m["row"] == row), named[0] if name is not None and named else None)


def archive_of(folder: Path, m: dict) -> Optional[str]:
    """A model's rebuild archive (`ARCHIVES`) in its experiment's folder, by its tag: its path there, or None."""
    tag = str(m["params"].get("tag") or m.get("name") or "")
    rel = f"{ARCHIVES}/{tag}"
    return rel if tag and "/" not in tag and (folder / rel / ARCHIVE_JSON).is_file() else None


def _found(s: dict, b: dict) -> tuple[Optional[dict], Optional[dict]]:
    """A baseline's experiment and model in a scan of its experiment's folder (None if not there)."""
    e = next((e for e in s["experiments"] if e["key"] == ""), None)
    return e, _find([m for m in s["models"] if m["experiment"] == ""], b["name"], b["base"], b["row"]) if e else None


def _sha256(path: Path) -> str:
    """A file's SHA-256, hashed again only when its size or time changes."""
    st = path.stat()
    with _lock:
        hit = _hashes.get(str(path))
    if hit and hit[:2] == (st.st_size, st.st_mtime_ns):
        return hit[2]
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    with _lock:
        _hashes[str(path)] = (st.st_size, st.st_mtime_ns, h.hexdigest())
    return h.hexdigest()


def _model_files(folder: Path, m: dict) -> list[str]:
    """A model's own files in its experiment's folder (`m` as scanned there), as imported: its provenance_<tag>.json, its
    runs' spike count files and its rebuild archive's (`archive_of`), if it has them."""
    names = [m["fit_provenance"]] if m["fit_provenance"] and (folder / m["fit_provenance"]).is_file() else []
    names += [r["file"] for r in m["runs"]]
    if rel := archive_of(folder, m):  # (its rebuild archive, what runs of it are made from)
        names += [f"{rel}/{f.name}" for f in sorted((folder / rel).iterdir()) if f.is_file()]
    return names


def _copy_in(files: list[tuple[Path, str]], dest: Path) -> dict:
    """Files copied into a folder of the data folder, in place of what it held: each (where it is, its path in `dest`),
    its time kept (imported again unchanged, backups are still current). They are copied into ``<dest>.partial`` first, so
    `dest` is only ever whole. Returns what they were, by their paths in `dest`: ``size``, ``mtime_ns`` and ``sha256``.
    Raises OSError (`dest` left as it was)."""
    part, old = dest.with_name(f"{dest.name}{PARTIAL}"), dest.with_name(f"{dest.name}.old")
    out = {}
    try:
        shutil.rmtree(part, ignore_errors=True)
        for src, rel in files:
            (part / rel).parent.mkdir(parents=True, exist_ok=True)
            st = src.stat()
            shutil.copy2(src, part / rel)
            out[rel] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": _sha256(part / rel)}
        shutil.rmtree(old, ignore_errors=True)
        if dest.exists():
            dest.rename(old)
        part.rename(dest)
        shutil.rmtree(old, ignore_errors=True)
    except OSError:
        shutil.rmtree(part, ignore_errors=True)
        raise
    return out


def add_baseline(db, body: dict, root: Path) -> tuple[int, dict]:
    """Choose a model as a baseline ({"experiment": its ``<source id>/<folder>`` as `listing`
    keys it, "row": its row}), its files imported (`import_baseline`). It is kept by its
    experiment's folder on tensor, its name, base (models of two bases may share a name) and row
    (`baselines`), so it is found again if its folder of model data is added again, or rows are
    added before it. Returns (HTTP status, the baseline as in `baselines`; or {"error"})."""
    key, row = str(body.get("experiment") or ""), body.get("row")
    sid, _, folder = key.partition("/")
    if not sid.isdigit() or not isinstance(row, int) or isinstance(row, bool):
        return 400, {"error": 'expected {"experiment": "<folder id>/<its folder>", "row": <its row>}'}
    src = next((s for s in sources(db) if s["id"] == int(sid)), None)
    if src is None:
        return 404, {"error": "no such folder of model data"}
    c = tensor.check_dir(src["path"], root)
    if not c["ok"]:
        return 400, {"error": f"{src['path']} cannot be read: {c['error']}"}
    try:
        s = scan(root / c["path"])
    except ScanError as e:
        return 400, {"error": str(e)}
    m = next((m for m in s["models"] if m["experiment"] == folder and m["row"] == row), None)
    if m is None:
        return 404, {"error": f"no model in row {row + 1} of the {PARAMS} of {folder or src['path']}"}
    path, name, base = f"{c['path']}/{folder}" if folder else c["path"], model_name(m["params"]), _base(m["params"])
    mates = [x for x in s["models"] if x["experiment"] == folder]
    if any(_find(mates, b["name"], b["base"], b["row"]) is m for b in baselines(db) if b["experiment"] == path):
        return 409, {"error": f"{name or f'row {row + 1}'} of {path} is a baseline already"}
    with db.connect() as con:
        bid = con.execute("INSERT INTO model_baselines (experiment, name, base, row, created_at) VALUES (?, ?, ?, ?, ?)",
                          (path, name, base, row, now())).lastrowid
    status, out = import_baseline(db, bid, root)
    if status != 200:
        with db.connect() as con:
            con.execute("DELETE FROM model_baselines WHERE id = ?", (bid,))
    return status, out


def import_baseline(db, baseline_id: int, root: Path) -> tuple[int, dict]:
    """Copy a baseline's files from tensor into the data folder (`baseline_dir`, so backups have
    them), in place of any copy made before: its experiment's params.csv and provenance.json,
    its own provenance_<tag>.json, its runs' spike count files and its rebuild archive, if it has one
    (`archive_of`), with what they were (size, time and SHA-256) to tell drift by (`drift`), and the
    fit_mb_model kwargs its model was made with (`model_kwargs`). Returns (HTTP status, the baseline as in
    `baselines`; or {"error"})."""
    b = next((b for b in _baseline_rows(db) if b["id"] == baseline_id), None)
    if b is None:
        return 404, {"error": "no such baseline"}
    c = tensor.check_dir(b["experiment"], root)
    if not c["ok"]:
        return 400, {"error": f"{b['experiment']} cannot be read: {c['error']}"}
    folder = root / c["path"]
    try:
        e, m = _found(scan(folder), b)
    except ScanError as err:
        return 400, {"error": str(err)}
    if m is None:
        return 404, {"error": f"no model {b['name'] or 'in row {}'.format(b['row'] + 1)} in the {PARAMS} of {b['experiment']} any more"}
    names = [n for n in (PARAMS, PROVENANCE) if (folder / n).is_file()] + _model_files(folder, m)
    dest = baseline_dir(baseline_id)
    try:
        files = _copy_in([(folder / n, n) for n in names], dest)
    except OSError as err:
        return 500, {"error": f"its files could not be imported: {err}"}
    with db.connect() as con:
        con.execute("UPDATE model_baselines SET imported_at = ?, imported_json = ?, row = ? WHERE id = ?",
                    (now(), json.dumps({"files": files}), m["row"], baseline_id))
    _store_kwargs(db, baseline_id, dest, m)
    with db.connect() as con:
        return 200, _baseline(con.execute("SELECT * FROM model_baselines WHERE id = ?", (baseline_id,)).fetchone())


def _fetch_source(repo: str, commit: str, path: str) -> Optional[str]:
    """A file of one of the lab's repositories at a commit, from GitHub (None if it has no such file there)."""
    try:
        with urllib.request.urlopen(RAW_URL.format(repo=repo, commit=commit, path=path), timeout=30) as r:
            return r.read().decode()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def signature_defaults(source: str, func: str = "fit_mb_model") -> Optional[dict]:
    """The defaults of a function's arguments in a module's source, by name (one not a literal as its
    source text, e.g. ``np.inf``); None if the module defines no such function."""
    tree = ast.parse(source)
    f = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func), None)
    if f is None:
        return None
    a = f.args
    pairs = [*zip(a.args[len(a.args) - len(a.defaults):], a.defaults), *((k, d) for k, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None)]
    out = {}
    for arg, d in pairs:
        try:
            out[arg.arg] = ast.literal_eval(d)
        except ValueError:
            out[arg.arg] = ast.get_source_segment(source, d)
    return out


def _commit_before(repo: str, path: str, until: str) -> Optional[str]:
    """The last commit on GitHub (its default branch) to change a file of a repository before a time (ISO 8601), or None."""
    url = COMMITS_URL.format(repo=repo, path=path, until=urllib.parse.quote(until))
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"}), timeout=30) as r:
        found = json.loads(r.read())
    return found[0]["sha"] if found else None


def fit_mb_model_defaults(repo: str, commit: str, made: Optional[str] = None) -> Optional[tuple[str, dict]]:
    """fit_mb_model's defaults (`signature_defaults`) in a repository of `FIT_MB_MODEL` at a commit, and the
    commit they are of: that one, or if GitHub does not have it (rebased before it was pushed), the last one
    there to change the file before `made` (when the model was made, ISO 8601), if given. None if it was not
    there (al_analysis' after it moved to olfsysm, olfsysm's before). Raises OSError if GitHub cannot be read."""
    key = (repo, commit, made)
    with _lock:
        if key in _defaults:
            return _defaults[key]
    out = None
    for path in FIT_MB_MODEL[repo]:
        src, at = _fetch_source(repo, commit, path), commit
        if src is None and made and (at := _commit_before(repo, path, made)):
            src = _fetch_source(repo, at, path)
        if src is not None and (d := signature_defaults(src)) is not None:
            out = (at, d)
            break
    with _lock:
        _defaults[key] = out
    return out


def renamed_kwargs(d: dict) -> dict:
    """fit_mb_model kwargs (or a params.csv row, or its defaults) with any of `OLD_SHUFFLE` as they are named now:
    ``shuffle_connectome`` ('pairs_kept' if ``shuffle_apl_pairs`` was True or not given, else 'pairs_broken';
    None if ``shuffle_connectome_seed`` was) and ``shuffle_seed`` (``shuffle_connectome_seed``)."""
    if not any(k in d for k in OLD_SHUFFLE):
        return d
    d = dict(d)
    seed, pairs = d.pop(OLD_SHUFFLE[0], None), d.pop(OLD_SHUFFLE[1], None)
    if isinstance(seed, float) and seed.is_integer():
        seed = int(seed)
    on = seed is not None and seed != ""
    d.setdefault("shuffle_connectome", ("pairs_broken" if pairs is False else "pairs_kept") if on else None)
    d.setdefault("shuffle_seed", seed if on else None)
    return d


def _read_json(path: Path) -> dict:
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def model_kwargs(folder: Path, m: dict) -> dict:
    """The fit_mb_model kwargs a model (`m`, as scanned in its experiment's `folder`) was made with.

    Returns:
        dict with ``recorded``: those its files record (its experiment's provenance.json's ``base``, of all
        its models, then its params.csv row's ``base_kwargs_json``, its own provenance_<tag>.json's ``base``,
        and its rebuild archive's ``model_kws``, each over the one before; not those of its output alone, `NOT_MODEL_KWARGS`;
        those renamed since as they are named now, `renamed_kwargs`, as are the defaults),
        ``defaults``: the function's (every argument's) at the commit its provenance says made it, and
        ``source``: that, as ``<repository>@<commit>`` (al_analysis', if fit_mb_model was there then, else
        olfsysm's), and ``note``: if that is not the commit named (one not on GitHub), how it was chosen (else
        None); ``error``: why there are no defaults (None if there are).
    """
    exp = _read_json(folder / PROVENANCE)
    fit = _read_json(folder / m["fit_provenance"]) if m.get("fit_provenance") else {}
    rel = archive_of(folder, m)
    try:
        row = json.loads(m["params"].get("base_kwargs_json") or "{}")
    except (TypeError, ValueError):
        row = None
    recorded = {}
    for d in (exp.get("base"), row, fit.get("base"), _read_json(folder / rel / ARCHIVE_JSON).get("model_kws") if rel else None):
        if isinstance(d, dict):
            recorded.update(d)
    recorded = renamed_kwargs(recorded)
    out = {"recorded": {k: v for k, v in recorded.items() if k not in NOT_MODEL_KWARGS}, "defaults": None, "source": None, "note": None,
           "error": None}
    flats = [flatten(fit), flatten(exp)]
    made = next((str(f[k]) for f in flats for k in (GENERATED, f"model{SEP}timestamp") if f.get(k)), None)
    commits = {repo: next((str(f[k]) for f in flats for k in keys if f.get(k)), None) for repo, keys in COMMIT_KEYS.items()}
    if not any(commits.values()):
        out["error"] = "its provenance names no commit of al_analysis or olfsysm"
        return out
    try:
        for repo, commit in commits.items():
            if commit and (found := fit_mb_model_defaults(repo, commit, made)) is not None:
                at, d = found
                out.update(defaults=renamed_kwargs(d), source=f"{repo}@{at}")
                if at != commit:
                    out["note"] = (f"{repo}@{commit[:7]}, which made it, is not on GitHub: fit_mb_model as in the last commit there "
                                   f"to change its file before it was made ({made})")
                return out
    except (OSError, ValueError, SyntaxError) as e:
        out["error"] = f"fit_mb_model could not be read from GitHub: {e}"
        return out
    out["error"] = "no fit_mb_model at " + " or ".join(f"{r}@{c[:7]}" for r, c in commits.items() if c)
    return out


def _store_kwargs(db, baseline_id: int, folder: Path, m: dict) -> None:
    with db.connect() as con:
        con.execute("UPDATE model_baselines SET kwargs_json = ? WHERE id = ?", (json.dumps(model_kwargs(folder, m)), baseline_id))


def refresh_kwargs(db, baseline_id: int) -> bool:
    """Find a baseline's fit_mb_model kwargs again (`model_kwargs`) in its imported copy, as `import_baseline`
    does. False if it has none."""
    b = next((b for b in _baseline_rows(db) if b["id"] == baseline_id), None)
    folder = baseline_dir(baseline_id)
    if b is None or b["imported_at"] is None or not folder.is_dir():
        return False
    _, m = _found(scan(folder), b)
    if m is None:
        return False
    _store_kwargs(db, baseline_id, folder, m)
    return True


def delete_baseline(db, baseline_id: int) -> bool:
    """A model no longer a baseline (it is still listed with the others), its imported files
    moved to the folder of deleted things (``model_baselines/<id>`` there). False if it was not one."""
    with db.connect() as con:
        if not con.execute("DELETE FROM model_baselines WHERE id = ?", (baseline_id,)).rowcount:
            return False
    if baseline_dir(baseline_id).exists():
        dest = config.DELETED_DIR / "model_baselines" / f"{baseline_id}_{dt.datetime.now():%Y%m%d-%H%M%S}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(baseline_dir(baseline_id), dest)
    return True


def drift(b: dict, e: dict, m: dict, root: Path) -> list[str]:
    """How a baseline's files on tensor now differ from its imported copy (`import_baseline`;
    `e` and `m` its experiment and model, as scanned there): its row of params.csv (its values,
    not the other rows'), the keys of provenance.json, and its other files' contents (by
    SHA-256), runs gone or added. Empty if none."""
    c = tensor.check_dir(b["experiment"], root)
    if not c["ok"]:
        return [f"its folder on tensor cannot be read: {c['error']}"]
    folder = root / c["path"]
    try:
        now_e, now_m = _found(scan(folder), b)
    except ScanError as err:
        return [str(err)]
    return _drift(b, e, m, folder, now_e, now_m)


def _drift(b: dict, e: dict, m: dict, folder: Path, now_e: Optional[dict], now_m: Optional[dict]) -> list[str]:
    """`drift`'s, of the experiment and model as scanned on tensor (`now_e`, `now_m`; None if not there), in `folder`."""
    out = []
    if now_m is None:
        out.append(f"no model {b['name'] or 'in row {}'.format(b['row'] + 1)} in its {PARAMS} any more" if now_e else f"no {PARAMS} any more")
    else:
        for what, old, new in ((f"its row of {PARAMS}", m["params"], now_m["params"]), (PROVENANCE, e["flat"], now_e["flat"])):
            changed = [k for k in dict.fromkeys([*old, *new]) if old.get(k) != new.get(k)]
            if changed:
                out.append(f"{what}: {', '.join(changed[:6])}{f' and {len(changed) - 6} more' if len(changed) > 6 else ''}")
        for n in [now_m["fit_provenance"], *(r["file"] for r in now_m["runs"])]:
            if n and n not in b["files"]:
                out.append(f"{n}: on tensor, not imported")
        rel = archive_of(folder, now_m)
        if rel and not any(n.startswith(f"{rel}/") for n in b["files"]):
            out.append(f"{rel}/: its rebuild archive, on tensor, not imported (import it again for it to be run from that)")
    for n, was in b["files"].items():
        if n in (PARAMS, PROVENANCE):
            continue
        p = folder / n
        try:
            if _sha256(p) != was["sha256"]:
                out.append(f"{n}: not as imported")
        except OSError:
            out.append(f"{n}: gone from tensor")
    return out


def baseline_summary(experiment: str, name: Optional[str]) -> Optional[str]:
    """How a baseline's model was made, in a few sentences of plain words (paragraphs apart by a blank line), from
    `SUMMARIES`: by its experiment's path on tensor and its name (``<path>/<name>``), else by the last folder of
    that path (``E13_bouton_coincidence/bouton_base``), so a folder moved on tensor keeps its texts. None if it has none."""
    try:
        texts = json.loads(SUMMARIES.read_text())["summaries"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if name is None or not isinstance(texts, dict):
        return None
    path = str(experiment).rstrip("/")
    for key in (f"{path}/{name}", f"{path.rsplit('/', 1)[-1]}/{name}"):
        if isinstance(texts.get(key), str):
            return texts[key]
    return None


def baseline_details() -> Optional[str]:
    """How the reference baseline models were made, at length (`DETAILS`, Markdown with tables), as HTML; None if
    there is none."""
    import markdown

    try:
        return markdown.markdown(DETAILS.read_text(), extensions=["tables"])
    except OSError:
        return None


def baseline_listing(db, root: Path) -> dict:
    """The baselines' table, as `listing`'s of them alone: each as imported (`import_baseline`;
    its runs' ids `BASELINE_RUN`<its id>/<file>), with how its files on tensor differ from that
    (`drift`), or if never imported, as on tensor (scanning only its experiment's folder, so it
    is quick, to be shown before the rest).

    Returns:
        dict with ``baselines`` (as `baselines`, with ``kwargs`` (`model_kwargs`', as imported; None if not
        found), ``ok``, ``error`` (why it is not shown), ``summary``
        (how its model was made, `baseline_summary`'s; None if none),
        ``drift`` (`drift`'s, None if not imported), ``archive`` (its imported rebuild archive, `archive_of`'s; None
        if it has none) and ``model``, its index in ``models``),
        ``experiments``, ``models`` (each with ``baseline``, its id) and ``columns``, as `listing`'s
        (an experiment of no folder added any more keyed ``baseline:<its id>``), ``details``
        (`baseline_details`'s HTML, or None) and ``glossary`` (`param_glossary`'s).
    """
    out = {"baselines": [], "experiments": {}, "models": []}
    srcs, keys, lists = sources(db), {}, {k: [] for k in LISTS}
    for b in _baseline_rows(db):
        entry = {**{k: v for k, v in b.items() if k != "files"}, "ok": False, "error": None, "drift": None, "model": None, "archive": None,
                 "summary": baseline_summary(b["experiment"], b["name"])}
        out["baselines"].append(entry)
        src = _source_of(b["experiment"], srcs)
        if b["imported_at"] is None:
            c = tensor.check_dir(b["experiment"], root)
            if src is None or not c["ok"]:
                entry["error"] = "its folder of model data is not added (any more)" if src is None else c["error"]
                continue
            folder = root / c["path"]
            path = c["path"]
        else:
            folder, path = baseline_dir(b["id"]), f"{BASELINE_RUN}{b['id']}"
        try:
            e, m = _found(scan(folder), b)
        except ScanError as err:
            entry["error"] = str(err)
            continue
        if m is None:
            which = b["name"] or "in row {}".format(b["row"] + 1)
            entry["error"] = (f"no {PARAMS} in it any more" if e is None else f"no model {which} in its {PARAMS} any more") \
                if b["imported_at"] is None else f"its imported copy has no model {which}"
            continue
        if b["imported_at"] is not None:
            entry["drift"] = drift(b, e, m, root)
            entry["archive"] = archive_of(folder, m)
        sub = b["experiment"][len(src["path"]) + 1:] if src else b["experiment"]
        key = f"{src['id']}/{sub}" if src else f"baseline:{b['id']}"
        out["experiments"][key] = _listed_experiment(src, sub, e)
        out["models"].append({**_listed_model(m, key, path, sub), "baseline": b["id"]})
        entry.update(ok=True, model=len(out["models"]) - 1)
        for k in [*e["params"], *e["keys"]]:
            keys[k] = keys.get(k, 0) + 1
        for k in LISTS:
            lists[k] += parse_list(src[k]) if src else []
    out["columns"] = _columns(keys, lists)
    out["details"] = baseline_details()
    out["glossary"] = param_glossary()
    return out


# ------------------------------------------------------------------ collections
def collections_config() -> tuple[list[dict], Optional[str]]:
    """The collections of models of `COLLECTIONS`, in its order: each with ``key``, ``title``, ``description`` (or None)
    and ``models``, each with ``name`` (its tag, else variant, in its params.csv), ``base`` (or None: of models of two
    bases with one name, the first), ``experiment`` (its folder on tensor, from its top: its own, else its collection's),
    ``folder`` (that folder's name, which its copy is kept under) and ``summary`` (or None).

    Returns:
        (those collections, None), or (none, why the file is not as it should be); with no file, none and None.
    """
    try:
        raw = json.loads(COLLECTIONS.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return [], None
    except (OSError, ValueError) as e:
        return [], f"{COLLECTIONS.name} could not be read: {e}"
    try:
        return _checked_collections(raw), None
    except ValueError as e:
        return [], f"{COLLECTIONS.name}: {e}"


def _text(v: Any, what: str, required: bool = False) -> Optional[str]:
    """A text of `COLLECTIONS`, stripped (None if left out, unless `required`). Raises ValueError, saying `what` it is."""
    if v is None and not required:
        return None
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"{what} is to be text{'' if required else ', or left out'}")
    return v.strip()


def _checked_collections(raw: Any) -> list[dict]:
    """`collections_config`'s, of `COLLECTIONS` as read. Raises ValueError for what is not as it should be."""
    items = raw.get("collections") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        raise ValueError('expected {"collections": [...]}')
    out = []
    for i, c in enumerate(items, 1):
        key = c.get("key") if isinstance(c, dict) else None
        if not isinstance(key, str) or not COLLECTION_KEY.fullmatch(key):
            raise ValueError(f"collection {i} has no key of letters, digits, _ and - (not first)")
        if any(x["key"] == key for x in out):
            raise ValueError(f"two collections are keyed {key}")
        models, folders, members = c.get("models"), {}, []
        if not isinstance(models, list) or not models:
            raise ValueError(f"{key} has no models")
        for j, m in enumerate(models, 1):
            what = f"{key}'s model {j}"
            if not isinstance(m, dict):
                raise ValueError(f"{what} is not an object")
            name = _text(m.get("name"), f"{what}'s name (its tag, or variant, in its params.csv)", True)
            exp = _text(m.get("experiment", c.get("experiment")), f"{what}'s experiment (its folder on tensor, from its top)", True).strip("/")
            parts = exp.split("/")
            if any(p in ("", ".", "..") for p in parts):
                raise ValueError(f"{what}'s experiment, {exp}, is not the path of a folder from the top of tensor")
            if folders.setdefault(parts[-1], exp) != exp:
                raise ValueError(f"{key} has models of two experiments named {parts[-1]} ({folders[parts[-1]]} and {exp}): its copy keeps "
                                 "them by that name")
            member = {"name": name, "base": _text(m.get("base"), f"{what}'s base"), "experiment": exp, "folder": parts[-1],
                      "summary": _text(m.get("summary"), f"{what}'s summary")}
            if any(_member_key(x) == _member_key(member) for x in members):
                raise ValueError(f"{key} has {_named(member)} of {exp} twice")
            members.append(member)
        out.append({"key": key, "title": _text(c.get("title"), f"{key}'s title", True),
                    "description": _text(c.get("description"), f"{key}'s description"), "models": members})
    return out


def _member_key(mem: dict) -> str:
    """A collection's model (`collections_config`'s) as its copy's record keys it: its experiment's folder's name, its name and base."""
    return json.dumps([mem["folder"], mem["name"], mem["base"]])


def _named(mem: dict) -> str:
    return mem["name"] + (f" (base {mem['base']})" if mem["base"] is not None else "")


def collection_dir(key: str) -> Path:
    """Where a collection's files are imported (`import_collection`): a folder for each of its experiments, by the name of
    its folder on tensor, laid out as that."""
    return config.MODEL_COLLECTIONS_DIR / key


def _collection_rows(db) -> dict[str, dict]:
    """The collections imported, by key: ``imported_at``, ``files`` and ``members`` (as `import_collection` records them),
    and ``kwargs`` (by `_member_key`)."""
    with db.connect() as con:
        rows = con.execute("SELECT * FROM model_collections").fetchall()
    out = {}
    for r in rows:
        imported = json.loads(r["imported_json"])
        out[r["collection"]] = {"imported_at": r["imported_at"], "files": imported["files"], "members": imported["members"],
                                "kwargs": json.loads(r["kwargs_json"])}
    return out


def import_collection(db, key: str, root: Path) -> tuple[int, dict]:
    """Copy a collection's files from tensor into the data folder (`collection_dir`, so backups have them), in place of any
    copy made before: of each of its experiments, its params.csv and provenance.json, and of each of its models there, its
    own files, as a baseline's are imported (`_model_files`), with what they were (size, time and SHA-256) to tell drift
    by, and the fit_mb_model kwargs each model was made with (`model_kwargs`). Nothing is copied unless every model is found.

    Returns:
        (HTTP status, {``key``, ``imported_at``, ``models`` and ``files`` (how many)}; or {"error"}).
    """
    cols, err = collections_config()
    c = next((c for c in cols if c["key"] == key), None)
    if c is None:
        return 404, {"error": err or f"no collection {key} in {COLLECTIONS.name}"}
    files, members = [], {}  # ((where it is, its path in the copy)); _member_key -> its files, by their paths in its experiment's folder
    for exp in dict.fromkeys(mem["experiment"] for mem in c["models"]):
        mems = [mem for mem in c["models"] if mem["experiment"] == exp]
        folder, s, error = _collection_scan(key, mems[0], False, root)
        if error is not None:
            return 400, {"error": error}
        shared, names = [n for n in (PARAMS, PROVENANCE) if (folder / n).is_file()], {}
        for mem in mems:
            m = _find([x for x in s["models"] if x["experiment"] == ""], mem["name"], mem["base"], None)
            if m is None:
                return 404, {"error": f"no model {_named(mem)} in the {PARAMS} of {exp}"}
            members[_member_key(mem)] = [*shared, *_model_files(folder, m)]
            names.update(dict.fromkeys(members[_member_key(mem)]))
        files += [(folder / n, f"{mems[0]['folder']}/{n}") for n in names]
    dest = collection_dir(key)
    try:
        copied = _copy_in(files, dest)
    except OSError as e:
        return 500, {"error": f"its files could not be imported: {e}"}
    kwargs = {}
    for mem in c["models"]:
        folder = dest / mem["folder"]
        _, m = _found(scan(folder), {**mem, "row": None})
        kwargs[_member_key(mem)] = model_kwargs(folder, m) if m else None
    at = now()
    with db.connect() as con:
        con.execute("INSERT OR REPLACE INTO model_collections (collection, imported_at, imported_json, kwargs_json) VALUES (?, ?, ?, ?)",
                    (key, at, json.dumps({"files": copied, "members": members}), json.dumps(kwargs)))
    return 200, {"key": key, "imported_at": at, "models": len(members), "files": len(copied)}


def _collection_scan(key: str, mem: dict, imported: bool, root: Path) -> tuple[Optional[Path], Optional[dict], Optional[str]]:
    """Where a collection's model is read: its copy of its experiment's folder (if `imported`), else that folder on tensor;
    as (that folder, its `scan`, None), or (None, None, why it cannot be read)."""
    if imported:
        folder = collection_dir(key) / mem["folder"]
    else:
        c = tensor.check_dir(mem["experiment"], root)
        if not c["ok"]:
            return None, None, f"{mem['experiment']} cannot be read: {c['error']}"
        folder = root / c["path"]
    try:
        return folder, scan(folder), None
    except ScanError as e:
        return None, None, f"its imported copy cannot be read: {e}" if imported else str(e)


def _member_drift(row: dict, mem: dict, e: dict, m: dict, on_tensor: tuple) -> list[str]:
    """How a collection's model's files on tensor differ from its copy (`drift`'s; `row` its collection's record, `e` and `m`
    its experiment and model as scanned in the copy, `on_tensor` its experiment's folder there as `_collection_scan` gives
    it), its own row of params.csv said of it."""
    folder, s, error = on_tensor
    if error is not None:
        return [error]
    where = f"{mem['folder']}/"
    b = {"experiment": mem["experiment"], "name": mem["name"], "base": mem["base"], "row": None,
         "files": {n: row["files"][where + n] for n in row["members"].get(_member_key(mem), []) if where + n in row["files"]}}
    now_e, now_m = _found(s, b)
    own = f"its row of {PARAMS}"
    return [f"{_named(mem)}'s row of {PARAMS}{d[len(own):]}" if d.startswith(own) else d for d in _drift(b, e, m, folder, now_e, now_m)]


def collection_listing(db, root: Path) -> dict:
    """The collections' tables, as `baseline_listing`'s of the baselines: each model as imported (`import_collection`), with
    how its files on tensor differ from that (`drift`), or if not (never imported, or added to its collection since), as on
    tensor (scanning only its experiment's folder).

    Returns:
        dict with ``collections`` (as `collections_config` has them, with ``imported_at`` (None if never imported), ``drift``
        (how its models' files on tensor differ from their copy, each said once; None if never imported), and each of its
        ``models`` with ``ok``, ``error`` (why it is not shown), ``imported`` (whether it is shown as imported), ``kwargs``
        (`model_kwargs`', as imported; None if not) and ``model`` (its index in ``models``)), ``experiments``, ``models``
        (each with ``collection``, its key, and ``member``, its index in its models; its runs' ids
        `COLLECTION_RUN`<key>/<its experiment's folder's name>/<file>) and ``columns``, as `listing`'s (experiments keyed
        ``collection:<key>/<its folder's name>``), ``glossary`` (`param_glossary`'s) and ``error`` (why `COLLECTIONS`
        cannot be taken, or None).
    """
    cols, err = collections_config()
    rows, srcs = _collection_rows(db), sources(db)
    out = {"collections": [], "experiments": {}, "models": [], "error": err}
    keys, lists = {}, {k: [] for k in LISTS}
    for c in cols:
        row = rows.get(c["key"])
        entry = {**{k: c[k] for k in ("key", "title", "description")}, "imported_at": row["imported_at"] if row else None,
                 "drift": [] if row else None, "models": []}
        out["collections"].append(entry)
        scans = {}  # (whether imported, its experiment) -> `_collection_scan`'s
        for i, mem in enumerate(c["models"]):
            imported = bool(row) and _member_key(mem) in row["members"]
            item = {**mem, "ok": False, "error": None, "imported": imported, "kwargs": None, "model": None}
            entry["models"].append(item)
            for where in ((imported, mem["experiment"]), *([(False, mem["experiment"])] if imported else [])):
                if where not in scans:
                    scans[where] = _collection_scan(c["key"], mem, where[0], root)
            folder, s, error = scans[(imported, mem["experiment"])]
            e, m = _found(s, {**mem, "row": None}) if error is None else (None, None)
            if m is None:
                item["error"] = error or (f"its imported copy has no model {_named(mem)}" if imported
                                          else f"no {PARAMS} in it" if e is None else f"no model {_named(mem)} in its {PARAMS}")
                continue
            if imported:
                item["kwargs"] = row["kwargs"].get(_member_key(mem))
                for d in _member_drift(row, mem, e, m, scans[(False, mem["experiment"])]):
                    if d not in entry["drift"]:
                        entry["drift"].append(d)
            src = _source_of(mem["experiment"], srcs)
            sub = mem["experiment"][len(src["path"]) + 1:] if src else mem["experiment"]
            key = f"collection:{c['key']}/{mem['folder']}"
            out["experiments"].setdefault(key, _listed_experiment(src, sub, e))
            out["models"].append({**_listed_model(m, key, f"{COLLECTION_RUN}{c['key']}/{mem['folder']}", sub), "collection": c["key"],
                                  "member": i})
            item.update(ok=True, model=len(out["models"]) - 1)
            for k in [*e["params"], *e["keys"]]:
                keys[k] = keys.get(k, 0) + 1
            for k in LISTS:
                lists[k] += parse_list((src or DEFAULTS)[k])
    out["columns"] = _columns(keys, lists)
    out["glossary"] = param_glossary()
    return out


# ------------------------------------------------------------------ a model's responses
def _odor_axis(ix: pd.Index) -> bool:
    """Whether a table's index (or columns) is of odors: named so, or mostly odor strings."""
    if any(n and "odor" in str(n).lower() for n in ix.names):
        return True
    labels = [str(x) for x in ix[:50]] if ix.nlevels == 1 else []
    return bool(labels) and sum(" @ " in x for x in labels) > len(labels) / 2


def run_file(db, run_id: str, root: Path) -> tuple[dict, Path, dict]:
    """The source, spike count file and experiment (as `scan`'s) of a run (its file's path on
    tensor, from its top: in the folder added nearest it). Raises LookupError for one that is
    not a run of a folder added (or no longer readable)."""
    i = run_info(db, run_id, root)
    return i["source"], i["path"], i["experiment"]


def run_info(db, run_id: str, root: Path) -> dict:
    """`run_file`'s, as ``source``, ``path`` and ``experiment``, with the ``folder`` added (on
    the server), the run's ``file`` there and its ``model`` (as `scan`'s). Of a run of a
    baseline's imported copy (`BASELINE_RUN`), ``source`` is None, ``folder`` the copy's, ``file``
    its path from its experiment's parent's, and ``baseline`` the baseline (`_baseline_rows`'). Of
    a baseline run on datasets (`JOB_RUN`), ``source`` is None too, ``job`` its id, and
    ``folder`` its `JOB_VIEW`. Of a run of a collection's model (`COLLECTION_RUN`), ``source`` is None,
    ``folder`` the one it is read from (`_collection_scan`'s) and ``collection`` (``key``, ``title``,
    ``member``: its model, as `collections_config` has it; ``imported_at`` and ``record``, its collection's
    record, if it is read from the copy, else None)."""
    if run_id.startswith(BASELINE_RUN):
        return _baseline_run_info(db, run_id)
    if run_id.startswith(JOB_RUN):
        return _job_run_info(run_id)
    if run_id.startswith(COLLECTION_RUN):
        return _collection_run_info(db, run_id, root)
    srcs = [s for s in sources(db) if run_id.startswith(s["path"] + "/")]
    src = max(srcs, key=lambda s: len(s["path"]), default=None)
    rel = run_id[len(src["path"]) + 1:] if src else ""
    if src is None or not rel.endswith(SUFFIX):
        raise LookupError("no such model run")
    c = tensor.check_dir(src["path"], root)
    if not c["ok"]:
        raise LookupError(f"its folder, {src['path']}, cannot be read: {c['error']}")
    folder = root / c["path"]
    try:
        s = scan(folder)
    except ScanError as e:
        raise LookupError(str(e)) from None
    model = next((m for m in s["models"] if any(r["file"] == rel for r in m["runs"])), None)
    if model is None:
        raise LookupError(f"{rel} is not a model run of {src['path']} (any more)")
    return {"source": src, "folder": folder, "file": rel, "path": folder / rel, "model": model,
            "experiment": next(e for e in s["experiments"] if e["key"] == model["experiment"])}


def runs_root() -> Path:
    return config.MODEL_RUNS_DIR


def job_dir(job_id: int) -> Path:
    """The folder of a baseline run on datasets (model_runs.py)."""
    return runs_root() / str(int(job_id))


def job_view_dir(job_id: int) -> Path:
    return job_dir(job_id) / JOB_VIEW


def _job_run_info(run_id: str) -> dict:
    jid, _, rel = run_id[len(JOB_RUN):].partition("/")
    if not jid.isdigit() or not rel.endswith(SUFFIX):
        raise LookupError("no such model run (of a baseline run on datasets)")
    folder = job_view_dir(int(jid))
    try:
        s = scan(folder)
    except ScanError:
        raise LookupError(f"run #{jid} has no spike counts (it is not done, or was deleted)") from None
    m = next((m for m in s["models"] if any(r["file"] == rel for r in m["runs"])), None)
    if m is None:
        raise LookupError(f"{rel} is not of run #{jid}")
    return {"source": None, "job": int(jid), "folder": folder, "file": f"run_{jid}/{rel}", "path": folder / rel, "model": m,
            "experiment": s["experiments"][0]}


def _collection_run_info(db, run_id: str, root: Path) -> dict:
    key, _, rest = run_id[len(COLLECTION_RUN):].partition("/")
    name, _, rel = rest.partition("/")
    cols, _ = collections_config()
    c = next((c for c in cols if c["key"] == key), None)
    mems = [mem for mem in c["models"] if mem["folder"] == name] if c else []
    if not mems or not rel.endswith(SUFFIX):
        raise LookupError("no such model run (of a collection)")
    row = _collection_rows(db).get(key)
    for imported in (True, False):  # (its models imported, read from the copy; the others, on tensor)
        mine = [mem for mem in mems if (bool(row) and _member_key(mem) in row["members"]) == imported]
        if not mine:
            continue
        folder, s, error = _collection_scan(key, mine[0], imported, root)
        if error is not None:
            raise LookupError(error)
        e = next((e for e in s["experiments"] if e["key"] == ""), None)
        for mem in mine:
            m = _find([x for x in s["models"] if x["experiment"] == ""], mem["name"], mem["base"], None) if e else None
            if m is not None and any(r["file"] == rel for r in m["runs"]):
                return {"source": None, "folder": folder, "file": f"{name}/{rel}", "path": folder / rel, "model": m, "experiment": e,
                        "collection": {"key": key, "title": c["title"], "member": mem, "imported_at": row["imported_at"] if imported else None,
                                       "record": row if imported else None}}
    raise LookupError(f"{rel} is not a run of a model of the collection {key}")


def _baseline_run_info(db, run_id: str) -> dict:
    bid, _, rel = run_id[len(BASELINE_RUN):].partition("/")
    b = next((b for b in _baseline_rows(db) if str(b["id"]) == bid and b["imported_at"]), None) if bid.isdigit() else None
    if b is None or not rel.endswith(SUFFIX):
        raise LookupError("no such model run (of a baseline)")
    folder = baseline_dir(b["id"])
    try:
        e, m = _found(scan(folder), b)
    except ScanError as err:
        raise LookupError(f"its imported copy cannot be read: {err}") from None
    if m is None or not any(r["file"] == rel for r in m["runs"]):
        raise LookupError(f"{rel} is not a run of the imported copy of {b['name']}")
    return {"source": None, "baseline": b, "folder": folder, "file": f"{Path(b['experiment']).name}/{rel}", "path": folder / rel,
            "model": m, "experiment": e}


def run_frame(path: Path) -> tuple[pd.DataFrame, bool]:
    """A run's spike counts as in its file, KCs as rows (and whether its file has them as columns)."""
    df = pd.read_parquet(path)
    transposed = _odor_axis(df.index) and not _odor_axis(df.columns)
    return (df.T if transposed else df), transposed


def read_run(path: Path, index: OdorIndex) -> dict:
    """A model run's spike counts, KCs as rows (transposed if its file has them as columns).

    Returns:
        dict with ``kcs`` (``labels``: each KC's first index level, e.g. its ``kc_id``;
        ``groups``: its ``kc_type``, if it has one, else None; ``levels``: the names of the
        file's levels of them), ``odors`` (each as in the file, ``odor``, with ``odor_id``,
        ``chem`` (``name``, ``abbrev``, ``cid``) and ``log10_conc``, if it is one of the odor
        table alone, else None), ``transposed`` (whether the file had KCs as columns) and
        ``values_b64`` (float32, KCs × odors, NaN where missing).
    """
    df, transposed = run_frame(path)
    ix = df.index
    names = [str(n) if n is not None else f"level {i}" for i, n in enumerate(ix.names)]
    level = lambda i: [str(x) for x in ix.get_level_values(i)]  # noqa: E731
    groups = level(names.index("kc_type")) if "kc_type" in names else None
    odors = run_odors(df.columns, index)
    values = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    return {"kcs": {"labels": level(0), "groups": groups, "levels": names}, "odors": odors, "transposed": transposed,
            "values_b64": base64.b64encode(np.ascontiguousarray(values).tobytes()).decode()}


def run_odors(columns: pd.Index, index: OdorIndex) -> list[dict]:
    """A run's odors (`run_frame`'s columns) as `read_run` gives them."""
    odors = []
    for col in columns:
        label = str(col)
        odor_id = conc = None
        try:
            o = parse_odor(label, strict=False)
            odor_id = index.match(o.name)[0]
            conc = o.log10_conc
        except OdorFormatError:
            odor_id = index.match(label)[0]
        chem = index.by_id.get(odor_id) if odor_id is not None else None
        odors.append({"odor": label, "odor_id": odor_id, "log10_conc": conc,
                      "chem": {"name": chem["name"], "abbrev": chem.get("abbrev"), "cid": chem.get("cid")} if chem else None})
    return odors


def fit_provenance(info: dict) -> Optional[dict]:
    """A run's model's `FIT_PROVENANCE` file (`run_info`'s), as {``file`` (its name),
    ``provenance`` (as it is, or None), ``error`` (why it could not be read, or None)}; None if
    it has none."""
    name = info["model"].get("fit_provenance")
    if not name:
        return None
    try:
        return {"file": name, "provenance": json.loads((info["folder"] / info["experiment"]["key"] / name).read_text(encoding="utf-8")),
                "error": None}
    except (OSError, UnicodeDecodeError, ValueError) as e:
        return {"file": name, "provenance": None, "error": f"{name} could not be read: {e}"}


def run(db, run_id: str, index: OdorIndex, root: Optional[Path] = None) -> dict:
    """A model run for the Models tab: `read_run`'s, with its ``id`` and ``file`` (its path on
    tensor, from its top), its experiment's ``provenance`` (as it is, or None) and its model's
    own (``fit_provenance``, `fit_provenance`'s); of a baseline's imported copy, ``file`` its path on
    tensor when imported, and ``imported`` (``at``, ``drift``: `drift`'s); of a collection's model, ``file``
    its path on tensor, and ``imported`` as a baseline's if it is read from the copy. Raises LookupError (see
    `run_file`)."""
    root = root or config.TENSOR_ROOT
    info = run_info(db, run_id, root)
    b, col, imported = info.get("baseline"), info.get("collection"), None
    if b:
        imported = {"at": b["imported_at"], "drift": drift(b, info["experiment"], info["model"], root)}
    elif col and col["imported_at"]:
        imported = {"at": col["imported_at"], "drift": _member_drift(col["record"], col["member"], info["experiment"], info["model"],
                                                                     _collection_scan(col["key"], col["member"], False, root))}
    rel = info["path"].relative_to(info["folder"]).as_posix()
    file = f"{b['experiment']}/{rel}" if b else f"{col['member']['experiment']}/{rel}" if col else info["file"] if info.get("job") else run_id
    return {"id": run_id, "file": file, "imported": imported, "job": info.get("job"),
            "provenance": info["experiment"]["provenance"], "fit_provenance": fit_provenance(info), **read_run(info["path"], index)}
