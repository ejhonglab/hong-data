"""Backups of the server's data (Admin tab), made into a folder it may write (one of the
write_dirs set there).

Each backup is a folder ``olfdb-backup-<date>_<time>`` laid out like the data folder: a
consistent copy of the database (SQLite's backup API), and the files the site keeps
(`data_files`: data files as uploaded, odor YAMLs, Experiment.xml, READMEs and
metadata.json of every dataset, reference data as imported, MetaCyc and LOTUS as imported
in the Admin tab (their files uploaded and their bundles), the files of baseline models as
imported (model_data.import_baseline), al-diag-seg fits (their models, held-out flies'
results, manifest and log: not `NOT_KEPT`), datasets deleted in the Admin tab, the folders
set in the Admin tab). Not other model data, which is read on tensor (model_data.py), nor
predictions, which a fit's model makes again, but for their ROIs as edited by hand in the
viewer (`ALSO_KEPT`), nor signals extracted, made again likewise. Not what only passes through the data folder
(uploads under way, downloads being sent, temporary files), nor raw and motion-corrected
data, which stay on tensor. A file unchanged since the last backup in the same folder (by
size and time) is a hard link to its copy there, so each backup is whole on its own but
takes the space of what changed only.

A backup is made in a ``.partial`` folder, renamed once it is done, with `MANIFEST`: what
it holds, by size and time, and the fingerprints of its database's tables
(`db.table_fingerprints`), which tell whether it is current, and if not, what changed since
(`status`).
"""
from __future__ import annotations

import datetime as dt
import errno
import fnmatch
import json
import logging
import os
import shutil
import sqlite3
import threading
from pathlib import Path
from typing import Optional

from . import config, sandbox
from .db import fingerprint_of, table_fingerprints

log = logging.getLogger("uvicorn.error")

PREFIX = "olfdb-backup-"
PARTIAL = ".partial"
MANIFEST = "backup.json"
DB_NAME = "olfdb.sqlite3"

# the backup being made, if any (one at a time)
JOB: dict = {"running": False, "folder": None, "started_at": None, "done": 0, "total": 0, "error": None, "name": None}
_lock = threading.Lock()
LISTED = 500  # files new, changed or removed since the last backup listed by `status` at most, of each
_tables: dict[str, tuple[tuple, Optional[dict]]] = {}  # a backup's database (from before they were in its MANIFEST) -> (its size and time, its tables)
FITS = "fits"  # al-diag-seg fits, in the data folder (fits.fits_dir)
NOT_KEPT = ("fits/*/work",)  # folders of those kept not copied (their paths in the data folder): a fit's Cellpose files, while it runs
# files copied though their folders are not: a prediction's ROIs as edited by hand in the viewer (predictions.save_edited),
# the one part of a prediction its model does not make again
ALSO_KEPT = ("predictions/*/*_pred-edited*",)


def _kept() -> list[Path]:
    """The folders and files of the data folder a backup copies, besides the database."""
    return [config.DATA_DIR / p.name for p in (config.DATASETS_DIR, config.REFERENCE_CACHE_DIR, config.METACYC_DIR,
                                               config.LOTUS_DIR, config.MODEL_BASELINES_DIR, config.MODEL_COLLECTIONS_DIR,
                                               config.DELETED_DIR, config.ADMIN_FILE)] \
        + [config.DATA_DIR / FITS]


def data_files() -> dict[str, list[int]]:
    """The files a backup copies, but the database: path relative to the data folder ->
    [size, modification time in ns]."""
    paths = []
    for p in _kept():
        if p.is_file():
            paths.append(p)
        for d, dirs, names in os.walk(p):
            rel = Path(d).relative_to(config.DATA_DIR).as_posix()
            dirs[:] = [x for x in dirs if not any(fnmatch.fnmatchcase(f"{rel}/{x}", pat) for pat in NOT_KEPT)]
            paths += [Path(d) / n for n in names]
    for pat in ALSO_KEPT:
        paths += [p for p in sorted(config.DATA_DIR.glob(pat)) if p.is_file() and not p.name.startswith(".")]
    out = {}
    for p in paths:
        try:
            st = os.stat(p)
        except OSError:
            continue
        out[p.relative_to(config.DATA_DIR).as_posix()] = [st.st_size, st.st_mtime_ns]
    return dict(sorted(out.items()))


def write_dirs() -> list[str]:
    """The folders the server may write (Admin tab), as in effect since it started."""
    return list((sandbox.STATUS["settings"] or sandbox.load())["write_dirs"])


def _manifest(path: Path) -> Optional[dict]:
    try:
        return json.loads((path / MANIFEST).read_text())
    except (OSError, ValueError):
        return None


def _summary(m: dict) -> dict:
    return {**{k: v for k, v in m.items() if k != "files"}, "database": {k: v for k, v in m.get("database", {}).items() if k != "tables"}}


def _backup_tables(path: Path) -> Optional[dict]:
    """The `table_fingerprints` of a backup's database, read from it (once, as it does not
    change): for backups from before they were kept in its `MANIFEST`. None if it cannot be read."""
    p = path / DB_NAME
    try:
        st = p.stat()
    except OSError:
        return None
    sig = (st.st_size, st.st_mtime_ns)
    with _lock:
        hit = _tables.get(str(p))
    if hit and hit[0] == sig:
        return hit[1]
    try:
        con = sqlite3.connect(f"file:{p}?mode=ro&immutable=1", uri=True)
        try:
            tables = table_fingerprints(con)
        finally:
            con.close()
    except sqlite3.Error:
        tables = None
    with _lock:
        _tables[str(p)] = (sig, tables)
    return tables


def backups(folder: Path) -> list[dict]:
    """The backups in `folder`, newest first: each with its ``name``, and ``complete``
    (False if it was interrupted, or is being made); the rest of its `MANIFEST` but its
    file list if it is complete."""
    try:
        entries = [e for e in os.scandir(folder) if e.name.startswith(PREFIX) and e.is_dir()]
    except OSError:
        return []
    out = []
    for e in sorted(entries, key=lambda e: e.name, reverse=True):
        m = None if e.name.endswith(PARTIAL) else _manifest(Path(e.path))
        out.append({"name": e.name, "complete": False} if m is None else {"name": e.name, "complete": True, **_summary(m)})
    return out


def _newest(folder: Path) -> Optional[tuple[Path, dict]]:
    """The last complete backup in `folder`, and its manifest."""
    for b in backups(folder):
        if b["complete"]:
            m = _manifest(folder / b["name"])
            if m is not None:
                return folder / b["name"], m
    return None


def make(db, folder: Path, progress=None) -> dict:
    """Back up the data into `folder` (see the module's docstring), removing backups of it
    left unfinished there before.

    Args:
        db: the `Database`.
        folder: a folder the server may write.
        progress: called with (files done, files in all) as files are copied.

    Returns:
        the new backup's `MANIFEST`, with its ``name``.
    """
    for e in os.scandir(folder):
        if e.name.startswith(PREFIX) and e.name.endswith(PARTIAL) and e.is_dir():
            shutil.rmtree(e.path, ignore_errors=True)
    created = dt.datetime.now()
    name = PREFIX + created.strftime("%Y-%m-%d_%H%M%S")
    k = 1
    while (folder / name).exists():  # two in the same second
        k += 1
        name = f"{PREFIX}{created:%Y-%m-%d_%H%M%S}_{k}"
    tmp = folder / (name + PARTIAL)
    tmp.mkdir()
    prev = _newest(folder)

    # the database, as it is at one moment
    src, dst = sqlite3.connect(db.path, timeout=60), sqlite3.connect(tmp / DB_NAME)
    try:
        src.backup(dst)
        tables = table_fingerprints(dst)
        n_datasets = dst.execute("SELECT count(*) FROM datasets").fetchone()[0]
    finally:
        dst.close()
        src.close()
    db_bytes = os.path.getsize(tmp / DB_NAME)

    files = data_files()
    kept, linked, copied, copied_bytes = {}, 0, 0, 0
    can_link = prev is not None
    for i, (rel, stat) in enumerate(files.items()):
        source, dest = config.DATA_DIR / rel, tmp / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        done = False
        if can_link and prev[1]["files"].get(rel) == stat:
            try:
                os.link(prev[0] / rel, dest)
                linked += 1
                done = True
            except FileNotFoundError:  # gone from that backup: copied
                pass
            except OSError as e:  # links not possible there (or too many to one file): copies from now on
                log.warning("backup into %s: copying instead of linking to the backup before (%s)", folder,
                            errno.errorcode.get(e.errno, e))
                can_link = False
        if not done:
            try:
                shutil.copy2(source, dest)
            except FileNotFoundError:  # deleted since it was listed
                continue
            copied += 1
            copied_bytes += stat[0]
        kept[rel] = stat
        if progress:
            progress(i + 1, len(files))

    manifest = {
        "created_at": created.isoformat(timespec="seconds"),
        "database": {"fingerprint": fingerprint_of(tables), "tables": tables, "bytes": db_bytes, "datasets": n_datasets},
        "n_files": len(kept) + 1,
        "bytes": db_bytes + sum(s[0] for s in kept.values()),
        "copied_bytes": db_bytes + copied_bytes,  # the space it takes (not linked to the one before)
        "linked": linked,
        "linked_to": prev[0].name if prev and linked else None,
        "files": kept,
    }
    (tmp / MANIFEST).write_text(json.dumps(manifest, indent=1))
    os.rename(tmp, folder / name)
    log.info("backed up into %s/%s: %d files, %d copied, %d linked", folder, name, len(kept) + 1, copied + 1, linked)
    return {"name": name, **manifest}


def start(db, folder: str) -> Optional[str]:
    """Start making a backup into `folder` (one of `write_dirs`) in the background; why it
    cannot be, if it cannot."""
    with _lock:
        if JOB["running"]:
            return "a backup is being made already"
        if folder not in write_dirs():
            return f"{folder} is not one of the folders the server may write (set above, in effect once it restarts)"
        path = Path(folder)
        if not path.is_dir():
            return f"{folder} is not on the server (or not mounted into the container)"
        if not sandbox.can_write(path) or not os.access(path, os.W_OK):
            return f"the server may not write {folder}"
        JOB.update(running=True, folder=folder, started_at=dt.datetime.now().isoformat(timespec="seconds"), done=0, total=0,
                   error=None, name=None)

    def run() -> None:
        try:
            JOB["name"] = make(db, path, progress=lambda done, total: JOB.update(done=done, total=total))["name"]
        except Exception as e:
            log.exception("backup into %s failed", folder)
            JOB["error"] = str(e) or type(e).__name__
        finally:
            JOB["running"] = False

    threading.Thread(target=run, name="backup", daemon=True).start()
    return None


def status(db) -> dict:
    """The backups, and whether the last one is current.

    Returns:
        dict with ``folders`` (each folder the server may write: its ``path``, ``ok`` and
        ``error``, and its ``backups``), ``pending`` (folders saved in the Admin tab, in
        effect once the server restarts), ``job`` (the backup being made, or the last one
        made since the server started), ``last`` (the newest complete backup, with its
        ``folder``) and ``current`` (None without one; else ``ok``, and what changed since:
        ``database``, ``tables`` (those changed: ``table``, its ``rows`` ``before`` and ``now``
        (None if it was not there, or is not); None if not known), the numbers of files
        ``added``, ``changed`` and ``removed``, and ``files``: those, each a list of their paths
        in the data folder, `LISTED` at most).
    """
    folders = []
    for d in write_dirs():
        p = Path(d)
        error = (None if p.is_dir() and sandbox.can_write(p) and os.access(p, os.W_OK)
                 else "not on the server (or not mounted into the container)" if not p.is_dir()
                 else "the server may not write it")
        folders.append({"path": d, "ok": error is None, "error": error, "backups": backups(p) if p.is_dir() else []})
    saved = sandbox.load()["write_dirs"]
    last = max(({**b, "folder": f["path"]} for f in folders for b in f["backups"] if b["complete"]),
               key=lambda b: b["created_at"], default=None)
    current = None
    if last:
        m = _manifest(Path(last["folder"]) / last["name"]) or {"files": {}, "database": {}}
        now, before = data_files(), m["files"]
        was, tables_now = m["database"].get("tables") or _backup_tables(Path(last["folder"]) / last["name"]), db.table_fingerprints()
        tables = None
        if was is not None:
            tables = [{"table": t, "before": was.get(t, {}).get("rows"), "now": tables_now.get(t, {}).get("rows")}
                      for t in sorted(was.keys() | tables_now.keys()) if was.get(t) != tables_now.get(t)]
        database = bool(tables) if tables is not None else fingerprint_of(tables_now) != m["database"].get("fingerprint")
        files = {"added": sorted(now.keys() - before.keys()), "changed": sorted(k for k in now.keys() & before.keys() if now[k] != before[k]),
                 "removed": sorted(before.keys() - now.keys())}
        current = {"ok": not (database or any(files.values())), "database": database, "tables": tables,
                   **{k: len(v) for k, v in files.items()}, "files": {k: v[:LISTED] for k, v in files.items()}}
    return {"folders": folders, "pending": [d for d in saved if d not in write_dirs()], "job": dict(JOB), "last": last,
            "current": current}
