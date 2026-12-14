"""The odor–odor matrices of a model beside Yang's APL16 KC data, as the KC-remapping queue's Summary shows them (its
*matrices* buttons: model_experiment_queue's `kcq/apl_effect.py` `draw`), for the Models tab's *Matrices* button of
each collection's model.

The KC data's row is the control flies (APL on), APL output blocked (TNT) (APL off) and their difference; the model's,
its APL-on run, its acute APL-off run (the run beside it, its condition ``acute_off``) and their difference. A distance is
1 − the cosine similarity of two odors' responses across KCs:

- in the KC data, of each KC's trial-mean response (the datasets of `config.APL16_KC_DATASETS`: whole-recording z) across
  the KCs of one recording (a fly's side of the brain), the mean over recordings: the queue's matrices
  (`harness.yang_mean_rdm`, its `TNT3c_dist_apl16.csv` and `TNT_dist_apl16.csv`), reproduced to 1e-9;
- in a model, of its spike counts across all its KCs: the queue's 'raw' readout (`readout_pair_distances(counts, 'raw')`),
  which its Summary's matrices use, not its calibrated one.

Odors are the model's that are in the KC data: the same chemical (by the odor table), at the same concentration, or
within 1 log10 unit of it (Tom's rule for the queue: the model's paa, euc and -aPine inputs are ORN data at -4, -1.75 and
-1.5 for the flies' -3, -2 and -2), said of each; the others are left out and named (a megamat run's odors not in the
APL16 panel). Its statistics are the Summary's: the KC data's mean difference, and of the model's difference, its
root mean squared difference from the KC data's per pair (the APL-effect loss), its mean and ρ (Spearman) with the KC
data's, over the pairs shown. Response rates: of the model, its KC-odor pairs with at least its ``n_spikes_for_response``
spikes; of the KC data, the queue's criterion of record (its realism bands'): KC-odor pairs whose trial mean is above
`config.APL16_NOISE_THRESHOLD` in units of the KC's baseline noise (the datasets of `config.APL16_KC_NOISE_DATASETS`: the
same recordings, KCs and trials), the mean over recordings, each over the odors shown (over all 16: the queue's 0.068
and 0.156, to 3e-6). Without those datasets the KC data's response rates are not given, rather than by another criterion.

The KC data's per-recording distances are computed once per dataset (and again when its data change), then kept.
"""
from __future__ import annotations

import base64
import json
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import compare, config, model_data
from .odormeta import OdorIndex

STAND_IN_LOG10 = 1.0  # the most a model's odor's concentration (log10) may differ from the KC data's for it to stand in
ON, OFF = "on", "acute_off"  # the conditions of a model's runs read
SOLVENTS = ("pfo", "solvent")  # odors of the KC data not named as left out of a model's runs (its solvent control)

_lock = threading.Lock()
_data_cache: dict[tuple, dict] = {}


def kc_data(db, ds_id: int, datasets_dir: Path, threshold: float = np.inf) -> dict:
    """A dataset of KCs as the matrices use it: its ``odors`` (Compare's rows: ``odor``, ``odor_id``, ``log10_conc``,
    ``chem``), ``dist`` (recordings × odors × odors: 1 − the cosine similarity across each recording's KCs of their
    trial-mean responses), ``frac`` (recordings × odors: the fraction of its KCs whose trial mean is above `threshold`),
    ``title`` and ``id``; kept once read, until its data change. LookupError if there is no such dataset."""
    ds = db.get_dataset(ds_id)
    if ds is None:
        raise LookupError(f"dataset {ds_id} (Yang's APL16 KC data) is not in olfdb")
    key = (ds_id, ds.get("data_sha256"), threshold)
    with _lock:
        if key in _data_cache:
            return _data_cache[key]
    d = compare.dataset(db, ds_id, datasets_dir, by_unit=True)
    values = np.frombuffer(base64.b64decode(d["values_b64"]), "<f4").reshape(d["shape"]).astype(float)  # odors × KCs
    recordings: dict[tuple, list[int]] = {}
    for j, c in enumerate(d["cols"]):
        if not c.get("bad"):
            recordings.setdefault((c["date"], c["fly_num"], json.dumps(c.get("extra"), sort_keys=True)), []).append(j)
    dist, frac = [], []
    with np.errstate(invalid="ignore", divide="ignore"):
        for js in recordings.values():
            x = np.nan_to_num(values[:, js])
            norms = np.linalg.norm(x, axis=1)
            dist.append(1 - (x @ x.T) / np.outer(norms, norms))
            frac.append((x > threshold).mean(axis=1))
    out = {"id": ds_id, "title": ds["title"], "odors": d["rows"], "dist": np.array(dist), "frac": np.array(frac)}
    with _lock:
        for k in [k for k in _data_cache if k[0] == ds_id]:
            del _data_cache[k]
        _data_cache[key] = out
    return out


def _label(o: dict) -> str:
    """An odor as the matrices name it: its abbreviation (else its name, else as its file has it, without a concentration)."""
    chem = o.get("chem") or {}
    return chem.get("abbrev") or chem.get("name") or str(o["odor"]).split(" @ ")[0]


def match_odors(model_odors: list[dict], data_odors: list[dict]) -> tuple[list[dict], list[dict]]:
    """The model's odors to show, each the KC data's odor it is: (``shown``: each ``label``, ``model`` and ``data`` (their
    indices), ``model_odor`` and ``data_odor`` (as their files name them) and ``stand_in`` (the model's at another
    concentration, within `STAND_IN_LOG10`), in the model's order; ``left_out``: each ``label``, ``odor`` and ``why``).
    An odor is matched by its chemical in the odor table; one of no concentration or of none there is left out."""
    shown, left_out = [], []
    for i, o in enumerate(model_odors):
        cands = [(j, d) for j, d in enumerate(data_odors) if o.get("odor_id") is not None and d.get("odor_id") == o["odor_id"]]
        if not cands:
            left_out.append({"label": _label(o), "odor": o["odor"], "why": "not in the KC data's panel"})
            continue
        if o.get("log10_conc") is None:
            left_out.append({"label": _label(o), "odor": o["odor"], "why": "its concentration is not known"})
            continue
        j, d = min(cands, key=lambda c: abs((c[1].get("log10_conc") if c[1].get("log10_conc") is not None else np.inf) - o["log10_conc"]))
        gap = abs(d["log10_conc"] - o["log10_conc"]) if d.get("log10_conc") is not None else np.inf
        if gap > STAND_IN_LOG10 + 1e-9:
            left_out.append({"label": _label(o), "odor": o["odor"],
                             "why": f"the KC data has it at {d['odor'].split(' @ ')[-1]} only, over {STAND_IN_LOG10:g} log10 unit away"})
            continue
        shown.append({"label": _label(o), "model": i, "data": j, "model_odor": o["odor"], "data_odor": d["odor"], "stand_in": gap > 1e-9})
    return shown, left_out


def cosine_distances(counts: np.ndarray) -> np.ndarray:
    """1 − the cosine similarity of each two columns (odors) of `counts` (KCs × odors), across its rows; NaN of an odor
    no KC responds to."""
    x = np.nan_to_num(np.asarray(counts, dtype=float))
    with np.errstate(invalid="ignore", divide="ignore"):
        norms = np.linalg.norm(x, axis=0)
        return 1 - (x.T @ x) / np.outer(norms, norms)


def _upper(m: np.ndarray) -> np.ndarray:
    return m[np.triu_indices(len(m), 1)]


def _spearman(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    """ρ of two vectors (average ranks for ties), or None of fewer than 3 pairs or no spread."""
    if len(a) < 3:
        return None
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def effect_stats(model_on: np.ndarray, model_off: np.ndarray, data_on: np.ndarray, data_off: np.ndarray) -> dict:
    """The Summary's statistics of the differences (APL on minus off, odors × odors): ``data_mean`` (the KC data's mean
    difference over its pairs), and over the pairs both have, ``loss`` (the root mean squared difference between the
    model's and the KC data's per pair), ``mean`` (the model's mean difference), ``rho`` (ρ between them) and
    ``n_pairs``; None where there are none."""
    m, d = _upper(model_on - model_off), _upper(data_on - data_off)
    data_mean = float(np.nanmean(d)) if np.isfinite(d).any() else None
    ok = np.isfinite(m) & np.isfinite(d)
    m, d = m[ok], d[ok]
    if not len(m):
        return {"data_mean": data_mean, "loss": None, "mean": None, "rho": None, "n_pairs": 0}
    return {"data_mean": data_mean, "loss": float(np.sqrt(np.mean((m - d) ** 2))), "mean": float(np.mean(m)), "rho": _spearman(m, d),
            "n_pairs": int(len(m))}


def _json(m: np.ndarray) -> list:
    return [[float(v) if np.isfinite(v) else None for v in row] for row in m]


def _runs(info: dict) -> tuple[dict, dict]:
    """(the APL-on run, the acute APL-off run beside it) of a run's `run_info`; ValueError if it is not an APL-on run,
    LookupError if it has no such run beside it."""
    model, path = info["model"], info["path"]
    run = next((r for r in model["runs"] if info["folder"] / r["file"] == path), None)
    if run is None:
        raise LookupError("not a run of a model of a folder of model data")
    where, _, cond = run["label"].rpartition("/")
    if cond != ON:
        raise ValueError(f"not a model's APL-on run (its condition is {cond or 'not given'})")
    off = next((r for r in model["runs"] if r["label"] == (f"{where}/{OFF}" if where else OFF)), None)
    if off is None:
        raise LookupError("the model has no acute APL-off run beside it")
    return run, off


def _same(odor: dict, odors: list[dict]) -> Optional[int]:
    """The index in `odors` (a dataset's) of `odor` (another's): the same chemical at the same concentration; else None."""
    return next((j for j, o in enumerate(odors) if o.get("odor_id") is not None and o.get("odor_id") == odor.get("odor_id")
                 and o.get("log10_conc") == odor.get("log10_conc")), None)


def _noise_rates(db, datasets_dir: Path, odors: list[dict]) -> dict:
    """The KC data's response rates (``on``, ``acute_off``) over `odors` under the queue's criterion of record (module
    docstring); None for a dataset missing or without one of them."""
    out = {}
    for c, ds_id in zip((ON, OFF), config.APL16_KC_NOISE_DATASETS):
        try:
            d = kc_data(db, ds_id, datasets_dir, config.APL16_NOISE_THRESHOLD)
        except LookupError:
            out[c] = None
            continue
        idx = [_same(o, d["odors"]) for o in odors]
        out[c] = float(d["frac"][:, idx].mean()) if idx and None not in idx and len(d["frac"]) else None
    return out


def matrices(db, run_id: str, index: OdorIndex, datasets_dir: Path, root: Optional[Path] = None) -> dict:
    """The matrices of a model's APL-on run (its id, as /api/models/run takes it) and its acute APL-off run, under the KC
    data's (module docstring), for the Models tab to draw.

    Returns:
        dict with ``id`` and ``off_id`` (its runs'), ``file`` and ``off_file`` (theirs as their folder has them), ``odors``
        (those shown: `match_odors`' ``shown``, with their indices dropped), ``left_out`` (the model's odors not shown,
        `match_odors`'), ``data_left_out`` (the KC data's odors not in the model's runs: their names), ``data`` (``on``
        and ``off``: each ``id``, ``title``, ``n_recordings``, ``rate`` (`_noise_rates`') and ``dist``, odors × odors,
        None where there is none), ``model`` (``on`` and ``off``: each ``rate`` and ``dist``; ``n_spikes``, its criterion of a response, and
        where it is from) and ``stats`` (`effect_stats`'). LookupError (no such run, no KC data), ValueError (not an
        APL-on run, or its runs' odors differ).
    """
    root = root or config.TENSOR_ROOT
    info = model_data.run_info(db, run_id, root)
    if info.get("job"):
        raise ValueError("the matrices are of the models of folders of model data and collections")
    run, off = _runs(info)
    if not run_id.endswith(run["file"]):
        raise LookupError("not a run of a model of a folder of model data")
    off_id = run_id[: len(run_id) - len(run["file"])] + off["file"]
    frames = [model_data.run_frame(info["folder"] / r["file"])[0] for r in (run, off)]
    if list(map(str, frames[0].columns)) != list(map(str, frames[1].columns)):
        raise ValueError("its APL-on and acute APL-off runs are not of the same odors")
    model_odors = model_data.run_odors(frames[0].columns, index)
    on_ds, off_ds = config.APL16_KC_DATASETS
    data = {c: kc_data(db, ds, datasets_dir) for c, ds in ((ON, on_ds), (OFF, off_ds))}
    shown, left_out = match_odors(model_odors, data[ON]["odors"])
    where_off = []
    for s in list(shown):
        j = _same(data[ON]["odors"][s["data"]], data[OFF]["odors"])
        if j is None:
            shown.remove(s)
            left_out.append({"label": s["label"], "odor": s["model_odor"], "why": "not in APL output blocked (TNT)'s data"})
        else:
            where_off.append(j)
    rates = _noise_rates(db, datasets_dir, [data[ON]["odors"][s["data"]] for s in shown])
    mi = [s["model"] for s in shown]
    n_spikes = (info["model"].get("n_spikes") or {}).get("value")
    out_model = {}
    for c, f in zip((ON, OFF), frames):
        counts = f.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)[:, mi]
        out_model[c] = {"dist": cosine_distances(counts),
                        "rate": float(np.nanmean(counts >= n_spikes)) if n_spikes is not None and counts.size else None}
    out_data = {}
    for c, idx in ((ON, [s["data"] for s in shown]), (OFF, where_off)):
        d = data[c]
        with np.errstate(invalid="ignore"):
            dist = np.nanmean(d["dist"][:, idx][:, :, idx], axis=0) if len(d["dist"]) else np.full((len(idx), len(idx)), np.nan)
        out_data[c] = {"id": d["id"], "title": d["title"], "n_recordings": int(len(d["dist"])), "dist": dist,
                       "rate": rates[c]}
    for m in (out_model, out_data):
        for c in (ON, OFF):
            np.fill_diagonal(m[c]["dist"], np.nan)
    stats = effect_stats(out_model[ON]["dist"], out_model[OFF]["dist"], out_data[ON]["dist"], out_data[OFF]["dist"])
    matched = {s["data"] for s in shown}
    return {
        "id": run_id, "off_id": off_id, "file": run["file"], "off_file": off["file"],
        "odors": [{k: s[k] for k in ("label", "model_odor", "data_odor", "stand_in")} for s in shown],
        "left_out": left_out,
        "data_left_out": [_label(o) for j, o in enumerate(data[ON]["odors"]) if j not in matched and _label(o) not in SOLVENTS],
        "data": {c: {**v, "dist": _json(v["dist"])} for c, v in out_data.items()},
        "model": {**{c: {**v, "dist": _json(v["dist"])} for c, v in out_model.items()},
                  "n_spikes": info["model"].get("n_spikes")},
        "stats": stats,
    }
