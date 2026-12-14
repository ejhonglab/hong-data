"""Tests of a model's matrices under Yang's APL16 KC data's (app/apl_matrices.py, /api/models/matrices; the Models tab's
Matrices: tests/apl_matrices.test.mjs). Run with: python -m pytest tests/"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import apl_matrices
from app.ingest import load_file
from tests.test_ingest import make_wide, write_csv
from tests.test_model_data import counts, odor_table, outputs  # noqa: F401 (fixtures)
from tests.test_tensor import call, main, root  # noqa: F401 (fixtures)

# Yang's panel as a test's: 2h and eb as the model has them, pa at another concentration (within 1 log10 unit), ms
# not in the model's runs, and the solvent control
KC_ODORS = ["2h @ -3", "eb @ -3", "pa @ -2", "ms @ -3", "pfo @ 0"]
RECORDINGS = [("2024-07-10", 1, "L"), ("2024-07-10", 1, "R"), ("2024-07-11", 2, "L")]


def kc_values(seed: int) -> np.ndarray:
    """Trials (each odor of KC_ODORS twice) × KCs (4 of each recording) of whole-recording z."""
    return np.random.default_rng(seed).normal(0.5, 1.2, size=(2 * len(KC_ODORS), 4 * len(RECORDINGS)))


def insert_kcs(db, tmp_path: Path, values: np.ndarray, name: str) -> int:
    rows = [("APL16", False, o, "solvent", r) for o in KC_ODORS for r in (0, 1)]
    cols = [(d, f, h, f"{k}") for d, f, h in RECORDINGS for k in range(4)]
    parsed = load_file(write_csv(make_wide(rows, cols, values, col_names=("date", "fly_num", "hemibrain", "roi")), tmp_path, name))
    return db.insert_dataset(
        created_at="2026-12-14T10:00:00", title=name, readme_md="#", readme_edited=False, data_file=name,
        metadata={"uploader_name": "me", "indicator": "GCaMP6s", "driver": "MB247", "coding_unit": "KCs"},
        data_format=parsed.source_format, data_sha256=name * 8, odor_yaml_files=[], experiment_xml_file=None,
        experiment_xml_info=None, summary=parsed.summary(), units=parsed.units, trials=parsed.trials, values=parsed.values)


def mean_distances(values: np.ndarray, odors: list[int]) -> np.ndarray:
    """The KC data's matrix as the queue computes it: per recording, 1 − cosine across its KCs of their trial means."""
    means = (values[0::2] + values[1::2]) / 2  # odors × KCs
    out = []
    for r in range(len(RECORDINGS)):
        x = means[odors][:, 4 * r: 4 * r + 4]
        n = np.linalg.norm(x, axis=1)
        out.append(1 - (x @ x.T) / np.outer(n, n))
    return np.mean(out, axis=0)


@pytest.fixture
def kcs(odor_table, tmp_path, monkeypatch):  # noqa: F811
    """The control flies' and APL output blocked (TNT)'s datasets, as config.APL16_KC_DATASETS, and in baseline-noise
    units, as config.APL16_KC_NOISE_DATASETS."""
    from app import config, odormeta

    rows, _, _ = odormeta.parse_sheet("name,abbrev,cid\n2-heptanone,2h,8051\nethyl butyrate,eb,7762\npentyl acetate,pa,12348\n"
                                      "methyl salicylate,ms,4133\nparaffin oil,pfo,\n")
    db = odor_table.db
    db.apply_odor_sync(added=odormeta.diff(rows, db.list_odors())["added"], changed=[], deleted=[], source="test", fingerprint="1" * 64,
                       details={}, when="2026-12-14T00:00:00")
    values = {"on": kc_values(1), "off": kc_values(2), "noise_on": 2 * kc_values(3), "noise_off": 2 * kc_values(4)}
    ids = (insert_kcs(db, tmp_path, values["on"], "ctrl.csv"), insert_kcs(db, tmp_path, values["off"], "tnt.csv"))
    noise = (insert_kcs(db, tmp_path, values["noise_on"], "ctrl_noise.csv"), insert_kcs(db, tmp_path, values["noise_off"], "tnt_noise.csv"))
    monkeypatch.setattr(config, "APL16_KC_DATASETS", ids)
    monkeypatch.setattr(config, "APL16_KC_NOISE_DATASETS", noise)
    apl_matrices._data_cache.clear()
    return ids, values


def test_match_odors():
    """Odors matched by their chemical, at the same concentration or within 1 log10 unit (standing in), else left out."""
    model = [{"odor": "2h @ -3", "odor_id": 1, "log10_conc": -3.0, "chem": {"abbrev": "2h"}},
             {"odor": "paa @ -4", "odor_id": 2, "log10_conc": -4.0, "chem": {"abbrev": "paa"}},
             {"odor": "euc @ -0.5", "odor_id": 3, "log10_conc": -0.5, "chem": {"abbrev": "euc"}},
             {"odor": "aa @ -3", "odor_id": 4, "log10_conc": -3.0, "chem": {"abbrev": "aa"}},
             {"odor": "x @ -3", "odor_id": None, "log10_conc": -3.0, "chem": None}]
    data = [{"odor": "paa @ -3", "odor_id": 2, "log10_conc": -3.0}, {"odor": "2h @ -3", "odor_id": 1, "log10_conc": -3.0},
            {"odor": "euc @ -2", "odor_id": 3, "log10_conc": -2.0}]
    shown, left = apl_matrices.match_odors(model, data)
    assert [(s["label"], s["model"], s["data"], s["stand_in"]) for s in shown] == [("2h", 0, 1, False), ("paa", 1, 0, True)]
    assert [(x["label"], x["why"]) for x in left] == [("euc", "the KC data has it at -2 only, over 1 log10 unit away"),
                                                      ("aa", "not in the KC data's panel"), ("x", "not in the KC data's panel")]


def test_effect_stats():
    """The Summary's statistics (kcq/apl_effect.py): over the pairs both sides have."""
    on, off = np.array([[0, .9, .8], [.9, 0, .7], [.8, .7, 0]]), np.array([[0, .5, .6], [.5, 0, .6], [.6, .6, 0]])
    d_on, d_off = np.array([[0, .8, .9], [.8, 0, .9], [.9, .9, 0]]), np.array([[0, .7, .5], [.7, 0, .6], [.5, .6, 0]])
    s = apl_matrices.effect_stats(on, off, d_on, d_off)
    m, d = np.array([.4, .2, .1]), np.array([.1, .4, .3])
    assert s["n_pairs"] == 3 and s["data_mean"] == pytest.approx(d.mean()) and s["mean"] == pytest.approx(m.mean())
    assert s["loss"] == pytest.approx(np.sqrt(np.mean((m - d) ** 2))) and s["rho"] == pytest.approx(-0.5)
    on[0, 1] = np.nan
    assert apl_matrices.effect_stats(on, off, d_on, d_off)["n_pairs"] == 2


def test_matrices(main, outputs, kcs, tmp_path):  # noqa: F811
    """A model's matrices beside the KC data's: its APL-on and acute APL-off runs, odors matched, the queue's
    distances, statistics and response rates; the KC data's read once."""
    (on_id, off_id), values = kcs
    call(main.admin_models_add, body={"path": "tom/model_outputs"})
    run_id = "tom/model_outputs/E1_apl/claw_sp0.05_k0_on_spike_counts.parquet"
    status, d = call(main.models_matrices, params={"id": run_id})
    assert status == 200, d
    assert d["off_id"] == "tom/model_outputs/E1_apl/claw_sp0.05_k0_acute_off_spike_counts.parquet"
    assert [(o["label"], o["stand_in"], o["data_odor"]) for o in d["odors"]] == [("2h", False, "2h @ -3"), ("eb", False, "eb @ -3"),
                                                                                  ("pa", True, "pa @ -2")]
    assert [o["odor"] for o in d["left_out"]] == ["nope @ -2"] and d["data_left_out"] == ["ms"]
    # the KC data: per recording, 1 − cosine across its KCs of their trial means; the mean over recordings
    for c, v in (("on", values["on"]), ("acute_off", values["off"])):
        got = np.array([[np.nan if x is None else x for x in row] for row in d["data"][c]["dist"]])
        want = mean_distances(v, [0, 1, 2])
        np.fill_diagonal(want, np.nan)
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
        assert d["data"][c]["n_recordings"] == 3
    # the KC data's response rates under the queue's criterion: above 1.97 baseline-noise SDs (its own datasets)
    for c, v in (("on", values["noise_on"]), ("acute_off", values["noise_off"])):
        means = (v[0::2] + v[1::2]) / 2
        rates = [(means[:3, 4 * r: 4 * r + 4] > 1.968444734024438).mean() for r in range(3)]
        assert d["data"][c]["rate"] == pytest.approx(np.mean(rates)) and 0 < d["data"][c]["rate"] < 1
    assert (d["data"]["on"]["id"], d["data"]["acute_off"]["id"]) == (on_id, off_id)
    # the model: 1 − cosine across all its KCs of its spike counts (odors 2h, eb, pa of its file's columns 0, 1, 3)
    x = counts(6).to_numpy()[:, [0, 1, 3]]
    n = np.linalg.norm(x, axis=0)
    want = 1 - (x.T @ x) / np.outer(n, n)
    np.fill_diagonal(want, np.nan)
    got = np.array([[np.nan if v is None else v for v in row] for row in d["model"]["on"]["dist"]])
    np.testing.assert_allclose(got, want, rtol=1e-6)
    assert d["model"]["on"]["rate"] == pytest.approx((x >= 2).mean()) and d["model"]["n_spikes"]["value"] == 2
    s = apl_matrices.effect_stats(got, got, *(np.array([[np.nan if v is None else v for v in row] for row in d["data"][c]["dist"]])
                                              for c in ("on", "acute_off")))
    assert d["stats"] == pytest.approx(s) and d["stats"]["n_pairs"] == 3 and d["stats"]["mean"] == 0
    # the KC data read once (each dataset), and again when its data change
    first = apl_matrices.kc_data(main.db, on_id, Path("."))
    assert apl_matrices.kc_data(main.db, on_id, Path(".")) is first
    with main.db.connect() as con:
        con.execute("UPDATE datasets SET data_sha256 = ? WHERE id = ?", ("f" * 64, on_id))
    assert apl_matrices.kc_data(main.db, on_id, Path(".")) is not first and len(apl_matrices._data_cache) == 4


def test_matrices_refused(main, outputs, kcs, monkeypatch):  # noqa: F811
    """Not an APL-on run, no acute APL-off run beside it, no such run, or no KC data."""
    from app import config

    call(main.admin_models_add, body={"path": "tom/model_outputs"})
    top = "tom/model_outputs/E1_apl/"
    status, d = call(main.models_matrices, params={"id": top + "claw_sp0.05_k0_acute_off_spike_counts.parquet"})
    assert status == 422 and "not a model's APL-on run" in d["error"]
    assert call(main.models_matrices, params={"id": top + "claw_sp0.05_k0_x_on_spike_counts.parquet"})[0] == 404  # (no acute_off)
    assert call(main.models_matrices, params={"id": top + "nope_on_spike_counts.parquet"})[0] == 404
    # without the KC data in baseline-noise units, no response rates of it (rather than by another criterion)
    monkeypatch.setattr(config, "APL16_KC_NOISE_DATASETS", (996, 997))
    status, d = call(main.models_matrices, params={"id": top + "claw_sp0.05_k0_on_spike_counts.parquet"})
    assert status == 200 and d["data"]["on"]["rate"] is None and d["data"]["acute_off"]["rate"] is None and d["model"]["on"]["rate"] > 0
    monkeypatch.setattr(config, "APL16_KC_DATASETS", (998, 999))
    status, d = call(main.models_matrices, params={"id": top + "claw_sp0.05_k0_on_spike_counts.parquet"})
    assert status == 404 and "998" in d["error"]


def test_matrices_js():
    """tests/apl_matrices.test.mjs: the Matrices' runs, titles, scales and notes (app/static/apl_matrices.js), where there
    is a node to run it."""
    node = shutil.which("node")
    if not node:
        pytest.skip("no node")
    done = subprocess.run([node, str(Path(__file__).with_name("apl_matrices.test.mjs"))], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr


def test_pandas_rank_ties():
    """ρ with ties: average ranks (as scipy's spearmanr, which the server does not have)."""
    a, b = np.array([1.0, 1.0, 2.0, 3.0]), np.array([1.0, 2.0, 2.0, 4.0])
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    assert apl_matrices._spearman(a, b) == pytest.approx(np.corrcoef(ra, rb)[0, 1]) and apl_matrices._spearman(a[:2], b[:2]) is None
