"""Tests of model data for the Models tab (model_data.py) and its API: folders of model outputs
on tensor, their params.csv and provenance.json as a table of models, spike count files
matched to them, and a run read. Run with: OLFDB_DATA_DIR=<a scratch folder> python -m pytest tests/."""
from __future__ import annotations

import base64
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import model_data, odormeta
from tests.test_tensor import call, main, post, root  # noqa: F401 (fixtures)

ODORS = ["2h @ -3", "eb @ -3", "nope @ -2", "pa @ -3"]
PROVENANCE = {"generated": "2026-11-05T03:11:26+00:00", "script": "E1.py", "claw_thr": 70.0, "inhadd": [1, 2], "empty": {},
              "base": {"n_spikes_for_response": 2, "prat_claws": True},
              "runs": {"k0": {"seconds": 5}, "k0_x": {"seconds": 7, "host": "hal"}, "note": "x"},  # (each model's, by its tag)
              "scales": {"kc": 1, "claw": 2, "both": 3}}  # (the experiment's: one key of three a model's name, its base)
FIT = {"bounds": [0, 1], "seed_fit": "k0"}  # provenance_k0_x.json: of its model of that tag alone


def counts(n_kcs: int, transposed: bool = False, types: bool = True) -> pd.DataFrame:
    """A run's spike counts as the models write them: KCs (kc_id, kc_type) × odors; the first KC
    spiking to none, the second once, the rest more."""
    v = np.arange(n_kcs * len(ODORS), dtype=float).reshape(n_kcs, len(ODORS)) % 5
    v[0] = 0
    v[1] = [1, 0, 0, 0]
    ix = (pd.MultiIndex.from_arrays([range(100, 100 + n_kcs), ["ab" if k % 2 else "g" for k in range(n_kcs)]], names=["kc_id", "kc_type"])
          if types else pd.Index(range(100, 100 + n_kcs), name="kc_id"))
    df = pd.DataFrame(v, index=ix, columns=pd.Index(ODORS, name="odor"))
    if transposed:
        df = df.T
        df.columns = df.columns.astype(str)  # (parquet's column names are text)
    return df


@pytest.fixture
def outputs(root):  # noqa: F811
    """Two experiments on tensor (tom/model_outputs), laid out as the KC-remapping experiments are."""
    top = root / "tom/model_outputs"
    e1, e2 = top / "E1_apl", top / "E2_gain"
    for d in (e1 / "sub", e1 / "probe", e2):
        d.mkdir(parents=True)
    pd.DataFrame([
        {"source_table": "s.csv", "tag": "k0", "variant": "k0", "base": "claw", "n_kcs": "6", "claw_thr": "", "rate_on": "0.05", "seed": "1"},
        {"source_table": "s.csv", "tag": "k0", "variant": "k0", "base": "claw-dynamics", "n_kcs": "6", "claw_thr": "40", "rate_on": "0.1", "seed": "2"},
        {"source_table": "s.csv", "tag": "k0_x", "variant": "k0_x", "base": "claw", "n_kcs": "6", "claw_thr": "", "rate_on": "nan", "seed": "3"},
        {"source_table": "s.csv", "tag": "gone", "variant": "gone", "base": "claw", "n_kcs": "6", "claw_thr": "", "rate_on": "", "seed": "True"},
    ]).to_csv(e1 / "params.csv", index=False)
    (e1 / "provenance.json").write_text(json.dumps(PROVENANCE))
    (e1 / "provenance_k0_x.json").write_text(json.dumps(FIT))
    (e1 / "provenance_comparison.json").write_text("{}")  # (of no tag)
    for name in ("claw_sp0.05_k0_on", "claw_sp0.05_k0_acute_off", "claw-dynamics_sp0.05_k0_on", "claw_sp0.05_k0_x_on", "sub/claw_sp0.05_k0_on"):
        counts(6).to_parquet(e1 / f"{name}_spike_counts.parquet")
    (e1 / "probe/provenance.json").write_text("{}")  # a run of its own: its files are of none of E1's models
    counts(6).to_parquet(e1 / "probe/k0_on_spike_counts.parquet")
    counts(6).to_parquet(e1 / "claw_sp0.05_k0_on_responses.parquet")  # (not spike counts)
    pd.DataFrame([{"tag": "f2", "variant": "f2", "base": "bouton", "wAPLKC": "0.25"}]).to_csv(e2 / "params.csv", index=False)
    (e2 / "provenance.json").write_text(json.dumps({"generated": "2026-11-04T00:00:00+00:00", "script": "E2.py",
                                                     "bases": {"bouton": {"n_spikes_for_response": 3}}}))
    counts(5, transposed=True, types=False).to_parquet(e2 / "f2_on_spike_counts.parquet")
    counts(5).to_parquet(top / "stray_on_spike_counts.parquet")  # of no experiment
    return top


@pytest.fixture
def copies(tmp_path, monkeypatch):
    """A data folder of the test's own, for baselines' and collections' imported files (and those deleted)."""
    from app import config

    data = tmp_path / "data"
    for k, v in {"DATA_DIR": data, "MODEL_BASELINES_DIR": data / "model_baselines", "MODEL_COLLECTIONS_DIR": data / "model_collections",
                 "DELETED_DIR": data / "deleted"}.items():
        monkeypatch.setattr(config, k, v)
    return data


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """fit_mb_model's source never read from GitHub: of none at any commit, unless a test says so."""
    monkeypatch.setattr(model_data, "_fetch_source", lambda repo, commit, path: None)
    monkeypatch.setattr(model_data, "_commit_before", lambda repo, path, until: None)
    model_data._defaults.clear()


@pytest.fixture
def odor_table(main):  # noqa: F811
    rows, _, _ = odormeta.parse_sheet("name,abbrev,cid\n2-heptanone,2h,8051\nethyl butyrate,eb,7762\npentyl acetate,pa,12348\n")
    main.db.apply_odor_sync(added=odormeta.diff(rows, [])["added"], changed=[], deleted=[], source="test",
                            fingerprint="0" * 64, details={}, when="2026-11-05T00:00:00")
    return main


def test_values():
    assert [model_data._value(t) for t in ("", "True", "False", "6", "-2", "0.05", "1e3", "nan", "inf", "k0")] == \
        [None, True, False, 6, -2, 0.05, 1000.0, "nan", "inf", "k0"]
    assert model_data.flatten(PROVENANCE) == {
        "generated": PROVENANCE["generated"], "script": "E1.py", "claw_thr": 70.0, "inhadd": "[1, 2]", "empty": "{}",
        "base->n_spikes_for_response": 2, "base->prat_claws": True, "runs->k0->seconds": 5, "runs->k0_x->seconds": 7,
        "runs->k0_x->host": "hal", "runs->note": "x", "scales->kc": 1, "scales->claw": 2, "scales->both": 3}
    assert model_data.parse_list(" a, b ,,a,c ") == ["a", "b", "c"]


def test_scan(outputs):
    s = model_data.scan(outputs)
    assert model_data.summary(s) == {"experiments": 2, "models": 5, "runs": 6, "unmatched": 2, "skipped": 0}
    assert [e["key"] for e in s["experiments"]] == ["E1_apl", "E2_gain"]
    runs = {(m["experiment"], m["params"]["tag"], m["params"]["base"]): [(r["label"], r["prefix"]) for r in m["runs"]] for m in s["models"]}
    assert runs == {
        # the longest name, and of models named alike, the one whose base begins the file's name; its folders' after its own
        ("E1_apl", "k0", "claw"): [("on", "claw_sp0.05"), ("acute_off", "claw_sp0.05"), ("sub/on", "claw_sp0.05")],
        ("E1_apl", "k0", "claw-dynamics"): [("on", "claw-dynamics_sp0.05")],
        ("E1_apl", "k0_x", "claw"): [("on", "claw_sp0.05")],
        ("E1_apl", "gone", "claw"): [],
        ("E2_gain", "f2", "bouton"): [("on", "")],
    }
    assert s["unmatched"] == ["E1_apl/probe/k0_on_spike_counts.parquet", "stray_on_spike_counts.parquet"]
    m = s["models"]
    assert m[0]["params"] == {"source_table": "s.csv", "tag": "k0", "variant": "k0", "base": "claw", "n_kcs": 6, "claw_thr": None,
                              "rate_on": 0.05, "seed": 1}
    assert m[2]["params"]["rate_on"] == "nan" and m[3]["params"]["seed"] is True
    # provenance.json's keys under a model's name: of it alone (named with * for it), not of all its experiment's models
    assert [x["own"] for x in m] == [{"runs->*->seconds": 5}, {"runs->*->seconds": 5}, {"runs->*->seconds": 7, "runs->*->host": "hal"}, {},
                                     {"bases->*->n_spikes_for_response": 3}]
    e1, e2 = s["experiments"]
    assert "runs->note" in e1["shared"] and not any(k.startswith("runs->k0") for k in e1["shared"]) and "runs->k0->seconds" in e1["flat"]
    assert e1["shared"]["scales->claw"] == 2 and not any(k.startswith("scales") for x in m for k in x["own"])
    # a provenance_<tag>.json: of the model of that tag
    assert e1["fit_provenance"] == ["provenance_comparison.json", "provenance_k0_x.json"] and e2["fit_provenance"] == []
    assert [x["fit_provenance"] for x in m] == [None, None, "provenance_k0_x.json", None, None]
    assert e1["keys"][-2:] == ["runs->*->seconds", "runs->*->host"] and e2["shared"] == {"generated": "2026-11-04T00:00:00+00:00", "script": "E2.py"}
    assert [x["n_spikes"] for x in m] == [{"value": 2, "from": "base->n_spikes_for_response in provenance.json"}] * 4 + [
        {"value": 3, "from": "bases->bouton->n_spikes_for_response in provenance.json"}]
    # made again only when its files change
    assert model_data.scan(outputs) is s
    counts(6).to_parquet(outputs / "E1_apl/gone_on_spike_counts.parquet")
    s2 = model_data.scan(outputs)
    assert s2 is not s and [r["label"] for r in s2["models"][3]["runs"]] == ["on"]


def test_runs_in_a_folder(root):  # noqa: F811
    """A model's runs all in one folder under its experiment's (E171's read/): APL on first there too."""
    e = root / "tom/oracle/E171"
    (e / "read").mkdir(parents=True)
    pd.DataFrame([{"tag": "F-N_x4", "base": "F"}]).to_csv(e / "params.csv", index=False)
    for cond in ("acute_off", "on"):
        counts(4).to_parquet(e / f"read/F-N_x4_{cond}_spike_counts.parquet")
    s = model_data.scan(root / "tom/oracle")
    assert [r["label"] for r in s["models"][0]["runs"]] == ["read/on", "read/acute_off"]


def test_runs_js():
    """tests/models_runs.test.mjs: what a model's runs' buttons say (app/static/models.js), where there is a node to run it."""
    node = shutil.which("node")
    if not node:
        pytest.skip("no node")
    done = subprocess.run([node, str(Path(__file__).with_name("models_runs.test.mjs"))], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr


def test_skip(outputs):
    """Spike count files of no model that the patterns a folder is added with say are not models:
    only counted; a model's files its runs whatever the patterns."""
    s = model_data.scan(outputs)
    assert model_data.summary(s, ["*/probe/*", "stray_*", "*_acute_off_spike_counts.parquet", "E2_gain/*"]) == {
        "experiments": 2, "models": 5, "runs": 6, "unmatched": 0, "skipped": 2}
    assert model_data.summary(s, ["probe/*", "*/stray_*"])["skipped"] == 0  # (by their paths in the folder, * across folders too)
    assert model_data.summary(s, ["*probe*"])["skipped"] == 1


def test_columns(outputs):
    keys = model_data.scan(outputs)["keys"]
    by = {k["name"]: k["files"] for k in keys}
    assert by["tag"] == 2 and by["generated"] == 2 and by["claw_thr"] == 2 and by["seed"] == 1  # (of 2 params.csv and 2 provenance.json)
    cols = model_data.columns(keys, {"n_kcs", "nope"}, ["base", "missing"], ["tag", "variant"])
    assert cols[:2] == ["generated", "base"] and cols[-2:] == ["tag", "variant"]
    assert "n_kcs" not in cols and "missing" not in cols
    middle = cols[2:-2]
    # those in more files first, ties in the order they first come (params.csv's columns, then provenance.json's keys)
    assert middle[:2] == ["claw_thr", "script"]  # (in 2 files each; base and tag placed already)
    assert middle.index("source_table") < middle.index("seed") < middle.index("inhadd") < middle.index("base->n_spikes_for_response")
    assert "runs->*->seconds" in middle and "bases->*->n_spikes_for_response" in middle and "runs->k0->seconds" not in middle


def test_read_run(outputs, odor_table):
    index = odormeta.OdorIndex(odor_table.db.list_odors())
    r = model_data.read_run(outputs / "E1_apl/claw_sp0.05_k0_on_spike_counts.parquet", index)
    assert r["kcs"] == {"labels": [str(k) for k in range(100, 106)], "groups": ["g", "ab"] * 3, "levels": ["kc_id", "kc_type"]}
    assert [o["odor"] for o in r["odors"]] == ODORS and not r["transposed"]
    assert [o["chem"]["name"] if o["chem"] else None for o in r["odors"]] == ["2-heptanone", "ethyl butyrate", None, "pentyl acetate"]
    assert [o["log10_conc"] for o in r["odors"]] == [-3, -3, -2, -3]
    v = np.frombuffer(base64.b64decode(r["values_b64"]), dtype=np.float32).reshape(6, 4)
    assert np.array_equal(v, counts(6).to_numpy(dtype=np.float32))
    t = model_data.read_run(outputs / "E2_gain/f2_on_spike_counts.parquet", index)  # (odors × KCs in its file)
    assert t["transposed"] and t["kcs"]["groups"] is None and len(t["kcs"]["labels"]) == 5 and len(t["odors"]) == 4


def test_linked_runs(root, odor_table):  # noqa: F811
    """Runs that are links (beside them) to files named otherwise, as E6_readout_window's
    `<base>_<condition>_<window>_counts.parquet` are, and of odors named with no concentration:
    matched to the Odors table, their concentration None (so Compare matches them to no dataset's)."""
    e = root / "tom/windows/E6"
    e.mkdir(parents=True)
    pd.DataFrame([{"tag": f"claw_{w}", "base": "claw", "window": w} for w in ("early", "late")]).to_csv(e / "params.csv", index=False)
    bare = counts(4)
    bare.columns = pd.Index([o.split(" @ ")[0] for o in ODORS], name="odor")
    for w in ("early", "late"):
        for cond in ("on", "acute_off"):
            bare.to_parquet(e / f"claw_{cond}_{w}_counts.parquet")
            (e / f"claw_{w}_{cond}_spike_counts.parquet").symlink_to(f"claw_{cond}_{w}_counts.parquet")
    s = model_data.scan(root / "tom/windows")
    assert [[r["label"] for r in m["runs"]] for m in s["models"]] == [["on", "acute_off"]] * 2 and s["unmatched"] == []
    r = model_data.read_run(e / "claw_early_on_spike_counts.parquet", odormeta.OdorIndex(odor_table.db.list_odors()))
    assert [o["chem"]["abbrev"] if o["chem"] else None for o in r["odors"]] == ["2h", "eb", None, "pa"]
    assert [o["log10_conc"] for o in r["odors"]] == [None] * 4


def test_api(main, outputs, odor_table):  # noqa: F811
    status, out = call(main.models_list)
    assert status == 200 and out["sources"] == [] and out["models"] == []
    for body, want in [({"path": "/abs/path"}, "absolute"), ({"path": "tom/nothing"}, "not found"),
                       ({"path": "tom/raw"}, "no params.csv"), ({}, "")]:
        status, out = call(main.admin_models_add, body=body)
        assert status == 400 and want in out["error"], (body, out)
    status, added = call(main.admin_models_add, body={"path": "tom//model_outputs/", "hidden": "n_kcs, seed", "first": "base"})
    assert status == 200 and added["path"] == "tom/model_outputs"
    assert added["scan"] == {"experiments": 2, "models": 5, "runs": 6, "unmatched": 2, "skipped": 0}
    assert (added["hidden"], added["first"], added["last"], added["skip"]) == ("n_kcs,seed", "base", model_data.DEFAULTS["last"], "")
    assert call(main.admin_models_add, body={"path": "tom/model_outputs"})[0] == 409
    status, out = call(main.models_list)
    assert status == 200 and [s["ok"] for s in out["sources"]] == [True]
    assert out["columns"][:2] == ["generated", "base"] and "seed" not in out["columns"] and "n_kcs" not in out["columns"]
    assert out["columns"][-4:] == ["tag", "variant", "rate_on", "source_table"]  # (the default last but rate_off, which none has)
    sid = added["id"]
    assert set(out["experiments"]) == {f"{sid}/E1_apl", f"{sid}/E2_gain"}
    e1 = out["experiments"][f"{sid}/E1_apl"]
    assert e1["flat"]["claw_thr"] == 70.0 and "claw_thr" in e1["params"]  # (a row's own value over its experiment's: in the browser)
    assert "runs->k0->seconds" not in e1["flat"] and out["models"][2]["own"] == {"runs->*->seconds": 7, "runs->*->host": "hal"}
    run_id = out["models"][0]["runs"][0]["id"]
    assert run_id == "tom/model_outputs/E1_apl/claw_sp0.05_k0_on_spike_counts.parquet"
    assert out["unmatched"] == ["tom/model_outputs/E1_apl/probe/k0_on_spike_counts.parquet", "tom/model_outputs/stray_on_spike_counts.parquet"]

    status, run = call(main.models_run, params={"id": run_id})
    assert status == 200 and run["file"] == "tom/model_outputs/E1_apl/claw_sp0.05_k0_on_spike_counts.parquet"
    assert run["provenance"] == PROVENANCE and run["odors"][0]["odor_id"] is not None and run["fit_provenance"] is None
    status, fitted = call(main.models_run, params={"id": "tom/model_outputs/E1_apl/claw_sp0.05_k0_x_on_spike_counts.parquet"})
    assert status == 200 and fitted["fit_provenance"] == {"file": "provenance_k0_x.json", "provenance": FIT, "error": None}
    assert out["experiments"][f"{sid}/E1_apl"]["fit_provenance"] == ["provenance_comparison.json", "provenance_k0_x.json"]
    for bad in ("", "tom/model_outputs/stray_on_spike_counts.parquet", "tom/model_outputs/E1_apl/probe/k0_on_spike_counts.parquet",
                "tom/model_outputs/../../etc/passwd", "tom/model_outputs/E1_apl/../E1_apl/claw_sp0.05_k0_on_spike_counts.parquet",
                "tom/other/E1_apl/claw_sp0.05_k0_on_spike_counts.parquet", "tom/model_outputs/E1_apl/claw_sp0.05_k0_on_responses.parquet"):
        assert call(main.models_run, params={"id": bad})[0] == 404, bad

    status, changed = call(main.admin_models_update, body={"hidden": "", "last": "tag"}, path_params={"id": sid})
    assert status == 200 and (changed["hidden"], changed["first"], changed["last"], changed["skip"]) == ("", "base", "tag", "")
    # spike count files of no model known not to be models: not listed as of no model; a model's still its runs
    status, changed = call(main.admin_models_update, body={"skip": " */probe/*, stray_*,*_k0_acute_off_*"}, path_params={"id": sid})
    assert status == 200 and changed["skip"] == "*/probe/*,stray_*,*_k0_acute_off_*" and changed["last"] == "tag"
    out = call(main.models_list)[1]
    assert out["unmatched"] == [] and out["sources"][0]["scan"]["skipped"] == 2 and len(out["models"][0]["runs"]) == 3
    assert call(main.models_run, params={"id": "tom/model_outputs/E1_apl/claw_sp0.05_k0_acute_off_spike_counts.parquet"})[0] == 200
    call(main.admin_models_update, body={"skip": ""}, path_params={"id": sid})
    assert call(main.admin_models_update, body={}, path_params={"id": sid + 1})[0] == 404
    cols = call(main.models_list)[1]["columns"]
    assert "n_kcs" in cols and cols[-1] == "tag"
    assert call(main.admin_models_delete, path_params={"id": sid})[1] == {"deleted": True}
    assert call(main.admin_models_delete, path_params={"id": sid})[0] == 404
    assert call(main.models_list)[1]["sources"] == [] and (outputs / "E1_apl/params.csv").is_file()


def test_baselines(main, outputs, copies):  # noqa: F811
    """Models chosen as baselines: kept by their experiment's folder on tensor, name, base and row; listed alone, as /api/models lists them
    (but their runs: of their imported copy)."""
    status, empty = call(main.models_baselines)
    assert status == 200 and {k: v for k, v in empty.items() if k not in ("details", "glossary")} == {"baselines": [], "experiments": {}, "models": [], "columns": []}
    sid = call(main.admin_models_add, body={"path": "tom/model_outputs"})[1]["id"]
    for body, want in [({}, 400), ({"experiment": f"{sid}/E1_apl", "row": True}, 400), ({"experiment": f"{sid + 1}/E1_apl", "row": 0}, 404),
                       ({"experiment": f"{sid}/E1_apl", "row": 9}, 404), ({"experiment": f"{sid}/nope", "row": 0}, 404)]:
        assert call(main.admin_models_baseline_add, body=body)[0] == want, body
    status, b = call(main.admin_models_baseline_add, body={"experiment": f"{sid}/E1_apl", "row": 1})  # (k0 of claw-dynamics)
    assert status == 200 and {k: b[k] for k in ("experiment", "name", "base", "row")} == {
        "experiment": "tom/model_outputs/E1_apl", "name": "k0", "base": "claw-dynamics", "row": 1}
    assert b["imported_at"] and sorted(p.name for p in (copies / f"model_baselines/{b['id']}").iterdir()) == [
        "claw-dynamics_sp0.05_k0_on_spike_counts.parquet", "params.csv", "provenance.json"]
    assert call(main.admin_models_baseline_add, body={"experiment": f"{sid}/E1_apl", "row": 1})[0] == 409
    assert call(main.admin_models_baseline_add, body={"experiment": f"{sid}/E2_gain", "row": 0})[0] == 200
    status, out = call(main.models_baselines)
    listed = call(main.models_list)[1]
    assert status == 200 and [x["ok"] for x in out["baselines"]] == [True, True] and [x["model"] for x in out["baselines"]] == [0, 1]
    assert [m["experiment"] for m in out["models"]] == [f"{sid}/E1_apl", f"{sid}/E2_gain"] and [x["drift"] for x in out["baselines"]] == [[], []]
    mine = lambda m: {k: v for k, v in m.items() if k not in ("baseline", "runs")}  # noqa: E731
    assert mine(out["models"][0]) == mine(listed["models"][1])  # (as /api/models has it)
    assert [{k: r[k] for k in ("id", "file", "label")} for r in out["models"][0]["runs"]] == [
        {"id": f"olfdb:baselines/{b['id']}/claw-dynamics_sp0.05_k0_on_spike_counts.parquet",
         "file": "E1_apl/claw-dynamics_sp0.05_k0_on_spike_counts.parquet", "label": "on"}]
    exp = lambda e: {k: v for k, v in e.items() if k != "fit_provenance"}  # noqa: E731 (the copy's: its model's alone)
    assert exp(out["experiments"][f"{sid}/E1_apl"]) == exp(listed["experiments"][f"{sid}/E1_apl"])
    assert out["experiments"][f"{sid}/E1_apl"]["fit_provenance"] == []
    assert out["columns"][:2] == ["generated", "base"] and "wAPLKC" in out["columns"] and "n_kcs" not in out["columns"]
    # found again after rows are added before it (by its name and base), and after its folder is deleted and added again
    p = outputs / "E1_apl/params.csv"
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    pd.concat([df.iloc[[0]].assign(tag="new", variant="new"), df]).to_csv(p, index=False)
    out = call(main.models_baselines)[1]
    assert out["models"][0]["params"]["base"] == "claw-dynamics" and out["baselines"][0]["drift"] == []  # (its row the same)
    # shown from its copy when its folder is deleted here (keyed by its own id then), and after it is added again
    call(main.admin_models_delete, path_params={"id": sid})
    gone = call(main.models_baselines)[1]
    assert [x["ok"] for x in gone["baselines"]] == [True, True] and [m["experiment"] for m in gone["models"]] == [f"baseline:{b['id']}", "baseline:2"]
    assert gone["experiments"][f"baseline:{b['id']}"]["folder"] == "tom/model_outputs/E1_apl"
    sid = call(main.admin_models_add, body={"path": "tom/model_outputs"})[1]["id"]
    out = call(main.models_baselines)[1]
    assert [m["experiment"] for m in out["models"]] == [f"{sid}/E1_apl", f"{sid}/E2_gain"]
    p.write_text("tag,base\nother,claw\n")
    out = call(main.models_baselines)[1]
    assert out["baselines"][0]["ok"] and out["baselines"][0]["drift"] == ["no model k0 in its params.csv any more"]
    assert call(main.admin_models_baseline_import, path_params={"id": b["id"]})[0] == 404  # (nothing to import any more)
    assert call(main.admin_models_baseline_delete, path_params={"id": b["id"]}) == (200, {"deleted": True})
    assert call(main.admin_models_baseline_delete, path_params={"id": b["id"]})[0] == 404
    assert len(call(main.models_baselines)[1]["baselines"]) == 1
    assert not (copies / f"model_baselines/{b['id']}").exists() and len(list((copies / "deleted/model_baselines").iterdir())) == 1


def test_baseline_import(main, outputs, odor_table, copies, tmp_path):  # noqa: F811
    """A baseline's files imported: shown, opened and downloaded as imported, and backed up; how the files on tensor differ from them said."""
    from app import backup, config, matrix_download

    sid = call(main.admin_models_add, body={"path": "tom/model_outputs"})[1]["id"]
    bid = call(main.admin_models_baseline_add, body={"experiment": f"{sid}/E1_apl", "row": 2})[1]["id"]  # (k0_x of claw: with its fit's provenance)
    copy = copies / f"model_baselines/{bid}"
    assert sorted(p.relative_to(copy).as_posix() for p in copy.rglob("*") if p.is_file()) == [
        "claw_sp0.05_k0_x_on_spike_counts.parquet", "params.csv", "provenance.json", "provenance_k0_x.json"]
    assert f"model_baselines/{bid}/provenance_k0_x.json" in backup.data_files()
    assert (copy / "params.csv").stat().st_mtime_ns == (outputs / "E1_apl/params.csv").stat().st_mtime_ns  # (so backups stay current when imported again)
    run_id = f"olfdb:baselines/{bid}/claw_sp0.05_k0_x_on_spike_counts.parquet"
    status, run = call(main.models_run, params={"id": run_id})
    assert status == 200 and run["file"] == "tom/model_outputs/E1_apl/claw_sp0.05_k0_x_on_spike_counts.parquet"
    assert run["imported"]["drift"] == [] and run["provenance"] == PROVENANCE and run["fit_provenance"]["provenance"] == FIT
    for bad in (f"olfdb:baselines/{bid + 1}/claw_sp0.05_k0_x_on_spike_counts.parquet", f"olfdb:baselines/{bid}/../{bid}/claw_sp0.05_k0_x_on_spike_counts.parquet",
                f"olfdb:baselines/{bid}/claw_sp0.05_k0_on_spike_counts.parquet", f"olfdb:baselines/{bid}/params.csv", "olfdb:baselines/x/y"):
        assert call(main.models_run, params={"id": bad})[0] == 404, bad
    index, dest = odormeta.OdorIndex(main.db.list_odors()), tmp_path / "files.zip"
    matrix_download.model_download(main.db, run_id, index, "files", dest, config.TENSOR_ROOT)
    with zipfile.ZipFile(dest) as zf:
        stem = "olfdb_model_E1_apl_claw_sp0.05_k0_x_on_spike_counts"
        assert sorted(zf.namelist()) == [f"{stem}/{n}" for n in ("README.md", "claw_sp0.05_k0_x_on_spike_counts.parquet", "params.csv",
                                                                  "provenance.json", "provenance_k0_x.json")]
        assert "imported" in zf.read(f"{stem}/README.md").decode()

    # its files on tensor changed: said, and it still shown as imported
    e1 = outputs / "E1_apl"
    counts(4).to_parquet(e1 / "claw_sp0.05_k0_x_on_spike_counts.parquet")
    (e1 / "provenance.json").write_text(json.dumps({**PROVENANCE, "claw_thr": 71.0}))
    df = pd.read_csv(e1 / "params.csv", dtype=str, keep_default_na=False)
    df.loc[2, "seed"] = "4"
    df.to_csv(e1 / "params.csv", index=False)
    counts(6).to_parquet(e1 / "claw_sp0.05_k0_x_late_on_spike_counts.parquet")
    (e1 / "provenance_k0_x.json").unlink()
    drift = ["its row of params.csv: seed", "provenance.json: claw_thr", "claw_sp0.05_k0_x_late_on_spike_counts.parquet: on tensor, not imported",
             "provenance_k0_x.json: gone from tensor", "claw_sp0.05_k0_x_on_spike_counts.parquet: not as imported"]
    out = call(main.models_baselines)[1]
    assert out["baselines"][0]["drift"] == drift and len(out["models"][0]["runs"]) == 1 and out["models"][0]["params"]["seed"] == 3
    status, run = call(main.models_run, params={"id": run_id})
    assert status == 200 and run["imported"]["drift"] == drift and len(run["kcs"]["labels"]) == 6
    # imported again: as on tensor now
    status, again = call(main.admin_models_baseline_import, path_params={"id": bid})
    assert status == 200 and again["imported_at"] and again["row"] == 2
    out = call(main.models_baselines)[1]
    assert out["baselines"][0]["drift"] == [] and [r["label"] for r in out["models"][0]["runs"]] == ["on", "late_on"]
    assert len(call(main.models_run, params={"id": run_id})[1]["kcs"]["labels"]) == 4 and not (copy / "provenance_k0_x.json").exists()
    assert sorted(p.name for p in copies.joinpath("model_baselines").iterdir()) == [str(bid)]  # (no partial nor old copy left)

    # a baseline from before files were imported: read on tensor, until imported
    with main.db.connect() as con:
        con.execute("INSERT INTO model_baselines (experiment, name, base, row, created_at) VALUES (?, ?, ?, ?, ?)",
                    ("tom/model_outputs/E2_gain", "f2", "bouton", 0, "2026-11-09T00:00:00"))
    out = call(main.models_baselines)[1]
    assert (out["baselines"][1]["imported_at"], out["baselines"][1]["drift"]) == (None, None)
    assert out["models"][1]["runs"][0]["id"] == "tom/model_outputs/E2_gain/f2_on_spike_counts.parquet"
    assert call(main.admin_models_baseline_import, path_params={"id": bid + 1})[0] == 200
    assert call(main.models_baselines)[1]["models"][1]["runs"][0]["id"] == f"olfdb:baselines/{bid + 1}/f2_on_spike_counts.parquet"
    assert call(main.admin_models_baseline_import, path_params={"id": bid + 2})[0] == 404


def test_download(main, outputs, odor_table, tmp_path, monkeypatch):  # noqa: F811
    from app import config, matrix_download

    assert call(main.admin_models_add, body={"path": "tom/model_outputs"})[0] == 200
    run_id, index = "tom/model_outputs/E1_apl/claw_sp0.05_k0_on_spike_counts.parquet", odormeta.OdorIndex(main.db.list_odors())
    stem = "olfdb_model_E1_apl_claw_sp0.05_k0_on_spike_counts"

    def wide(run=run_id, **picked):
        dest = tmp_path / "wide.csv"
        assert matrix_download.model_download(main.db, run, index, "wide", dest, config.TENSOR_ROOT, **picked)[1] == "text/csv"
        return dest

    # its KCs' levels as in its file; its odors as there, with the odor table's name, abbreviation and CID, and their concentrations
    df = pd.read_csv(wide(), header=[0, 1, 2, 3, 4], index_col=[0, 1])
    assert df.index.names == ["kc_id", "kc_type"] and df.index.tolist()[:2] == [(100, "g"), (101, "ab")]
    assert df.columns.names == ["odor", "odor_table_name", "odor_table_abbrev", "cid", "log10_conc"]
    assert df.columns.tolist()[0] == ("2h @ -3", "2-heptanone", "2h", "8051", "-3")
    assert df.columns.get_level_values("odor").tolist() == ODORS and np.array_equal(df.to_numpy(), counts(6).to_numpy())
    # as shown: of the KCs and odors picked, in that order, transposed
    df = pd.read_csv(wide(rows=[3, 1], cols=[3, 0], transpose=True), header=[0, 1], index_col=[0, 1, 2, 3, 4])
    assert df.index.get_level_values("odor").tolist() == ["pa @ -3", "2h @ -3"] and df.columns.tolist() == [("103", "ab"), ("101", "ab")]
    assert np.array_equal(df.to_numpy(), counts(6).to_numpy()[[3, 1]][:, [3, 0]].T)
    assert len(pd.read_csv(wide("tom/model_outputs/E2_gain/f2_on_spike_counts.parquet"), header=[0, 1, 2, 3, 4], index_col=0)) == 5
    # its files: as on tensor, with its experiment's, and a README of its model
    dest = tmp_path / "files.zip"
    assert matrix_download.model_download(main.db, run_id, index, "files", dest, config.TENSOR_ROOT)[0] == f"{stem}_files.zip"
    with zipfile.ZipFile(dest) as zf:
        assert sorted(zf.namelist()) == [f"{stem}/{n}" for n in ("README.md", "claw_sp0.05_k0_on_spike_counts.parquet", "params.csv",
                                                                 "provenance.json")]
    fitted = "tom/model_outputs/E1_apl/claw_sp0.05_k0_x_on_spike_counts.parquet"  # (with its fit's provenance)
    assert matrix_download.model_download(main.db, fitted, index, "files", dest, config.TENSOR_ROOT)
    with zipfile.ZipFile(dest) as zf:
        assert "olfdb_model_E1_apl_claw_sp0.05_k0_x_on_spike_counts/provenance_k0_x.json" in zf.namelist()
    matrix_download.model_download(main.db, run_id, index, "files", dest, config.TENSOR_ROOT)
    with zipfile.ZipFile(dest) as zf:
        assert zf.read(f"{stem}/params.csv") == (outputs / "E1_apl/params.csv").read_bytes()
        readme = zf.read(f"{stem}/README.md").decode()
    assert "row 1 of `tom/model_outputs/E1_apl/params.csv`" in readme and "- tag: k0\n" in readme and "- claw_thr: \n" in readme
    # through the API
    monkeypatch.setattr(config, "EXPORTS_DIR", tmp_path / "exports")
    config.EXPORTS_DIR.mkdir()
    r = post(main.models_run_download, {"id": run_id, "format": "files"})
    assert r.status_code == 200 and f'filename="{stem}_files.zip"' in r.headers["content-disposition"] and zipfile.is_zipfile(r.path)
    assert post(main.models_run_download, {"id": "tom/model_outputs/stray_on_spike_counts.parquet", "format": "wide"}).status_code == 404
    assert post(main.models_run_download, {"id": run_id, "format": "wide", "rows": [6]}).status_code == 422


def test_baseline_summaries(main, outputs, copies, tmp_path, monkeypatch):  # noqa: F811
    """Each baseline is listed with how its model was made (`model_data.baseline_summary`), by its experiment's path
    and name, else its folder's last part and name; and the repository's texts are those of the baselines the site has."""
    shipped = json.loads(model_data.SUMMARIES.read_text())["summaries"]
    for key in ("E13_bouton_coincidence/bouton_base", "E44_operating_point/thr40_gain1.5_rate0.068_k2_cap3",
                "E67_apl_effect_fits/rate0.068_aplboth_k2_cap3", "olfdb_baselines/bouton_base",
                "olfdb_baselines/uniform_glomeruli_claws_uniform_apl", "olfdb_baselines/shuffled_connectome_pairs_kept_seed0",
                "olfdb_baselines/shuffled_connectome_pairs_broken_seed0",
                *(f"olfdb_baselines/{n}_input_glomeruli" for n in ("bouton_base", "uniform_glomeruli_claws_uniform_apl",
                                                                   "shuffled_connectome_pairs_kept_seed0", "shuffled_connectome_pairs_broken_seed0"))):
        assert isinstance(shipped[key], str) and 20 < len(shipped[key].split()) < 160, key
    f = tmp_path / "summaries.json"
    f.write_text(json.dumps({"summaries": {"E1_apl/k0": "By folder.", "tom/model_outputs/E2_gain/f2": "By path.\n\nTwo paragraphs."}}))
    monkeypatch.setattr(model_data, "SUMMARIES", f)
    assert model_data.baseline_summary("x/E1_apl", "k0") == "By folder." and model_data.baseline_summary("x/E1_apl", None) is None
    sid = call(main.admin_models_add, body={"path": "tom/model_outputs"})[1]["id"]
    for exp, row in (("E1_apl", 1), ("E2_gain", 0), ("E1_apl", 2)):
        assert call(main.admin_models_baseline_add, body={"experiment": f"{sid}/{exp}", "row": row})[0] == 200
    out = call(main.models_baselines)[1]
    assert [b["summary"] for b in out["baselines"]] == ["By folder.", "By path.\n\nTwo paragraphs.", None]
    f.write_text("not JSON")
    assert [b["summary"] for b in call(main.models_baselines)[1]["baselines"]] == [None, None, None]


def test_baseline_details(main, copies, tmp_path, monkeypatch):  # noqa: F811
    """The reference baseline models' details, served with the baselines as HTML (from Markdown with tables): the
    repository's, and none when there is none."""
    html = call(main.models_baselines)[1]["details"]
    assert "<h3" in html and "<table>" in html and "input_glomeruli_only" in html
    f = tmp_path / "details.md"
    f.write_text("### A\n\n- one\n\n| a | b |\n|---|---|\n| 1 | 2 |\n")
    monkeypatch.setattr(model_data, "DETAILS", f)
    assert call(main.models_baselines)[1]["details"] == ("<h3>A</h3>\n<ul>\n<li>one</li>\n</ul>\n<table>\n<thead>\n<tr>\n<th>a</th>\n<th>b</th>\n"
                                                         "</tr>\n</thead>\n<tbody>\n<tr>\n<td>1</td>\n<td>2</td>\n</tr>\n</tbody>\n</table>")
    monkeypatch.setattr(model_data, "DETAILS", tmp_path / "none.md")
    assert call(main.models_baselines)[1]["details"] is None



COLLECTIONS = {"collections": [
    {"key": "c1", "title": "Two of E1", "description": "Para one.\n\nPara two.", "experiment": "tom/model_outputs/E1_apl",
     "models": [{"name": "k0", "base": "claw-dynamics", "summary": "Of claw-dynamics."}, {"name": "k0_x", "summary": "Fitted."},
                {"name": "f2", "experiment": "tom/model_outputs/E2_gain/"}]},
    {"key": "c2", "title": "Missing", "experiment": "tom/model_outputs/E1_apl", "models": [{"name": "nope"}]},
]}


@pytest.fixture
def collections(tmp_path, monkeypatch):
    """The collections of models as COLLECTIONS has them (rewritten by `write`)."""
    f = tmp_path / "model_collections.json"
    monkeypatch.setattr(model_data, "COLLECTIONS", f)

    def write(doc=COLLECTIONS):
        f.write_text(doc if isinstance(doc, str) else json.dumps(doc))
    write()
    return write


def test_collections_config(collections, tmp_path, monkeypatch):
    """The collections of model_collections.json, checked: each model by its name, base and experiment (its own, else its
    collection's), and what is wrong said (none, with no file)."""
    cols, err = model_data.collections_config()
    assert err is None and [c["key"] for c in cols] == ["c1", "c2"] and cols[0]["description"] == "Para one.\n\nPara two."
    assert [(m["name"], m["base"], m["experiment"], m["folder"], m["summary"]) for m in cols[0]["models"]] == [
        ("k0", "claw-dynamics", "tom/model_outputs/E1_apl", "E1_apl", "Of claw-dynamics."), ("k0_x", None, "tom/model_outputs/E1_apl", "E1_apl", "Fitted."),
        ("f2", None, "tom/model_outputs/E2_gain", "E2_gain", None)]
    c = lambda **kw: {"key": "k", "title": "T", "experiment": "a/E1", "models": [{"name": "m"}], **kw}  # noqa: E731
    for doc, why in [("not JSON", "could not be read"), ([], "expected"), ({"collections": [c(key="-x")]}, "no key"),
                     ({"collections": [c(), c()]}, "two collections are keyed k"), ({"collections": [c(models=[])]}, "k has no models"),
                     ({"collections": [c(title=" ")]}, "k's title"), ({"collections": [c(models=[{"base": "b"}])]}, "k's model 1's name"),
                     ({"collections": [c(experiment="a/../E1")]}, "not the path of a folder"), ({"collections": [c(experiment=None)]}, "experiment"),
                     ({"collections": [c(models=[{"name": "m"}, {"name": "n", "experiment": "b/E1"}])]}, "two experiments named E1"),
                     ({"collections": [c(models=[{"name": "m"}, {"name": "m", "experiment": "a/E1/"}])]}, "has m of a/E1 twice"),
                     ({"collections": [c(models=[{"name": "m", "summary": 3}])]}, "summary is to be text")]:
        collections(doc)
        cols, err = model_data.collections_config()
        assert cols == [] and why in err, (doc, err)
    collections({"collections": [c(models=[{"name": "m"}, {"name": "m", "base": "b"}])]})
    assert model_data.collections_config()[1] is None
    monkeypatch.setattr(model_data, "COLLECTIONS", tmp_path / "none.json")
    assert model_data.collections_config() == ([], None)


def test_collections_shipped():
    """The repository's collections are as they should be, each with a description and a summary of each model, of a few
    sentences; E14's 16 models among them."""
    cols, err = model_data.collections_config()
    assert err is None and cols
    for c in cols:
        assert 20 < len(c["description"].split()) < 250, c["key"]
        for m in c["models"]:
            assert m["summary"] and 20 < len(m["summary"].split()) < 160, (c["key"], m["name"], m["base"])
    e14 = next(c for c in cols if c["key"] == "E14_oracle_coresponders")
    assert len(e14["models"]) == 16 and {m["experiment"] for m in e14["models"]} == {"Tom/claude_kc_remapping/data/model_outputs/E14_oracle_coresponders"}
    assert sorted({m["base"] for m in e14["models"]}) == ["claw-dynamics", "claw-dynamics_coinc3"]
    # E171's: each arm on the hemibrain's own wiring (real), with the bases it varies, from their own experiments
    e171 = next(c for c in cols if c["key"] == "E171_oracle_coresponders_stages")
    top = "Tom/claude_kc_remapping/data/model_outputs/"
    assert len(e171["models"]) == 45 and all(m["name"].endswith("real") for m in e171["models"])
    assert {m["experiment"].removeprefix(top) for m in e171["models"]} == {
        "E171_oracle_coresponders_stages", "E134_population_baseline", "E161_kc_specific_gains", "E139_normalization_ladder",
        "E136_stage_population_fit", "E90_model_stages"}
    assert len({(m["experiment"], m["name"], m["base"]) for m in e171["models"]}) == 45


def test_collections(main, outputs, odor_table, copies, collections, tmp_path):  # noqa: F811
    """Collections of models: listed alone, as /api/models lists their models, read on tensor until imported, then as
    imported (backed up), with how their files on tensor differ said; their runs opened and downloaded either way, by ids
    that stay the same."""
    from app import backup, config, matrix_download

    sid = call(main.admin_models_add, body={"path": "tom/model_outputs"})[1]["id"]
    status, out = call(main.models_collections)
    assert status == 200 and out["error"] is None and [c["key"] for c in out["collections"]] == ["c1", "c2"]
    c1, c2 = out["collections"]
    assert (c1["title"], c1["description"], c1["imported_at"], c1["drift"]) == ("Two of E1", "Para one.\n\nPara two.", None, None)
    assert [(m["ok"], m["imported"], m["model"], m["summary"]) for m in c1["models"]] == [
        (True, False, 0, "Of claw-dynamics."), (True, False, 1, "Fitted."), (True, False, 2, None)]
    assert [(m["ok"], m["error"]) for m in c2["models"]] == [(False, "no model nope in its params.csv")]
    assert [(m["collection"], m["member"], m["experiment"]) for m in out["models"]] == [
        ("c1", 0, "collection:c1/E1_apl"), ("c1", 1, "collection:c1/E1_apl"), ("c1", 2, "collection:c1/E2_gain")]
    listed = call(main.models_list)[1]
    mine = lambda m: {k: v for k, v in m.items() if k not in ("collection", "member", "runs", "experiment")}  # noqa: E731
    assert mine(out["models"][0]) == mine(listed["models"][1]) and mine(out["models"][2]) == mine(listed["models"][4])
    assert out["experiments"]["collection:c1/E1_apl"] == listed["experiments"][f"{sid}/E1_apl"]
    run_id = "olfdb:collections/c1/E1_apl/claw-dynamics_sp0.05_k0_on_spike_counts.parquet"
    assert [r["id"] for r in out["models"][0]["runs"]] == [run_id]
    assert "wAPLKC" in out["columns"] and "n_kcs" not in out["columns"]
    # read on tensor, until imported
    status, run = call(main.models_run, params={"id": run_id})
    assert status == 200 and run["file"] == "tom/model_outputs/E1_apl/claw-dynamics_sp0.05_k0_on_spike_counts.parquet" and run["imported"] is None
    assert run["provenance"] == PROVENANCE and len(run["kcs"]["labels"]) == 6
    fitted = "olfdb:collections/c1/E1_apl/claw_sp0.05_k0_x_on_spike_counts.parquet"
    assert call(main.models_run, params={"id": fitted})[1]["fit_provenance"]["provenance"] == FIT
    index, dest = odormeta.OdorIndex(main.db.list_odors()), tmp_path / "files.zip"
    matrix_download.model_download(main.db, run_id, index, "files", dest, config.TENSOR_ROOT)
    with zipfile.ZipFile(dest) as zf:
        readme = zf.read("olfdb_model_E1_apl_claw-dynamics_sp0.05_k0_on_spike_counts/README.md").decode()
    assert "of a model of the collection \"Two of E1\"" in readme and "as on tensor" in readme

    # imported: its files copied, by experiment, and backed up
    assert call(main.admin_models_collection_import, body={}, path_params={"key": "c2"}) == (404, {"error": "no model nope in the params.csv of tom/model_outputs/E1_apl"})
    assert call(main.admin_models_collection_import, body={}, path_params={"key": "c3"})[0] == 404
    status, r = call(main.admin_models_collection_import, body={}, path_params={"key": "c1"})
    assert status == 200 and (r["key"], r["models"], r["files"]) == ("c1", 3, 8) and r["imported_at"]
    copy = copies / "model_collections/c1"
    assert sorted(p.relative_to(copy).as_posix() for p in copy.rglob("*") if p.is_file()) == [
        "E1_apl/claw-dynamics_sp0.05_k0_on_spike_counts.parquet", "E1_apl/claw_sp0.05_k0_x_on_spike_counts.parquet", "E1_apl/params.csv",
        "E1_apl/provenance.json", "E1_apl/provenance_k0_x.json", "E2_gain/f2_on_spike_counts.parquet", "E2_gain/params.csv", "E2_gain/provenance.json"]
    assert "model_collections/c1/E1_apl/provenance_k0_x.json" in backup.data_files()
    out = call(main.models_collections)[1]
    c1 = out["collections"][0]
    assert c1["imported_at"] and c1["drift"] == [] and [m["imported"] for m in c1["models"]] == [True, True, True]
    assert [r["id"] for r in out["models"][0]["runs"]] == [run_id] and c1["models"][0]["kwargs"]["recorded"] == {"n_spikes_for_response": 2, "prat_claws": True}
    status, run = call(main.models_run, params={"id": run_id})
    assert status == 200 and run["imported"]["drift"] == [] and run["file"] == "tom/model_outputs/E1_apl/claw-dynamics_sp0.05_k0_on_spike_counts.parquet"
    assert call(main.models_run, params={"id": fitted})[1]["fit_provenance"]["provenance"] == FIT
    matrix_download.model_download(main.db, run_id, index, "files", dest, config.TENSOR_ROOT)
    with zipfile.ZipFile(dest) as zf:
        readme = zf.read("olfdb_model_E1_apl_claw-dynamics_sp0.05_k0_on_spike_counts/README.md").decode()
    assert "olfdb's copy of the files of a model of the collection" in readme and "as imported" in readme
    for bad in ("olfdb:collections/c1/E1_apl/params.csv", "olfdb:collections/c9/E1_apl/claw-dynamics_sp0.05_k0_on_spike_counts.parquet",
                "olfdb:collections/c1/../c1/E1_apl/claw-dynamics_sp0.05_k0_on_spike_counts.parquet",
                "olfdb:collections/c1/E1_apl/../E2_gain/f2_on_spike_counts.parquet", "olfdb:collections/c1/E1_apl/claw_sp0.05_k0_on_spike_counts.parquet",
                "olfdb:collections/c2/E1_apl/claw-dynamics_sp0.05_k0_on_spike_counts.parquet", "olfdb:collections/c1"):
        assert call(main.models_run, params={"id": bad})[0] == 404, bad

    # its files on tensor changed: said once, and it still shown as imported
    e1 = outputs / "E1_apl"
    counts(4).to_parquet(e1 / "claw-dynamics_sp0.05_k0_on_spike_counts.parquet")
    (e1 / "provenance.json").write_text(json.dumps({**PROVENANCE, "claw_thr": 71.0}))
    df = pd.read_csv(e1 / "params.csv", dtype=str, keep_default_na=False)
    df.loc[1, "seed"] = "5"
    df.to_csv(e1 / "params.csv", index=False)
    drift = ["k0 (base claw-dynamics)'s row of params.csv: seed", "provenance.json: claw_thr",
             "claw-dynamics_sp0.05_k0_on_spike_counts.parquet: not as imported"]
    assert call(main.models_collections)[1]["collections"][0]["drift"] == drift
    status, run = call(main.models_run, params={"id": run_id})
    assert status == 200 and run["imported"]["drift"] == drift and len(run["kcs"]["labels"]) == 6
    # a model added to it since: read on tensor, until it is imported again
    collections({"collections": [{**COLLECTIONS["collections"][0], "models": [*COLLECTIONS["collections"][0]["models"], {"name": "k0", "base": "claw"}]}]})
    out = call(main.models_collections)[1]
    assert [m["imported"] for m in out["collections"][0]["models"]] == [True, True, True, False]
    later = "olfdb:collections/c1/E1_apl/claw_sp0.05_k0_on_spike_counts.parquet"
    assert later in [r["id"] for r in out["models"][3]["runs"]]
    status, run = call(main.models_run, params={"id": later})
    assert status == 200 and run["imported"] is None
    # imported again: as on tensor now
    assert call(main.admin_models_collection_import, body={}, path_params={"key": "c1"})[1]["models"] == 4
    out = call(main.models_collections)[1]
    assert out["collections"][0]["drift"] == [] and all(m["imported"] for m in out["collections"][0]["models"])
    assert len(call(main.models_run, params={"id": run_id})[1]["kcs"]["labels"]) == 4
    assert call(main.models_run, params={"id": later})[1]["imported"]["drift"] == []
    assert sorted(p.name for p in copies.joinpath("model_collections").iterdir()) == ["c1"]  # (no partial nor old copy left)
    # the file not as it should be: said, and nothing listed
    collections("{")
    out = call(main.models_collections)[1]
    assert out["collections"] == [] and out["models"] == [] and "could not be read" in out["error"]
    assert call(main.admin_models_collection_import, body={}, path_params={"key": "c1"})[0] == 404


MB_MODEL = """
import numpy as np

def fit_mb_model(orn_deltas, sim=None, *, prat_claws: bool = False, pn_claw_to_apl: bool = False, kc_kc_tau=None,
                 claw_thr: float = 1.5, max_iters=np.inf, wAPLKC=None, make_plots=True):
    pass
"""


def test_glossary(main):  # noqa: F811
    """What each parameter means, listed with both tables."""
    g = model_data.param_glossary()
    assert "pn_claw_to_apl" in g and all(isinstance(v, str) and v for v in g.values())
    assert call(main.models_baselines)[1]["glossary"] == g == call(main.models_list)[1]["glossary"]


def test_signature_defaults():
    assert model_data.signature_defaults(MB_MODEL) == {"sim": None, "prat_claws": False, "pn_claw_to_apl": False, "kc_kc_tau": None,
                                                       "claw_thr": 1.5, "max_iters": "np.inf", "wAPLKC": None, "make_plots": True}
    assert model_data.signature_defaults("def other(x=1):\n    pass\n") is None


def test_baseline_kwargs(main, outputs, copies, monkeypatch):  # noqa: F811
    """A baseline's fit_mb_model kwargs found when imported: those its files record (the experiment's base, its fit's, its rebuild
    archive's), and the defaults of fit_mb_model at the commit its provenance names (or of a commit not on GitHub, the last one
    there before it was made); listed with it, and found again (refresh_kwargs)."""
    e1 = outputs / "E1_apl"
    (e1 / "provenance_k0_x.json").write_text(json.dumps({**FIT, "al_analysis_commit": "a" * 40, "base": {"claw_thr": 40.0, "silent": True}}))
    arch = e1 / "rebuild/k0_x"
    arch.mkdir(parents=True)
    (arch / "rebuild.json").write_text(json.dumps({"model_kws": {"kc_kc_tau": 0.05, "make_plots": False}}))
    fetched = []

    def fetch(repo, commit, path):
        fetched.append((repo, commit, path))
        return MB_MODEL if (repo, commit, path) == ("al_analysis", "b" * 40, "al_analysis/mb_model.py") else None
    monkeypatch.setattr(model_data, "_fetch_source", fetch)
    monkeypatch.setattr(model_data, "_commit_before", lambda repo, path, until: "b" * 40 if until == PROVENANCE["generated"] else None)
    p = e1 / "params.csv"  # (its own base kwargs over its experiment's)
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    df["base_kwargs_json"] = ["", "", json.dumps({"prat_claws": False, "n_claws": 7}), ""]
    df.to_csv(p, index=False)
    sid = call(main.admin_models_add, body={"path": "tom/model_outputs"})[1]["id"]
    bid = call(main.admin_models_baseline_add, body={"experiment": f"{sid}/E1_apl", "row": 2})[1]["id"]
    kw = next(x for x in call(main.models_baselines)[1]["baselines"] if x["id"] == bid)["kwargs"]
    assert kw["recorded"] == {"n_spikes_for_response": 2, "prat_claws": False, "n_claws": 7, "claw_thr": 40.0, "kc_kc_tau": 0.05}
    assert kw["defaults"]["pn_claw_to_apl"] is False and kw["source"] == f"al_analysis@{'b' * 40}" and "not on GitHub" in kw["note"]
    assert ("al_analysis", "a" * 40, "al_analysis/mb_model.py") in fetched and kw["error"] is None
    # of no commit named: none
    bid2 = call(main.admin_models_baseline_add, body={"experiment": f"{sid}/E2_gain", "row": 0})[1]["id"]
    kw2 = next(x for x in call(main.models_baselines)[1]["baselines"] if x["id"] == bid2)["kwargs"]
    assert kw2["defaults"] is None and "no commit" in kw2["error"]
    with main.db.connect() as con:
        con.execute("UPDATE model_baselines SET kwargs_json = NULL")
    assert model_data.refresh_kwargs(main.db, bid) and not model_data.refresh_kwargs(main.db, bid + 99)
    assert next(x for x in call(main.models_baselines)[1]["baselines"] if x["id"] == bid)["kwargs"] == kw


def test_renamed_kwargs():
    """The connectome shuffle's kwargs as named before olfsysm's rename, as named now (and what is run from them)."""
    from app import model_runs

    old = {"prat_claws": True, "shuffle_connectome_seed": 0, "shuffle_apl_pairs": False}
    assert model_data.renamed_kwargs(old) == {"prat_claws": True, "shuffle_connectome": "pairs_broken", "shuffle_seed": 0}
    assert model_data.renamed_kwargs({"shuffle_connectome_seed": 3.0}) == {"shuffle_connectome": "pairs_kept", "shuffle_seed": 3}
    assert model_data.renamed_kwargs({"shuffle_connectome_seed": None, "shuffle_apl_pairs": True}) == {
        "shuffle_connectome": None, "shuffle_seed": None}  # (fit_mb_model's defaults before)
    assert model_data.renamed_kwargs({"seed": 1}) == {"seed": 1}
    row = {"tag": "s", "base_kwargs_json": json.dumps(old), "shuffle_connectome_seed": 0, "shuffle_apl_pairs": False,
           "fixed_thr": 250.0, "wAPLKC_scale": 0.1}
    p = model_runs.plan(row, ["prat_claws", "shuffle_connectome", "shuffle_seed"])
    assert p["runnable"] and p["model"] == {"prat_claws": True, "shuffle_connectome": "pairs_broken", "shuffle_seed": 0}
