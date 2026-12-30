"""Each trial's dF/F image of a movie, and each odor's mean (trial_dff.py, the movie player's), and the API that makes them."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pytest
import tifffile

from app import config, extract, movies, roi_responses, trial_dff
from tests.test_fits import call
from tests.test_extract import raw_recording, stimuli
from tests.test_roi_responses import DIAG, PANEL, fly
from tests.test_tensor import main, root  # noqa: F401 (fixtures)


@pytest.fixture
def rec(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    d = tmp_path / "rec"
    d.mkdir()
    rng = np.random.default_rng(0)
    movie = rng.integers(100, 200, (24, 2, 5, 6)).astype(np.uint16)
    trials = [{"start_frame": 6 * k, "first_odor_frame": 6 * k + 2, "end_frame": 6 * k + 5, "odors": f"o{k // 2} @ -3"} for k in range(4)]
    tifffile.imwrite(d / "mocorr.tif", movie, imagej=True, metadata={"axes": "TZYX"})
    (d / "trial_frames_and_odors.json").write_text(json.dumps(trials))
    return d, movie, trials


def test_compute(rec):
    d, movie, trials = rec
    f = trial_dff.files(d / "mocorr.tif")
    assert f["source"] == "computed" and not f["ready"]
    seen = []
    f = trial_dff.compute(d / "mocorr.tif", d / "trial_frames_and_odors.json", lambda a, b: seen.append((a, b)))
    assert f["ready"] and seen[-1] == (4, 4)
    got, means = tifffile.imread(f["trials"]), tifffile.imread(f["odors"])
    m = movie.astype(np.float64)
    want = np.stack([((m[t["first_odor_frame"]:t["first_odor_frame"] + 2] - m[t["start_frame"]:t["first_odor_frame"]].mean(0))
                      / m[t["start_frame"]:t["first_odor_frame"]].mean(0)).mean(0) for t in trials])
    assert got.shape == (4, 2, 5, 6) and got.dtype == np.float32 and np.allclose(got, want, atol=1e-6)
    assert means.shape == (2, 2, 5, 6) and np.allclose(means[1], got[2:].mean(0), atol=1e-6)
    assert [x["odor"] for x in trial_dff.labels(d / "trial_frames_and_odors.json", "odors")] == ["o0 @ -3", "o1 @ -3"]
    assert trial_dff.labels(d / "trial_frames_and_odors.json", "trials")[3] == {"start": 3, "onset": 3, "end": 3, "odor": "o1 @ -3"}
    # al_analysis' own, where they are as new as the movie
    for n in trial_dff.OWN[False]:
        tifffile.imwrite(d / n, np.zeros((1, 2, 5, 6), np.float32))
    assert trial_dff.files(d / "mocorr.tif")["source"] == "al_analysis"
    old = os.stat(d / "mocorr.tif").st_mtime - 100
    os.utime(d / "trial_dff.tif", (old, old))
    assert trial_dff.files(d / "mocorr.tif")["source"] == "computed"


def test_api(main, root, rec):  # noqa: F811
    d, _, _ = rec
    movie = root / "ann/rec"
    movie.mkdir(parents=True)
    for n in ("mocorr.tif", "trial_frames_and_odors.json"):
        (movie / n).write_bytes((d / n).read_bytes())
    item = {"path": str(movie / "mocorr.tif"), "trials": str(movie / "trial_frames_and_odors.json")}
    ask = lambda: call(main.movie_trial_dff, method="POST", body={"movies": [item], "first": item["path"]})[1]["movies"][0]  # noqa: E731
    s = ask()
    assert s["status"] in ("queued", "running", "ready") and s["path"] == item["path"]
    for _ in range(100):
        if (s := ask())["status"] == "ready":
            break
        time.sleep(0.05)
    assert s["status"] == "ready" and s["source"] == "computed"
    assert call(main.movie_info, query={"path": s["trials"]})[1]["t"] == 4
    labels = call(main.movie_trials, query={"path": item["trials"], "by": "odors"})[1]["trials"]
    assert [x["odor"] for x in labels] == ["o0 @ -3", "o1 @ -3"]
    assert call(main.movie_trial_dff, method="POST", body={"movies": "x"})[0] == 400


def link(d, name):
    """A recording's movie moved into a suite2p folder and linked to from its own, as al_analysis leaves it."""
    (d / "suite2p").mkdir(exist_ok=True)
    real = d / f"suite2p/{name}.tif"
    (d / name / "mocorr.tif").rename(real)
    (d / name / "mocorr.tif").symlink_to(f"../suite2p/{name}.tif")
    return real


def test_own_of_linked_movie(main, root, tmp_path, monkeypatch):  # noqa: F811
    """al_analysis' images are found next to the movie as listed, though it links into the suite2p folder."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    d = fly(root, concat=False)
    link(d, PANEL)
    for n in trial_dff.OWN[False]:
        tifffile.imwrite(d / PANEL / n, np.zeros((1, 2, 5, 6), np.float32))
    item = {"path": str(d / PANEL / "mocorr.tif"), "trials": str(d / PANEL / movies.TRIALS)}
    got = call(main.movie_trial_dff, method="POST", body={"movies": [item]})[1]["movies"][0]
    assert got["status"] == "ready" and got["source"] == "al_analysis" and got["trials"] == str(d / PANEL / "trial_dff.tif")
    assert got["path"] == item["path"] and got["about"] is None


@pytest.fixture
def two(tmp_path, monkeypatch):
    """A fly of two recordings, the panel's first by name, and each one's trials' images, as the site computes them."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    d = fly(tmp_path)
    (d / DIAG).rename(d / "z_diag")
    each = {}
    for n in ("z_diag", PANEL):
        f = trial_dff.compute(d / n / "mocorr.tif", d / n / movies.TRIALS)
        each[n] = tifffile.imread(f["trials"])
    return d, each


def about(f):
    with open(f["about"]) as fh:
        return json.load(fh)


def test_fly_order(two):
    """Every recording's trials, in the order of the plot of an ROI's responses (diagnostics first), whatever theirs is."""
    d, each = two
    f = trial_dff.compute_fly(d / movies.CONCAT)
    assert f["ready"] and f["source"] == "computed"
    a, got, means = about(f), tifffile.imread(f["trials"]), tifffile.imread(f["odors"])
    plot = roi_responses.compute(d / movies.CONCAT, None, d / "z_diag" / movies.ROISET, 1, "DM2", 2, [], lambda p: p)
    names = {n: {t["recorded"]: " + ".join(t["odors"]) for t in extract.read_trials(d / n / movies.TRIALS)} for n in each}
    shown = {"glomeruli_diagnostics": names["z_diag"], "megamat": names[PANEL]}
    assert [(x["panel"], shown[x["panel"]][x["odor"]]) for x in a["odors"]] == [(c["panel"], c["odor"]) for c in plot["columns"]]
    assert [x["panel"] for x in a["trials"]] == ["glomeruli_diagnostics"] * 4 + ["megamat"] * 4
    assert len(got) == len(a["trials"]) == 8 and len(means) == len(a["odors"]) == 4 and got.dtype == np.float32
    k = 0
    for o, mean in zip(a["odors"], means):
        name = {"glomeruli_diagnostics": "z_diag", "megamat": PANEL}[o["panel"]]
        of = [i for i, t in enumerate(extract.read_trials(d / name / movies.TRIALS)) if t["recorded"] == o["odor"]]
        assert np.array_equal(got[k:k + len(of)], each[name][of]) and np.allclose(mean, each[name][of].mean(0), atol=1e-6)
        assert [x["odor"] for x in a["trials"][k:k + len(of)]] == [o["odor"]] * len(of)
        k += len(of)
    assert [x["start"] for x in a["trials"]] == list(range(8)) and not a["left_out"]


def test_fly_own(two):
    """al_analysis' images are taken if every recording has them as new as its movie, else none are."""
    d, each = two
    for n, x in each.items():
        tifffile.imwrite(d / n / "trial_dff.tif", x + 1)
    f = trial_dff.compute_fly(d / movies.CONCAT)
    assert f["source"] == about(f)["source"] == "al_analysis"
    own = tifffile.imread(f["trials"])
    old = os.stat(d / PANEL / "mocorr.tif").st_mtime - 100
    os.utime(d / PANEL / "trial_dff.tif", (old, old))
    f = trial_dff.files(d / movies.CONCAT)
    assert f["source"] == "computed" and not f["ready"]  # (made again: what it is made from changed)
    f = trial_dff.compute_fly(d / movies.CONCAT)
    assert np.allclose(own, tifffile.imread(f["trials"]) + 1, atol=1e-5)
    # a file that is not of the recording's trials: computed too, and said to be
    os.utime(d / PANEL / "trial_dff.tif")
    tifffile.imwrite(d / PANEL / "trial_dff.tif", each[PANEL][:-1])
    f = trial_dff.compute_fly(d / movies.CONCAT)
    assert f["source"] == "al_analysis" and about(f)["source"] == "computed"
    assert trial_dff.status([{"path": str(d / movies.CONCAT), "trials": ""}])[0]["source"] == "computed"


def test_fly_unregistered_and_left_out(two):
    """A recording not in the concatenated movie is shown, said not to be registered; one of another size is left out."""
    d, _ = two
    link(d, "z_diag")
    (d / movies.CONCAT).unlink()
    (d / "suite2p/mocorr_concat.tif").write_bytes(b"")
    (d / movies.CONCAT).symlink_to("suite2p/mocorr_concat.tif")
    a = about(trial_dff.compute_fly(d / movies.CONCAT))
    assert {x["panel"]: x["registered"] for x in a["odors"]} == {"glomeruli_diagnostics": True, "megamat": False}
    small = tifffile.imread(d / PANEL / "mocorr.tif")[..., :-1]
    tifffile.imwrite(d / PANEL / "mocorr.tif", small, imagej=True, metadata={"axes": "TZYX"})
    a = about(trial_dff.compute_fly(d / movies.CONCAT))
    assert a["recordings"] == ["z_diag"] and len(a["left_out"]) == 1 and a["left_out"][0].startswith(PANEL)


def test_fly_api(main, root, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    d = fly(root)
    (d / movies.TRIALS).write_text((d / DIAG / movies.TRIALS).read_text())
    item = {"path": str(d / movies.CONCAT), "trials": str(d / movies.TRIALS)}
    # (made only for the movie shown, not of every fly listed)
    ask = lambda first: call(main.movie_trial_dff, method="POST", body={"movies": [item], "first": first, "about": True})[1]["movies"][0]  # noqa: E731
    assert ask(None)["status"] == "unasked"
    for _ in range(200):
        s = ask(item["path"])
        if s["status"] not in ("queued", "running"):
            break
        time.sleep(0.05)
    assert s["status"] == "ready", s
    assert [x["panel"] for x in s["about"]["odors"]] == ["glomeruli_diagnostics"] * 2 + ["megamat"] * 2
    assert call(main.movie_info, query={"path": s["odors"]})[1]["t"] == 4
    # a page from before they were in an order of their own, which would name them by the trials file: not given them
    s = call(main.movie_trial_dff, method="POST", body={"movies": [item], "first": item["path"]})[1]["movies"][0]
    assert s["status"] == "failed" and "reload" in s["error"] and "odors" not in s and s["path"] == item["path"]


def test_pulse_window(tmp_path, monkeypatch):
    """The images computed here average the volumes a recording's own odor pulse can reach: two where it is not known."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    d = fly(tmp_path)
    before = trial_dff.compute(d / PANEL / "mocorr.tif", d / PANEL / movies.TRIALS)
    raw = raw_recording(tmp_path / "ann/raw_data/2024-01-01/1" / PANEL)
    stimuli(tmp_path / "ann")

    def mean_of(name, n):
        m = tifffile.imread(d / name / "mocorr.tif").astype(np.float64)
        f0 = lambda t: m[t["start"]:t["onset"]].mean(0)  # noqa: E731
        return [((m[t["onset"]:min(t["end"] + 1, t["onset"] + n)] - f0(t)) / f0(t)).mean(0) for t in movies.read_trials(d / name / movies.TRIALS)]

    assert extract.window(raw, extract.WINDOW)["volumes"] == 3
    f = trial_dff.files(d / PANEL / "mocorr.tif")
    assert f["trials"] != before["trials"] and not f["ready"]  # (made again once its pulse is known)
    assert np.allclose(tifffile.imread(before["trials"]), mean_of(PANEL, 2), atol=1e-6)
    f = trial_dff.compute(d / PANEL / "mocorr.tif", d / PANEL / movies.TRIALS)
    assert np.allclose(tifffile.imread(f["trials"]), mean_of(PANEL, 3), atol=1e-6)
    # of a fly, each recording by its own
    f = trial_dff.compute_fly(d / movies.CONCAT)
    a, got = about(f), tifffile.imread(f["trials"])
    assert a["windows"] == {DIAG: 2, PANEL: 3}
    want = {"glomeruli_diagnostics": np.array(mean_of(DIAG, 2)), "megamat": np.array(mean_of(PANEL, 3))}
    for image, t in zip(got, a["trials"]):
        assert np.abs(want[t["panel"]] - image).max(axis=(1, 2, 3)).min() < 1e-6


def test_fly_own_concatenated(two):
    """With al_analysis' concatenated images in place, its recordings' are taken, though older than their movies; none is computed."""
    d, each = two
    old = os.stat(d / PANEL / "mocorr.tif").st_mtime - 100
    for n, x in each.items():
        tifffile.imwrite(d / n / "trial_dff.tif", x + 1)
    os.utime(d / PANEL / "trial_dff.tif", (old, old))
    assert trial_dff.files(d / movies.CONCAT)["source"] == "computed"
    for n in trial_dff.OWN[True]:
        (d / n).write_bytes(b"")  # (only that they are there, and when they were made, matter)
    f = trial_dff.compute_fly(d / movies.CONCAT)
    a, got = about(f), tifffile.imread(f["trials"])
    assert f["source"] == a["source"] == "al_analysis" and a["older"] == [PANEL] and not a["left_out"] and a["windows"] is None
    assert np.allclose(np.sort(got, axis=None), np.sort(np.concatenate([x + 1 for x in each.values()]), axis=None))
    # one older, but of the movie as it is now: not named, by al_analysis' formula or the fork's
    m = tifffile.imread(d / PANEL / "mocorr.tif").astype(np.float64)
    tr = movies.read_trials(d / PANEL / movies.TRIALS)
    fork = []
    for i, t in enumerate(tr):
        f0 = m[tr[i - i % 3]["start"]:tr[i - i % 3]["onset"]].mean(0)
        x = (m[t["onset"]:min(t["end"] + 1, t["onset"] + 3)] - f0) / f0
        fork.append(np.take_along_axis(x, np.abs(x).argmax(0)[None], 0)[0])
    for x, named in [(each[PANEL], []), (np.array(fork, np.float32), []), (np.roll(each[PANEL], 1, axis=-1), [PANEL])]:
        tifffile.imwrite(d / PANEL / "trial_dff.tif", x)
        os.utime(d / PANEL / "trial_dff.tif", (old, old))
        assert about(trial_dff.compute_fly(d / movies.CONCAT))["older"] == named
        old -= 1
    # a recording without its own: left out, and said to be, not computed beside them
    (d / PANEL / "trial_dff.tif").unlink()
    a = about(trial_dff.compute_fly(d / movies.CONCAT))
    assert a["source"] == "al_analysis" and a["recordings"] == ["z_diag"] and a["left_out"][0].startswith(PANEL)
    # concatenated ones older than the movie are not of it: all computed
    for n in trial_dff.OWN[True]:
        os.utime(d / n, (0, 0))
    a = about(trial_dff.compute_fly(d / movies.CONCAT))
    assert a["source"] == "computed" and len(a["recordings"]) == 2 and a["older"] == []
