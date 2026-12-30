"""Each trial's dF/F image of a movie, and each odor's mean of them, for the movie player:
al_analysis' (``trial_dff.tif`` and ``trialmean_dff.tif`` in a recording's folder), read where it
left them, else computed here, in the background, from the movie and its trials.

A trial's image is its dF/F at each voxel, (F - F0) / F0, averaged over the volumes from the odor's
onset that its recording's odor pulse can reach (`extract.window`, as the player's P and an
extraction take a response from; `extract.N_RESPONSE`, 2, where the pulse is not known), F0 the mean
of its volumes before the onset (al_analysis' ``delta_f_over_f``, with its defaults: no fewer
baseline volumes, the mean, not the median); an odor's, the mean of its trials' (those presented one
after another: al_analysis' trials of one odor are). al_analysis averages 2 volumes whatever the
pulse: with as many, on Tom's 2023-05-08/1 diagnostics1, both are its files to the last bit (the
means within 2.4e-7). A fork of al_analysis may make its files otherwise (Sam's: the dF/F of
largest magnitude of 3 volumes, F0 that of the odor's first trial), and those are what is shown.

Of a fly's recordings registered together (`movies.CONCAT`), the images are of all the fly's
recordings, in one order: that of the plot of an ROI's responses (`roi_responses.order`:
diagnostic panels first), over the same recordings (`extract.recordings`: also any not in the
concatenated movie, said to be so, as it may be shifted against the ROIs). They are put together
from each recording's own (`compute_fly`): al_analysis' ``trial_dff.tif`` if every recording has
one as new as its movie, or if the fly has al_analysis' concatenated images as new as its
concatenated movie; else all computed here, so that one image is never made otherwise than the next.
(Those concatenated are of the recordings' ``trial_dff.tif`` as they were then, some of which may be
older than their motion correction: mostly the same all the same, being of one that gave the same
movie, but not always. So those older are made again from the movie, by the formulas they may be of
(`_of_movie`), and the player says which cannot be.)

al_analysis' files are used only where they are as new as the movie: one made from an older
motion correction is not of the movie shown (Sam's 2024-06-11/2, whose trial_dff.tif predates
its mocorr.tif, correlates 0.51 with what the movie gives). They are looked for next to the movie
as it is listed, not where it links to (al_analysis' movies are links into its suite2p folder).
Those made here are kept in ``data/trial_dff/`` (by the movies' paths, sizes and times), as ImageJ
hyperstacks, (trial or odor, Z, [C,] Y, X), float32. One is made at a time, those asked for last
first (`want`).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import config, extract, movies, roi_responses

OWN = {False: ("trial_dff.tif", "trialmean_dff.tif"), True: ("trial_dff_concat.tif", "trialmean_dff_concat.tif")}
VERSION = 2  # of how images are computed here and a fly's put together: 1 more makes them all again


def cache_dir() -> Path:
    return config.DATA_DIR / "trial_dff"


def _key(movie: Path) -> str:
    st = os.stat(movie)
    return hashlib.sha1(f"{os.path.realpath(movie)}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:20]


def _own(movie: Path, names: tuple[str, ...]) -> Optional[list[Path]]:
    """al_analysis' files of `names` next to `movie` (as listed), if all are there and as new as it."""
    own = [movie.parent / n for n in names]
    try:
        made = os.stat(movie).st_mtime
        return own if all(p.is_file() and os.stat(p).st_mtime >= made for p in own) else None
    except OSError:
        return None


def _recordings(movie: Path) -> list[dict]:
    """The recordings a fly's concatenated movie's images are put together from; none for any other movie."""
    return extract.recordings(movie.parent) if movie.name == movies.CONCAT else []


def _raw(movie: Path) -> Optional[Path]:
    """The raw data folder of the recording a movie (as listed) is of, if it can be told: its odor pulse is known from it."""
    raw = None if movie.name == movies.CONCAT else roi_responses.raw_dir(movie.parent.parent)
    return raw / movie.parent.name if raw and (raw / movie.parent.name / extract.XML).is_file() else None


def files(movie: Path) -> dict:
    """Where a movie's (its path as listed, not resolved) per-trial and per-odor dF/F images are, or
    would be: ``trials`` and ``odors`` (paths), ``source`` ("al_analysis" or "computed"), ``ready``
    (whether both are there) and, of a fly's (`compute_fly`), ``about`` (the path of what they are of)."""
    movie = Path(movie)
    recs = _recordings(movie)
    if recs:
        file = [r["movie"].parent / OWN[False][0] for r in recs]
        kept = _own(movie, OWN[True]) and any(p.is_file() for p in file)
        source = "al_analysis" if kept or all(_own(r["movie"], OWN[False][:1]) for r in recs) else "computed"
        of = [VERSION, source, roi_responses.orders(),
              *([r["name"], str(_raw(r["movie"])), _key(r["movie"]), _key(r["trials"]), _key(p) if source == "al_analysis" and p.is_file() else None]
                for r, p in zip(recs, file))]
        if source == "al_analysis" and not all(_own(r["movie"], OWN[False][:1]) for r in recs):
            of.append("older ones checked")  # (`_of_movie`: not those kept from before it was)
        k = hashlib.sha1(json.dumps(of).encode()).hexdigest()[:20]
        out = [cache_dir() / f"{k}_fly_{n}" for n in ("trials.tif", "odors.tif", "about.json")]
        return {"trials": str(out[0]), "odors": str(out[1]), "about": str(out[2]), "source": source, "ready": all(p.is_file() for p in out)}
    own = _own(movie, OWN[movie.name == movies.CONCAT])
    if own:
        return {"trials": str(own[0]), "odors": str(own[1]), "source": "al_analysis", "ready": True}
    k = hashlib.sha1(json.dumps([VERSION, str(_raw(movie)), _key(movie)]).encode()).hexdigest()[:20]
    out = [cache_dir() / f"{k}_trials.tif", cache_dir() / f"{k}_odors.tif"]
    return {"trials": str(out[0]), "odors": str(out[1]), "source": "computed", "ready": all(p.is_file() for p in out)}


def _usable(t: dict, n: int) -> bool:
    """Whether a trial has volumes before its odor and with it, in a movie of `n`."""
    return 0 <= t["start"] < t["onset"] <= t["end"] < n


def _image(m: movies.Movie, t: dict, window: int) -> np.ndarray:
    """A trial's dF/F image, (Z, C, Y, X): the mean of its first `window` volumes from the odor's onset."""
    s = m.shape
    out = np.empty((s["z"], s["c"], s["y"], s["x"]), np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        for c in range(s["c"]):
            base = m.volumes(t["start"], t["onset"] - t["start"], c).mean(axis=0, dtype=np.float64)
            resp = m.volumes(t["onset"], min(window, t["end"] + 1 - t["onset"]), c).mean(axis=0, dtype=np.float64)
            out[:, c] = (resp - base) / base
    return out


def _write(arr: np.ndarray, path: str) -> None:
    """Writes images, (trial or odor, Z, C, Y, X), as an ImageJ hyperstack."""
    several = arr.shape[2] > 1
    cache_dir().mkdir(parents=True, exist_ok=True)
    tmp = Path(path).with_name(f".{Path(path).name}.tmp.tif")
    import tifffile

    tifffile.imwrite(tmp, arr if several else arr[:, :, 0], imagej=True, metadata={"axes": "TZCYX" if several else "TZYX"})
    os.replace(tmp, path)


def compute(movie: Path, trials: Path, progress=None, also: list[Path] = ()) -> dict:
    """Computes a movie's per-trial and per-odor dF/F images (see the module's docstring) into the
    cache (`files`), `progress` told (trials done, of how many); `also` as `compute_fly` takes it.
    Returns `files`'."""
    movie = Path(movie)
    window = extract.window(_raw(movie), extract.WINDOW, also)["volumes"]
    m = movies.open_movie(movie)
    s = m.shape
    tr = [t for t in movies.read_trials(Path(trials)) if _usable(t, s["t"])]
    if not tr:
        raise movies.MovieError("none of its trials has volumes before its odor and with it, in the movie")
    out = np.empty((len(tr), s["z"], s["c"], s["y"], s["x"]), np.float32)
    for k, t in enumerate(tr):
        out[k] = _image(m, t, window)
        if progress:
            progress(k + 1, len(tr))
    groups = [k for k, t in enumerate(tr) if k == 0 or tr[k - 1]["odor"] != t["odor"]] + [len(tr)]
    means = np.stack([out[a:b].mean(axis=0) for a, b in zip(groups[:-1], groups[1:])])
    f = files(movie)
    _write(out, f["trials"])
    _write(means, f["odors"])
    return files(movie)


def _own_images(rec: dict, check: Callable[[Path], Path]) -> Optional[np.ndarray]:
    """al_analysis' image of each of a recording's trials, (trial, Z, C, Y, X); None if its file is not of them."""
    import tifffile

    s = rec["m"].shape
    shape = (len(rec["all"]), s["z"], s["c"], s["y"], s["x"])
    try:
        a = tifffile.imread(check(rec["movie"].parent / OWN[False][0]))
    except Exception:  # noqa: BLE001 (tifffile raises many kinds)
        return None
    # (one of a single trial or plane has no axis for it)
    return a.reshape(shape) if a.size == np.prod(shape) and a.shape[-2:] == shape[-2:] else None


def _of_movie(rec: dict, images: np.ndarray) -> bool:
    """Whether a recording's al_analysis images (`_own_images`) are of its movie as it is now: some of
    its trials' are what a formula of al_analysis, or of Sam's fork, gives from it. That is the mean, or
    the change of the largest magnitude, of 2 or 3 volumes from the odor's onset, F0 of the trial or of
    the first of its odor's 3, to which the fork adds 20 if it is below 15 anywhere. (One of another
    formula cannot be told from one of another movie: False.)"""
    m, every = rec["m"], rec["all"]
    ok = [i for i, t in enumerate(every) if _usable(t, m.shape["t"]) and _usable(every[i - i % 3], m.shape["t"])]
    read = lambda start, n: np.stack([m.volumes(start, n, c) for c in range(m.shape["c"])], axis=2).astype(np.float64)  # noqa: E731
    for i in sorted({ok[k] for k in (1 % len(ok), len(ok) // 2, max(len(ok) - 2, 0))}) if ok else []:
        t, image = every[i], np.asarray(images[i], np.float64)
        after = read(t["onset"], min(3, t["end"] + 1 - t["onset"]))
        same = False
        for of in {i, i - i % 3}:
            base = read(every[of]["start"], every[of]["onset"] - every[of]["start"]).mean(axis=0)
            for f0 in (base, base + 20) if base.min() < 15 else (base,):
                with np.errstate(divide="ignore", invalid="ignore"):
                    dff = (after - f0) / f0
                for n in (2, 3):
                    d = dff[:n]
                    for made in (d.mean(axis=0), np.take_along_axis(d, np.abs(d).argmax(axis=0)[None], 0)[0]):
                        at = np.isfinite(made) & np.isfinite(image)
                        same |= bool(at.any()) and np.mean(np.abs(made - image)[at] <= 1e-3 * (1 + np.abs(made[at]))) > 0.99
        if not same:
            return False
    return bool(ok)


def compute_fly(movie: Path, also: list[Path] = (), check: Callable[[Path], Path] = Path, progress=None) -> dict:
    """Puts together the per-trial and per-odor dF/F images of all of a fly's recordings (see the
    module's docstring), `movie` its concatenated one, into the cache (`files`), with ``about``: the
    ``source``, the time points of each (``trials`` and ``odors``: as `labels` gives them, with their
    ``panel`` and whether their recording is ``registered`` with the others), the ``windows`` of the
    recordings (volumes averaged, if computed here), those whose al_analysis image is ``older`` than
    their movie and not of it as it is now (`_of_movie`) and those ``left_out`` (why each). An odor's image is the mean of all its trials' in its panel.

    `also` is `extract.stimulus_folders`' and `check` as `roi_responses.compute` takes them;
    `progress` is told (trials done, of how many). Returns `files`'."""
    f, fly = files(movie), movie.parent
    together = set(movies._concat_recordings(fly, movie))
    recs, left_out = [], []
    for r in _recordings(movie):
        try:
            r = {**r, "m": movies.open_movie(check(r["movie"])), "all": extract.read_trials(check(r["trials"]))}
        except Exception as e:  # noqa: BLE001 (one that cannot be read, or may not be: left out, and said to be)
            left_out.append(f"{r['name']}: {getattr(e, 'detail', None) or e}")
            continue
        recs.append({**r, "registered": not together or r["name"] in together, "panel": extract.panel(r["name"])})
    size = lambda r: tuple(r["m"].shape[a] for a in "zcyx")  # noqa: E731
    want = next((size(r) for r in recs if r["registered"]), size(recs[0]) if recs else None)
    for r in [r for r in recs if size(r) != want]:
        z, _, y, x = size(r)
        left_out.append(f"{r['name']}: its movie is of {z} planes of {x} × {y}, not {want[0]} of {want[3]} × {want[2]}")
        recs.remove(r)
    own = {r["name"]: _own_images(r, check) for r in recs} if f["source"] == "al_analysis" else {}
    if any(a is None for a in own.values()):
        if _own(movie, OWN[True]) and any(a is not None for a in own.values()):
            # (al_analysis' concatenated images are there: theirs are shown, and none computed beside them)
            left_out += [f"{r['name']}: no {OWN[False][0]} of its trials, as the fly's other recordings have" for r in recs if own[r["name"]] is None]
            recs = [r for r in recs if own[r["name"]] is not None]
        else:
            own = {}
    tr = [(r, i, t) for r in recs for i, t in enumerate(r["all"]) if _usable(t, r["m"].shape["t"])]
    if not tr:
        raise movies.MovieError("; ".join(["no trial of its recordings has volumes before its odor and with it", *left_out]))

    windows = {r["name"]: extract.window(_raw(r["movie"]), extract.WINDOW, also) for r in recs}
    yaml_odors = [o for w in windows.values() for o in roi_responses._yaml_order(w.get("yaml"))]
    keys = [(r["panel"], " + ".join(t["odors"])) for r, _, t in tr]
    columns = roi_responses.order(list(dict.fromkeys(keys)), [r["panel"] for r in recs], yaml_odors)
    rank = {k: i for i, k in enumerate(columns)}
    at = sorted(range(len(tr)), key=lambda i: rank[keys[i]])  # (the trials in their new order; those of one odor as presented)

    out = np.empty((len(tr), *want), np.float32)
    for n, i in enumerate(at):
        r, k, t = tr[i]
        out[n] = own[r["name"]][k] if own else _image(r["m"], t, windows[r["name"]]["volumes"])
        if progress:
            progress(n + 1, len(tr))
    ordered = [keys[i] for i in at]
    first = [ordered.index(k) for k in columns]
    means = np.stack([out[a:b].mean(axis=0) for a, b in zip(first, [*first[1:], len(tr)])])

    def label(n: int, of: list[int]) -> dict:
        r, _, t = tr[of[0]]
        return {"start": n, "onset": n, "end": n, "odor": t["recorded"], "panel": r["panel"], "registered": all(tr[i][0]["registered"] for i in of)}

    about = {"source": "al_analysis" if own else "computed", "recordings": [r["name"] for r in recs], "left_out": left_out,
             "older": [r["name"] for r in recs if not _own(r["movie"], OWN[False][:1]) and not _of_movie(r, own[r["name"]])] if own else [],
             "windows": None if own else {n: w["volumes"] for n, w in windows.items()},
             "trials": [label(n, [i]) for n, i in enumerate(at)],
             "odors": [label(n, at[a:b]) for n, (a, b) in enumerate(zip(first, [*first[1:], len(tr)]))]}
    _write(out, f["trials"])
    _write(means, f["odors"])
    tmp = Path(f["about"]).with_suffix(".tmp")
    tmp.write_text(json.dumps(about))
    os.replace(tmp, f["about"])
    return files(movie)


def labels(trials: Path, by: str) -> list[dict]:
    """The labels of a per-trial (``by`` "trials") or per-odor ("odors") image's time points, as
    `movies.read_trials` gives a movie's trials: each its ``start``, ``onset`` and ``end`` (the time
    point it is) and ``odor``. (Not of a fly's, `compute_fly`: its ``about`` has them.)"""
    tr = movies.read_trials(Path(trials))
    if by == "odors":
        tr = [t for k, t in enumerate(tr) if k == 0 or tr[k - 1]["odor"] != t["odor"]]
    return [{"start": i, "onset": i, "end": i, "odor": t["odor"]} for i, t in enumerate(tr)]


# ------------------------------------------------------------- in the background

class _Queue:
    """Movies to compute, one at a time, in a thread of the web server: the one asked for last first."""

    def __init__(self):
        self.lock = threading.Condition()
        self.order: list[str] = []  # movie paths waiting, the next first
        self.jobs: dict[str, Callable] = {}  # movie path -> what makes its images, given `tell`
        self.state: dict[str, dict] = {}  # movie path -> {status, done, total, error}
        self.thread: Optional[threading.Thread] = None

    def want(self, jobs: dict[str, Callable], first: Optional[str] = None) -> None:
        with self.lock:
            for p, job in jobs.items():
                if p in self.order or self.state.get(p, {}).get("status") in ("running", "failed"):
                    continue
                self.order.append(p)
                self.jobs[p] = job
                self.state[p] = {"status": "queued", "done": 0, "total": None}
            if first in self.order:
                self.order.remove(first)
                self.order.insert(0, first)
            if self.order and (self.thread is None or not self.thread.is_alive()):
                self.thread = threading.Thread(target=self._run, daemon=True)
                self.thread.start()
            self.lock.notify_all()

    def _run(self) -> None:
        while True:
            with self.lock:
                if not self.order:
                    return
                p = self.order.pop(0)
                self.state[p] = {"status": "running", "done": 0, "total": None, "started": time.time()}

            def tell(done, total, p=p):
                self.state[p].update(done=done, total=total)

            try:
                if not files(Path(p))["ready"]:
                    self.jobs[p](tell)
                self.state[p] = {"status": "done"}
            except Exception as e:  # noqa: BLE001 (said to the player)
                self.state[p] = {"status": "failed", "error": str(e) if isinstance(e, (movies.MovieError, OSError)) else f"{type(e).__name__}: {e}"}


QUEUE = _Queue()


def _job(it: dict, also: list[Path], check: Callable[[Path], Path]) -> Callable:
    movie = Path(it["path"])
    if _recordings(movie):
        return lambda tell: compute_fly(movie, also, check, tell)
    return lambda tell: compute(movie, Path(it["trials"]), tell, also)


def status(items: list[dict], first: Optional[str] = None, also: list[Path] = (), check: Callable[[Path], Path] = Path) -> list[dict]:
    """Of each movie (``path``, as listed; ``trials``: its trials file), its images (`files`) and how
    they are coming: ``status`` "ready" (a fly's then with its ``about``, read), "queued", "running"
    (with ``fraction``), "failed" (with ``error``) or, of a fly's, "unasked"; those not ready and not
    under way are asked for (`first` before the others), but a fly's only as `first`: they are 0.3 GB a
    fly, and a dataset may have dozens of flies. `also` and `check` as `compute_fly` takes them."""
    out, missing = [], {}
    for it in items:
        f = files(Path(it["path"]))
        about = f.pop("about", None)
        if f["ready"]:
            of = json.loads(Path(about).read_text()) if about else None
            out.append({**it, **f, "status": "ready", "about": of, "source": of["source"] if of else f["source"]})
            continue
        st = QUEUE.state.get(it["path"])
        if st is None or st["status"] == "done":
            if about and it["path"] != first:
                out.append({**it, **f, "status": "unasked"})
                continue
            missing[it["path"]] = _job(it, also, check)
            st = {"status": "queued"}
        frac = (st["done"] / st["total"]) if st.get("total") else 0.0
        out.append({**it, **f, "status": st["status"], "fraction": frac, "error": st.get("error")})
    if missing or first:
        QUEUE.want(missing, first)
    return out
