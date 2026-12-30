// Movie player for a dataset's raw and motion-corrected movies on tensor, with the ImageJ
// ROIs drawn on them; or for a prediction of a fly's glomerulus ROIs (the AL segmentation tab),
// its images with the ROIs predicted and the fly's own. Planes are read on the server a few at a
// time (app/movies.py), and kept here while there is room, so only what is shown is ever read.
// A prediction's ROIs can be edited there (roi_edit.js): a copy of them, their outlines simplified
// and their points moved, added and deleted as ImageJ's are, saved at each change
// (predictions.save_edited); those predicted, and the fly's own, are only ever shown. Glomeruli the
// predicted ROIs miss can be looked for in the fly's movies there (nmf_check.py): what that finds is
// listed first, and merged into the edited ROIs or not (nmf_merge.js).

import { History, area, deletePoint, inside, movePoints, nearestPoint, nextNumber, outlineDist, rename, renumber, simplify, splitPoint } from './roi_edit.js';
import { showIdentity, showNoIdentity } from './identity.js';
import { changes, copyPredicted, kindOf, merge, mergedIds, mergedOf, provisional } from './nmf_merge.js';
import { Heatmap } from './heatmap.js';
import { COLORMAPS, drawColorbar, makeNorm } from './colormaps.js';

const TYPED = { uint8: Uint8Array, int8: Int8Array, uint16: Uint16Array, int16: Int16Array, uint32: Uint32Array, int32: Int32Array, float32: Float32Array };
const CACHE_BYTES = 256 * 1024 * 1024;
const CHUNK_BYTES = 4 * 1024 * 1024; // planes asked for at once
const AHEAD = 2; // chunks fetched ahead while playing
const ROI_COLOR = '#ffd400';
const SELECTED_COLOR = '#00e5ff';
// ROIs of the planes next to the one shown: the one above (its number less one) and below
const ABOVE_COLOR = '#ff5050';
const BELOW_COLOR = '#4aa3ff';
// a prediction's ROIs, by where they are from (`openPrediction`)
// (of a prediction whose ROIs were refined: those refined, and, apart, the model's own before that)
const SOURCES = { predicted: { label: 'predicted', color: '#ff4fd8' }, unrefined: { label: 'predicted, before refinement', color: '#e6e6e6' },
  manual: { label: 'manual', color: ROI_COLOR },
  edited: { label: 'predicted, as edited here', color: '#a394ff' }, nmf: { label: 'found by NMF, not merged', color: '#39b8ff' } };
// a look for glomeruli the predicted ROIs miss (nmf_check.py): what its stages are called, and how often it is asked how far it is
const NMF_STAGES = { load: 'reading the fly', register: 'registering the atlas to the fly', read: 'reading its movies', factorize: 'factorizing its planes',
  name: 'naming what it found' };
const NMF_POLL_MS = 2000;
// each trial's dF/F image of a movie, and each odor's mean (trial_dff.py): how often their making is asked after, and what they are called
const DFF_POLL_MS = 2000;
const DFF_FIRST_MS = 3000; // how long opening the player waits to hear whether a fly's are there, to open with them
const DFF_NAMES = { trials: 'dF/F, each trial', odors: 'dF/F, each odor (mean of its trials)' };
const HANDLE = 6; // the side of an edited ROI's points' handles, and how near one the pointer takes hold of it (CSS pixels)
const CLICK = 3; // how far the pointer may move between press and release for it to be a click, not a drag
const WHEEL_STEP = 40; // pixels of wheel scrolling (a trackpad's, added up) for one step of a slider
// the movies of recordings with none in the other folder, listed apart in each
const ONLY = { raw: 'Not in the motion-corrected data', mocorr: 'Not in the raw data' };
// brightness and contrast, as ImageJ's B&C window: steps of its sliders, bins of its
// histogram, and the fraction of pixels (1 / this) a histogram bin must have for Auto to
// keep it, halved at each press (more contrast) until the range found is empty
const SLIDER = 1000;
const HIST_BINS = 256;
const STRONGEST_BYTES = 32 * 1024 * 1024; // at most this much of a movie's planes is read to find its strongest (`_startContrast`)
const AUTO_THRESHOLD = 5000;
// the plot of ROIs' responses to each odor (P, Alt+P): its cells' size, and at most how much of the movie's room it takes
const PLOT_CELL = 18;
const PLOT_MAX_SHARE = 0.45;

const sleep = (ms) => new Promise((r) => { setTimeout(r, ms); });

// a '#rrggbb' colour moved toward the grey of its luminance (by k, from 0 to 1)
const desaturate = (hex, k = 0.6) => {
  const rgb = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)), l = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
  return `rgb(${rgb.map((c) => Math.round(c + (l - c) * k)).join(',')})`;
};

export class MoviePlayer {
  // el: the player's <dialog>; api, esc, fmtBytes: the app's helpers; clickDraws: whether a click outside every ROI
  // of a prediction starts drawing a new one (the user's setting)
  constructor(el, { api, esc, fmtBytes, clickDraws = () => false }) {
    Object.assign(this, { el, api, esc, fmtBytes, clickDraws });
    this.$ = (sel) => el.querySelector(sel);
    this.movie = null; // as listed by /api/datasets/<id>/movies, with its info
    this.cache = new Map(); // `${t}|${z}|${c}` -> plane (most recently used last)
    this.cacheBytes = 0;
    this.pending = new Map(); // chunk key -> promise of its planes
    this.view = { scale: 1, ox: 0, oy: 0 };
    this.showRois = true;
    this.showNames = true;
    this.roiPlanes = 'adjacent'; // the ROIs of other planes drawn: 'current' (none), 'adjacent' or 'all'
    this.glomOnly = true; // only ROIs named as glomeruli (and tentative ones, if shown)
    this.showTentative = true;
    this.showUnnamed = true; // a prediction's ROIs the model could not name (numbered), which glomOnly leaves alone
    this.roiQuery = ''; // what the ROI list is searched for
    this.selectedRoi = null;
    this.hoverHandle = -1; // the point of the edited ROI chosen that the pointer is on
    this.mode = null; // 'prediction': a prediction's ROIs (`openPrediction`), else a dataset's movies
    this.showSource = { predicted: true, manual: true };
    this.canvas = this.$('.player-canvas');
    this.canvas.tabIndex = -1; // (to give the viewer's keys back to, from the rename box)
    this.off = document.createElement('canvas');

    this.$('.player-close').addEventListener('click', () => el.close());
    el.addEventListener('close', () => this._unload());
    this.$('.player-list').addEventListener('click', (e) => {
      const d = e.target.closest('[data-dff]');
      if (d) { this._loadDff(+d.dataset.dff, d.dataset.by); return; }
      const b = e.target.closest('[data-movie]');
      if (b) this.load(this.movies[+b.dataset.movie]);
    });
    this.$('.player-play').addEventListener('click', () => this.toggle());
    this.$('.player-t').addEventListener('input', (e) => this.goTo(+e.target.value));
    this.$('.player-z').addEventListener('input', (e) => { this.z = +e.target.value; this._planeChanged(); });
    this.$('.player-max').addEventListener('change', (e) => { this.maxProj = e.target.checked; this._planeChanged(); });
    this.$('.player-c').addEventListener('change', (e) => { this.c = +e.target.value; this._planeChanged(); });
    this.$('.player-fps').addEventListener('change', (e) => { this.fps = Math.max(0.1, Math.min(200, +e.target.value || 10)); e.target.value = this.fps; });
    this.bc = { min: this.$('.player-bc-min'), max: this.$('.player-bc-max'), bright: this.$('.player-bc-bright'), contrast: this.$('.player-bc-contrast') };
    this.bc.min.addEventListener('input', (e) => { const v = this._fromSlider(+e.target.value); this._setLevels(v, Math.max(this.hi, v), 'min'); });
    this.bc.max.addEventListener('input', (e) => { const v = this._fromSlider(+e.target.value); this._setLevels(Math.min(this.lo, v), v, 'max'); });
    this.bc.bright.addEventListener('input', (e) => this._brightness(+e.target.value));
    this.bc.contrast.addEventListener('input', (e) => this._contrast(+e.target.value));
    this.$('.player-auto').addEventListener('click', () => this._autoContrast());
    this.$('.player-reset').addEventListener('click', () => this._resetContrast());
    this.showOdors = true;
    this.$('.player-odors').addEventListener('change', (e) => { this.showOdors = e.target.checked; this._paint(); });
    this.$('.player-fit').addEventListener('click', () => { this._fit(); this._paint(); });
    this.$('.player-show-rois').addEventListener('change', (e) => { this.showRois = e.target.checked; this._roiLegend(); this._paint(); });
    this.$('.player-roi-planes').addEventListener('change', (e) => { this.roiPlanes = e.target.value; this._roiLegend(); this._paint(); });
    this.$('.player-roi-glom').addEventListener('change', (e) => { this.glomOnly = e.target.checked; this._roisFiltered(); });
    this.$('.player-roi-tentative').addEventListener('change', (e) => { this.showTentative = e.target.checked; this._roisFiltered(); });
    this.$('.player-roi-unnamed').addEventListener('change', (e) => { this.showUnnamed = e.target.checked; this._roisFiltered(); });
    this.$('.player-roi-search').addEventListener('input', (e) => { this.roiQuery = e.target.value.trim().toLowerCase(); this._renderRoiList(this.roiPath); });
    this.$('.player-roi-names').addEventListener('change', (e) => { this.showNames = e.target.checked; this._paint(); });
    this.$('.player-roi-sources').addEventListener('change', (e) => {
      const s = e.target.dataset.source;
      if (!s) return;
      this.showSource[s] = e.target.checked;
      this._roisFiltered();
    });
    this.$('.player-roi-list').addEventListener('click', (e) => {
      const b = e.target.closest('[data-roi]');
      if (!b) return;
      this._selectRoi(+b.dataset.roi);
    });
    this.edit = null; // a prediction's ROIs as edited here: { id, revision, hist, name, ... } (`openPrediction`)
    this.nmf = null; // the look for glomeruli its ROIs miss: { state, found, pick (candidates ticked to merge) } (`openPrediction`)
    this.$('.player-nmf-find').addEventListener('click', () => this._nmfAsk());
    this.$('.player-nmf-merge').addEventListener('click', () => this._nmfMerge());
    this.$('.player-roi-list').addEventListener('change', (e) => {
      const c = e.target.closest('.player-nmf-pick');
      if (!c || !this.nmf) return;
      if (c.checked) this.nmf.pick.add(+c.dataset.cand); else this.nmf.pick.delete(+c.dataset.cand);
      this._renderNmf();
    });
    this.base = null; // the ROIs read for the movie shown: { predicted, manual }
    this.$('.player-simplify').addEventListener('click', () => this._simplifyAll());
    this.$('.player-simplify-tol').addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); this._simplifyAll(); } });
    this.$('.player-edit-copy').addEventListener('click', () => { if (this.edit?.hist && !this.edit.hist.current) this._commit(this._copyPredicted(null)); });
    this.$('.player-edit-discard').addEventListener('click', () => this._discard());
    this.$('.player-roi-download').addEventListener('click', () => this._downloadRois());
    this.$('.player-undo').addEventListener('click', () => this._undo());
    this.draw = null; // an ROI being drawn: { points, at (the pointer's place) } (`_startDraw`)
    this.renaming = null; // the ROI being renamed: { from, z } (`_startRename`)
    this.$('.player-add-roi').addEventListener('click', () => (this.draw ? this._cancelDraw() : this._startDraw()));
    this.$('.player-rename-roi').addEventListener('click', () => this._startRename());
    this.$('.player-delete-roi').addEventListener('click', () => this._deleteRoi());
    const box = this.$('.player-rename'), input = this.$('.player-rename-input');
    box.addEventListener('submit', (e) => { e.preventDefault(); this._finishRename(); });
    input.addEventListener('keydown', (e) => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); this._closeRename(); } });
    input.addEventListener('input', () => { this.$('.player-rename-warn').textContent = ''; });
    // (Escape stops drawing or renaming, not the viewer)
    el.addEventListener('cancel', (e) => { if (this.draw || this.renaming) e.preventDefault(); });
    this.$('.player-redo').addEventListener('click', () => this._undo(true));
    el.addEventListener('keydown', (e) => this._key(e));
    this.plot = { rows: [], seq: 0, heatmap: null };
    // this player, to the server: which movies it has held in memory, for plots (movie_memory.py), let go of once it is closed
    this.holder = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
    window.addEventListener('pagehide', () => { if (this.el.open) this._letGo(); });
    this.$('.player-roiplot-close').addEventListener('click', () => this._plotClear());
    el.addEventListener('wheel', (e) => this._wheelSlider(e), { passive: false });
    this._wireView();
    new ResizeObserver(() => {
      this._sizeCanvas();
      if (this.fitted) this._fit(); else this._clampView();
      this._paint();
    }).observe(this.$('.player-stage'));
  }

  // Opens the player on a dataset's movies of one `kind` ('raw' or 'mocorr'), showing the first.
  async open(datasetId, title, kind) {
    this._setMode(null);
    if (datasetId !== this.datasetId) this._plotClear();
    this.datasetId = datasetId;
    this.$('.player-title').textContent = `${kind === 'raw' ? 'Raw' : 'Motion-corrected'} movies of ${title}`;
    this.$('.player-list').innerHTML = '<p class="muted">Looking for movies…</p>';
    this._clearMovie('Choose a movie on the left.');
    if (!this.el.open) this.el.showModal();
    let res;
    try { res = await this.api(`/api/datasets/${datasetId}/movies`); } catch (e) {
      this.$('.player-list').innerHTML = `<p class="player-error">${this.esc(e.message)}</p>`;
      return;
    }
    this.movies = [];
    const groups = [kind].map((k) => {
      const found = res[k];
      const item = (m) => {
        this.movies.push({ ...m, kind: k });
        return `<button type="button" class="player-item${m.unmatched ? ' unmatched' : ''}" data-movie="${this.movies.length - 1}" title="${this.esc(m.path)}">
          <span>${this.esc(m.label)}</span><span class="muted">${this.fmtBytes(m.size)}${m.rois ? ' · ROIs' : ''}${m.trials ? ' · odors' : ''}</span>
          ${m.recordings ? `<span class="player-item-recs">${this.esc(this._registered(m))}</span>` : ''}</button>`;
      };
      const items = found.movies.filter((m) => !m.unmatched).map(item).join('');
      const only = found.movies.filter((m) => m.unmatched).map(item).join('');
      const none = found.error ? `no folder: ${found.error}` : 'none found';
      // the folders of flies not in the dataset in it, left out
      const left = found.skipped?.length ? `<p class="muted small">Left out: the folders of flies not in this dataset (${
        this.esc(found.skipped.map((f) => `${f.date} fly ${f.fly_num}`).join(', '))}).</p>` : '';
      return `${left}${items || only ? items : `<p class="muted small">${this.esc(none)}</p>`}`
        + (only ? `<h4 class="player-unmatched">${ONLY[k]}</h4>${only}` : '');
    });
    this.$('.player-list').innerHTML = groups.join('');
    const asked = this._dffInit();
    if (this.movies[0]) this._openFirst(asked);
    else this._clearMovie(`No ${kind === 'raw' ? 'raw' : 'motion-corrected'} movies were found for this dataset.`);
  }

  // Opens the player on a prediction of a fly's glomerulus ROIs (as from /api/predictions/<id>/view):
  // its images (the fly's average image, as the model saw it, and its motion-corrected movies), each
  // with the ROIs predicted and the fly's own, in colours of their own, only those of the plane shown.
  // The predicted ROIs can be edited (a copy of them: see "editing a prediction's ROIs" below), as
  // `name()` (who: the name set in Settings, if any), `onSaved` called after each save. `onNaming(label)`: opens
  // the naming explorer (naming.js) at a predicted ROI, from the box of what its name cost.
  openPrediction(view, title, { name, onSaved, onNaming } = {}) {
    this._setMode('prediction');
    this._plotClear();
    this.edit = { id: view.id, revision: view.revision || 0, saved: view.edited || null, hist: null, name, onSaved, onNaming, drag: null,
      editedPath: view.edited?.path || null };
    this.nmf = { state: view.nmf || null, found: null, pick: new Set(), run: null };
    if (view.nmf) this._nmfRefresh(this.edit);
    this.refined = view.refined || null; // what refining its ROIs did to each (refinement.details), if they were
    this.datasetId = null;
    this.$('.player-title').textContent = title;
    this._clearMovie('Choose an image on the left.');
    if (!this.el.open) this.el.showModal();
    this.movies = view.movies.map((m) => ({ ...m, kind: 'mocorr' }));
    this.$('.player-list').innerHTML = this.movies.length ? this.movies.map((m, i) => `<button type="button" class="player-item"
      data-movie="${i}" title="${this.esc(m.path)}"><span>${this.esc(m.label)}</span><span class="muted">${this.fmtBytes(m.size)}${
      m.rois ? ' · manual ROIs' : ''}${m.trials ? ' · odors' : ''}</span>${m.recordings
      ? `<span class="player-item-recs">${this.esc(this._registered(m))}</span>` : ''}</button>`).join('')
      : '<p class="muted small">No image of this fly was found.</p>';
    const asked = this._dffInit();
    if (this.movies[0]) this._openFirst(asked);
  }

  // a dataset's movies (null), or a prediction's ('prediction': only the ROIs of the plane shown,
  // none on a max projection; those the model could not name, numbered, under a box of their own)
  _setMode(mode) {
    this._cancelDraw();
    this._closeRename();
    this.mode = mode;
    const pred = mode === 'prediction';
    this.el.classList.toggle('player-prediction', pred);
    this.roiPlanes = pred ? 'current' : this.$('.player-roi-planes').value;
    this.glomOnly = this.showTentative = this.showUnnamed = true;
    for (const c of ['glom', 'tentative', 'unnamed']) this.$(`.player-roi-${c}`).checked = true;
    this.roiQuery = this.$('.player-roi-search').value = '';
    this.showSource = { predicted: true, unrefined: false, manual: true, edited: true, nmf: true };
    if (!pred) { this.edit = null; this.nmf = null; this.refined = null; }
    this.base = null;
    this.hoverHandle = -1;
  }

  // What the player opens with, once it has asked how the dF/F images are coming (`asked`): each odor's of all the
  // recordings of the first movie's fly, where ROIs are drawn on it; until those are made, the first movie, and they
  // take its place when they are (`_dffAsk`), if nothing was done in the player meanwhile.
  async _openFirst(asked) {
    const i = this.movies.findIndex((m) => m.recordings && (m.rois || m.predicted)), id = this.loadId, d = this.dff;
    const wanted = d?.items.some((x) => x.i === i) && (this.mode === 'prediction' || i === 0) ? i : -1;
    if (wanted >= 0) {
      await Promise.race([asked, sleep(DFF_FIRST_MS)]);
      if (d !== this.dff || id !== this.loadId || !this.el.open) return; // (closed, or another movie chosen, meanwhile)
      if (d.status.get(this.movies[i].path)?.status === 'ready') { this._loadDff(i, 'odors'); return; }
    }
    this.load(this.movies[0]);
    if (wanted >= 0) d.first = { i, id: this.loadId };
  }

  // whether the movie opened with (`_openFirst`) is still as it opened
  _untouched(first) {
    return first.id === this.loadId && (!this.movie || (this.t === 0 && this.z === 0 && !this.maxProj)) && !this.playing && this.selectedRoi == null
      && !this.draw && !this.renaming && !this.edit?.drag && !this.edit?.hist?.canUndo && !this.plot.rows.length;
  }

  // the recordings in a fly's movie of them registered together, as said in the list
  _registered(m) {
    const n = m.recordings.length;
    return n ? `${n} recording${n === 1 ? '' : 's'} registered together: ${m.recordings.join(', ')}`
      : 'its recordings registered together (which: not known)';
  }

  async load(movie) {
    this.stop();
    this._cancelDraw();
    this._closeRename();
    this._resetCache();
    const id = (this.loadId = (this.loadId || 0) + 1);
    this.el.querySelectorAll('.player-item').forEach((b) => b.classList.toggle('active', this.movies[+b.dataset.movie] === movie));
    this.el.querySelectorAll('[data-dff]').forEach((b) => b.classList.toggle('active', movie.dff?.of === +b.dataset.dff && movie.dff.by === b.dataset.by));
    if (movie.trials && !movie.dff && this.dff?.items.some(({ m }) => m.path === movie.path) && this.dff.status.get(movie.path)?.status !== 'ready') this._dffAsk(movie.path);
    this._clearMovie('Opening the movie…');
    let info;
    try { info = await this.api(`/api/movie?path=${encodeURIComponent(movie.path)}`); } catch (e) {
      if (id === this.loadId) this._clearMovie(`Could not open it: ${e.message}`, true);
      return;
    }
    if (id !== this.loadId) return;
    this.movie = { ...movie, info };
    Object.assign(this, { t: 0, z: 0, c: 0, maxProj: false, rois: [], roiPath: null, selectedRoi: null, current: null, lo: null, hi: null,
      range: null, autoThreshold: 0, trials: null, base: null, hoverHandle: -1 });
    if (this.edit) this.edit.drag = null;
    this._renderEdit();
    this.fps = info.fps ? Math.round(info.fps * 10) / 10 : 10;
    const s = this.$('.player-t'), zs = this.$('.player-z');
    s.max = info.t - 1; s.value = 0;
    // (one time point, e.g. a mean over time: nothing to play, nor a time to choose)
    this.$('.player-trow').hidden = info.t < 2;
    this.$('.player-speed').hidden = info.t < 2;
    zs.max = info.z - 1; zs.value = 0;
    this.$('.player-zrow').hidden = info.z < 2;
    this.$('.player-max').checked = false;
    this.$('.player-c').innerHTML = Array.from({ length: info.c }, (_, i) => `<option value="${i}">${i + 1}</option>`).join('');
    this.$('.player-crow').hidden = info.c < 2;
    this.$('.player-fps').value = this.fps;
    const rate = info.fps ? ` · ${+info.fps.toFixed(2)} ${info.z > 1 ? 'volumes' : 'frames'}/s` : '';
    this.$('.player-sub').textContent = `${movie.label}${movie.recordings ? ` (${this._registered(movie)})` : ''}: `
      + `${info.t} time points × ${info.z} plane${info.z > 1 ? 's' : ''}`
      + `${info.c > 1 ? ` × ${info.c} channels` : ''}, ${info.x} × ${info.y} px, ${info.dtype}${rate}`;
    this.$('.player-warnings').textContent = info.warnings.join(' ');
    this.$('.player-msg').textContent = '';
    this._sizeCanvas();
    if (movie.rois || movie.predicted) this._loadRois(movie, id);
    else this._renderRoiList(null);
    this.$('.player-odors-row').hidden = true;
    if (movie.trials) this._loadTrials(movie.trials, id);
    this._holdMovies(movie);
    const plane = await this._plane(0);
    if (id !== this.loadId || !plane) return;
    this.current = plane;
    this._fit();
    if (!(await this._startContrast(id))) return;
    this._updateLabels();
  }

  // The levels a movie opens with: as Reset gives them on its plane with the strongest signal (the highest
  // 99.5th percentile, at its first time point; of a movie with more planes than STRONGEST_BYTES of them,
  // of as many, evenly spaced), whichever plane is shown. Returns whether the movie is still the one loaded.
  async _startContrast(id) {
    const i = this.movie.info, c = this.c, per = i.x * i.y * (TYPED[i.dtype]?.BYTES_PER_ELEMENT || 2);
    const k = Math.max(1, Math.min(i.z, Math.floor(STRONGEST_BYTES / per)));
    const zs = [...new Set(Array.from({ length: k }, (_, j) => (k > 1 ? Math.round((j * (i.z - 1)) / (k - 1)) : 0)))];
    // (each plane's first time point alone: not the chunk of them a plane shown is read in)
    await Promise.all(zs.map((z) => (this.cache.has(`0|${z}|${c}`) ? null : this._fetch(0, 1, z, c).catch(() => {}))));
    if (id !== this.loadId) return false;
    let best = this.current, top = -Infinity;
    for (const z of zs) {
      const p = this.cache.get(`0|${z}|${c}`), v = p ? this._high(p) : -Infinity;
      if (v > top) { top = v; best = p; }
    }
    this._resetContrast(true, best);
    return true;
  }

  // a plane's 99.5th percentile (of at most about 65,000 of its values, evenly spaced; NaN left out)
  _high(p) {
    const step = Math.max(1, Math.floor(p.length / 65536)), v = [];
    for (let j = 0; j < p.length; j += step) if (p[j] === p[j]) v.push(p[j]);
    if (!v.length) return -Infinity;
    v.sort((a, b) => a - b);
    return v[Math.floor((v.length - 1) * 0.995)];
  }

  // the movie's trials (al_analysis' trial_frames_and_odors.json), to name the odor of each over it
  async _loadTrials(path, id) {
    let res;
    const { by: dffBy, about } = this.movie?.dff || {}, by = dffBy ? `&by=${dffBy}` : '';
    if (about) { // (a fly's dF/F images: in an order of their own, which came with them)
      this.trials = about[dffBy];
      this.$('.player-odors-row').hidden = !this.trials.length;
      this.$('.player-odors-row').title = `Of ${about.recordings.join(', ')}`;
      this.$('.player-warnings').textContent = [about.left_out.length ? `Left out: ${about.left_out.join('; ')}.` : '',
        about.older.length ? `dF/F TIFFs from before the last motion correction, which do not match this movie: ${about.older.join(', ')}.` : ''].filter(Boolean).join(' ');
      this._paint();
      return;
    }
    try { res = await this.api(`/api/movie/trials?path=${encodeURIComponent(path)}${by}`); } catch (e) {
      if (id === this.loadId) this.$('.player-msg').textContent = `Could not read its odors: ${e.message}`;
      return;
    }
    if (id !== this.loadId) return;
    this.trials = res.trials.slice().sort((a, b) => a.start - b.start);
    this.$('.player-odors-row').hidden = !this.trials.length;
    this.$('.player-odors-row').title = `From …/${path.split('/').slice(-2).join('/')}`;
    this._paint();
  }

  // the trial (and its index) time point t is in, if any
  _trialAt(t) {
    const tr = this.trials || [];
    let lo = 0, hi = tr.length - 1, found = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (tr[mid].start <= t) { found = mid; lo = mid + 1; } else hi = mid - 1;
    }
    return found >= 0 && t <= tr[found].end ? { trial: tr[found], i: found } : null;
  }

  // a movie's ROIs (its `rois`), and those predicted (`predicted`, a prediction's), each with its `source`
  async _loadRois(movie, id) {
    this.$('.player-roi-list').innerHTML = '<p class="muted small">Reading the ROIs…</p>';
    const read = async (path) => {
      if (!path) return [];
      const q = new URLSearchParams({ path, ...(this.datasetId != null ? { dataset: this.datasetId } : {}) });
      return (await this.api(`/api/movie/rois?${q}`)).rois;
    };
    // (a prediction's ROIs as edited: read once, when it is opened; then as they are here)
    const ed = this.mode === 'prediction' ? this.edit : null, first = ed && !ed.hist;
    let manual, predicted, edited, unrefined;
    try {
      [manual, predicted, edited, unrefined] = await Promise.all([read(movie.rois), read(movie.predicted), read(first && ed.saved?.path), read(movie.unrefined)]);
    } catch (e) {
      if (id === this.loadId) this.$('.player-roi-list').innerHTML = `<p class="player-error small">${this.esc(e.message)}</p>`;
      return;
    }
    if (id !== this.loadId) return;
    this.base = { predicted: predicted.map((r) => ({ ...r, source: 'predicted' })), manual: manual.map((r) => ({ ...r, source: 'manual' })),
      unrefined: unrefined.map((r) => ({ ...r, source: 'unrefined' })) };
    if (first && !ed.hist) {
      // (with what was merged into them of a look for missed glomeruli, and which of them are of it)
      const state = ed.saved && edited.length ? { simplified: ed.saved.simplified ?? null, pointsEdited: Boolean(ed.saved.points_edited),
        nmf: ed.saved.nmf || null, rois: edited.map((r, i) => ({ name: r.name, z: r.z ?? r.position ?? null, kind: r.kind, points: r.paths[0],
          nmf: ed.saved.from_nmf?.[i] ?? null, unlinked: Boolean(ed.saved.unlinked?.[i]) })).filter((r) => r.points?.length >= 3) } : null;
      ed.hist = new History(state);
      if (state) this.showSource.predicted = false; // (the edited ones are shown in their place)
    }
    this._composeRois();
    this.roiPath = movie.rois || movie.predicted;
    this._renderRoiList(this.roiPath);
    this._renderDownload();
    this._renderEdit();
    this._renderNmf();
    this._roiLegend();
    this._paint();
  }

  // whether an ROI is listed and drawn: those not named as glomeruli only if asked for (by
  // the server: tentative ones, a glomerulus with _t0, _t1…, apart; and a prediction's unnamed ones)
  _visible(r) {
    if (this.mode === 'prediction' && !this.showSource[r.source]) return false;
    if (r.kind === 'tentative') return this.showTentative;
    if (r.kind !== 'other') return true;
    return this._predicted(r) ? this.showUnnamed : !this.glomOnly;
  }

  // whether an ROI is predicted (or a copy of one, edited, or one found for them by NMF), not one drawn by hand
  _predicted(r) { return ['predicted', 'unrefined', 'edited', 'nmf'].includes(r.source); }

  // a prediction's legend: the colour of each source of ROIs, how many there are, and whether shown
  _renderSources() {
    const box = this.$('.player-roi-sources'), pred = this.mode === 'prediction';
    box.hidden = !pred;
    if (!pred) { box.innerHTML = ''; return; }
    const n = (s) => this.rois.filter((r) => r.source === s).length;
    // (the edited ones, those found by NMF and those before refinement: only once there are any)
    const what = (s, label) => (s === 'predicted' && this.refined ? 'predicted, refined' : label);
    box.innerHTML = Object.entries(SOURCES).map(([s, { label, color }]) => (['edited', 'nmf', 'unrefined'].includes(s) && !n(s) ? '' : `<label class="check"><input type="checkbox"
      data-source="${s}"${this.showSource[s] ? ' checked' : ''}><span class="swatch-roi" style="background:${color}"></span>
      ${this.esc(what(s, label))} <span class="muted">(${n(s)})</span></label>`)).join('');
  }

  _roisFiltered() {
    if (this.selectedRoi != null && !this._visible(this.rois[this.selectedRoi])) this.selectedRoi = null;
    this._renderRoiList(this.roiPath);
    this._paint();
  }

  _renderRoiList(path) {
    this._renderSources();
    // (counting only the sources of ROIs shown, so not both those predicted and their edited copies)
    const box = this.$('.player-roi-list'), pred = this.mode === 'prediction';
    const n = (f) => this.rois.filter((r) => (!pred || this.showSource[r.source]) && f(r)).length;
    const others = n((r) => r.kind === 'other' && !this._predicted(r)), tentative = n((r) => r.kind === 'tentative');
    const unnamed = n((r) => r.kind === 'other' && this._predicted(r));
    this.$('.player-roi-glom-n').textContent = path && others ? `(${others} ${this.glomOnly ? 'hidden' : 'not'})` : '';
    this.$('.player-roi-tentative-row').hidden = !(path && tentative);
    this.$('.player-roi-tentative-n').textContent = tentative ? `(${tentative}${this.showTentative ? '' : ' hidden'})` : '';
    this.$('.player-roi-unnamed-row').hidden = !(path && pred);
    this.$('.player-roi-unnamed-n').textContent = `(${unnamed}${unnamed && !this.showUnnamed ? ' hidden' : ''})`;
    this.$('.player-roi-search').hidden = !path;
    if (!path) { box.innerHTML = '<p class="muted small">No ImageJ ROIs (RoiSet.zip) next to this movie, or in a folder above it.</p>'; return; }
    // (a prediction's: those of the plane shown only, as drawn; but those found by NMF and not merged, of every
    // plane, first: each is to be looked at, and choosing one shows its plane)
    const cand = (r) => r.source === 'nmf';
    // (searched for: of every plane, each with its plane, which choosing it shows)
    const q = this.roiQuery, onPlane = (r) => this._visible(r) && (cand(r) || q || !(pred && this._roiPlane(r) != null && this._roiPlane(r) !== this.z));
    const listed = (r) => onPlane(r) && (!q || String(r.name).toLowerCase().includes(q));
    const from = path.split('/').slice(-2).join('/'), shown = this.rois.filter(listed).length, all = this.rois.filter(onPlane).length;
    const cands = this.rois.filter((r) => cand(r) && listed(r)).length;
    const found = q ? `${shown} of ${all} ROI${all === 1 ? '' : 's'} matching “${this.esc(q)}”${pred ? ', on every plane' : ''}` : '';
    const head = pred ? `${found || `${shown - cands} ROI${shown - cands === 1 ? '' : 's'} on plane ${this.z + 1}`}${!q && cands
      ? `${found ? ', or' : ' ·'} ${found ? '' : `${cands} `}found by NMF on any plane` : ''}`
      : `${found || (shown === this.rois.length ? this.rois.length : `${shown} of ${this.rois.length}`)} from …/${this.esc(from)}`;
    const tag = '<span class="tag-nmf" title="Found by NMF in the fly\'s movies (a look for glomeruli the predicted ROIs miss), not predicted by the model">NMF</span>';
    // (searched for: grouped by name, each name's by plane; else as they are)
    const order = this.rois.map((r, i) => i);
    if (q) {
      const nat = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' }), z = (i) => this._roiPlane(this.rois[i]) ?? -1;
      order.sort((a, b) => nat.compare(String(this.rois[a].name), String(this.rois[b].name)) || z(a) - z(b) || a - b);
    }
    box.innerHTML = `<p class="muted small" title="${this.esc(path)}">${head}</p>`
      + order.map((i) => {
        const r = this.rois[i];
        if (!listed(r)) return '';
        const plane = this._roiPlane(r);
        const name = this.esc(r.name);
        const tested = this._tested(r), done = this._refinedOf(r), title = [...done.map((x) => x.text), tested.text].filter(Boolean).join('\n\n');
        const row = `<button type="button" class="player-roi${i === this.selectedRoi ? ' active' : ''}" data-roi="${i}"${title ? ` title="${this.esc(title)}"` : ''}>
          <span class="swatch-roi" style="background:${this.esc(this._roiColor(r))}"></span>${name}${cand(r) || r.nmf != null ? tag : ''}${tested.tag}
          <span class="muted">${cand(r) ? `${this.esc(r.what)} · ` : ''}${plane == null ? 'all planes' : `plane ${plane + 1}`}${done.map((x) => ` · ${x.word}`).join('')}</span></button>`;
        // (one found by NMF: ticked if it is to be merged, at its first outline)
        return cand(r) ? `<div class="player-roi-cand"><input type="checkbox" class="player-nmf-pick" data-cand="${r.cand}"${
          this.nmf?.pick.has(r.cand) ? ' checked' : ''}${r.first ? '' : ' style="visibility:hidden"'} aria-label="Merge ${name}"
          title="Ticked: merged into the ROIs with the others ticked, by Merge">${row}</div>` : row;
      }).join('');
  }

  // what refining a prediction's ROIs did to a refined one on its plane (the server's refinement.details): [{ word, text }],
  // split (a part of an outline of the model's cut in two) and trimmed (its edge cut back), as far as each was
  _refinedOf(r) {
    const done = r.source === 'predicted' ? this.refined?.rois?.[r.name]?.[String(this._roiPlane(r))] : null;
    if (!done) return [];
    return [...(done.split_from != null ? [{ word: 'split', text: `Split: on this plane, a part of the model's outline ${
      /^\d+$/.test(done.split_from) ? `numbered ${done.split_from}` : `named ${done.split_from}`}, which was cut in two as it held two glomeruli tuned unlike (then the planes' outlines were joined and named again)` }] : []),
    ...(done.trimmed != null ? [{ word: 'trimmed', text: `Trimmed: its edge cut back on this plane, where it carried a neighbor's signal (${
      Math.round(done.trimmed * 100)}% of its area here kept)` }] : [])];
  }

  // an ROI's colour: in a prediction, its source's; else its own (as set in ImageJ), if it has one
  _roiColor(r) { return this.mode === 'prediction' ? SOURCES[r.source].color : r.color || ROI_COLOR; }

  // which planes' ROIs are drawn, and how, when they are not all of the plane shown
  _roiLegend() {
    const box = this.$('.player-roi-legend'), info = this.movie?.info;
    if (this.mode === 'prediction') {
      const nmf = this.rois.some((r) => r.source === 'nmf' || r.nmf != null);
      box.textContent = `${info?.z > 1 && this.showRois ? 'The ROIs of the plane shown.' : ''}${nmf && this.showRois
        ? ' Dashed: found by NMF (in the fly\'s movies), in short strokes until merged.' : ''}`;
      return;
    }
    if (!info || info.z < 2 || !this.showRois || !this.rois.some((r) => this._roiPlane(r) != null)) { box.textContent = ''; return; }
    if (this.maxProj) box.textContent = 'On the max projection: the ROIs of every plane.';
    else if (this.roiPlanes === 'adjacent') {
      const above = this.z > 0 ? `<span class="above">red: plane ${this.z} (above)</span>` : 'no plane above';
      const below = this.z < info.z - 1 ? `<span class="below">blue: plane ${this.z + 2} (below)</span>` : 'no plane below';
      box.innerHTML = `Dashed, ${above}; ${below}.`;
    } else box.textContent = this.roiPlanes === 'all' ? 'Dashed and paler: the ROIs of the other planes.' : '';
  }

  // the Z plane an ROI was drawn on: its hyperstack Z, or its stack position on a volume (as hong2p reads them)
  _roiPlane(r) {
    if (r.z != null) return r.z;
    return this.movie?.info.z > 1 && r.position != null && r.position < this.movie.info.z ? r.position : null;
  }

  _selectRoi(i) {
    this.selectedRoi = this.selectedRoi === i ? null : i;
    const plane = this.selectedRoi == null ? null : this._roiPlane(this.rois[i]);
    if (plane != null && !this.maxProj && plane !== this.z) {
      this.z = plane;
      this.$('.player-z').value = plane;
      this._planeChanged();
    } else this._paint();
    this.el.querySelectorAll('.player-roi').forEach((b) => b.classList.toggle('active', +b.dataset.roi === this.selectedRoi));
  }

  // ------------------------------------------- editing a prediction's ROIs
  // What is edited is a copy of the predicted ROIs, made when they are first simplified (or copied
  // as they are): `this.edit.hist` keeps its states to undo and redo through, each null (no copy:
  // those predicted are the ones shown) or { rois: [{ name, z, points, kind }], simplified (by
  // how many pixels, null if not), pointsEdited }. Each change is saved at once (`_save`).

  // the ROIs listed and drawn: those found by NMF and not merged (first: they are to be looked at), those
  // predicted, the fly's own, and the edited ones as they are now
  _composeRois() {
    const state = this.edit?.hist?.current, b = this.base || { predicted: [], manual: [], unrefined: [] };
    const roi = (r, more) => ({ name: r.name, z: r.z, position: null, color: null, closed: true, type: 'polygon', kind: r.kind, paths: [r.points],
      unlinked: Boolean(r.unlinked), ...more });
    const edited = (state?.rois || []).map((r, k) => roi(r, { source: 'edited', k, nmf: r.nmf ?? null }));
    const found = this.base && this.mode === 'prediction' ? provisional(this.nmf?.found, state).map((r) => roi(r, { source: 'nmf', cand: r.cand,
      what: r.what, first: r.first })) : [];
    this.rois = [...found, ...b.predicted, ...(b.unrefined || []), ...b.manual, ...edited];
    this.editedFrom = this.rois.length - edited.length; // (where the edited ones start)
  }

  // the edited ROI chosen (its handles shown, its points to drag), if it is on the plane shown: { roi, state }
  _chosenEdited() {
    const r = this.selectedRoi == null ? null : this.rois[this.selectedRoi];
    if (!r || r.source !== 'edited' || !this.showRois || !this._visible(r) || this.maxProj) return null;
    return this._roiPlane(r) == null || this._roiPlane(r) === this.z ? r : null;
  }

  // a copy of the predicted ROIs to edit, each outline simplified to within `tolerance` pixels
  // (null: as it is); a composite ROI's outlines become ROIs of their own. What the edited ROIs have
  // merged in of the look for missed glomeruli is merged into the copy again, as detailed (nmf_merge.js).
  _copyPredicted(tolerance) {
    const found = this.nmf?.found, nmf = mergedOf(found, this.edit?.hist?.current);
    const predicted = this.base.predicted.map((r) => ({ name: r.name, z: this._roiPlane(r), kind: r.kind, paths: r.paths }));
    return { rois: copyPredicted(predicted, found, nmf, tolerance), simplified: tolerance, pointsEdited: false, nmf };
  }

  _simplifyAll() {
    if (!this.edit?.hist || !this.base?.predicted.length) return;
    const box = this.$('.player-simplify-tol'), tol = Math.max(0, Math.min(20, Number.isFinite(+box.value) ? +box.value : 1));
    box.value = tol;
    const s = this.edit.hist.current;
    // (ROIs merged from a look that is no longer there cannot be made again from it: the outlines as they are, with fewer points)
    if (s?.nmf && !mergedOf(this.nmf?.found, s)) this._commit({ ...s, simplified: tol, rois: s.rois.map((r) => ({ ...r, points: simplify(r.points, tol) })) });
    else this._commit(this._copyPredicted(tol));
  }

  // edited ROI k with `points` in place of its own, as a new state
  _withPoints(k, points) {
    const s = this.edit.hist.current;
    return { ...s, pointsEdited: true, rois: s.rois.map((r, i) => (i === k ? { ...r, points } : r)) };
  }

  // Discards the edited ROIs, once that is confirmed: they are deleted on the server at once, for
  // everyone, and only this viewer's Undo (while it stays open) brings them back.
  async _discard() {
    const ed = this.edit;
    if (!ed?.hist?.current || ed.stale) return;
    const dialog = document.getElementById('roi-discard-confirm');
    const answer = await new Promise((resolve) => {
      dialog.returnValue = '';
      dialog.addEventListener('close', () => resolve(dialog.returnValue), { once: true });
      dialog.showModal();
    });
    if (answer === 'discard' && ed === this.edit && ed.hist.current && !ed.stale) {
      this._commit(null);
      this.$('.player-undo').focus(); // (the button pressed is gone: Ctrl+Z still reaches the viewer)
    }
  }

  // The ROIs the download button gives: a prediction's as edited here, if they are, else as predicted;
  // else the movie's own (the fly's, drawn by hand). { path (on the server), what }, or null if none.
  _roisToDownload() {
    const m = this.movie, ed = this.mode === 'prediction' ? this.edit : null;
    if (!m) return null;
    if (ed?.hist?.current && ed.editedPath) return { path: ed.editedPath, what: 'the ROIs as edited here' };
    if (m.predicted && !ed?.hist?.current) return { path: m.predicted, what: 'the ROIs as predicted' };
    if (m.predicted) return null; // (edited, but not saved yet)
    return m.rois ? { path: m.rois, what: this.mode === 'prediction' ? "the fly's own ROIs" : 'these ROIs' } : null;
  }

  _renderDownload() {
    const b = this.$('.player-roi-download'), d = this._roisToDownload();
    b.hidden = !d && !(this.mode === 'prediction' && this.edit?.hist?.current);
    if (d) b.title = `Download ${d.what}, for ImageJ: ${d.path.split('/').pop()}`;
  }

  // saves the ROIs' file under its own name, once the last change to them is saved
  async _downloadRois() {
    const ed = this.edit;
    if (this.mode === 'prediction' && ed?.saving) await ed.saving;
    const d = this._roisToDownload();
    if (!d) { this._renderEdit({ text: 'Nothing to download: the edited ROIs are not saved.', error: true }); return; }
    const a = document.createElement('a');
    a.href = `/api/movie/rois/download?path=${encodeURIComponent(d.path)}`;
    a.download = '';
    this.el.appendChild(a);
    a.click();
    a.remove();
  }

  _commit(state) {
    const prev = this.edit.hist.current;
    this.edit.hist.push(state);
    this._stateChanged(prev, state);
  }

  _undo(redo = false) {
    const h = this.edit?.hist;
    if (!h || this.edit.drag || this.edit.stale || this.mode !== 'prediction' || !(redo ? h.canRedo : h.canUndo)) return;
    const prev = h.current;
    this._stateChanged(prev, redo ? h.redo() : h.undo());
  }

  // the edited ROIs changed (to `next`, from `prev`): shown, listed and saved. Those predicted are
  // hidden when the copy is made, and shown again when it is discarded; the ROI chosen stays so
  // (a predicted one's copy in its place).
  _stateChanged(prev, next) {
    const was = this.selectedRoi == null ? null : this.rois[this.selectedRoi];
    if (!prev !== !next) this.showSource.predicted = !next;
    this._composeRois();
    this.selectedRoi = null;
    if (was && next && (was.source === 'edited' || (was.source === 'predicted' && !prev))) {
      const k = was.source === 'edited' ? was.k : this.base.predicted.indexOf(was);
      // (a predicted ROI and its copy are in the same place, unless one of several outlines)
      if (k >= 0 && k < next.rois.length && next.rois[k].name === was.name) this.selectedRoi = this.editedFrom + k;
    } else if (was && was.source !== 'edited' && this._visible(was)) this.selectedRoi = this.rois.indexOf(was);
    if (this.selectedRoi === -1) this.selectedRoi = null;
    this._renderRoiList(this.roiPath);
    this._renderEdit();
    this._renderNmf();
    this._roiLegend();
    this._paint();
    this._save();
    this._renderDownload();
  }

  // the editing box: only for a prediction's ROIs, what can be done now, and how many points there are
  _renderEdit(status) {
    const box = this.$('.player-edit'), ed = this.edit, on = Boolean(this.mode === 'prediction' && ed?.hist && this.base?.predicted.length);
    box.hidden = !on;
    if (!on) return;
    const s = ed.hist.current, busy = Boolean(ed.stale);
    this.$('.player-edit-copy').hidden = Boolean(s);
    this.$('.player-edit-discard').hidden = !s;
    this.$('.player-undo').disabled = busy || !ed.hist.canUndo;
    this.$('.player-redo').disabled = busy || !ed.hist.canRedo;
    for (const c of ['.player-simplify', '.player-edit-copy', '.player-edit-discard']) this.$(c).disabled = busy;
    if (status !== undefined) ed.status = status;
    const points = (rois) => rois.reduce((n, r) => n + r.paths.reduce((m, p) => m + p.length, 0), 0);
    const of = s ? `${points(this.rois.slice(this.editedFrom)).toLocaleString()} points in ${s.rois.length} ROIs (${
      points(this.base.predicted).toLocaleString()} as predicted)${s.simplified == null ? '' : `, simplified within ${s.simplified} px`}${
      s.pointsEdited ? ', points edited' : ''}${s.nmf?.merged.length ? `, ${s.nmf.merged.length} found by NMF merged in${
      s.nmf.joint ? ' (all named again)' : ''}` : ''}. ` : '';
    const el = this.$('.player-edit-status');
    el.textContent = `${of}${ed.status?.text || ''}`;
    el.classList.toggle('player-error', Boolean(ed.status?.error));
  }

  // Saves the edited ROIs as they are now (or deletes them, if there are none), one save at a time, the
  // last state winning; stops for good if they were changed elsewhere meanwhile (the server says).
  _save() {
    const ed = this.edit;
    ed.dirty = true;
    if (!ed.saving) ed.saving = this._saveLoop(ed).finally(() => { ed.saving = null; });
  }

  async _saveLoop(ed) {
    const say = (text, error = false) => { ed.status = { text, error }; if (ed === this.edit) this._renderEdit(); };
    while (ed.dirty && !ed.stale) {
      ed.dirty = false;
      const s = ed.hist.current, name = ed.name?.() || '';
      say('Saving…');
      try {
        if (s) {
          const info = await this.api(`/api/predictions/${ed.id}/edited`, { method: 'PUT', json: { base: ed.revision, name,
            simplified: s.simplified, points_edited: s.pointsEdited, nmf: s.nmf ?? null,
            rois: s.rois.map((r) => ({ name: r.name, z: r.z, points: r.points, nmf: r.nmf ?? null, unlinked: Boolean(r.unlinked) })) } });
          ed.revision = info.revision;
          ed.editedPath = info.path || ed.editedPath;
        } else {
          const q = new URLSearchParams({ base: ed.revision, name });
          ed.revision = (await this.api(`/api/predictions/${ed.id}/edited?${q}`, { method: 'DELETE' })).revision;
        }
        say(`${s ? 'Saved' : 'Edited ROIs deleted'} ${new Date().toLocaleTimeString()}.`);
        if (ed === this.edit) this._renderDownload();
        ed.onSaved?.();
      } catch (e) {
        if (e.status === 409) {
          ed.stale = true;
          const by = e.body?.edited;
          say(`Not saved: these ROIs were changed elsewhere since they were opened here${by?.by ? ` (by ${by.by})` : ''}. Close this and view them again to edit those.`, true);
        } else {
          say(`Not saved (${e.message}): the next change is saved with this one.`, true);
          return;
        }
      }
    }
  }

  // --------------------------------- glomeruli the predicted ROIs miss (NMF)
  // A look for them in the fly's movies is asked of the server (nmf_check.py: the fit worker makes it),
  // and followed while it is waiting and running (`this.nmf.state`, with how far it is). What it finds
  // (`this.nmf.found`) is listed and drawn with the ROIs, each candidate ticked (`this.nmf.pick`) or not;
  // those ticked are merged into the edited ROIs once the change, with the names it gives, is agreed to.

  // What the look's tests say of a predicted ROI's own outline on its plane (or its copy's, not from NMF), as the list
  // shows it: { title (an attribute: its numbers), tag (a mark, if it is under a threshold the look had) }
  _tested(r) {
    const f = this.nmf?.found, none = { text: '', tag: '' };
    if (!f?.rois?.length || !['predicted', 'edited'].includes(r.source) || r.nmf != null || r.unlinked) return none;
    const names = mergedOf(f, this.edit?.hist?.current)?.names, plane = this._roiPlane(r);
    // (its name is its label's: as predicted, or as named when candidates were merged)
    const m = f.rois.find((x) => x.z === plane && (r.source === 'edited' && names ? (names[x.label] ?? String(x.label)) : x.name) === r.name);
    if (!m) return none;
    const p = f.params || {}, low = [...(m.eta2 < (p.min_eta2 ?? 0.5) ? [`answers odors less reliably than the look asked of a place (${m.eta2.toFixed(2)})`] : []),
      ...(m.novelty < (p.min_novelty ?? 0.5) ? [`is mostly a mixture of the ROIs next to it (${m.novelty.toFixed(2)} of its tuning is its own)`] : [])];
    const text = `By the look's tests, this outline: odors explain ${m.eta2.toFixed(2)} of its trial responses' variance; the ROIs next to it leave ${
      m.novelty.toFixed(2)} of its tuning unexplained; ${m.area_um2.toFixed(0)} µm², holding a circle of ${m.radius_um.toFixed(1)} µm.`;
    return { text, tag: low.length ? `<span class="tag-weak" title="${this.esc(`This outline ${low.join(', and ')}: it may be no glomerulus of its own, or one that answers none of the odors. ${text}`)}">?</span>` : '' };
  }

  // asks the server how the look is (and what it found, once), then again while it is not over
  async _nmfRefresh(ed) {
    const n = this.nmf;
    if (!n || n.asking) return;
    n.asking = true;
    let res = null;
    try { res = await this.api(`/api/predictions/${ed.id}/nmf`); } catch (e) { n.error = e.message; }
    n.asking = false;
    if (ed !== this.edit || n !== this.nmf || !this.el.open) return;
    if (res) {
      const was = n.state?.status;
      n.state = res.nmf;
      n.error = null;
      if (res.found && res.found.run !== n.run) { // (a look just read: what it found, the parts of ROIs not ticked to begin with)
        n.found = res.found;
        n.run = res.found.run;
        n.pick = new Set(res.found.candidates.filter((c) => c.kind !== 'split').map((c) => c.id));
        if (this.base) { this._composeRois(); this._renderRoiList(this.roiPath); this._roiLegend(); this._paint(); }
      }
      if (was && was !== n.state?.status) ed.onSaved?.(); // (said in the tab too)
    }
    this._renderNmf();
    if (!res || ['queued', 'running'].includes(n.state?.status)) setTimeout(() => { if (ed === this.edit && n === this.nmf && this.el.open) this._nmfRefresh(ed); }, NMF_POLL_MS);
  }

  // asks for a look (again, if one was made), as whoever is named in Settings
  async _nmfAsk() {
    const ed = this.edit, n = this.nmf;
    if (!ed || !n || ed.stale) return;
    const name = ed.name?.() || '';
    if (!name) { n.error = 'Enter your first name in Settings first: a look says who asked for it.'; this._renderNmf(); return; }
    // (its settings, as the form has them: the server keeps those that are not the defaults)
    const settings = {}, box = this.$('.player-nmf-settings');
    for (const i of box.querySelectorAll('input[type=number]')) if (i.value !== '' && Number.isFinite(+i.value)) settings[i.dataset.nmf] = +i.value;
    if (!box.querySelector('[data-nmf=nmf]').checked) settings.n_free = 0;
    settings.split = box.querySelector('[data-nmf=split]').checked;
    try {
      n.state = (await this.api(`/api/predictions/${ed.id}/nmf`, { method: 'POST', json: { name, settings } })).nmf;
      n.error = null;
    } catch (e) { n.error = `Could not ask for it: ${e.message}`; }
    if (ed !== this.edit || n !== this.nmf) return;
    ed.onSaved?.();
    this._renderNmf();
    this._nmfRefresh(ed);
  }

  // the look's box: what can be asked for now, how far a look is, what one found
  _renderNmf() {
    const box = this.$('.player-nmf'), ed = this.edit, n = this.nmf;
    const on = Boolean(this.mode === 'prediction' && ed?.hist && n && this.base?.predicted.length);
    box.hidden = !on;
    if (!on) return;
    const st = n.state, status = st?.status || null, active = status === 'queued' || status === 'running';
    const found = status === 'done' ? n.found : null, merged = mergedIds(found, ed.hist.current);
    const left = found ? found.candidates.filter((c) => !merged.has(c.id)) : [], picked = left.filter((c) => n.pick.has(c.id)).length;
    const find = this.$('.player-nmf-find'), go = this.$('.player-nmf-merge'), bar = this.$('.player-nmf-bar');
    // (not again while ROIs of the last look are merged in: they are known by it)
    find.hidden = active || merged.size > 0;
    find.disabled = Boolean(ed.stale);
    find.textContent = status ? 'Look again' : 'Look for missed glomeruli';
    go.hidden = !left.length;
    go.disabled = !picked || Boolean(ed.stale);
    go.textContent = picked ? `Merge the ${picked} ticked…` : 'Merge…';
    bar.hidden = !active;
    if (status === 'running' && st.fraction != null) bar.value = st.fraction; else bar.removeAttribute('value');
    const count = (k) => (found ? found.candidates.filter((c) => c.kind === k).length : 0), by = st?.name ? `, asked for by ${st.name}` : '';
    const pr = st?.progress || {}, of = pr.total ? ` (${pr.done || 0} of ${pr.total})` : '';
    const text = n.error ? n.error
      : status === 'queued' ? `Waiting for the fit worker${by}.`
      : status === 'running' ? `${NMF_STAGES[pr.stage] || 'starting'}${of}${pr.device ? `, on the ${pr.device}` : ''}: ${Math.round((st.fraction || 0) * 100)}%${by}.`
      : status === 'done' && !found ? 'Reading what it found…'
      : status === 'done' && found.params?.n_free === 0 && !found.candidates.length ? `Nothing was factorized (as its settings said): the predicted ROIs' own outlines were put to the tests, and ${
        this.rois.filter((r) => this._tested(r).tag).length} of those listed now are marked ? (hover over one for why, and over any for its numbers).`
      : status === 'done' ? (found.candidates.length ? `Found ${found.candidates.length} in the fly's movies: ${[[count('added'), 'new'], [count('extended'), 'more of an ROI on a plane it had no outline on'],
        [count('split'), `part${count('split') === 1 ? '' : 's'} of ROIs that may hold two glomeruli (not ticked to begin with: of those found so on flies with ROIs drawn by hand, few were)`]]
        .filter(([k]) => k).map(([k, w]) => `${k} ${w}`).join(', ')}${merged.size ? `; ${merged.size} merged in` : ''}. Those not merged are listed first, dashed on the image: look at each, and tick those to merge.`
        : 'Found none: no place in the fly\'s movies that the predicted ROIs leave out passed for a glomerulus.')
      : status ? `${status === 'failed' ? 'Failed' : 'Interrupted'}${st.error ? `: ${st.error}` : ''}. Its log is the prediction's.`
      : 'Looks in the fly\'s movies for glomeruli the predicted ROIs miss (by NMF: on the GPU when no fit has it), about a minute. What it finds is listed here, to merge into the ROIs or not.';
    const out = this.$('.player-nmf-status');
    out.textContent = text;
    // (in a box of its own, closed to begin with: what it says in a word or two above it)
    this.$('.player-nmf-status-box summary').textContent = `The look: ${n.error ? 'could not be asked for'
      : status === 'running' ? `${Math.round((st.fraction || 0) * 100)}%` : status === 'done' && found ? `found ${found.candidates.length}`
        : { queued: 'waiting', failed: 'failed', interrupted: 'interrupted' }[status] || 'what it does'}`;
    out.classList.toggle('player-error', Boolean(n.error) || status === 'failed' || status === 'interrupted');
  }

  // Merges the candidates ticked into the edited ROIs (a copy of those predicted, if there is none yet), once
  // the change is agreed to in a box that says what it is: the ROIs added, which are from NMF, and the
  // names: all ROIs named again together (asked of the server: names that change are listed), or the
  // predicted ROIs' kept.
  async _nmfMerge() {
    const ed = this.edit, n = this.nmf, found = n?.found;
    if (!ed?.hist || ed.stale || !found || this.nmfMerging) return;
    const state = ed.hist.current || this._copyPredicted(null), had = mergedIds(found, state);
    const more = found.candidates.filter((c) => n.pick.has(c.id) && !had.has(c.id)).map((c) => c.id);
    if (!more.length) return;
    const chosen = [...had, ...more], dialog = document.getElementById('nmf-merge');
    const body = dialog.querySelector('.nmf-merge-body'), msg = dialog.querySelector('.nmf-merge-msg'), ok = dialog.querySelector('.nmf-merge-ok');
    let plan = null, asked = 0;
    const show = async () => {
      const joint = dialog.querySelector('[name=nmf-names]:checked').value === 'joint', id = (asked += 1);
      plan = null;
      ok.disabled = true;
      body.innerHTML = '';
      msg.classList.remove('player-error');
      msg.textContent = joint ? 'Naming the ROIs…' : '';
      let p;
      try { p = await this.api(`/api/predictions/${ed.id}/nmf/plan`, { method: 'POST', json: { chosen, joint } }); } catch (e) {
        if (id !== asked) return;
        msg.textContent = `${e.message}.${joint ? ' The predicted ROIs\' names can be kept instead (below).' : ''}`;
        msg.classList.add('player-error');
        return;
      }
      if (id !== asked) return;
      plan = { ...p, joint };
      msg.textContent = '';
      body.innerHTML = this._nmfChanges(changes(found, state, p, chosen), joint, state);
      ok.disabled = false;
    };
    dialog.querySelector('.nmf-merge-names').onchange = show;
    dialog.querySelector('[name=nmf-names][value=joint]').checked = true;
    this.nmfMerging = true;
    const answer = await new Promise((resolve) => {
      dialog.returnValue = '';
      dialog.addEventListener('close', () => resolve(dialog.returnValue), { once: true });
      dialog.showModal();
      show();
    });
    this.nmfMerging = false;
    asked += 1;
    if (answer !== 'merge' || !plan || ed !== this.edit || ed.stale) return;
    this._commit(merge(state, found, plan, chosen, plan.joint));
  }

  // what a merge changes, as the box shows it (nmf_merge.js's `changes`): the ROIs added, each marked as from NMF,
  // and the ROIs whose names change, each marked as predicted or from NMF
  _nmfChanges(c, joint, state) {
    const esc = this.esc, plural = (k, w) => `${k} ${w}${k === 1 ? '' : 's'}`;
    const nmf = '<span class="tag-nmf">NMF</span>', pred = '<span class="tag-pred">predicted</span>';
    const name = (r) => (r.named ? `<b>${esc(r.name)}</b>` : `<b>${esc(r.name)}</b> <span class="muted">(not named: numbered)</span>`);
    const planes = (r) => `plane${r.planes.length === 1 ? '' : 's'} ${r.planes.map((z) => z + 1).join(', ')}`;
    const kinds = { added: (r) => `a new ROI, ${name(r)}`, extended: (r) => `more of ${name(r)}`,
      split: (r) => `cut off ${esc(r.of)}, as ${name(r)}; what is left of ${esc(r.of)} there replaces its outline${state.pointsEdited ? ' (as edited, if it was)' : ''}` };
    const added = c.added.map((r) => `<tr><td>${nmf}</td><td>${kinds[r.kind](r)}</td><td class="muted">${planes(r)}</td></tr>`).join('');
    const renamed = c.renamed.map((r) => `<tr><td>${r.nmf ? nmf : pred}</td><td>${esc(r.from)} → <b>${esc(r.to)}</b>${
      /^\d+$/.test(r.to) ? ' <span class="muted">(no longer named: numbered)</span>' : /^\d+$/.test(r.from) ? ' <span class="muted">(was not named)</span>' : ''}</td></tr>`).join('');
    return `<h3>Added from NMF (${c.added.length})</h3><table class="nmf-merge-table"><tbody>${added}</tbody></table>
      <h3>Names that change (${c.renamed.length})</h3>${c.renamed.length ? `<table class="nmf-merge-table"><tbody>${renamed}</tbody></table>` : ''}
      <p class="muted small">${c.renamed.length ? `The other ${plural(c.kept, 'ROI')} keep${c.kept === 1 ? 's its name' : ' their names'}.` : `No ROI's name changes${
      joint ? ': named again together, they get the names they have' : ''}.`} ROIs' outlines stay as they are${state.simplified == null ? ''
      : `, those from NMF simplified within ${state.simplified} px as they are`}. Undo takes all of it back.</p>`;
  }

  // --------------------------------------- what a predicted ROI's name cost
  // Whether the edited ROIs named as `r` are still the predicted ROI's outlines, point for point, on
  // every plane it has one (what a name cost is of the ROI as a 3D object, as predicted).
  _asPredicted(r) {
    const same = (a, b) => a.length === b.length && a.every((p, i) => Math.abs(p[0] - b[i][0]) < 0.011 && Math.abs(p[1] - b[i][1]) < 0.011);
    const mine = this.rois.filter((x) => x.source === 'edited' && x.name === r.name);
    const theirs = this.base.predicted.filter((x) => x.name === r.name)
      .flatMap((x) => x.paths.filter((p) => p.length >= 3).map((p) => ({ z: this._roiPlane(x) ?? null, p })));
    return mine.length === theirs.length && mine.every((m) => theirs.some((t) => t.z === (m.z ?? null) && same(m.paths[0], t.p)));
  }

  // Opens the box of what the name of ROI i (a predicted one, or its edited copy) cost (identity.js):
  // each term's value for the glomeruli that cost least, read once per prediction opened; or why
  // not: a copy no longer as predicted (the values are of the predicted outlines), or a prediction
  // made before they were kept.
  async _showIdentity(i) {
    const r = this.rois[i], ed = this.edit, dialog = document.getElementById('roi-identity');
    if (!ed || !r || r.source === 'manual' || !this.base) return;
    const copy = r.source === 'edited';
    if (r.source === 'unrefined' && this.refined?.steps?.includes('split')) { // (named before the outlines split were named again: not kept apart)
      showNoIdentity(dialog, `ROI ${/^\d+$/.test(r.name) ? `${r.name}: not named` : `named ${r.name}`}, before refinement`, `This is one of the model's
        own ROIs, before they were refined. Refining split outlines over two glomeruli and named all the ROIs again, and what the names cost is kept of
        those refined: double-click a refined ROI (“predicted, refined”) for those values.`);
      return;
    }
    if (r.source === 'nmf' || r.nmf != null || (copy && ed.hist.current.nmf)) { // (named when what NMF found was, or was merged: not what the prediction kept)
      showNoIdentity(dialog, `ROI ${/^\d+$/.test(r.name) ? `${r.name}: not named` : `named ${r.name}`}`, r.source === 'nmf' || r.nmf != null
        ? `This ROI was found by NMF in the fly's movies, not predicted by the model. It was named as the model names a fly's ROIs (by its odor
          tuning, position, shape and the atlas), ${r.source === 'nmf' ? 'among the glomeruli the predicted ROIs left' : 'with the others, when it was merged'}; what
          that name cost is not kept.`
        : `ROIs found by NMF were merged into these, and ${ed.hist.current.nmf.joint ? 'all of them named again together' : 'named with them'}: what
          a name cost then is not kept. Tick “predicted” above the list and double-click that ROI's name on the image for the values the model named it by.`);
      return;
    }
    if (copy && r.unlinked) {
      showNoIdentity(dialog, `ROI ${r.name}`, `This ROI was drawn, renamed or numbered again here, so its name is not one the model gave: there
        is nothing kept of what a name cost for it. Tick “predicted” above the list and double-click a predicted ROI's name on the image for
        the values the model named it by.`);
      return;
    }
    const title = `${/^\d+$/.test(r.name) ? `Predicted ROI ${r.name}: not named` : `Predicted ROI named ${r.name}`}${copy ? ' (its copy to edit)' : ''}`;
    if (copy && !this._asPredicted(r)) {
      const s = ed.hist.current;
      showNoIdentity(dialog, title, `What this name cost cannot be shown for this ROI: it is a copy of the predicted ROI whose outline is no
        longer as predicted (${s.simplified ? `the copy was simplified within ${s.simplified} px${s.pointsEdited ? ', and points of it edited' : ''}`
    : 'a point of it was moved, added or deleted'}). The values were computed for the predicted outlines, on all the ROI's planes;
        computing them for the outlines as they are now needs the fly's odor responses and the atlas registered to the fly, which only
        predicting its ROIs again reads. The copy keeps the name the predicted ROI was given: tick “predicted” above the list and double-click
        that ROI's name
        on the image for the values it was named by.`);
      return;
    }
    ed.identity ??= this.api(`/api/predictions/${ed.id}/identity`);
    let terms;
    try { terms = await ed.identity; } catch (e) {
      ed.identity = null;
      if (ed === this.edit) showNoIdentity(dialog, title, `Could not read what this name cost: ${this.esc(e.message)}`);
      return;
    }
    if (ed !== this.edit || !this.el.open) return;
    const label = terms.rois ? terms.by_name[r.name] : null;
    if (!terms.rois) {
      showNoIdentity(dialog, title, `This prediction was made before what each name cost was kept with it. Predict this fly's ROIs again
        (<i>Predict its ROIs</i>, in the tab) to see it.`);
    } else if (label == null || !terms.rois[label]) showNoIdentity(dialog, title, 'This ROI is not among those the model named.');
    else showIdentity(dialog, `${title}${copy ? ', unchanged' : ''}`, terms, label, this.esc, ed.onNaming ? () => ed.onNaming(+label) : null);
  }

  // the ROI whose name, drawn on the image, the pointer is on: its index, or null (the last drawn, if names overlap: the one on top)
  _nameAt(e) {
    const r = this.canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const hit = (this.nameBoxes || []).findLast((b) => x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h);
    return hit ? hit.i : null;
  }

  // the pointer's place in the image, in pixels (as ROIs' points are)
  _imagePoint(e) {
    const r = this.canvas.getBoundingClientRect(), { scale, ox, oy } = this.view;
    return [(e.clientX - r.left - ox) / scale, (e.clientY - r.top - oy) / scale];
  }

  // the point of the edited ROI chosen that the pointer is on (within a handle of it): { roi, i }, or null
  _handleAt(e) {
    const roi = this.edit?.hist && !this.edit.stale ? this._chosenEdited() : null;
    if (!roi) return null;
    const [x, y] = this._imagePoint(e), i = nearestPoint(roi.paths[0], x, y, HANDLE / this.view.scale);
    return i < 0 ? null : { roi, i };
  }

  // the edited ROI of the plane shown that the pointer is in (the smallest, if in several): its index, or null
  _editedAt(e) {
    if (!this.edit?.hist?.current || !this.showRois || this.maxProj) return null;
    const [x, y] = this._imagePoint(e);
    let best = null, least = Infinity;
    this.rois.forEach((r, i) => {
      if (r.source !== 'edited' || !this._visible(r) || (this._roiPlane(r) != null && this._roiPlane(r) !== this.z)) return;
      if (inside(r.paths[0], x, y) && area(r.paths[0]) < least) { least = area(r.paths[0]); best = i; }
    });
    return best;
  }

  // the ROI drawn on the plane shown that a click there chooses (its index, or null): those predicted (or
  // edited, or found by NMF) before those drawn by hand, and an outline clicked on (within `HANDLE` / 2) before
  // the inside of one. So: the nearest predicted outline, else the nearest manual one, else the smallest
  // predicted ROI the pointer is in, else the smallest manual one.
  _roiAt(e) {
    if (!this.showRois || this.maxProj) return null;
    const [x, y] = this._imagePoint(e), reach = HANDLE / 2 / this.view.scale;
    const best = [[null, Infinity], [null, Infinity], [null, Infinity], [null, Infinity]]; // (predicted, manual) lines, then insides
    const keep = (k, i, v) => { if (v < best[k][1]) best[k] = [i, v]; };
    this.rois.forEach((r, i) => {
      const plane = this._roiPlane(r), manual = this._predicted(r) ? 0 : 1;
      if (!this._visible(r) || (plane != null && plane !== this.z)) return;
      for (const p of r.paths) {
        if (p.length < 3) continue;
        const d = outlineDist(p, x, y);
        if (d <= reach) keep(manual, i, d);
        if (inside(p, x, y)) keep(2 + manual, i, area(p));
      }
    });
    return best.find(([i]) => i != null)?.[0] ?? null;
  }

  // whether the pointer is in the edited ROI chosen (which a drag from there moves)
  _inChosen(e) {
    const roi = this.edit?.hist && !this.edit.stale ? this._chosenEdited() : null;
    return Boolean(roi) && inside(roi.paths[0], ...this._imagePoint(e));
  }

  // A press on a point of the edited ROI chosen, as on a point of an ImageJ polygon: with Shift it
  // becomes two, with Alt (or Ctrl: window managers take Alt-click) it is deleted, else it is
  // dragged. A press inside that ROI, not on a point, takes hold of all of it, to move it as ImageJ
  // moves a selection (`whole`). Returns whether the press was on either.
  _pressHandle(e) {
    const hit = this._handleAt(e);
    if (!hit && this._inChosen(e)) {
      const roi = this._chosenEdited();
      this.edit.drag = { roi, whole: true, from: roi.paths[0], at: this._imagePoint(e), x: e.clientX, y: e.clientY, moved: false };
      this.canvas.setPointerCapture(e.pointerId);
      return true;
    }
    if (!hit) return false;
    const { roi, i } = hit, points = roi.paths[0];
    if (e.altKey || e.ctrlKey || e.metaKey) {
      const fewer = deletePoint(points, i);
      if (fewer) this._commit(this._withPoints(roi.k, fewer));
    } else if (e.shiftKey) this._commit(this._withPoints(roi.k, splitPoint(points, i).map(([x, y]) => [+x.toFixed(2), +y.toFixed(2)])));
    else {
      this.edit.drag = { roi, i, from: points[i], x: e.clientX, y: e.clientY, moved: false };
      this.canvas.setPointerCapture(e.pointerId);
    }
    return true;
  }

  // the point held (or the whole ROI) follows the pointer (within the image), the ROI redrawn as it goes
  _dragHandle(e) {
    const d = this.edit.drag, info = this.movie.info;
    if (!d.moved && Math.hypot(e.clientX - d.x, e.clientY - d.y) < CLICK) return;
    d.moved = true;
    const [x, y] = this._imagePoint(e);
    if (d.whole) {
      d.roi.paths = [movePoints(d.from, x - d.at[0], y - d.at[1], info.x, info.y)];
      this._paint();
      return;
    }
    const points = d.roi.paths[0].slice();
    points[d.i] = [+Math.max(0, Math.min(info.x, x)).toFixed(2), +Math.max(0, Math.min(info.y, y)).toFixed(2)];
    d.roi.paths = [points];
    this._paint();
  }

  // the point let go: where it is now is a change (to undo, and saved), if it was moved at all
  _dropHandle() {
    const d = this.edit.drag;
    this.edit.drag = null;
    if (d.moved) this._commit(this._withPoints(d.roi.k, d.roi.paths[0]));
  }

  // the handles of the edited ROI chosen: a square on each of its points
  _paintHandles(ctx) {
    const roi = this.edit?.hist ? this._chosenEdited() : null;
    if (!roi) return;
    const { scale, ox, oy } = this.view, held = this.edit.drag?.roi === roi ? this.edit.drag.i : this.hoverHandle;
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
    ctx.lineWidth = 1;
    roi.paths[0].forEach(([x, y], i) => {
      ctx.fillStyle = i === held ? SELECTED_COLOR : '#fff';
      ctx.strokeStyle = '#000';
      ctx.fillRect(ox + x * scale - HANDLE / 2, oy + y * scale - HANDLE / 2, HANDLE, HANDLE);
      ctx.strokeRect(ox + x * scale - HANDLE / 2 + 0.5, oy + y * scale - HANDLE / 2 + 0.5, HANDLE - 1, HANDLE - 1);
    });
  }

  // ------------------------------------------- drawing and renaming a prediction's ROIs
  // As in ImageJ (and imagej_macros' R and N): a new ROI is drawn as a polygon on the plane shown (A, the Add ROI
  // button, or a click outside every ROI if the setting says so), numbered, then named as typed; R renames the
  // ROI chosen on every plane it is on. Both change the edited ROIs (a copy of those predicted, made if there is
  // none yet); numbered ROIs are then numbered again from 0 (`renumber`). Those drawn, renamed or numbered again
  // are marked `unlinked`: their names no longer say their labels (nmf_merge.js).

  // whether the ROIs shown can be added to and renamed now
  _canEdit() {
    return Boolean(this.mode === 'prediction' && this.movie && this.edit?.hist && !this.edit.stale && this.base?.predicted.length);
  }

  // the edited ROIs as they are, or a copy of those predicted to edit
  _editState() { return this.edit.hist.current || this._copyPredicted(null); }

  // why an ROI cannot be drawn or renamed, said where the edits' status is
  _editSay(text) { if (this.mode === 'prediction') this._renderEdit({ text, error: true }); }

  // starts drawing a new ROI (its first corner at `first`, an image point, if given)
  _startDraw(first = null) {
    if (this.mode !== 'prediction') return;
    if (!this._canEdit()) { this._editSay('ROIs can be added only to a prediction\'s, once they are read, and not while they cannot be saved.'); return; }
    if (this.maxProj) { this._editSay('An ROI is drawn on a plane: leave the max projection first (M).'); return; }
    this._closeRename();
    this.draw = { points: first ? [first] : [], at: first };
    if (this.selectedRoi != null) this._selectRoi(this.selectedRoi); // (none chosen meanwhile)
    this._drawShown(true);
  }

  _cancelDraw() {
    if (!this.draw) return;
    this.draw = null;
    this._drawShown(false);
  }

  _drawShown(on) {
    this.$('.player-draw-note').hidden = !on;
    this.$('.player-add-roi').textContent = on ? 'Stop drawing' : 'Add ROI';
    this.canvas.style.cursor = on ? 'crosshair' : '';
    this._paint();
  }

  // a click while drawing: a corner more, or (on the first corner, once there are three) the ROI closed
  _drawClick(pt) {
    const d = this.draw, first = d.points[0], last = d.points.at(-1);
    if (d.points.length >= 3 && Math.hypot(pt[0] - first[0], pt[1] - first[1]) <= HANDLE / this.view.scale) { this._finishDraw(); return; }
    if (last && Math.hypot(pt[0] - last[0], pt[1] - last[1]) < 1 / this.view.scale) return; // (a double click's second)
    d.points.push(pt);
    d.at = pt;
    this._paint();
  }

  // the ROI drawn, added to the edited ROIs on the plane shown, numbered (then the others again), chosen, and named as typed
  _finishDraw() {
    const d = this.draw;
    if (!d) return;
    this._cancelDraw();
    if (d.points.length < 3) { this._editSay('An ROI needs three corners or more: none was added.'); return; }
    if (!this._canEdit()) return;
    const info = this.movie.info, clamp = (v, hi) => +Math.max(0, Math.min(hi, v)).toFixed(2);
    const points = d.points.map(([x, y]) => [clamp(x, info.x), clamp(y, info.y)]);
    const s = this._editState(), k = s.rois.length;
    const rois = renumber([...s.rois, { name: nextNumber(s.rois), z: this.z, kind: 'other', points, nmf: null, unlinked: true }]);
    this.showSource.edited = true;
    this._commit({ ...s, rois, pointsEdited: true });
    this._chooseEdited(k);
    this._startRename();
  }

  // chooses edited ROI k (of the state now)
  _chooseEdited(k) {
    this.selectedRoi = null;
    this._selectRoi(this.editedFrom + k);
  }

  _paintDraw(ctx) {
    const d = this.draw;
    if (!d?.points.length || this.maxProj) return;
    const { scale, ox, oy } = this.view, at = (p) => [ox + p[0] * scale, oy + p[1] * scale];
    ctx.save();
    ctx.globalAlpha = 1;
    ctx.strokeStyle = SOURCES.edited.color;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([]);
    ctx.beginPath();
    d.points.forEach((p, k) => (k ? ctx.lineTo(...at(p)) : ctx.moveTo(...at(p))));
    ctx.stroke();
    if (d.at) { // (to the pointer, and from it back to the first corner: the ROI as it would close)
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(...at(d.points.at(-1)));
      ctx.lineTo(...at(d.at));
      if (d.points.length >= 2) ctx.lineTo(...at(d.points[0]));
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.lineWidth = 1;
    d.points.forEach((p, k) => {
      const [x, y] = at(p);
      ctx.fillStyle = k === 0 && d.points.length >= 3 ? SELECTED_COLOR : '#fff';
      ctx.strokeStyle = '#000';
      ctx.fillRect(x - HANDLE / 2, y - HANDLE / 2, HANDLE, HANDLE);
      ctx.strokeRect(x - HANDLE / 2 + 0.5, y - HANDLE / 2 + 0.5, HANDLE - 1, HANDLE - 1);
    });
    ctx.restore();
  }

  // Deletes the ROI chosen, on its plane only (an ROI of ImageJ's is on one), as Delete and Backspace do in ImageJ one
  // shown from its ROI Manager: not asked first, but Undo brings it back. Numbered ROIs keep their numbers.
  _deleteRoi() {
    if (this.mode !== 'prediction') return;
    const r = this.selectedRoi == null ? null : this.rois[this.selectedRoi];
    if (!r) { this._editSay('Choose an ROI to delete first (click on or in it, or on its name), then Delete.'); return; }
    if (!['edited', 'predicted'].includes(r.source)) {
      this._editSay(r.source === 'nmf' ? 'This ROI found by NMF is not merged: there is nothing to delete.'
        : `${r.source === 'manual' ? 'Manual ROIs' : 'ROIs before refinement'} are only shown: delete the predicted ROIs, or their copy edited here.`);
      return;
    }
    if (!this._canEdit()) { this._editSay('These ROIs cannot be edited now.'); return; }
    if (r.source === 'predicted' && this.edit.hist.current) { this._editSay('Choose its copy as edited here to delete it: the ROIs as predicted stay as they are.'); return; }
    this._cancelDraw();
    const s = this._editState(), plane = this._roiPlane(r);
    // (one predicted may be of several outlines, each an ROI of its own in the copy)
    const rois = s.rois.filter((x, k) => (r.source === 'edited' ? k !== r.k : x.name !== r.name || (x.z ?? null) !== plane));
    if (!rois.length) { this._editSay('The last ROI cannot be deleted. Discard… goes back to those predicted.'); return; }
    this.selectedRoi = null; // (else the next ROI of its name, on another plane, would be chosen in its place)
    this._commit({ ...s, rois, pointsEdited: true });
    this.canvas.focus({ preventScroll: true });
  }

  // opens the box to rename the ROI chosen (a predicted one, or its copy), on every plane it is on; keys go there
  _startRename() {
    if (this.mode !== 'prediction') return;
    const r = this.selectedRoi == null ? null : this.rois[this.selectedRoi];
    if (!r) { this._editSay('Choose an ROI to rename first (click on or in it, or on its name), then R.'); return; }
    if (!['edited', 'predicted'].includes(r.source)) {
      this._editSay(r.source === 'nmf' ? 'Merge this ROI found by NMF first (tick it, then Merge…), then rename it.'
        : `${r.source === 'manual' ? 'Manual ROIs' : 'ROIs before refinement'} are only shown: rename the predicted ROIs, or their copy edited here.`);
      return;
    }
    if (!this._canEdit()) { this._editSay('These ROIs cannot be edited now.'); return; }
    this._cancelDraw();
    const planes = this._editState().rois.filter((x) => x.name === r.name).length;
    this.renaming = { from: r.name, z: this._roiPlane(r) };
    this.$('.player-rename-of').textContent = `${r.name}${planes > 1 ? ` (on ${planes} planes)` : ''}`;
    this.$('.player-rename-warn').textContent = '';
    const box = this.$('.player-rename'), input = this.$('.player-rename-input');
    box.hidden = false;
    input.value = r.name;
    input.focus();
    input.select();
  }

  _closeRename() {
    if (!this.renaming) return;
    this.renaming = null;
    this.$('.player-rename').hidden = true;
    this.canvas.focus({ preventScroll: true }); // (so the viewer's keys work again)
  }

  // renames the ROI (on every plane), unless another ROI has the name; then numbers those numbered again
  async _finishRename() {
    const rn = this.renaming, warn = (t) => { this.$('.player-rename-warn').textContent = t; };
    if (!rn) return;
    const to = this.$('.player-rename-input').value.trim();
    if (!to) { warn('An ROI needs a name.'); return; }
    if (to.length > 100 || /\p{C}/u.test(to)) { warn('A name is at most 100 characters, all printable.'); return; }
    if (to === rn.from) { this._closeRename(); return; }
    if (!this._canEdit()) { warn('These ROIs cannot be edited now.'); return; }
    const taken = this._editState().rois.filter((r) => r.name === to);
    if (taken.length) {
      const planes = [...new Set(taken.map((r) => (r.z ?? 0) + 1))].sort((a, b) => a - b);
      warn(`Another ROI is named ${to} already (on plane${planes.length > 1 ? 's' : ''} ${planes.join(', ')}): not renamed.`);
      return;
    }
    let kind;
    try { kind = (await this.api('/api/movie/roi_kinds', { method: 'POST', json: { names: [to] } })).kinds[to]; } catch { kind = kindOf(null, to); }
    if (rn !== this.renaming || !this._canEdit()) return; // (closed, or the ROIs changed, meanwhile)
    const s = this._editState(), rois = rename(s.rois, rn.from, to, kind);
    if (!rois) { warn(`Another ROI is named ${to} already: not renamed.`); return; }
    this._closeRename();
    const k = s.rois.findIndex((r) => r.name === rn.from && (r.z ?? null) === (rn.z ?? null));
    this._commit({ ...s, rois });
    if (k >= 0) this._chooseEdited(k);
  }

  // --------------------------------------------------------------- planes
  _zKey() { return this.maxProj ? 'max' : this.z; }

  _resetCache() {
    this.cache.clear();
    this.cacheBytes = 0;
    this.pending.clear();
  }

  _chunk() {
    const i = this.movie.info, per = i.x * i.y * (TYPED[i.dtype]?.BYTES_PER_ELEMENT || 2) * (this.maxProj ? i.z : 1);
    return Math.max(1, Math.min(64, Math.floor(CHUNK_BYTES / per)));
  }

  // the plane at time t (of the plane / projection and channel shown), read from the server if need be
  async _plane(t, { z = this._zKey(), c = this.c } = {}) {
    const key = `${t}|${z}|${c}`;
    if (!this.cache.has(key)) {
      const n = this._chunk(), t0 = Math.floor(t / n) * n;
      await this._fetch(t0, n, z, c).catch((e) => { this.$('.player-msg').textContent = `Could not read the movie: ${e.message}`; });
      if (!this.cache.has(key)) await this._fetch(t, 1, z, c).catch(() => {});
    }
    const plane = this.cache.get(key);
    if (plane) { this.cache.delete(key); this.cache.set(key, plane); }
    return plane || null;
  }

  _fetch(t0, n, z, c) {
    const ck = `${t0}|${n}|${z}|${c}`, movie = this.movie;
    if (!this.pending.has(ck)) {
      const p = (async () => {
        const q = new URLSearchParams({ path: movie.path, t: t0, n, z, c });
        const res = await fetch(`/api/movie/planes?${q}`);
        if (!res.ok) {
          const body = await res.json().catch(() => null);
          throw new Error(body?.error || `${res.status} ${res.statusText}`);
        }
        const [k, h, w] = res.headers.get('x-shape').split(',').map(Number);
        const Ctor = TYPED[res.headers.get('x-dtype')] || Uint16Array;
        const buf = await res.arrayBuffer();
        if (movie !== this.movie) return;
        for (let i = 0; i < k; i++) this._keep(`${t0 + i}|${z}|${c}`, new Ctor(buf, i * h * w * Ctor.BYTES_PER_ELEMENT, h * w));
      })().finally(() => this.pending.delete(ck));
      this.pending.set(ck, p);
    }
    return this.pending.get(ck);
  }

  _keep(key, plane) {
    if (this.cache.has(key)) return;
    this.cache.set(key, plane);
    this.cacheBytes += plane.byteLength;
    for (const [k, p] of this.cache) {
      if (this.cacheBytes <= CACHE_BYTES) break;
      this.cache.delete(k);
      this.cacheBytes -= p.byteLength;
    }
  }

  _prefetch(t) {
    const n = this._chunk(), T = this.movie.info.t;
    for (let i = 1; i <= AHEAD; i++) {
      const t0 = (Math.floor(t / n) + i) * n % (Math.ceil(T / n) * n);
      if (t0 < T && !this.cache.has(`${t0}|${this._zKey()}|${this.c}`)) this._fetch(t0, n, this._zKey(), this.c).catch(() => {});
    }
  }

  async goTo(t) {
    if (!this.movie) return;
    this.t = Math.max(0, Math.min(this.movie.info.t - 1, t));
    this._updateLabels();
    const want = `${this.t}|${this._zKey()}|${this.c}`;
    const plane = await this._plane(this.t);
    if (plane && want === `${this.t}|${this._zKey()}|${this.c}`) { this.current = plane; this._render(); }
  }

  _planeChanged() {
    this._cancelDraw(); // (its corners are of the plane before)
    this.$('.player-z').disabled = this.maxProj;
    this._updateLabels();
    if (this.mode === 'prediction' && this.roiPath) this._renderRoiList(this.roiPath);
    this.goTo(this.t);
  }

  // -------------------------------------------------------------- playing
  toggle() { if (this.playing) this.stop(); else this.play(); }

  async play() {
    if (!this.movie || this.playing || this.movie.info.t < 2) return;
    this.playing = true;
    this.$('.player-play').textContent = '❚❚';
    this.$('.player-play').title = 'Pause (space)';
    const id = this.loadId;
    while (this.playing && id === this.loadId) {
      const started = performance.now(), next = (this.t + 1) % this.movie.info.t;
      this._prefetch(next);
      const plane = await this._plane(next);
      if (!this.playing || id !== this.loadId) break;
      if (plane) { this.t = next; this.current = plane; this._render(); this._updateLabels(); }
      const wait = 1000 / this.fps - (performance.now() - started);
      await sleep(Math.max(wait, 0));
    }
  }

  stop() {
    this.playing = false;
    this.$('.player-play').textContent = '▶';
    this.$('.player-play').title = 'Play (space)';
  }

  // ------------------------------------------------------------- drawing
  // the plane's lowest and highest values (NaN left out)
  _extent(p) {
    let mn = Infinity, mx = -Infinity;
    for (let i = 0; i < p.length; i++) {
      const v = p[i];
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    return mn <= mx ? [mn, mx] : [0, 1];
  }

  // Reset, as ImageJ's: the sliders' range and the levels, the full range of the plane shown (or of plane `p`)
  _resetContrast(render = true, p = this.current) {
    if (!p) return;
    const [mn, mx] = this._extent(p);
    this.range = { lo: mn, hi: mx > mn ? mx : mn + 1 };
    this.autoThreshold = 0;
    if (render) this._setLevels(this.range.lo, this.range.hi);
    else { this.lo = this.range.lo; this.hi = this.range.hi; }
  }

  // Auto, as ImageJ's: from the plane's histogram (256 bins over its range), black and white
  // at the first bins from each end with more than 1 / autoThreshold of its pixels (bins
  // with over a tenth of them not counting), the threshold doubling at each press
  _autoContrast() {
    const p = this.current;
    if (!p) return;
    const [mn, mx] = this._extent(p), bin = (mx - mn) / HIST_BINS, hist = new Uint32Array(HIST_BINS);
    let n = 0;
    for (let i = 0; i < p.length; i++) {
      const v = p[i];
      if (v !== v) continue; // NaN
      hist[bin > 0 ? Math.min(HIST_BINS - 1, Math.floor((v - mn) / bin)) : 0]++;
      n++;
    }
    const limit = Math.floor(n / 10);
    this.autoThreshold = this.autoThreshold < 10 ? AUTO_THRESHOLD : this.autoThreshold / 2;
    const threshold = Math.floor(n / this.autoThreshold), over = (i) => (hist[i] > limit ? 0 : hist[i]) > threshold;
    let lo = 0, hi = HIST_BINS - 1;
    while (lo < HIST_BINS - 1 && !over(lo)) lo++;
    while (hi > 0 && !over(hi)) hi--;
    if (hi < lo) { this._resetContrast(); return; }
    let black = mn + lo * bin, white = mn + hi * bin;
    if (black === white) { black = mn; white = mx > mn ? mx : mn + 1; }
    if (!this.range) this.range = { lo: mn, hi: mx > mn ? mx : mn + 1 };
    this._setLevels(black, white);
  }

  _fromSlider(v) { return this.range.lo + (this.range.hi - this.range.lo) * v / SLIDER; }

  _toSlider(x) { return Math.round(Math.max(0, Math.min(1, (x - this.range.lo) / (this.range.hi - this.range.lo))) * SLIDER); }

  // brightness and contrast, as ImageJ's sliders: moving the middle of the levels, and
  // their width (the middle slider position keeping the full range)
  _brightness(v) {
    const r = this.range, mid = r.lo + (r.hi - r.lo) * ((SLIDER - v) / SLIDER), w = this.hi - this.lo;
    this._setLevels(mid - w / 2, mid + w / 2, 'bright');
  }

  _contrast(v) {
    const r = this.range, mid = this.lo + (this.hi - this.lo) / 2, half = SLIDER / 2;
    const slope = v <= half ? v / half : half / (SLIDER - v);
    if (slope > 0) this._setLevels(mid - (r.hi - r.lo) / 2 / slope, mid + (r.hi - r.lo) / 2 / slope, 'contrast');
  }

  // black and white at lo and hi (from the slider moved, `from`, which is left where it is)
  _setLevels(lo, hi, from = null) {
    if (!this.range) return;
    this.lo = lo;
    this.hi = hi > lo ? hi : lo + (this.range.hi - this.range.lo) / SLIDER;
    const r = this.range, w = this.hi - this.lo, half = SLIDER / 2;
    const pos = {
      min: this._toSlider(this.lo), max: this._toSlider(this.hi),
      bright: Math.round(Math.max(0, Math.min(1, 1 - ((this.lo + w / 2) - r.lo) / (r.hi - r.lo))) * SLIDER),
      contrast: (() => { let c = ((r.hi - r.lo) / w) * half; if (c > half) c = SLIDER - (w / (r.hi - r.lo)) * half; return Math.round(Math.max(0, Math.min(SLIDER, c))); })(),
    };
    for (const [k, el] of Object.entries(this.bc)) if (k !== from) el.value = pos[k];
    this.$('.player-bc-min-out').textContent = this._fmtLevel(this.lo);
    this.$('.player-bc-max-out').textContent = this._fmtLevel(this.hi);
    this._render();
  }

  _fmtLevel(v) {
    const int = /int/.test(this.movie?.info.dtype || '');
    return int ? String(Math.round(v)) : String(+v.toPrecision(4));
  }

  // the histogram of the plane shown over the sliders' range, and how its values become grey levels
  _drawHist() {
    const c = this.$('.player-hist'), p = this.current, r = this.range, dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, c.clientWidth), h = Math.max(1, c.clientHeight);
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
    const ctx = c.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    this.$('.player-bc-range-lo').textContent = r ? this._fmtLevel(r.lo) : '';
    this.$('.player-bc-range-hi').textContent = r ? this._fmtLevel(r.hi) : '';
    if (!p || !r) return;
    const hist = new Uint32Array(HIST_BINS), k = HIST_BINS / (r.hi - r.lo);
    for (let i = 0; i < p.length; i++) {
      const b = Math.floor((p[i] - r.lo) * k);
      if (b >= 0 && b < HIST_BINS) hist[b]++;
      else if (p[i] === r.hi) hist[HIST_BINS - 1]++;
    }
    // scaled to the second-highest bin, so a single tall one (background) does not flatten the rest
    const sorted = Array.from(hist).sort((a, b) => b - a), top = Math.max(1, Math.min(sorted[0], (sorted[1] || sorted[0]) * 1.5));
    ctx.fillStyle = getComputedStyle(c).color;
    const bw = w / HIST_BINS;
    for (let i = 0; i < HIST_BINS; i++) {
      const bh = Math.min(h, (hist[i] / top) * h);
      if (bh > 0) ctx.fillRect(i * bw, h - bh, Math.max(bw, 1), bh);
    }
    const x = (v) => ((v - r.lo) / (r.hi - r.lo)) * w;
    ctx.strokeStyle = getComputedStyle(c).getPropertyValue('--line').trim() || '#000';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(0, h - 0.75);
    ctx.lineTo(x(this.lo), h - 0.75);
    ctx.lineTo(x(this.hi), 0.75);
    ctx.lineTo(w, 0.75);
    ctx.stroke();
  }

  // the plane, in grey levels from lo (black) to hi (white), into the offscreen canvas
  _render() {
    const p = this.current, info = this.movie?.info;
    if (!p || !info) return;
    const { x: w, y: h } = info;
    if (this.off.width !== w || this.off.height !== h || !this.img) {
      this.off.width = w;
      this.off.height = h;
      this.img = this.off.getContext('2d').createImageData(w, h);
      this.pixels = new Uint32Array(this.img.data.buffer);
    }
    const lo = this.lo, k = 255 / ((this.hi - lo) || 1), px = this.pixels;
    for (let i = 0; i < p.length; i++) {
      let v = (p[i] - lo) * k;
      v = v < 0 ? 0 : v > 255 ? 255 : v | 0;
      px[i] = 0xff000000 | (v << 16) | (v << 8) | v;
    }
    this.off.getContext('2d').putImageData(this.img, 0, 0);
    this._drawHist();
    this._paint();
  }

  _sizeCanvas() {
    const stage = this.$('.player-stage'), dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.max(1, Math.round(stage.clientWidth * dpr));
    this.canvas.height = Math.max(1, Math.round(stage.clientHeight * dpr));
  }

  // the least zoom: the image fit to the stage, filling it across or down
  _minScale() {
    const info = this.movie.info, stage = this.$('.player-stage');
    return Math.min(stage.clientWidth / info.x, stage.clientHeight / info.y) || 1;
  }

  _fit() {
    if (!this.movie?.info) return;
    this.view = { scale: this._minScale(), ox: 0, oy: 0 };
    this._clampView();
    this.fitted = true;
  }

  // the view kept from showing anything around the image: zoomed out no further than it
  // fits, centred across (or down) where it is narrower than the stage, else its edges
  // never inside the stage's
  _clampView() {
    if (!this.movie?.info) return;
    const info = this.movie.info, stage = this.$('.player-stage'), v = this.view;
    v.scale = Math.max(v.scale, this._minScale());
    const clamp = (o, size, room) => (size <= room ? (room - size) / 2 : Math.min(0, Math.max(room - size, o)));
    v.ox = clamp(v.ox, info.x * v.scale, stage.clientWidth);
    v.oy = clamp(v.oy, info.y * v.scale, stage.clientHeight);
  }

  // the plane (zoomed and moved) and the ROIs over it
  _paint() {
    const ctx = this.canvas.getContext('2d'), dpr = window.devicePixelRatio || 1, { scale, ox, oy } = this.view;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = '#111';
    ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.nameBoxes = []; // where ROIs' names are drawn, to click: `_nameAt`
    if (!this.current) return;
    ctx.imageSmoothingEnabled = false;
    ctx.setTransform(dpr * scale, 0, 0, dpr * scale, dpr * ox, dpr * oy);
    ctx.drawImage(this.off, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this._paintOdor(ctx);
    if (!this.showRois || !this.rois.length) { this._paintDraw(ctx); return; }
    ctx.font = '500 12px system-ui, sans-serif'; // (ROIs' names: a little heavier than normal, to stand out on the image)
    this.rois.forEach((r, i) => {
      const style = this._roiStyle(r, i);
      if (!style) return;
      ctx.strokeStyle = style.color;
      ctx.lineWidth = style.width;
      ctx.setLineDash(style.dash);
      ctx.globalAlpha = style.alpha;
      let cx = 0, cy = 0, n = 0;
      for (const path of r.paths) {
        ctx.beginPath();
        path.forEach(([x, y], k) => {
          const sx = ox + x * scale, sy = oy + y * scale;
          if (k) ctx.lineTo(sx, sy); else ctx.moveTo(sx, sy);
          cx += sx; cy += sy; n++;
        });
        if (r.closed) ctx.closePath();
        ctx.stroke();
      }
      if (this.showNames && n && style.named) {
        ctx.setLineDash([]);
        ctx.fillStyle = ctx.strokeStyle;
        ctx.shadowColor = '#000';
        ctx.shadowBlur = 3;
        ctx.fillText(r.name, cx / n + 4, cy / n);
        ctx.shadowBlur = 0;
        this.nameBoxes.push({ i, x: cx / n + 2, y: cy / n - 12, w: ctx.measureText(r.name).width + 4, h: 16 });
      }
    });
    ctx.globalAlpha = 1;
    ctx.setLineDash([]);
    this._paintHandles(ctx);
    this._paintDraw(ctx);
  }

  // how an ROI is drawn over the plane shown (null: not): those of the plane, or of every
  // plane, as they are; of the planes above and below (red, blue) or all others (paler),
  // dashed, as asked; the one chosen in the list as it is, wherever it is
  _roiStyle(r, i) {
    if (!this._visible(r)) return null;
    const plane = this._roiPlane(r), z = this.maxProj ? null : this.z, here = z == null || plane == null || plane === z;
    if (this.mode === 'prediction') { // (only those of the plane shown)
      if (this.maxProj || (plane != null && plane !== this.z)) return null;
      const dash = r.source === 'nmf' ? [5, 3] : r.nmf != null ? [10, 3] : []; // (found by NMF: dashed, in longer strokes once merged)
      return i === this.selectedRoi ? { color: SELECTED_COLOR, width: 2.5, dash, alpha: 1, named: true }
        : { color: this._roiColor(r), width: 1.5, dash, alpha: 1, named: true };
    }
    if (i === this.selectedRoi) return { color: SELECTED_COLOR, width: 2.5, dash: here ? [] : [4, 4], alpha: 1, named: true };
    if (here) return { color: r.color || ROI_COLOR, width: 1.5, dash: [], alpha: 1, named: true };
    if (this.roiPlanes === 'all') return { color: desaturate(r.color || ROI_COLOR), width: 1.2, dash: [4, 4], alpha: 0.6, named: false };
    if (this.roiPlanes === 'adjacent' && Math.abs(plane - z) === 1) {
      return { color: plane < z ? ABOVE_COLOR : BELOW_COLOR, width: 1.2, dash: [4, 3], alpha: 0.75, named: false };
    }
    return null;
  }

  // the odor of the trial shown, at the top left: white from its first frame with odor, grey before
  _paintOdor(ctx) {
    const at = this.showOdors && this.movie ? this._trialAt(this.t) : null;
    if (!at) return;
    const on = this.t >= at.trial.onset;
    ctx.save();
    ctx.shadowColor = '#000';
    ctx.shadowBlur = 4;
    ctx.textBaseline = 'top';
    ctx.font = '600 16px system-ui, sans-serif';
    ctx.fillStyle = on ? '#fff' : '#9a9a9a';
    ctx.fillText(at.trial.odor ?? '(odor not named)', 20, 10);
    ctx.font = '12px system-ui, sans-serif';
    const by = this.movie.dff?.by;
    const more = `${at.trial.panel ? ` · ${at.trial.panel}` : ''}${at.trial.registered === false ? ' · NOT registered with the other recordings' : ''}`;
    ctx.fillText(by ? `${by === 'odors' ? 'odor' : 'trial'} ${at.i + 1} / ${this.trials.length} · dF/F${more}` : `trial ${at.i + 1} / ${this.trials.length} · ${on ? 'odor on' : 'before odor'}`, 20, 31);
    if (on) {
      ctx.shadowBlur = 0;
      ctx.fillStyle = '#ff5a4f';
      ctx.beginPath();
      ctx.arc(10, 18, 4, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.restore();
  }

  _updateLabels() {
    const info = this.movie?.info;
    if (!info) return;
    this.$('.player-t').value = this.t;
    const secs = info.fps ? ` · ${(this.t / info.fps).toFixed(2)} s` : '';
    this.$('.player-t-out').textContent = `${this.t + 1} / ${info.t}${secs}`;
    this.$('.player-z-out').textContent = this.maxProj ? 'max projection' : `${this.z + 1} / ${info.z}`;
    this._roiLegend();
  }

  _clearMovie(msg, error = false) {
    this.movie = null;
    this.current = null;
    this.rois = [];
    this.base = null;
    this._renderEdit();
    this._renderNmf();
    this.$('.player-sub').textContent = '';
    this.$('.player-warnings').textContent = '';
    this.$('.player-msg').textContent = msg;
    this.$('.player-msg').classList.toggle('player-error', error);
    this.$('.player-roi-list').innerHTML = '';
    this._renderSources();
    this.$('.player-roi-legend').textContent = '';
    this.$('.player-roi-glom-n').textContent = '';
    this.$('.player-roi-tentative-row').hidden = true;
    this.$('.player-roi-unnamed-row').hidden = true;
    this.$('.player-roi-search').hidden = true;
    this.$('.player-roi-download').hidden = true;
    this.$('.player-pixel').textContent = '';
    this.trials = null;
    this.range = null;
    this.$('.player-odors-row').hidden = true;
    this.$('.player-bc-min-out').textContent = '';
    this.$('.player-bc-max-out').textContent = '';
    this._drawHist();
    this._paint();
  }

  _unload() {
    this._letGo();
    this.dff = null; // (no more asking after dF/F images being made)
    this.stop();
    this.loadId = (this.loadId || 0) + 1;
    this._resetCache();
    this.movie = null;
  }

  // --------------------------------------------------- zooming and moving
  _wireView() {
    const c = this.canvas;
    c.addEventListener('wheel', (e) => {
      if (!this.movie) return;
      e.preventDefault();
      const r = c.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top, v = this.view;
      const f = Math.exp(-e.deltaY * 0.0015), scale = Math.max(this._minScale(), Math.min(64, v.scale * f)), k = scale / v.scale;
      this.view = { scale, ox: mx - (mx - v.ox) * k, oy: my - (my - v.oy) * k };
      this._clampView();
      this.fitted = this.view.scale <= this._minScale();
      this._paint();
    }, { passive: false });
    // a press on a point of the edited ROI chosen edits it, and one inside it moves it (`_pressHandle`);
    // elsewhere, dragging moves the view. A click chooses the edited ROI it is in (or none), or the ROI
    // whose name it is on; a double click on a name opens what the name cost (`_showIdentity`).
    let drag = null;
    c.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || !this.movie) return;
      if (!this.draw && this._pressHandle(e)) { e.preventDefault(); return; }
      drag = { x: e.clientX, y: e.clientY, ox: this.view.ox, oy: this.view.oy, moved: false };
      c.setPointerCapture(e.pointerId);
    });
    c.addEventListener('pointermove', (e) => {
      if (this.edit?.drag) this._dragHandle(e);
      else if (drag) {
        if (Math.hypot(e.clientX - drag.x, e.clientY - drag.y) >= CLICK) drag.moved = true;
        this.view.ox = drag.ox + e.clientX - drag.x;
        this.view.oy = drag.oy + e.clientY - drag.y;
        this._clampView();
        this._paint();
      } else if (this.draw) { // (the line from the last corner follows the pointer)
        this.draw.at = this._imagePoint(e);
        c.style.cursor = 'crosshair';
        this._paint();
      } else if (this.movie) { // (over a point that can be dragged, or an edited ROI that can be chosen)
        const hit = this._handleAt(e), at = hit ? hit.i : -1;
        c.style.cursor = hit ? 'crosshair' : this._nameAt(e) != null ? 'pointer' : this._inChosen(e) ? 'move' : this._roiAt(e) != null ? 'pointer' : '';
        if (at !== this.hoverHandle) { this.hoverHandle = at; this._paint(); }
      }
      this._readout(e);
    });
    c.addEventListener('pointerup', (e) => {
      // (a press inside the ROI chosen that did not move it is a click too)
      const held = this.edit?.drag, click = Boolean(this.movie) && (held ? held.whole && !held.moved : drag && !drag.moved);
      const named = click ? this._nameAt(e) : null;
      if (held) this._dropHandle();
      if (click && this.draw) this._drawClick(this._imagePoint(e));
      else if (named != null) { // (a click on an ROI's name: the ROI chosen, if it is not)
        if (named !== this.selectedRoi) this._selectRoi(named);
      } else if (click) { // (an ROI clicked on or in: chosen, to edit if it is an edited one, and to plot with P)
        const i = this._roiAt(e), chosen = this.selectedRoi != null && this.rois[this.selectedRoi]?.source === 'edited';
        if (i == null && this.clickDraws() && this._canEdit()) this._startDraw(this._imagePoint(e)); // (as ImageJ's polygon tool)
        else if (i != null ? i !== this.selectedRoi : chosen) this._selectRoi(i ?? this.selectedRoi);
      }
      drag = null;
    });
    c.addEventListener('pointercancel', () => { drag = null; if (this.edit?.drag) this._dropHandle(); });
    c.addEventListener('pointerleave', () => { this.$('.player-pixel').textContent = ''; });
    c.addEventListener('dblclick', (e) => {
      if (this.draw) { // (its clicks added a corner, once: it is closed there; or, of fewer than three, given up)
        if (this.draw.points.length >= 3) { this._finishDraw(); return; }
        this._cancelDraw();
      }
      const named = this.movie ? this._nameAt(e) : null;
      if (named != null) { this._showIdentity(named); return; }
      if (this._handleAt(e) || this._editedAt(e) != null) return;
      this._fit();
      this._paint();
    });
  }

  // the wheel over a slider steps it: a step a notch (a trackpad's scrolling added up), up
  // or right for more; ten with Shift; the brightness and contrast sliders by a hundredth
  _wheelSlider(e) {
    if (e.target.closest?.('.player-fps')) { this._wheelFps(e); return; }
    const el = e.target.closest?.('input[type=range]');
    if (!el || el.disabled) return;
    e.preventDefault();
    const px = (e.deltaY || e.deltaX) * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1);
    if (this.wheel?.el !== el || Math.sign(this.wheel.px) !== Math.sign(px)) this.wheel = { el, px: 0 };
    this.wheel.px += px;
    if (Math.abs(this.wheel.px) < WHEEL_STEP) return;
    const dir = this.wheel.px < 0 ? 1 : -1;
    this.wheel.px = 0;
    const lo = +el.min, hi = +el.max, step = (el.closest('.player-bc') ? Math.max(1, Math.round((hi - lo) / 100)) : 1) * (e.shiftKey ? 10 : 1);
    const v = Math.max(lo, Math.min(hi, +el.value + dir * step));
    if (v === +el.value) return;
    el.value = v;
    el.dispatchEvent(new Event('input', { bubbles: true }));
  }

  // the wheel over the speed box: a frame per second faster (up) or slower a notch, ten with Shift; under 1, by tenths
  _wheelFps(e) {
    e.preventDefault();
    const px = (e.deltaY || e.deltaX) * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1);
    if (this.wheel?.el !== 'fps' || Math.sign(this.wheel.px) !== Math.sign(px)) this.wheel = { el: 'fps', px: 0 };
    this.wheel.px += px;
    if (Math.abs(this.wheel.px) < WHEEL_STEP) return;
    const dir = this.wheel.px < 0 ? 1 : -1, box = this.$('.player-fps');
    this.wheel.px = 0;
    const v = +box.value || this.fps || 10, step = (v < 1 || (v === 1 && dir < 0) ? 0.1 : 1) * (e.shiftKey ? 10 : 1);
    this.fps = Math.max(0.1, Math.min(200, Math.round((v + dir * step) * 10) / 10));
    box.value = this.fps;
  }

  // ------------------------------------------- dF/F images of each trial and odor
  // For each movie with trials, its per-trial and per-odor dF/F images (trial_dff.py): al_analysis' where it left them, as
  // new as the movie, else made on the server in the background, one at a time, the movie chosen first; listed under the
  // movie, each with a bar while it is being made, to show as a movie whose time points are the trials (or odors), named.

  // the movies to ask after, and a place under each in the list for its images
  _dffInit() {
    // (not of a recording's own movie where the fly's concatenated one, al_analysis' mocorr_concat.tif, has it: that one's are enough)
    const inConcat = new Set(this.movies.filter((m) => m.path.endsWith('/mocorr_concat.tif')).flatMap((m) => m.recordings || []));
    const items = this.movies.map((m, i) => ({ m, i })).filter(({ m }) => m.trials && !(m.recording && inConcat.has(m.recording)));
    this.dff = items.length ? { items, status: new Map(), timer: null, id: (this.dff?.id || 0) + 1 } : null;
    for (const { i } of items) {
      const b = this.$(`.player-item[data-movie="${i}"]`);
      if (b && !b.nextElementSibling?.classList.contains('player-dff')) b.insertAdjacentHTML('afterend', `<div class="player-dff" data-of="${i}"></div>`);
    }
    return this.dff ? this._dffAsk(items[0].m.path) : null;
  }

  // asks the server how each movie's images are coming (`first`: one to make before the others), and again while some are being made
  async _dffAsk(first) {
    const d = this.dff;
    if (!d) return;
    clearTimeout(d.timer);
    let res;
    try {
      res = await this.api('/api/movie/trial_dff', { method: 'POST', json: { movies: d.items.map(({ m }) => ({ path: m.path, trials: m.trials })), first, about: true } });
    } catch (e) {
      if (d === this.dff) this._dffRender(e.message);
      return;
    }
    if (d !== this.dff || !this.el.open) return;
    for (const s of res.movies) d.status.set(s.path, s);
    this._dffRender();
    if (d.first && d.status.get(this.movies[d.first.i].path)?.status === 'ready') {
      const f = d.first;
      d.first = null;
      if (this._untouched(f)) this._loadDff(f.i, 'odors');
    }
    if (res.movies.some((s) => s.status === 'queued' || s.status === 'running')) d.timer = setTimeout(() => this._dffAsk(null), DFF_POLL_MS);
  }

  _dffRender(error) {
    const d = this.dff;
    if (!d) return;
    for (const { m, i } of d.items) {
      const box = this.$(`.player-dff[data-of="${i}"]`), s = d.status.get(m.path);
      if (!box) continue;
      if (error) { box.innerHTML = `<span class="player-error">dF/F images: ${this.esc(error)}</span>`; continue; }
      if (!s) { box.innerHTML = ''; continue; }
      const active = (by) => (this.movie?.dff?.of === i && this.movie.dff.by === by ? ' active' : '');
      box.innerHTML = s.status === 'ready' ? Object.entries(DFF_NAMES).map(([by, label]) => `<button type="button" class="player-dff-item${active(by)}"
          data-dff="${i}" data-by="${by}" title="${this.esc(s[by])}">${label}</button>`).join('') + this._dffSource(s)
        : s.status === 'failed' ? `<span class="player-error" title="${this.esc(s.error || '')}">dF/F images could not be made${s.error ? `: ${this.esc(s.error)}` : ''}</span>`
        : s.status === 'unasked' ? '<span class="muted">dF/F images: made once this movie is opened</span>'
        : `<span class="muted">dF/F images: ${s.status === 'running' ? `being made, ${Math.round(100 * s.fraction)}%` : 'waiting to be made'}</span>
          <progress max="1"${s.status === 'running' ? ` value="${s.fraction}"` : ''}></progress>`;
    }
  }

  // whose dF/F images they are, and of which recordings: the fly's own analysis may make them otherwise than the site does
  _dffSource(s) {
    const own = s.source === 'al_analysis', n = s.about?.recordings.length;
    const over = [...new Set(Object.values(s.about?.windows || {}))].sort((a, b) => a - b).join(' or ');
    return `<span class="muted" title="${this.esc(own ? "From the TIFFs the fly's own analysis (al_analysis, or a fork of it) left with its movies, however it computes dF/F"
      : 'The recordings have no dF/F TIFFs as new as their movies, so these were made on the server: the mean of the volumes from the odor\'s onset that its pulse can reach (2 where the pulse is not known), F0 the mean before it in the same trial')}">${
      n ? `${n} recording${n === 1 ? '' : 's'}, diagnostics first; ` : ''}${own ? "from its own analysis' TIFFs" : `computed by the site${over ? `, over ${over} volumes` : ''}`}</span>`;
  }

  // shows a movie's per-trial or per-odor dF/F images, with the movie's ROIs, its trials naming each time point
  _loadDff(i, by) {
    const m = this.movies[i], s = this.dff?.status.get(m.path);
    if (!s || s.status !== 'ready') return;
    this.load({ ...m, path: s[by], label: `${m.label}: ${DFF_NAMES[by]}`, recordings: m.recordings, size: null, dff: { of: i, by, about: s.about } });
  }

  // the value of the pixel under the pointer
  _readout(e) {
    const info = this.movie?.info, p = this.current;
    if (!info || !p) return;
    const r = this.canvas.getBoundingClientRect(), { scale, ox, oy } = this.view;
    const x = Math.floor((e.clientX - r.left - ox) / scale), y = Math.floor((e.clientY - r.top - oy) / scale);
    this.$('.player-pixel').textContent = x >= 0 && y >= 0 && x < info.x && y < info.y ? `x ${x}, y ${y}: ${+p[y * info.x + x].toFixed(3)}` : '';
  }

  _key(e) {
    if (!this.movie || e.target.matches('input, select, textarea')) return;
    if (e.ctrlKey || e.metaKey) { // undo and redo of the edited ROIs
      const k = e.key.toLowerCase(), redo = k === 'y' || (k === 'z' && e.shiftKey);
      if (redo || k === 'z') { e.preventDefault(); this._undo(redo); }
      return;
    }
    const keys = {
      ' ': () => this.toggle(), '\\': () => this.toggle(),
      ArrowRight: () => this.goTo(this.t + (e.shiftKey ? 10 : 1)), ArrowLeft: () => this.goTo(this.t - (e.shiftKey ? 10 : 1)),
      '>': () => this.goTo(this.t + 1), '<': () => this.goTo(this.t - 1),
      ArrowUp: () => this._stepZ(1), ArrowDown: () => this._stepZ(-1),
      m: () => {
        if (this.mode === 'prediction') return;
        this.maxProj = !this.maxProj;
        this.$('.player-max').checked = this.maxProj;
        this._planeChanged();
      },
      a: () => (this.draw ? this._cancelDraw() : this._startDraw()),
      r: () => this._startRename(),
      Delete: () => { if (!e.shiftKey && !e.repeat) this._deleteRoi(); },
      Backspace: () => { if (!e.shiftKey && !e.repeat) this._deleteRoi(); },
      A: () => this._autoContrast(),
      R: () => this._resetContrast(),
      o: () => { this.showOdors = !this.showOdors; this.$('.player-odors').checked = this.showOdors; this._paint(); },
      f: () => { this._fit(); this._paint(); },
    };
    // (by the key's place: Alt+P types another character on some layouts, e.g. a Mac's π)
    if (e.code === 'KeyP' && !e.shiftKey) { e.preventDefault(); this._plotRoi(e.altKey); return; }
    if (this.draw && ['Escape', 'Enter', 'Backspace'].includes(e.key)) {
      e.preventDefault();
      if (e.key === 'Escape') this._cancelDraw();
      else if (e.key === 'Enter') this._finishDraw();
      else { this.draw.points.pop(); this._paint(); }
      return;
    }
    if (e.altKey) return;
    const f = keys[e.key];
    if (f) { e.preventDefault(); f(); }
  }

  // ------------------------------------------- ROIs' responses to each odor (P, Alt+P)
  // As Sam's ImageJ macros' P (al_analysis' plot_roi.py): the mean response to each odor of the ROI chosen, in
  // every recording of its fly (roi_responses.py), shown as a row of a matrix above the movie; P starts the
  // matrix again with it, Alt+P adds it (in place of its row, if it has one). Of any ROI: one drawn by hand
  // read from its RoiSet.zip (as al_analysis reads it), any other (predicted, edited, found by NMF) as drawn
  // here; on a movie with odors, or its fly's recordings with theirs (of a prediction's average image: the
  // fly's movies').
  async _plotRoi(add) {
    const m = this.movie, r = this.selectedRoi == null ? null : this.rois[this.selectedRoi];
    if (!m || !r) { this._plotShow('Choose an ROI first (click in it, or on its name, or in the list), then P to plot it, or Alt+P to add it to the plot.'); return; }
    const src = this._plotSource(m);
    if (!src) { this._plotShow('No movie of this fly has odors (trial_frames_and_odors.json) to plot responses to.'); return; }
    // (a manual ROI from its file, if it is the file of the movie its responses are read from)
    const k = r.source === 'manual' && src.rois && src.rois === this.roiPath ? this.base?.manual.indexOf(r) ?? -1 : -1;
    const plane = this._roiPlane(r);
    if (!add) { this.plot.rows = []; this.plot.seq += 1; }
    const seq = this.plot.seq, key = k >= 0 ? `${src.rois}|${k}` : `${r.source}|${r.name}|${plane}`;
    const row = { key, label: r.name, plane, pending: true, values: new Map(), error: null };
    const at = this.plot.rows.findIndex((x) => x.key === key);
    if (at >= 0) this.plot.rows[at] = row; else this.plot.rows.push(row);
    this._plotRender();
    let res;
    try {
      res = await this.api('/api/movie/roi_responses', { method: 'POST',
        json: { path: src.path, trials: src.trials || null, holder: this.holder,
          ...(k >= 0 ? { rois: src.rois, index: k, name: r.name } : { roi: { name: r.name, z: plane, paths: r.paths } }) } });
    } catch (e) {
      row.error = e.message;
    }
    if (seq !== this.plot.seq || !this.plot.rows.includes(row)) return; // (another plot asked for since)
    row.pending = false;
    if (res) {
      row.res = res;
      res.columns.forEach((c, i) => row.values.set(`${c.panel}|${c.odor}`, res.values[i]));
    }
    this._plotRender();
  }

  // the movie whose recordings a plot of ROIs shown on `movie` reads: itself (or the movie its dF/F images are
  // of), if it has odors or is its fly's recordings registered together; else (a prediction's average image)
  // the first of the fly's movies that is, those registered together first. Null if none is.
  _plotSource(movie) {
    const src = movie.dff ? this.movies[movie.dff.of] : movie, ok = (x) => x && (x.trials || x.recordings);
    if (ok(src)) return src;
    return this.mode === 'prediction' ? this.movies.find((x) => x.recordings) || this.movies.find(ok) || null : null;
  }

  // the movies a plot of this movie's ROIs reads, held in the server's memory meanwhile, if one of its slots is free
  _holdMovies(movie) {
    const src = this._plotSource(movie);
    if (!src || !(src.rois || movie.predicted)) return;
    this.api('/api/movie/memory', { method: 'POST', json: { holder: this.holder, path: src.path, trials: src.trials || null } }).catch(() => {});
  }

  // (as a beacon: it is sent as the page goes too)
  _letGo() {
    try { navigator.sendBeacon('/api/movie/memory/release', new Blob([JSON.stringify({ holder: this.holder })], { type: 'application/json' })); } catch { /* none */ }
  }

  _plotClear() {
    this.plot.rows = [];
    this.plot.seq += 1;
    this._plotRender();
  }

  // the plot's place, with only a note in it
  _plotShow(note) {
    const box = this.$('.player-roiplot');
    box.hidden = false;
    this.$('.player-roiplot-title').innerHTML = note;
    if (!this.plot.rows.length) { this.$('.player-roiplot-map').hidden = true; this.$('.player-roiplot-bar').hidden = true; }
  }

  _plotRender() {
    const box = this.$('.player-roiplot'), rows = this.plot.rows;
    box.hidden = !rows.length;
    if (!rows.length) { this.plot.heatmap?.destroy(); this.plot.heatmap = null; return; }
    // the odors: of the first ROI plotted, in their order, then any others' after them
    const cols = new Map();
    for (const r of rows) r.res?.columns.forEach((c) => {
      const key = `${c.panel}|${c.odor}`;
      if (!cols.has(key)) cols.set(key, { key, label: c.label, detail: `${c.odor} · ${c.panel} · mean of ${c.trials} trial${c.trials === 1 ? '' : 's'}` });
    });
    const colList = [...cols.values()], flies = new Set(rows.filter((r) => r.res).map((r) => r.res.fly));
    const values = new Float32Array(rows.length * colList.length).fill(NaN);
    rows.forEach((r, i) => colList.forEach((c, j) => { const v = r.values.get(c.key); if (v != null) values[i * colList.length + j] = v; }));
    // (an ROI's plane said where another row is of the same name: Sam draws a glomerulus on each of its planes)
    const named = (r) => (r.plane != null && rows.some((x) => x !== r && x.label === r.label) ? `${r.label} (plane ${r.plane + 1})` : r.label);
    const model = { cols: colList, values, rows: rows.map((r) => ({ key: r.key, label: `${named(r)}${r.pending ? ' …' : r.error ? ' (failed)' : ''}`,
      detail: r.error || (r.res ? `${flies.size > 1 ? `${r.res.fly.split('/').slice(-2).join('/')} · ` : ''}${r.res.recordings.length} recordings` : 'computing…') })) };
    const map = this.$('.player-roiplot-map'), bar = this.$('.player-roiplot-bar');
    map.hidden = false;
    bar.hidden = !colList.length;
    const pending = rows.filter((r) => r.pending).length, failed = rows.filter((r) => r.error);
    const done = rows.find((r) => r.res)?.res;
    const windows = done ? [...new Set(done.recordings.map((x) => x.window))].join(' or ') : null;
    const warn = [...new Set(rows.flatMap((r) => r.res?.warnings || []))];
    this.$('.player-roiplot-title').innerHTML = [
      done ? `Mean response to each odor (dF/F, the largest of ${windows} volumes from the odor's onset)` : '',
      pending ? `<span class="muted">computing ${pending} ROI${pending === 1 ? '' : 's'}…</span>` : '',
      ...failed.map((r) => `<span class="player-error">${this.esc(r.label)}: ${this.esc(r.error)}</span>`),
      warn.length ? `<span class="player-roiplot-warn">${warn.length} recording${warn.length === 1 ? '' : 's'} left out</span>` : '',
    ].filter(Boolean).join(' · ');
    this.$('.player-roiplot-title').title = [...(done ? done.recordings.map((x) => `${x.name}: ${x.how}`) : []), ...warn].join('\n');
    if (!colList.length) { map.hidden = true; return; }
    if (!this.plot.heatmap) this.plot.heatmap = new Heatmap(this.$('.player-roiplot-hm'), { cellW: PLOT_CELL, cellH: PLOT_CELL });
    let lo = 0, hi = 0;
    for (const v of values) if (Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    const lut = COLORMAPS['oklab-div'].lut, norm = makeNorm('twoslope', lo, hi);
    const hm = this.plot.heatmap;
    hm.setModel(model, { lut, norm });
    // (as high as its rows, a scrollbar's room more, up to a share of the movie's room)
    const room = this.$('.player-main').clientHeight * PLOT_MAX_SHARE;
    map.style.height = `${Math.round(Math.min(room, hm.headerH + rows.length * PLOT_CELL + 14))}px`;
    drawColorbar(bar, lut, norm);
  }

  _stepZ(d) {
    const info = this.movie.info;
    if (info.z < 2 || this.maxProj) return;
    this.z = Math.max(0, Math.min(info.z - 1, this.z + d));
    this.$('.player-z').value = this.z;
    this._planeChanged();
  }
}
