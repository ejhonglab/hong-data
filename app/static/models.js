// The Models tab (model_data.py): the models chosen as baselines in the Admin tab first, in a table
// of their own (quick to load: only their experiments' folders are read), then the collections of models
// (app/model_collections.json), each in a table as the baselines' (as quick), then every model of the
// folders of model data added there, by its parameters, in a table sorted by any of them, whose
// rows and columns are drawn as they come into view (hundreds of models by hundreds of
// parameters, the archive's, would be a million cells); and a model run opened below them, its KCs' spike counts
// to odors in a viewer (KCs that never spike left out, unless chosen), to compare with datasets
// in the Compare tab. A collection's model's Matrices button shows its odor–odor matrices under Yang's APL16 KC data's
// (apl_matrices.js).

import { apl16Twin, matrixRun, showMatrices } from './apl_matrices.js';

const KEY = 'olfdb.models'; // {hideSameAll, hideSameBase, hideSameColl, allKeys, sort: {col, dir}}: kept in this browser
const EXP = ':experiment'; // the column of a model's experiment (its folder), before its parameters
const ROW_H = 29; // a row's height (px) until it has been drawn, with its runs on one line
const OVERSCAN = 20; // rows drawn above and below those in view
const COL_OVERSCAN = 8; // columns drawn left and right of those in view
// the starts of the ids of runs not on tensor: a baseline's imported copy, a baseline run on datasets, a collection's
// model (its copy, or on tensor) (model_data.py's)
const BASELINE_RUN = 'olfdb:baselines/';
const JOB_RUN = 'olfdb:runs/';
const COLLECTION_RUN = 'olfdb:collections/';
const MAX_CH = 26; // a column's width at most (characters): longer values are cut short (all of them on hover)
// the baselines' table (and the collections'): what is not shown of their params.csv (what made the files, their names, the duplicates of
// base_kwargs_json's kwargs, what was counted of the model's responses or size, not of what it does, and thr_factor,
// fixed_thr over the base's)
const BASE_HIDDEN = new Set(['generated', 'source_table', 'tag', 'variant', 'base_kwargs_json', 'rate_on', 'rate_off', 'n_kcs', 'n_glomeruli',
  'thr_factor']);
// and the parameters set by tuning (fit_mb_model's: the threshold to twice the target response rate, then the APL
// weights, which move together, to the target; or fitted, as E10_joint_fit's fits are), shown together under "Tuned",
// never filled in from fit_mb_model's defaults (kc_kc_inh, which only such fits fit, is with what each model is)
const TUNED = ['fixed_thr', 'wAPLKC_scale', 'wKCAPL_scale', 'wAPLPN_scale', 'wPNAPL_scale', 'wAPLKC', 'wKCAPL', 'wAPLPN', 'wPNAPL'];
// parameters the same as another, shown in its column (where it has no value of its own), and in their own only
// where they differ from it: fixed_thr_mean (the mean of per-KC thresholds) and fixed_thr; with connectome APL
// weights, a weight passed to fit_mb_model and its scale; wKCKC_scale and kc_kc_inh
const SAME_AS = { fixed_thr_mean: 'fixed_thr', wAPLKC: 'wAPLKC_scale', wKCAPL: 'wKCAPL_scale', wAPLPN: 'wAPLPN_scale', wPNAPL: 'wPNAPL_scale',
  wKCKC_scale: 'kc_kc_inh' };
const SAME_IF_CONNECTOME = new Set(['wAPLKC', 'wKCAPL', 'wAPLPN', 'wPNAPL']);
// fit_mb_model kwargs with no effect on some models (given which other kwargs): shown as such (a dash) there, whatever
// their value, by why not
const NO_EFFECT = {
  shuffle_seed: (v) => (v('shuffle_connectome') == null ? 'only with shuffle_connectome (the connectome shuffled)' : null),
  seed: (v) => (v('pn2kc_connections') === 'hemibrain' ? 'only with a random wiring (pn2kc_connections not hemibrain)' : null),
  n_claws: (v) => (v('pn2kc_connections') === 'hemibrain' ? 'only with a random wiring (pn2kc_connections not hemibrain)' : null),
  kc_kc_tau: (v) => (!v('kc_kc_inh') ? 'only with KC-KC inhibition (kc_kc_inh)' : null),
};
// fit_mb_model defaults of None shown as what they mean (kc_kc_inh None: no KC-KC inhibition, as 0)
const NONE_IS = { kc_kc_inh: 0 };
// and how they were fitted (what the fit aimed at, started from, and its bounds and method), not the model itself
const FIT_SETTINGS = ['target_rate', 'part', 'base_params', 'init_from', 'init_params', 'init_thr', 'kckc0', 'thr0_factor', 'aplpn_max',
  'aplpn_fixed', 'aplkc_min', 'loss_variant', 'method', 'maxfev'];

// a cell's value as shown: numbers to 6 significant digits (all of them on hover)
function fmtValue(v) {
  if (v == null) return '';
  if (typeof v === 'boolean') return v ? 'true' : 'false';
  if (typeof v === 'number') return String(Number(v.toPrecision(6)));
  return String(v);
}

// two cells' values in order: missing last, then numbers, booleans and text
function cmpValues(a, b) {
  if (a == null || b == null) return a == null && b == null ? 0 : a == null ? 1 : -1;
  const rank = (v) => (typeof v === 'number' ? 0 : typeof v === 'boolean' ? 1 : 2);
  if (rank(a) !== rank(b)) return rank(a) - rank(b);
  if (typeof a === 'string') return a.localeCompare(b, undefined, { numeric: true });
  return a < b ? -1 : a > b ? 1 : 0;
}

// the characters a value takes as shown, about
const valueChars = (v) => (typeof v === 'number' ? 9 : typeof v === 'boolean' ? 5 : String(v).length);

// what a model's runs' buttons say (`runs` as listed): each its condition alone when all of them are in one folder under
// its experiment's (read/on: on), else its label as it is (the folders telling them apart); of no condition, 'spike counts'
export function runLabels(runs) {
  const dir = (r) => (r.label || '').slice(0, (r.label || '').lastIndexOf('/') + 1);
  const one = runs.every((r) => dir(r) === dir(runs[0]));
  return runs.map((r) => (one ? (r.label || '').slice(dir(r).length) : r.label) || 'spike counts');
}

// a listing's experiments' params.csv columns, for looking them up (once per listing)
function prep(d) {
  if (d.paramCols) return;
  d.paramCols = new Set();
  for (const e of Object.values(d.experiments)) {
    e.paramSet = new Set(e.params);
    e.params.forEach((c) => d.paramCols.add(c));
  }
}

export class ModelsPage {
  // helpers: { $, esc, api, msgBox, fmtWhen, LS, decodeValues, fitViewer, MatrixViewer (class),
  // download(url, status, {json}), wireMenu(menu, onPick), onCompare(model: {id, title, filter, nSpikes, run}) }
  constructor(h) {
    this.h = h;
    this.data = null; // as from /api/models
    this.base = null; // as from /api/models/baselines
    this.coll = null; // as from /api/models/collections
    this.jobs = null; // the models of baseline runs on datasets, done (model_runs.js: /api/models/runs' view), listed as base's
    this.loadedAt = 0;
    this._loading = null; // the load under way
    this.runs = new Map(); // run id -> as from /api/models/run
    this.shown = new Map(); // `${run id}|${filter}` -> the matrix shown (kept, for its edits to stay)
    this.current = null; // the run shown: {id, model, run, label}
    this.openId = null; // the run opened (its row marked in the tables), shown once loaded
    this._seq = 0;
    this.summaryOf = null; // the baseline (id) whose summary is shown below their table
    this.collSummaryOf = null; // the collection's model (`${its key}|${its index in its models}`) whose summary is shown below its table
    this.viewer = null;
    // (hideSame* ticked unless unticked: an older hideSame, unticked by default then, is not taken)
    const kept = h.LS.get(KEY, {});
    delete kept.hideSame;
    this.o = { hideSameAll: true, hideSameBase: true, hideSameColl: true, allKeys: false, sort: { col: null, dir: 1 }, ...kept };
    this.find = ''; // what the rows shown have, as typed
    this.heights = new Map(); // a model's row height as drawn (px), by its index in data.models
    this.widths = new Map(); // a column's width (characters), of data
    this.view = null; // the table of every model as laid out: {cols, order, lefts, first, last, c0, c1} (the rows and columns drawn)
    this.filter = { spiking: true, responding: false };
    const { $ } = h;
    $('#models-hide-same').checked = !!this.o.hideSameAll;
    $('#models-hide-same').addEventListener('change', (e) => { this.o.hideSameAll = e.target.checked; this._save(); this.render(); });
    $('#models-base-hide-same').checked = !!this.o.hideSameBase;
    $('#models-base-hide-same').addEventListener('change', (e) => { this.o.hideSameBase = e.target.checked; this._save(); this.renderBase(); });
    $('#models-all-keys').checked = !!this.o.allKeys;
    $('#models-all-keys').addEventListener('change', (e) => { this.o.allKeys = e.target.checked; this._save(); this.render(); });
    let findTimer = null;
    $('#models-find').addEventListener('input', (e) => {
      clearTimeout(findTimer);
      findTimer = setTimeout(() => { this.find = e.target.value; this.render(); }, 200);
    });
    for (const id of ['#models-table', '#models-base-table']) {
      $(id).addEventListener('click', (e) => {
        const th = e.target.closest('[data-sort]');
        if (th) {
          const col = th.dataset.sort, s = this.o.sort;
          this.o.sort = { col, dir: s.col === col ? -s.dir : 1 };
          this._save();
          this.render();
          return;
        }
        const sum = e.target.closest('[data-summary]');
        if (sum) {
          const sid = +sum.dataset.summary;
          this.summaryOf = this.summaryOf === sid ? null : sid;
          this.renderBase();
          return;
        }
        const b = e.target.closest('[data-run]');
        if (b) location.hash = `#models/${encodeURIComponent(b.dataset.run)}`;
        const x = e.target.closest('[data-exp]');
        if (x) { this._place($('#models-exp'), x.closest('.step')); this.showExperiment(id === '#models-table' ? this.data : this.base, x.dataset.exp); }
      });
    }
    // (the box a run was opened from, by its button or a link to it: its spike counts are shown right below it, `show`)
    $('#tab-models').addEventListener('click', (e) => {
      const a = e.target.closest('[data-run], a[href^="#models/"]');
      if (a) this._from = { step: a.closest('.step'), at: Date.now() };
    }, true);
    let frame = 0;
    const redraw = () => { if (!frame) frame = requestAnimationFrame(() => { frame = 0; this._draw(); }); };
    $('#models-table').addEventListener('scroll', redraw, { passive: true });
    window.addEventListener('resize', redraw);
    $('#model-spiking').addEventListener('change', (e) => { this.filter.spiking = e.target.checked; this._showRun(); });
    $('#model-responding').addEventListener('change', (e) => { this.filter.responding = e.target.checked; this._showRun(); });
    $('#model-compare').addEventListener('click', () => this._compare());
    h.wireMenu($('#model-download'), ({ format }) => this._download(format));
  }

  _save() {
    const o = this.o;
    this.h.LS.set(KEY, { hideSameAll: o.hideSameAll, hideSameBase: o.hideSameBase, hideSameColl: o.hideSameColl, allKeys: o.allKeys, sort: o.sort });
  }

  // after folders of model data, or baselines, were added, changed or deleted, or a collection imported (Admin tab): read
  // again when next shown
  invalidate() { this.data = null; this.base = null; this.coll = null; this.runs.clear(); this.shown.clear(); }

  // the tab opened with no run: none shown
  close() {
    this._seq++;
    this.openId = null;
    this.current = null;
    this.h.$('#model-view').hidden = true;
    this._mark();
  }

  // the tab shown (`id`: a run to open, or none), from another tab (`entering`) or within it (a run's button, a link
  // to one). Only entering it reads the folders again (`load`): a run opened within the tab is shown at once. Each
  // run waits only for the listing it is in: a baseline's (BASELINE_RUN), a collection's (COLLECTION_RUN) or a run on
  // datasets' (JOB_RUN, `runs`: model_runs.js's) not for every model's, which reads tensor (seconds).
  async route(id, entering, runs) {
    const all = entering || !this.data ? this.load() : Promise.resolve();
    const jobs = entering || !this.jobs ? runs.load() : Promise.resolve();
    if (!id) { await Promise.all([all, jobs]); this.close(); return; }
    const seq = ++this._seq;
    if (id.startsWith(BASELINE_RUN)) await (this._baseLoading || all);
    else if (id.startsWith(COLLECTION_RUN)) await (this._collLoading || all);
    else if (id.startsWith(JOB_RUN)) await jobs;
    else await Promise.all([all, jobs]);
    if (seq === this._seq) this.show(id);
  }

  // each time the tab is opened (models may have been added to the folders since), but not
  // again within a few seconds; the baselines and the collections shown as soon as they come (`_baseLoading`, `_collLoading`)
  load() {
    if (this.data && Date.now() - this.loadedAt < 10e3) return Promise.resolve();
    if (!this._loading) this._loading = this._load().finally(() => { this._loading = null; });
    return this._loading;
  }

  async _load() {
    const { $, api, msgBox, esc } = this.h, t0 = Date.now(), what = $('#models-loading-what');
    const tell = () => {
      const s = Math.round((Date.now() - t0) / 1000);
      what.textContent = `Reading the folders of model data on tensor${this.base && this.coll ? ' for every model' : ''}…${s >= 2 ? ` ${s} s` : ''}`;
    };
    $('#models-loading').hidden = false;
    tell();
    const timer = setInterval(tell, 1000);
    const base = this._baseLoading = api('/api/models/baselines').then((b) => { this.base = b; this.renderBase(); tell(); }, (e) => {
      $('#models-base-step').hidden = false;
      $('#models-base-status').replaceChildren(msgBox('error', `Could not load the baseline models: ${esc(e.message)}`));
    });
    const coll = this._collLoading = api('/api/models/collections').then((c) => { this.coll = c; this.renderCollections(); tell(); }, (e) => {
      $('#models-collections').replaceChildren(msgBox('error', `Could not load the collections of models: ${esc(e.message)}`));
    });
    try {
      const data = await api('/api/models');
      this.data = data;
      this.heights.clear();
      this.widths.clear();
      this.loadedAt = Date.now();
      this.render();
    } catch (e) {
      $('#models-status').replaceChildren(msgBox('error', `Could not load the models: ${esc(e.message)}`));
    }
    await Promise.all([base, coll]);
    clearInterval(timer);
    $('#models-loading').hidden = true;
  }

  // a model's value of a parameter: its row's, if its params.csv has the column, else its
  // experiment's provenance.json's (of it alone, or of all its experiment's models)
  _value(d, m, col) {
    const e = d.experiments[m.experiment];
    if (col === EXP) return e.folder || '(top)';
    return (e.paramSet.has(col) ? m.params[col] : m.own?.[col] ?? e.flat[col]) ?? null;
  }

  // what a run of a model is called: its experiment's folder, its tag (or variant) after what its
  // file's name has before that (e.g. its base: models of two bases may share a tag), and its condition
  _title(d, m, r) {
    const e = d.experiments[m.experiment], name = [r.prefix, m.params.tag ?? m.params.variant].filter((x) => x != null && x !== '');
    return `${e.folder || this._source(e.source)?.path || 'model'}: ${name.join('_')}, ${r.label || 'spike counts'}`;
  }

  _source(id) { return this.data?.sources.find((s) => s.id === id); }

  // whether the models that have a parameter differ in it
  _differ(d, models, c, value = (m) => this._value(d, m, c)) {
    let first;
    for (const m of models) {
      const v = value(m);
      if (v == null) continue;
      if (first === undefined) first = v;
      else if (v !== first) return true;
    }
    return false;
  }

  // the parameters shown: params.csv's (and provenance.json's keys of the same names), or (as
  // chosen) all of provenance.json's too; all, or (as chosen) those whose models that have them differ
  _columns() {
    const d = this.data;
    let cols = this.o.allKeys ? d.columns : d.columns.filter((c) => c === 'generated' || d.paramCols.has(c));
    if (this.o.hideSameAll) cols = cols.filter((c) => this._differ(d, d.models, c));
    return cols;
  }

  _cell(d, m, c) {
    const { esc } = this.h, v = this._value(d, m, c);
    if (c === EXP) {
      return `<td><button type="button" class="linkish" data-exp="${esc(m.experiment)}" title="Show ${esc(v)}'s provenance.json (what made its models)">${esc(v)}</button></td>`;
    }
    return this._valueCell(c, v);
  }

  // a parameter's cell, of its value v (none: empty); cls: its class, more: said after its value on hover
  _valueCell(c, v, cls = '', more = '') {
    if (v == null) return '<td></td>';
    const { esc } = this.h, text = c === 'generated' && typeof v === 'string' ? this.h.fmtWhen(v) : fmtValue(v);
    cls = [cls, typeof v === 'number' ? 'num' : ''].filter(Boolean).join(' ');
    return `<td${cls ? ` class="${cls}"` : ''} title="${esc(`${c}: ${typeof v === 'string' ? v : JSON.stringify(v)}${more}`)}">${esc(text)}</td>`;
  }

  // a model's row: its runs, and its values of cols (of those from c0 to c1 alone, if given: the
  // others stood in for by a cell as wide); lead: a first cell's HTML (the baselines' Summary button); cell: of a column's (_cell)
  _row(d, m, cols, i = null, c0 = 0, c1 = cols.length - 1, lead = '', cell = (c) => this._cell(d, m, c)) {
    const { esc } = this.h, open = this.openId, labels = runLabels(m.runs);
    const runs = m.runs.length ? m.runs.map((r, k) => `<button type="button" class="btn small${r.id === open ? ' primary' : ''}" data-run="${esc(r.id)}"
      title="${esc(`Open ${r.file}`)}">${esc(labels[k])}</button>`).join('')
      : '<span class="muted small" title="No spike count file of it was found">none</span>';
    const cells = cols.slice(c0, c1 + 1).map(cell).join('');
    return `<tr${i != null ? ` data-i="${i}"` : ''}${m.runs.some((r) => r.id === open) ? ' class="hl"' : ''}>${lead}<td class="model-runs">${runs}</td>`
      + `${c0 > 0 ? `<td colspan="${c0}"></td>` : ''}${cells}${c1 < cols.length - 1 ? `<td colspan="${cols.length - 1 - c1}"></td>` : ''}</tr>`;
  }

  // the columns' names (glossary: what each means, model_params.json, said on hover)
  _head(cols, sortable, glossary = {}) {
    const { esc } = this.h, s = this.o.sort;
    return cols.map((c) => {
      const name = c === EXP ? 'experiment' : c, what = glossary[c] ? `: ${glossary[c]}` : '';
      if (!sortable) return `<th title="${esc(name + what)}"><span class="th-plain">${esc(name)}</span></th>`;
      const on = s.col === c;
      return `<th aria-sort="${on ? (s.dir > 0 ? 'ascending' : 'descending') : 'none'}"><button type="button" class="th-sort${on ? ' on' : ''}" data-sort="${esc(c)}"
        title="${esc(`${name}${what}\n\nClick to sort by it${on ? (s.dir > 0 ? ' (again: descending)' : ' (again: ascending)') : ''}`)}">${esc(name)}${on ? (s.dir > 0 ? ' ▲' : ' ▼') : ''}</button></th>`;
    }).join('');
  }

  // a baseline's (or a collection's model's) own value of a parameter: its params.csv row's (or provenance.json's of it
  // alone), else the fit_mb_model kwarg its files record (model_data.model_kwargs: b._kw's, `_pinnedTable`); not its
  // experiment's of all its models
  _baseOwn(b, m, c) {
    const v = b.experiments[m.experiment].paramSet.has(c) ? m.params[c] : m.own?.[c];
    if (v != null) return v;
    const kw = b._kw.get(m);
    return kw?.recorded && c in kw.recorded ? kw.recorded[c] : null;
  }

  // whether a parameter is the same as another (SAME_AS) of a baseline
  _sameAs(b, m, c) {
    return c in SAME_AS && (!SAME_IF_CONNECTOME.has(c) || this._baseValue(b, m, 'use_connectome_APL_weights').v === true);
  }

  // a baseline's value of a parameter (as shown in its column): its own (_baseOwn), else that of one the same as it
  // (SAME_AS), else (unless tuned) the kwarg's default at the commit that made it (model_data.model_kwargs; None as
  // NONE_IS says); dflt: that last; na: why it has no effect on it (NO_EFFECT), then shown as such, not its value
  _baseValue(b, m, c) {
    const na = NO_EFFECT[c]?.((k) => this._baseValue(b, m, k).v);
    if (na) return { v: null, na };
    let v = this._baseOwn(b, m, c);
    for (const [d, to] of Object.entries(SAME_AS)) {
      if (v == null && to === c && this._sameAs(b, m, d)) v = this._baseOwn(b, m, d);
    }
    if (v != null) return { v };
    const kw = b._kw.get(m);
    if (kw?.defaults && c in kw.defaults && !TUNED.includes(c)) return { v: kw.defaults[c] ?? NONE_IS[c] ?? null, dflt: true, kw };
    return { v: null };
  }

  // whether a parameter the same as another (SAME_AS) needs its own column: some baseline's differs from that one's
  _ownColumn(b, c) {
    const near = (x, y) => x === y || (typeof x === 'number' && typeof y === 'number' && Math.abs(x - y) <= 1e-9 * Math.max(Math.abs(x), Math.abs(y)));
    return b.models.some((m) => {
      const v = this._baseOwn(b, m, c);
      return v != null && !(this._sameAs(b, m, c) && near(v, this._baseValue(b, m, SAME_AS[c]).v));
    });
  }

  _baseCell(b, m, c) {
    const { esc } = this.h;
    if (c === EXP) {
      const name = b._names?.get(m) ?? m.params.variant ?? m.params.tag ?? `row ${m.row + 1}`;
      return `<td class="model-name"><button type="button" class="linkish" data-exp="${esc(m.experiment)}"
        title="${esc(`${name}: show ${this._value(b, m, EXP)}'s provenance.json (what made its models)`)}">${esc(name)}</button></td>`;
    }
    const x = c in SAME_AS ? { v: this._baseOwn(b, m, c) } : this._baseValue(b, m, c);
    if (x.na) return `<td class="model-na" title="${esc(`${c}: no effect on this model: ${x.na}`)}">–</td>`;
    const kw = b._kw.get(m);
    if (x.v == null && kw?.defaults && !(c in kw.defaults) && b._kwAll.some((k) => k?.defaults && c in k.defaults)) {
      return `<td title="${esc(`${c}: not a fit_mb_model kwarg at ${kw.source.replace(/@(\w{7})\w*/, '@$1')}, which made it (not an option yet)`)}"></td>`;
    }
    if (!x.dflt) return this._valueCell(c, x.v);
    const at = x.kw.source.replace(/@(\w{7})\w*/, '@$1');
    const none = x.kw.defaults[c] == null && x.v != null ? ' (None: none)' : '';
    return this._valueCell(c, x.v ?? 'None', 'model-default', `${none}, fit_mb_model's default (${at}), as its files do not set it${x.kw.note ? `. ${x.kw.note}` : ''}`);
  }

  // the baselines' table (`_pinnedTable`), with what is wrong with any, and how they were made at length (Model details)
  renderBase() {
    const { $, esc, msgBox } = this.h, b = this.base;
    if (!b) return;
    prep(b);
    $('#models-base-step').hidden = !b.baselines.length;
    const named = (x) => `<code>${esc(x.name ?? `row ${x.row + 1}`)}</code> of <code>${esc(x.experiment)}</code>`;
    $('#models-base-status').replaceChildren(...b.baselines.filter((x) => !x.ok).map((x) => msgBox('warn', `${named(x)} is not shown: ${esc(x.error)}.`)),
      ...b.baselines.filter((x) => x.ok && x.drift?.length).map((x) => msgBox('warn', `${named(x)} is shown as imported into olfdb
        (${esc(this.h.fmtWhen(x.imported_at))}). Its files on tensor differ since: ${esc(x.drift.join('; '))}. To show them instead, import it
        again in the <a href="#admin">Admin tab</a>.`)),
      ...b.baselines.filter((x) => x.ok && !x.imported_at).map((x) => msgBox('info', `${named(x)} is read on tensor: its files are not imported
        into olfdb, so not backed up (<a href="#admin">Admin tab</a>: Import).`)));
    $('#models-base-count').textContent = b.models.length > 1 ? `${b.models.length}` : '';
    if (!b.models.length) { $('#models-base-table').replaceChildren(); return; }
    const byId = new Map(b.baselines.map((x) => [x.id, x]));
    b._kw = new Map(b.models.map((m) => [m, byId.get(m.baseline)?.kwargs]));
    b._kwAll = b.baselines.map((x) => x.kwargs);
    const lead = (m) => {
      const x = byId.get(m.baseline), on = x && this.summaryOf === x.id;
      return `<td class="model-summary">${x?.summary ? `<button type="button" class="btn small${on ? ' primary' : ''}" data-summary="${x.id}"
        aria-expanded="${on}" title="How ${esc(x.name ?? 'this model')} was made">Summary</button>` : '<span class="muted small" title="No summary of it is kept">none</span>'}</td>`;
    };
    this._pinnedTable(b, $('#models-base-table'), this.o.hideSameBase, lead);
    this._showSummary();
    const det = $('#models-base-details');
    det.hidden = !b.details;
    if (b.details && det.dataset.html !== b.details) {
      // (the repository's own text, as HTML: app/baseline_details.md; kept open or closed as it was)
      $('#models-base-details-body').innerHTML = b.details;
      det.dataset.html = b.details;
    }
  }

  // a table of models of their own (the baselines', or a collection's: `b`, a listing as /api/models/baselines', with
  // b._kw, each model's fit_mb_model kwargs (model_data.model_kwargs), b._kwAll, those of all of them, and b._names, the
  // models' names if not their variant or tag), in `wrap`: their params.csv's parameters (but those of BASE_HIDDEN, and
  // those the same as another, SAME_AS, where they are), and the fit_mb_model kwargs any of them records; first what each
  // model is, then those tuned, then how they were fitted, under a row naming those two groups; if `hideSame`, only those
  // that differ between them (of those that have them). lead(m): its first cell's HTML (its Summary button)
  _pinnedTable(b, wrap, hideSame, lead) {
    const { esc } = this.h;
    const recorded = b._kwAll.flatMap((k) => Object.keys(k?.recorded ?? {}));
    const all = [...new Set([...b.columns.filter((c) => b.paramCols.has(c)), ...recorded])].filter((c) => !BASE_HIDDEN.has(c) && !c.includes('->'))
      .filter((c) => !(c in SAME_AS) || this._ownColumn(b, c))
      .filter((c) => b.models.some((m) => this._baseValue(b, m, c).v != null))
      .filter((c) => !hideSame || this._differ(b, b.models, c, (m) => {
        const v = c in SAME_AS ? this._baseOwn(b, m, c) : this._baseValue(b, m, c).v;
        return v == null || typeof v !== 'object' ? v : JSON.stringify(v);
      }));
    const groups = [['', all.filter((c) => !TUNED.includes(c) && !FIT_SETTINGS.includes(c))],
      ['Tuned', TUNED.filter((c) => all.includes(c)), 'Set by tuning: fit_mb_model\'s (the threshold to twice the target response rate, then the APL weights, together, to the target), or a fit\'s (E10_joint_fit\'s Nelder-Mead)'],
      ['How it was fitted', FIT_SETTINGS.filter((c) => all.includes(c)), 'What the tuning or fit aimed at, started from, and its bounds and method: not the model itself']]
      .filter(([, cs]) => cs.length);
    const params = groups.flatMap(([, cs]) => cs), cols = [EXP, ...params];
    const grouped = groups.map(([g, cs, what]) => `<th colspan="${cs.length}" class="models-group${g ? ' named' : ''}"${what ? ` title="${esc(what)}"` : ''}>${g ? `<span class="th-plain">${esc(g)}</span>` : ''}</th>`).join('');
    wrap.innerHTML = `<table class="odor-table models-table"><thead>
      <tr><th rowspan="2" class="b-summary">Summary</th><th rowspan="2" class="b-open">Open</th>
        <th rowspan="2" class="b-name" title="Its variant: click one for its experiment's provenance.json"><span class="th-plain">Name</span></th>${grouped}</tr>
      <tr>${this._head(params, false, b.glossary)}</tr></thead>
      <tbody>${b.models.map((m) => this._row(b, m, cols, null, 0, cols.length - 1, lead(m), (c) => this._baseCell(b, m, c))).join('')}</tbody></table>`;
    this._layoutPinned(wrap);
  }

  // a table of `_pinnedTable`'s as drawn: its names kept in view right after the runs (however wide those are), a line
  // before each group of parameters but the first, down through every row, and, when some names are cut short, a grip on
  // the names' right edge to drag it wider or narrower (double-click: as wide as the longest name; wrap._nameW the width
  // dragged to, none: at most 18em)
  _layoutPinned(wrap) {
    const table = wrap.querySelector('table');
    if (!table) return;
    if (!wrap._seen) {
      // (laid out again once shown: a hidden tab's table has no widths)
      wrap._seen = new ResizeObserver(() => { if (wrap.offsetWidth) this._layoutPinned(wrap); });
      wrap._seen.observe(wrap);
    }
    const [r1, r2] = table.tHead.rows, groups = [...r1.cells].slice(3);
    let at = 0;
    groups.forEach((th, k) => {
      if (k > 0 && !th.classList.contains('g-start')) {
        th.classList.add('g-start');
        r2.cells[at].classList.add('g-start');
        for (const tr of table.tBodies[0].rows) tr.cells[3 + at]?.classList.add('g-start');
      }
      at += th.colSpan;
    });
    if (!wrap.offsetWidth) return;
    table.style.setProperty('--b-name-left', `${r1.cells[0].offsetWidth + r1.cells[1].offsetWidth}px`);
    const th = r1.cells[2], names = [...table.querySelectorAll('td.model-name')];
    const pad = names.length ? names[0].offsetWidth - names[0].clientWidth + parseFloat(getComputedStyle(names[0]).paddingLeft) * 2 : 0;
    const longest = Math.ceil(Math.max(0, ...names.map((td) => td.firstElementChild?.scrollWidth ?? 0)) + pad);
    const set = (w) => {
      wrap._nameW = w;
      table.style.setProperty('--b-name-min', w == null ? '' : `${w}px`);
      table.style.setProperty('--b-name-w', w == null ? '' : `${w}px`);
    };
    set(wrap._nameW == null ? null : Math.min(wrap._nameW, longest));
    let grip = th.querySelector('.col-grip');
    if (longest <= th.offsetWidth + 1 && wrap._nameW == null) { grip?.remove(); return; }
    if (grip) return;
    grip = document.createElement('span');
    grip.className = 'col-grip';
    grip.title = 'Drag to widen or narrow the names (double-click: as wide as the longest)';
    th.append(grip);
    grip.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      grip.setPointerCapture(e.pointerId);
      grip.classList.add('on');
      const x0 = e.clientX, w0 = th.offsetWidth;
      const move = (ev) => set(Math.round(Math.min(Math.max(w0 + ev.clientX - x0, 64), longest)));
      grip.addEventListener('pointermove', move);
      grip.addEventListener('pointerup', () => { grip.removeEventListener('pointermove', move); grip.classList.remove('on'); }, { once: true });
    });
    grip.addEventListener('dblclick', () => set(longest));
  }

  // the summary of the baseline whose Summary button was pressed (pressed again: hidden), below their table
  _showSummary() {
    const { $, esc } = this.h, x = this.base?.baselines.find((y) => y.id === this.summaryOf && y.summary);
    const box = $('#models-base-summary');
    box.hidden = !x;
    if (!x) { box.replaceChildren(); return; }
    box.innerHTML = `<h3><code>${esc(x.name ?? `row ${x.row + 1}`)}</code> <span class="muted small">of <code>${esc(x.experiment)}</code></span></h3>`
      + x.summary.split(/\n\s*\n/).map((t) => `<p>${esc(t.trim())}</p>`).join('');
  }

  // the collections of models (app/model_collections.json), each in a box of its own (made once for each collection,
  // before the anchor #models-collections, which says what is wrong with that file), with its description, what is wrong
  // with any of its models, and its table (`_pinnedTable`)
  renderCollections() {
    const { $, esc, msgBox } = this.h, C = this.coll, anchor = $('#models-collections');
    if (!C) return;
    prep(C);
    anchor.replaceChildren(...(C.error ? [msgBox('error', `The collections of models are not shown: ${esc(C.error)}.`)] : []));
    const keys = C.collections.map((c) => c.key).join('\n');
    if (anchor.dataset.keys !== keys) {
      document.querySelectorAll('.models-coll-step').forEach((s) => s.remove());
      for (const c of C.collections) anchor.before(this._collectionStep(c));
      anchor.dataset.keys = keys;
    }
    for (const c of C.collections) {
      const step = document.querySelector(`.models-coll-step[data-coll="${CSS.escape(c.key)}"]`);
      const ok = c.models.filter((x) => x.ok), when = c.imported_at && esc(this.h.fmtWhen(c.imported_at));
      const named = (x) => `<code>${esc(x.name)}</code>${x.base != null ? ` (base <code>${esc(x.base)}</code>)` : ''} of <code>${esc(x.experiment)}</code>`;
      const later = ok.filter((x) => !x.imported).length;
      step.querySelector('.models-coll-count').textContent = ok.length > 1 ? `${ok.length}` : '';
      step.querySelector('.models-coll-status').replaceChildren(
        ...c.models.filter((x) => !x.ok).map((x) => msgBox('warn', `${named(x)} is not shown: ${esc(x.error)}.`)),
        ...(!c.imported_at ? [msgBox('info', `Its models are read on tensor: their files are not imported into olfdb, so not backed up
          (<a href="#admin">Admin tab</a>, under <i>Model collections</i>: Import).`)] : []),
        ...(c.drift?.length ? [msgBox('warn', `Shown as imported into olfdb (${when}). Its files on tensor differ since: ${esc(c.drift.join('; '))}.
          To show them instead, import it again in the <a href="#admin">Admin tab</a>.`)] : []),
        ...(c.imported_at && later ? [msgBox('info', `${later} of its models ${later === 1 ? 'is' : 'are'} read on tensor (added to it since it was
          imported, ${when}): import it again in the <a href="#admin">Admin tab</a> for ${later === 1 ? 'it' : 'them'} to be backed up.`)] : []));
      step.querySelector('.models-coll-hide-same').checked = !!this.o.hideSameColl;
      const wrap = step.querySelector('.models-coll-table');
      if (!ok.length) { wrap.replaceChildren(); continue; }
      const v = { experiments: C.experiments, columns: C.columns, glossary: C.glossary, paramCols: C.paramCols, models: ok.map((x) => C.models[x.model]) };
      v._kw = new Map(ok.map((x) => [C.models[x.model], x.kwargs]));
      v._kwAll = ok.map((x) => x.kwargs);
      v._names = new Map(ok.map((x) => [C.models[x.model], x.base != null ? `${x.name} · ${x.base}` : x.name]));
      const lead = (m) => {
        const x = c.models[m.member], k = `${c.key}|${m.member}`, on = this.collSummaryOf === k;
        const mx = matrixRun(m.runs) ? `<button type="button" class="btn small" data-cmatrices="${esc(k)}" aria-haspopup="dialog"
          title="Its odor–odor distances with APL on and acute APL off, and their difference, under those of Yang's APL16 KC data (control flies, APL output blocked (TNT)), as the queue's Summary shows them">Matrices</button>` : '';
        return `<td class="model-summary">${x.summary ? `<button type="button" class="btn small${on ? ' primary' : ''}" data-csummary="${esc(k)}"
          aria-expanded="${on}" title="What ${esc(x.name)} is">Summary</button>` : '<span class="muted small" title="No summary of it is kept">none</span>'}${mx}</td>`;
      };
      this._pinnedTable(v, wrap, this.o.hideSameColl, lead);
      const [key, i] = (this.collSummaryOf ?? '').split('|'), x = key === c.key ? c.models[+i] : null;
      const box = step.querySelector('.models-coll-summary');
      box.hidden = !x?.summary;
      box.innerHTML = x?.summary ? `<h3><code>${esc(x.name)}</code> <span class="muted small">${x.base != null ? `(base <code>${esc(x.base)}</code>) ` : ''}of
        <code>${esc(x.experiment)}</code></span></h3>${x.summary.split(/\n\s*\n/).map((t) => `<p>${esc(t.trim())}</p>`).join('')}` : '';
    }
  }

  // the Matrices of a collection's model (`${its key}|${its index in its models}`), in their box (apl_matrices.js)
  _showMatrices(k) {
    const { $, esc } = this.h, C = this.coll, [key, i] = k.split('|');
    const c = C?.collections.find((y) => y.key === key), x = c?.models[+i];
    const m = x?.ok ? C.models[x.model] : null, run = m && matrixRun(m.runs);
    if (!run) return;
    const sub = `${x.base != null ? `(base <code>${esc(x.base)}</code>) ` : ''}of <code>${esc(x.experiment)}</code>, in ${esc(c.title)}`;
    showMatrices($('#model-matrices'), this.h, run.id, `Matrices: ${x.name}`, sub, apl16Twin(x.name, c.models.map((y) => y.name)));
  }

  // a collection's box (`renderCollections` fills it)
  _collectionStep(c) {
    const { esc } = this.h, step = document.createElement('div');
    step.className = 'step models-coll-step';
    step.dataset.coll = c.key;
    step.innerHTML = `<div class="step-head"><h2>${esc(c.title)} <span class="muted models-coll-count"></span></h2></div>
      ${c.description ? `<div class="models-coll-desc">${c.description.split(/\n\s*\n/).map((t) => `<p>${esc(t.trim())}</p>`).join('')}</div>` : ''}
      <p class="muted small">A collection of models (kept in <code>app/model_collections.json</code>), its parameters shown as the baseline
        models' above: one left out is <i>in grey</i>, <code>fit_mb_model</code>'s default at the commit that made the model (hover over it for
        which); a dash, one with no effect on that model. <i>Summary</i> says what each model is; its name opens its experiment's
        <code>provenance.json</code>. Its models are also in the table of every model, as on tensor.</p>
      <div class="models-coll-status"></div>
      <div class="actions models-tools">
        <label class="check"><input type="checkbox" class="models-coll-hide-same" checked> Hide parameters the same for every model that has them</label>
      </div>
      <div class="models-table-wrap models-base-wrap models-coll-table"></div>
      <div class="models-base-summary models-coll-summary" aria-live="polite" hidden></div>`;
    step.querySelector('.models-coll-hide-same').addEventListener('change', (e) => {
      this.o.hideSameColl = e.target.checked;
      this._save();
      this.renderCollections();
    });
    step.querySelector('.models-coll-table').addEventListener('click', (e) => {
      const sum = e.target.closest('[data-csummary]');
      if (sum) {
        this.collSummaryOf = this.collSummaryOf === sum.dataset.csummary ? null : sum.dataset.csummary;
        this.renderCollections();
        return;
      }
      const mx = e.target.closest('[data-cmatrices]');
      if (mx) { this._showMatrices(mx.dataset.cmatrices); return; }
      const b = e.target.closest('[data-run]');
      if (b) location.hash = `#models/${encodeURIComponent(b.dataset.run)}`;
      const x = e.target.closest('[data-exp]');
      if (x) { this._place(this.h.$('#models-exp'), step); this.showExperiment(this.coll, x.dataset.exp); }
    });
    return step;
  }

  // a column's width in characters: its name's, or its longest value's, up to MAX_CH (each value
  // seen once, for every column, when first needed)
  _width(c) {
    const d = this.data, w = this.widths;
    if (!w.size) {
      const see = (k, v) => { if (v != null) { const n = valueChars(v); if (!(w.get(k) >= n)) w.set(k, n); } };
      for (const e of Object.values(d.experiments)) {
        for (const k in e.flat) see(k, e.flat[k]);
        see(EXP, e.folder || '(top)');
      }
      for (const m of d.models) {
        for (const k in m.params) see(k, m.params[k]);
        for (const k in m.own || {}) see(k, m.own[k]);
      }
      w.set('generated', 16);
    }
    return Math.min(Math.max((c === EXP ? 10 : c.length) + 2, w.get(c) ?? 0), MAX_CH);
  }

  // the table of every model: laid out with its columns' widths set, its rows drawn as they come into view (`_draw`)
  render() {
    const { $, esc, msgBox } = this.h, d = this.data;
    if (!d) return;
    prep(d);
    const status = [];
    if (!d.sources.length) {
      status.push(msgBox('info', 'No model data yet: folders of it on tensor are added in the <a href="#admin">Admin tab</a> (under <i>Model data</i>).'));
    }
    for (const s of d.sources.filter((x) => !x.ok)) status.push(msgBox('error', `<code>${esc(s.path)}</code> cannot be read: ${esc(s.error)}`));
    const ok = d.sources.filter((s) => s.ok);
    const nExp = Object.keys(d.experiments).length, nRuns = d.models.reduce((n, m) => n + m.runs.length, 0);
    $('#models-count').textContent = ok.length ? `${d.models.length.toLocaleString()} models of ${nExp} experiments, ${nRuns.toLocaleString()} runs` : '';
    const notes = [];
    if (ok.length) notes.push(`From ${ok.map((s) => `<code>${esc(s.path)}</code>`).join(', ')} on tensor (read there each time this tab is opened).`);
    const broken = Object.values(d.experiments).filter((e) => e.error);
    if (broken.length) notes.push(`<span class="warn">${broken.map((e) => `${esc(e.folder || '(top)')}: ${esc(e.error)}`).join('; ')}.</span>`);
    if (d.unmatched.length) {
      notes.push(`${d.unmatched.length.toLocaleString()} spike count file${d.unmatched.length === 1 ? ' is' : 's are'} of no model of a params.csv
        <span class="muted" title="${esc(d.unmatched.join('\n'))}">(hover to see which)</span>.`);
    }
    const skipped = ok.reduce((n, s) => n + (s.scan.skipped || 0), 0);
    if (skipped) notes.push(`${skipped.toLocaleString()} other spike count file${skipped === 1 ? ' is' : 's are'} not models, as the patterns set for their folder in the Admin tab say.`);
    if (notes.length) status.push(Object.assign(document.createElement('p'), { className: 'muted small', innerHTML: notes.join(' ') }));
    $('#models-status').replaceChildren(...status);
    $('#models-table-step').hidden = !d.models.length;
    if (!d.models.length) return;
    const params = this._columns(), cols = [EXP, ...params], s = this.o.sort;
    const nParams = d.columns.filter((c) => c === 'generated' || d.paramCols.has(c)).length;
    $('#models-all-n').textContent = `(${(d.columns.length - nParams).toLocaleString()} more)`;
    let order = d.models.map((m, i) => i);
    const q = this.find.trim().toLowerCase();
    if (q) {
      order = order.filter((i) => {
        const m = d.models[i];
        return cols.some((c) => { const v = this._value(d, m, c); return v != null && fmtValue(v).toLowerCase().includes(q); })
          || m.runs.some((r) => (r.label || '').toLowerCase().includes(q));
      });
    }
    if (s.col && cols.includes(s.col)) {
      const v = d.models.map((m) => this._value(d, m, s.col));
      order.sort((i, j) => (v[i] == null || v[j] == null ? cmpValues(v[i], v[j]) : s.dir * cmpValues(v[i], v[j])) || i - j);
    }
    const all = this.o.allKeys ? d.columns.length : nParams;
    $('#models-shown').textContent = `${params.length < all ? `${params.length.toLocaleString()} of ` : ''}${all.toLocaleString()} parameters`
      + (q ? ` · ${order.length.toLocaleString()} of ${d.models.length.toLocaleString()} models found` : '');
    const widths = cols.map((c) => this._width(c));
    const colTags = widths.map((w) => `<col style="width: calc(${w}ch + 16px)">`).join('');
    const width = `calc(15em + ${widths.reduce((a, b) => a + b, 0)}ch + ${16 * cols.length}px)`;
    const wrap = $('#models-table');
    wrap.innerHTML = `<table class="odor-table models-table models-virtual" style="width: ${width}">
      <colgroup><col style="width: 15em">${colTags}</colgroup>
      <thead><tr><th>Open</th>${this._head(cols, true, d.glossary)}</tr></thead><tbody></tbody></table>`
      + (order.length ? '' : '<p class="muted models-none">No model has that.</p>');
    // where each column starts (px from the table's left; and where the last ends)
    const ths = [...wrap.querySelectorAll('thead th')].slice(1);
    const lefts = Float64Array.from([...ths.map((th) => th.offsetLeft), wrap.querySelector('table').offsetWidth]);
    this.view = { cols, order, lefts, first: -1, last: -1, c0: -1, c1: -1 };
    this._draw(true);
  }

  // a model's row height (px) until drawn: a line of its runs per two of them
  _guess(i) { return ROW_H + 24 * Math.max(0, Math.ceil(this.data.models[i].runs.length / 2) - 1); }

  // the rows and columns in view drawn (and some either side), the others stood in for by the
  // space they take; drawn again only once those in view come near the edge of those drawn
  _draw(force = false) {
    const v = this.view, wrap = this.h.$('#models-table'), d = this.data;
    const tbody = wrap.querySelector('tbody');
    if (!v || !tbody) return;
    const n = v.order.length, tops = new Float64Array(n + 1);
    for (let k = 0; k < n; k++) tops[k + 1] = tops[k] + (this.heights.get(v.order[k]) ?? this._guess(v.order[k]));
    const head = wrap.querySelector('thead')?.offsetHeight || 0, y = Math.max(0, wrap.scrollTop - head);
    let r0 = 0, hi = n; // the first row whose bottom is below the top of the view
    while (r0 < hi) { const mid = (r0 + hi) >> 1; if (tops[mid + 1] <= y) r0 = mid + 1; else hi = mid; }
    let r1 = r0;
    while (r1 < n - 1 && tops[r1 + 1] < y + wrap.clientHeight) r1++;
    // (the columns of parameters, right of the runs' kept in view at the left)
    const L = v.lefts, nc = v.cols.length, x = wrap.scrollLeft;
    let c0 = 0;
    while (c0 < nc - 1 && L[c0 + 1] <= x + L[0]) c0++;
    let c1 = c0;
    while (c1 < nc - 1 && L[c1 + 1] < x + wrap.clientWidth) c1++;
    if (!force && v.first <= Math.max(0, r0 - 5) && v.last >= Math.min(n - 1, r1 + 5)
        && v.c0 <= Math.max(0, c0 - 2) && v.c1 >= Math.min(nc - 1, c1 + 2)) return;
    const first = Math.max(0, r0 - OVERSCAN), last = Math.min(n - 1, r1 + OVERSCAN);
    Object.assign(v, { first, last, c0: Math.max(0, c0 - COL_OVERSCAN), c1: Math.min(nc - 1, c1 + COL_OVERSCAN) });
    const span = nc + 1, rows = [];
    for (let k = first; k <= last; k++) rows.push(this._row(d, d.models[v.order[k]], v.cols, v.order[k], v.c0, v.c1));
    const pad = (h) => `<tr class="pad" aria-hidden="true"><td colspan="${span}" style="height: ${h}px"></td></tr>`;
    tbody.innerHTML = n ? `${pad(tops[first])}${rows.join('')}${pad(tops[n] - tops[last + 1])}` : '';
    for (const tr of tbody.querySelectorAll('tr[data-i]')) this.heights.set(+tr.dataset.i, tr.getBoundingClientRect().height);
  }

  // the run opened marked in the tables
  _mark() {
    if (this.view) this._draw(true);
    this.renderBase();
    this.renderCollections();
  }

  // an experiment's provenance.json, shown once (its keys, but those of one of its models alone,
  // are of all its models: by default not shown as columns), and its fits' own provenance files
  showExperiment(d, key) {
    const { $, esc, fmtWhen } = this.h, e = d?.experiments[key];
    if (!e) return;
    const models = (this.data?.experiments[key] ? this.data : d).models.filter((m) => m.experiment === key);
    const src = this._source(e.source), name = e.folder || '(top)';
    const attached = new Set(models.map((m) => m.fit_provenance).filter(Boolean));
    const others = (e.fit_provenance || []).filter((f) => !attached.has(f));
    const keys = Object.entries(e.flat);
    $('#models-exp-title').textContent = `Experiment ${name}`;
    $('#models-exp-body').innerHTML = `<p class="muted small">${src ? `<code>${esc(src.path)}${e.folder ? `/${esc(e.folder)}` : ''}</code> on tensor: ` : ''}
        ${models.length.toLocaleString()} model${models.length === 1 ? '' : 's'}. Below, the keys of its <code>provenance.json</code>, which are of all its models
        (those under one model's tag, variant or base are of that model alone: with it, as <code>…-&gt;*-&gt;…</code>, when the table shows
        <code>provenance.json</code>'s other keys, and when one of its runs is opened).${attached.size ? ` ${attached.size} of its models have
        a <code>provenance_&lt;tag&gt;.json</code> of their own (their fit's), shown when one of their runs is opened.` : ''}${others.length
        ? ` Of no tag of its: ${others.map((f) => `<code>${esc(f)}</code>`).join(', ')}.` : ''}</p>`
      + (keys.length ? `<div class="models-exp-wrap"><table class="odor-table models-exp-table"><tbody>${keys.map(([k, v]) => `<tr><th scope="row"><code>${esc(k)}</code></th>
          <td>${esc(k === 'generated' && typeof v === 'string' ? fmtWhen(v) : fmtValue(v))}</td></tr>`).join('')}</tbody></table></div>`
        : `<p class="muted">${e.error ? esc(e.error) : 'It has no <code>provenance.json</code>.'}</p>`);
    $('#models-exp').hidden = false;
    $('#models-exp').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  // the done baseline runs on datasets, as model_runs.js has them (their spike counts opened as any model's)
  setJobs(view) {
    prep(view);
    this.jobs = view;
  }

  // a run's spike counts read again when next opened (a baseline run on datasets deleted, or done again)
  forget(prefix) {
    for (const m of [this.runs, this.shown]) for (const k of [...m.keys()]) if (k.startsWith(prefix)) m.delete(k);
  }

  // the model of a run, and the listing it is in (of every model, else of the baselines, else of the collections, else
  // of the runs on datasets)
  _find(id) {
    for (const d of [this.data, this.base, this.coll, this.jobs]) {
      const m = d?.models.find((x) => x.runs.some((r) => r.id === id));
      if (m) return { d, m };
    }
    return null;
  }

  // a box (`el`: a run's view, or an experiment's) moved to right below another (`step`: the box its button is in), if given
  _place(el, step) {
    if (step && step !== el && step.isConnected && step.nextElementSibling !== el) step.after(el);
  }

  // a run opened (from a table, or a link to it): its spike counts shown right below the box it was opened from (by a
  // link from elsewhere: the box listing it, of the baselines, its collection, the runs on datasets, or every model)
  async show(id) {
    const { $, api, msgBox, esc } = this.h, seq = ++this._seq;
    const found = this._find(id);
    this.openId = found ? id : null;
    const listing = found && (found.d === this.coll ? document.querySelector(`.models-coll-step[data-coll="${CSS.escape(found.m.collection)}"]`)
      : $(found.d === this.base ? '#models-base-step' : found.d === this.jobs ? '#model-runs-step' : '#models-table-step'));
    const from = this._from && Date.now() - this._from.at < 5e3 ? this._from.step : null; // (of a click just now: not one that opened nothing)
    this._place($('#model-view'), from || listing);
    this._from = null;
    $('#model-view').hidden = false;
    if (!found) {
      $('#model-title').textContent = 'No such model run';
      $('#model-msgs').replaceChildren(msgBox('error', `<code>${esc(id)}</code> is not a run of the models listed (any more).`));
      $('#model-body').hidden = true;
      return;
    }
    const { d, m: model } = found, r = model.runs.find((x) => x.id === id), title = this._title(d, model, r);
    $('#model-title').textContent = title;
    $('#model-msgs').replaceChildren();
    $('#model-body').hidden = false;
    this._mark();
    if (!this.runs.has(id)) {
      $('#model-sub').textContent = 'Loading…';
      try { this.runs.set(id, await api(`/api/models/run?id=${encodeURIComponent(id)}`)); } catch (e) {
        $('#model-msgs').replaceChildren(msgBox('error', `Could not load it: ${esc(e.message)}`));
        $('#model-body').hidden = true;
        return;
      }
    }
    if (seq !== this._seq) return; // another opened since
    const run = this.runs.get(id);
    this.current = { id, model, run, title };
    if (run.imported?.drift?.length) {
      $('#model-msgs').replaceChildren(msgBox('warn', `Shown as imported into olfdb (${esc(this.h.fmtWhen(run.imported.at))}): its model's files on tensor
        differ since: ${esc(run.imported.drift.join('; '))}.`));
    }
    const prov = run.provenance;
    $('#model-prov-box').hidden = !prov;
    $('#model-prov').textContent = prov ? JSON.stringify(prov, null, 2) : '';
    const fit = run.fit_provenance;
    $('#model-fit-prov-box').hidden = !fit;
    $('#model-fit-prov-name').textContent = fit?.file ?? '';
    $('#model-fit-prov').textContent = fit ? (fit.provenance ? JSON.stringify(fit.provenance, null, 2) : fit.error) : '';
    const n = model.n_spikes;
    $('#model-n-spikes').textContent = n ? fmtValue(n.value) : 'n';
    $('#model-responding').disabled = !n;
    $('#model-responding').checked = !!n && this.filter.responding;
    $('#model-responding-from').textContent = n ? `(${n.from})` : '(n_spikes_for_response: not given for this model)';
    this._showRun();
    $('#model-view').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  // the KCs kept: of each, whether its most spikes to any odor are over 0 (spiking) and at
  // least n_spikes_for_response (responding)
  _kept(run, values, filter, nSpikes) {
    const nK = run.kcs.labels.length, nO = run.odors.length, keep = [];
    for (let k = 0; k < nK; k++) {
      let max = -Infinity;
      for (let o = 0; o < nO; o++) { const v = values[k * nO + o]; if (v > max) max = v; }
      if (filter.spiking && !(max > 0)) continue;
      if (filter.responding && nSpikes != null && !(max >= nSpikes)) continue;
      keep.push(k);
    }
    return keep;
  }

  // the filter as named in Compare (and its key): 'responding', 'spiking' or 'all'
  _filterName() {
    const n = this.current?.model.n_spikes;
    return this.filter.responding && n ? 'responding' : this.filter.spiking ? 'spiking' : 'all';
  }

  _showRun() {
    const c = this.current;
    if (!c) return;
    const { $, decodeValues, MatrixViewer, fitViewer } = this.h, { run, model } = c;
    const filter = this._filterName(), key = `${c.id}|${filter}`, nSpikes = model.n_spikes?.value;
    if (!this.shown.has(key)) {
      const values = decodeValues(run.values_b64), nO = run.odors.length;
      const keep = this._kept(run, values, { spiking: filter !== 'all', responding: filter === 'responding' }, nSpikes);
      const kept = new Float32Array(keep.length * nO);
      keep.forEach((k, i) => kept.set(values.subarray(k * nO, (k + 1) * nO), i * nO));
      const groups = run.kcs.groups;
      this.shown.set(key, {
        payload: {
          meta: { kind: 'sequential', scale: 'log', colormap: 'oklab-red', value_label: 'spike count', row_label: run.kcs.levels[0] || 'KC', col_label: 'odor' },
          cluster: { rows: 'KCs', cols: 'odors' },
          rows: keep.map((k) => ({ label: run.kcs.labels[k], group: groups ? groups[k] : null })),
          cols: run.odors.map((o) => ({ label: o.odor, chem: o.chem ? { ...o.chem, odor_id: o.odor_id } : null })),
          values: kept, chemicals: run.odors.some((o) => o.chem) ? { matched: true, axis: 'cols' } : null, kcAxis: 'rows',
        },
        n: keep.length,
        keep, // (each row's KC in its file)
      });
    }
    const shown = this.shown.get(key), nK = run.kcs.labels.length, nO = run.odors.length;
    const matched = run.odors.filter((o) => o.odor_id != null).length;
    $('#model-sub').innerHTML = `${shown.n.toLocaleString()} of its ${nK.toLocaleString()} KCs shown (${filter === 'all' ? 'all of them'
      : filter === 'spiking' ? 'those spiking to some odor' : `those with at least ${fmtValue(nSpikes)} spikes to some odor`}) × ${nO} odors
      (${matched === nO ? 'all' : `${matched} of them`} matched to the Odors tab)${run.kcs.groups ? ', grouped by KC type' : ''}.
      From ${run.job ? `model run #${run.job} (above): ` : ''}<code>${this.h.esc(run.file)}</code>${run.imported ? `, as imported into olfdb ${this.h.esc(this.h.fmtWhen(run.imported.at))}` : ''}${run.transposed
        ? ', its KCs as columns there' : ''}.`;
    if (!this.viewer) {
      const el = $('#model-viewer');
      this.viewer = new MatrixViewer(el, { kind: 'model', similarity: true });
      this.viewer.onShow = () => fitViewer(el, this.viewer);
    }
    const stem = `olfdb_model_${c.title}`.replace(/[^\w.-]+/g, '_');
    this.viewer.setGenericData(shown.payload, { title: c.title, fileStem: stem, kind: 'model' });
  }

  // the run shown, to save: its files, or its spike counts as shown (`MatrixViewer.shownKeys`:
  // of the KCs kept, their rows in its file)
  _download(format) {
    const c = this.current;
    if (!c) return;
    const json = { id: c.id, format }, shown = this.shown.get(`${c.id}|${this._filterName()}`);
    const k = format === 'wide' && shown && this.viewer?.source === shown.payload ? this.viewer.shownKeys() : null;
    // (of KCs summed over, all of those kept)
    if (k) Object.assign(json, { rows: (k.rows || shown.keep.map((_, i) => i)).map((i) => shown.keep[i]), cols: k.cols, transpose: k.transpose });
    this.h.download('/api/models/run/download', this.h.$('#model-download-status'), { json });
  }

  // the run shown compared with datasets: in the Compare tab, with the KCs as shown
  _compare() {
    const c = this.current;
    if (!c) return;
    this.h.onCompare({ id: c.id, title: c.title, filter: this._filterName(),
      nSpikes: c.model.n_spikes?.value ?? null, run: c.run });
  }
}
