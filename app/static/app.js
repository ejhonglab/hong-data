// Odor response database — frontend (no build step; no dependencies but MathJax, vendored, for labels' math).
import { Heatmap } from './heatmap.js';
import { COLORMAPS, colormapsOfKind, makeNorm, drawColorbar, fmtNum } from './colormaps.js';
import { MAX_CLUSTER_ITEMS, CLUSTER_VERSION, ClusterPool, layoutDendrogram } from './cluster.js';
import { exportFigure } from './figure.js';
import { labelParts, labelText, renderLabel } from './latex.js';
import { MoviePlayer } from './player.js';
import { SIMILARITIES, similarityMatrix, tanimoto, correlateSimilarities, sharedSimilarities, holm } from './similarity.js';
import { MetacycPanel } from './metacyc.js';
import { LotusPanel, decisionsHtml } from './lotus.js';
import { BundleImport } from './imports.js';
import { FitsPanel, fmtDuration } from './fits.js';
import { PredictPanel } from './predictions.js';
import { NamingExplorer } from './naming.js';
import { ByGlomerulusPanel } from './by_glomerulus.js';
import { ExtractPanel } from './extract.js';
import { ModelsPage } from './models.js';
import { ModelRuns } from './model_runs.js';
import { AtlasPage } from './atlas.js';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const LS = {
  get(k, d) { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode etc. */ } },
};

// How odors are shown, as chosen in Settings (kept in this browser): lowerOdors, their
// names (abbreviations) in lowercase, in downloads too but of the original files; and the
// theme: 'system' (as the system or browser is set), 'light' or 'dark'
const DISPLAY_KEY = 'olfdb.display';
const display = { lowerOdors: false, theme: 'system', clickDraws: true, ...LS.get(DISPLAY_KEY, {}) };

// the theme shown (index.html's script sets it first, before the page is drawn): when it
// changes, 'olfdb-theme' on window, so that canvases are drawn again in its colors
const darkQuery = matchMedia('(prefers-color-scheme: dark)');
function applyTheme() {
  const theme = display.theme === 'light' || display.theme === 'dark' ? display.theme : darkQuery.matches ? 'dark' : 'light';
  if (document.documentElement.dataset.theme === theme) return;
  document.documentElement.dataset.theme = theme;
  window.dispatchEvent(new Event('olfdb-theme'));
}
darkQuery.addEventListener('change', applyTheme);
applyTheme();

// odor names (abbreviations) as shown in lowercase: each lowercased, but for those that
// would then be the same as another (differing from it only in case), which are left as
// they are, so that no two odors become one (as odors.lowercase_map on the server)
function lowercaseMap(names) {
  const groups = new Map();
  for (const n of new Set(names)) groups.set(n.toLowerCase(), [...(groups.get(n.toLowerCase()) || []), n]);
  const out = new Map();
  for (const [low, same] of groups) for (const n of same) out.set(n, same.length === 1 ? low : n);
  return out;
}

// the names in an odor string ('A @ -3 + b @ -2': A and b), but solvent
const odorNames = (s) => String(s).split(' + ').filter((p) => p !== 'solvent').map((p) => p.split(' @ ')[0]);

// a log10 concentration as shown: to at most 3 significant digits (2 after a leading '0.'),
// trailing zeros dropped ('-2.69897' as '-2.7', '-0.30103' as '-0.3', '-0.0123' as '-0.012');
// as it is if it is not a number
function shortConc(c) {
  const v = Number(c);
  if (c == null || String(c).trim() === '' || !Number.isFinite(v)) return c == null ? '' : String(c);
  return String(+(Math.abs(v) < 1 ? v.toPrecision(2) : Math.abs(v) >= 100 ? v.toFixed(0) : v.toPrecision(3)));
}

// an odor string with each of its concentrations as shown (shortConc): 'a @ -2.69897' as 'a @ -2.7'
const shortConcs = (s) => (s == null ? s : String(s).replace(/ @ ([-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)(?= \+ |$)/gi, (m, c) => ` @ ${shortConc(c)}`));

// shows odor strings (one odor, or a mixture) of `odorStrs`, all shown together, as
// Settings say: each odor's name lowercased (lowercaseMap, over them all), or as it is;
// concentrations shortened (shortConcs)
function odorShower(odorStrs) {
  let map = null;
  return (s) => {
    if (s == null) return s;
    s = shortConcs(s);
    if (!display.lowerOdors) return s;
    map ??= lowercaseMap(odorStrs.flatMap(odorNames));
    return String(s).split(' + ').map((p) => {
      const at = p.indexOf(' @ '), name = at < 0 ? p : p.slice(0, at);
      return (map.get(name) ?? name) + (at < 0 ? '' : p.slice(at));
    }).join(' + ');
  };
}

// shows the odor table's abbreviations of `abbrevs`, all shown together, as Settings say
function abbrevShower(abbrevs) {
  let map = null;
  return (a) => {
    if (!display.lowerOdors || !a) return a;
    map ??= lowercaseMap(abbrevs.filter(Boolean));
    return map.get(a) ?? a;
  };
}

// a download's query parameter for odor names in lowercase, if Settings say so
const lowerQuery = (sep = '&') => (display.lowerOdors ? `${sep}lower=1` : '');

// what is shown already, shown again as Settings now say odors are
function displayChanged() {
  LS.set(DISPLAY_KEY, display);
  browse.viewer?._rebuild();
  if (browse.selected != null && !$('#ds-odors').hidden) browse.showOdors(browse.selected);
  reference.viewer?._rebuild();
  if (currentTab === 'headspace') headspacePage.render();
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[ch]));
}

async function api(path, { method = 'GET', json, form } = {}) {
  const init = { method, headers: {} };
  if (json !== undefined) { init.headers['content-type'] = 'application/json'; init.body = JSON.stringify(json); }
  if (form) init.body = form;
  let res;
  try { res = await fetch(path, init); } catch (e) { throw new Error(`cannot reach the server (${e.message})`); }
  checkVersion();
  let body = null;
  const text = await res.text();
  try { body = text ? JSON.parse(text) : null; } catch { body = null; }
  if (!res.ok && !(body && (body.errors || body.error))) {
    throw new Error(`${res.status} ${res.statusText}${text ? ': ' + text.slice(0, 200) : ''}`);
  }
  if (!res.ok && body && body.error && !body.errors) throw Object.assign(new Error(body.error), { status: res.status, body });
  return body;
}

// A form POSTed as api() would, its upload's progress told as it goes (onProgress(bytes
// sent, of bytes)), which fetch cannot
function postForm(path, form, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', path);
    xhr.upload.addEventListener('progress', (e) => { if (e.lengthComputable) onProgress(e.loaded, e.total); });
    xhr.addEventListener('load', () => {
      let body = null;
      try { body = xhr.responseText ? JSON.parse(xhr.responseText) : null; } catch { body = null; }
      const ok = xhr.status >= 200 && xhr.status < 300;
      if (!ok && !(body && (body.errors || body.error))) {
        reject(new Error(`${xhr.status} ${xhr.statusText}${xhr.responseText ? ': ' + xhr.responseText.slice(0, 200) : ''}`));
      } else if (!ok && body.error && !body.errors) reject(new Error(body.error));
      else resolve(body);
    });
    xhr.addEventListener('error', () => reject(new Error('cannot reach the server')));
    xhr.send(form);
  });
}

// bytes as base64, and back (typed arrays, little-endian as the server's)
function bytesB64(arr) {
  const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

function b64Bytes(b64) {
  const bin = atob(b64), bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

// clusterings of a stored dataset kept on the server, for any browser to use again (and
// after the server restarts): get(keys) -> {key: {order, merges}} of those there are, put
// stores one (both quietly doing nothing if the server cannot be reached)
function serverClusterCache(dsId) {
  return {
    async get(keys) {
      try {
        const { found } = await api(`/api/datasets/${dsId}/clusterings/lookup`, { method: 'POST', json: { keys } });
        return Object.fromEntries(Object.entries(found).map(([k, c]) => [k, {
          order: new Int32Array(b64Bytes(c.order).buffer), merges: new Float64Array(b64Bytes(c.merges).buffer) }]));
      } catch { return {}; }
    },
    put(key, { order, merges }) {
      api(`/api/datasets/${dsId}/clusterings`, { method: 'POST', json: { key, order: bytesB64(order), merges: bytesB64(merges) } }).catch(() => {});
    },
  };
}

function decodeBytes(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

function decodeValues(b64) {
  const bytes = decodeBytes(b64);
  // server writes little-endian float32; nearly every client is little-endian too
  return new Float32Array(bytes.buffer, 0, bytes.length >> 2);
}

// a reference dataset's values (or a matrix like one's), as the server sends them: all of
// them (`values_b64`), or of a matrix most of whose cells are 0, the others (`values_sparse`:
// their flat indices and values); decoded once, and kept as its `values`
function matrixValues(m) {
  if (!m.values) {
    const s = m.values_sparse;
    if (s) {
      const index = new Uint32Array(decodeBytes(s.index_b64).buffer), vals = decodeValues(s.values_b64);
      m.values = new Float32Array(m.shape[0] * m.shape[1]);
      for (let k = 0; k < index.length; k++) m.values[index[k]] = vals[k];
    } else m.values = decodeValues(m.values_b64);
  }
  return m.values;
}

function msgBox(kind, html) {
  const d = document.createElement('div');
  d.className = `msg ${kind}`;
  d.innerHTML = html;
  return d;
}
// A warning of a reference dataset's chemicals not identified (no CID or InChI), naming
// the first `n` of them (`labels`, as in its file); when there are more, all of them can
// be shown (listed once asked for) and copied, one per line. after: what to do, after it
function unidentifiedBox(warning, labels, after, n = 20) {
  const box = msgBox('warn', `<b>${esc(warning)}</b>${labels.length ? `: ${labels.slice(0, n).map(esc).join(', ')}` : ''}${labels.length > n ? ', …' : '.'} ${after}`);
  if (labels.length <= n) return box;
  const all = document.createElement('details');
  all.className = 'unidentified';
  all.innerHTML = `<summary>Show all ${labels.length.toLocaleString()}</summary>
    <div class="actions"><button type="button" class="btn small">Copy them, one per line</button><span class="status"></span></div><ol></ol>`;
  all.addEventListener('toggle', () => {
    const ol = $('ol', all);
    if (all.open && !ol.childElementCount) ol.innerHTML = labels.map((l) => `<li>${l ? esc(l) : '<span class="muted">(no label)</span>'}</li>`).join('');
  });
  $('button', all).addEventListener('click', async (e) => {
    const status = e.target.nextElementSibling;
    try { await copyText(labels.join('\n')); setStatus(status, `✓ Copied ${labels.length.toLocaleString()}`); } catch (err) {
      setStatus(status, `Could not copy them: ${err.message}`, 'error');
    }
  });
  box.appendChild(all);
  return box;
}

// why a permalink's name is refused, as the server says (permalinks.slug_problem); '' if it is not
function slugProblem(s) {
  if (!s) return 'give it a name';
  if (s.length > 80) return 'at most 80 characters';
  if (!/^[a-z0-9]+(-[a-z0-9]+)*$/.test(s)) return "only lowercase letters, digits and '-' (not at either end, nor two together)";
  if (!/[a-z]/.test(s)) return "it needs a letter (a number alone is a dataset's number)";
  return '';
}

const permalinkUrl = (slug) => `${location.origin}/d/${encodeURIComponent(slug)}`;

function listHtml(items) { return `<ul>${items.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>`; }

function fmtBytes(n) { return n < 1e6 ? `${Math.max(1, Math.round(n / 1e3))} kB` : `${(n / 1e6).toFixed(1)} MB`; }

function saveBlob(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 60_000);
}

function setStatus(el, text, kind = '') {
  el.textContent = text;
  el.title = text;
  el.classList.toggle('error', kind === 'error');
}

// Fetched (rather than a plain link) so that the wait while the server builds a large
// zip (or CSV), and any error, show up in `status`. json: POSTed, if given.
async function download(url, status, { json } = {}) {
  if (status.dataset.busy) return;
  status.dataset.busy = '1';
  setStatus(status, 'Preparing the download…');
  try {
    const res = await fetch(url, json ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(json) } : undefined);
    if (!res.ok) {
      const body = await res.json().catch(() => null);
      throw new Error(body?.error || `${res.status} ${res.statusText}`);
    }
    const total = Number(res.headers.get('content-length')) || 0;
    const reader = res.body.getReader();
    const chunks = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      setStatus(status, `Downloading… ${fmtBytes(got)}${total ? ` of ${fmtBytes(total)}` : ''}`);
    }
    const cd = res.headers.get('content-disposition') || '';
    const m = cd.match(/filename\*=utf-8''([^;]+)/i) || cd.match(/filename="?([^";]+)"?/i);
    const type = res.headers.get('content-type') || 'application/zip';
    saveBlob(new Blob(chunks, { type }), m ? decodeURIComponent(m[1]) : `download.${type.includes('csv') ? 'csv' : 'zip'}`);
    setStatus(status, '');
  } catch (e) {
    setStatus(status, `Download failed: ${e.message}`, 'error');
  } finally {
    delete status.dataset.busy;
  }
}

// navigator.clipboard needs HTTPS (or localhost); the site is usually plain HTTP
async function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(text); return; }
  const t = document.createElement('textarea');
  t.value = text;
  t.style.cssText = 'position: fixed; opacity: 0;';
  (document.fullscreenElement || document.body).appendChild(t);
  t.select();
  const ok = document.execCommand('copy');
  t.remove();
  if (!ok) throw new Error('the browser did not allow it');
}

// shows a check of a dataset's data path by its input (as from /api/tensor/check, or a
// local one; null to clear it); one with a warning is still ok
function showPathCheck(input, msg, c) {
  const warn = !!c?.ok && !!c.warning;
  input.classList.toggle('invalid', !!c && !c.ok);
  input.classList.toggle('path-warn', warn);
  msg.className = `path-msg${c ? (c.ok ? (warn ? ' warn' : ' ok') : ' bad') : ''}`;
  msg.textContent = c ? (c.ok ? c.warning || '✓ found on tensor' : c.error) : '';
}

// an uploader's name (upload form, Edit panel, Settings) is a first name alone, as the server
// checks it (metadata.first_name_problem): folders saved under 'Ann' are not found for 'Ann Smith'
const FIRST_NAME_PROBLEM = 'the name must be a first name alone, with no spaces (e.g. Ann), as the folders on tensor saved under it in Settings are found by it at upload';
const normName = (s) => (s || '').trim().replace(/\s+/g, ' ').toLowerCase();
const firstNameProblem = (name) => (normName(name).includes(' ') ? FIRST_NAME_PROBLEM : '');

// shows why a name field's value is refused in the message after it ('' to clear it)
function showNameCheck(input, problem) {
  input.classList.toggle('invalid', !!problem);
  input.nextElementSibling.className = `path-msg${problem ? ' bad' : ''}`;
  input.nextElementSibling.textContent = problem;
}

// Checks a dataset's data path as typed, then on the server (as the Settings tab checks
// folders), writing it as normalized there if it is found and no longer being typed in.
async function checkPathInput(input, msg) {
  const value = input.value.trim();
  const problem = value ? localDirProblem(value) : null;
  showPathCheck(input, msg, problem ? { ok: false, error: problem } : null);
  if (!value || problem) return;
  let c;
  try { c = await api('/api/tensor/check', { method: 'POST', json: { path: value } }); } catch { return; }
  if (input.value.trim() !== c.input) return; // changed since
  if (c.ok && document.activeElement !== input) input.value = c.path;
  showPathCheck(input, msg, c);
}

// Completion of a path on tensor as it is typed (from its top): what is in the folder typed
// so far (GET /api/tensor/list), those starting with what follows its last '/' (else
// containing it), in a list under the field. Up and Down choose one, Enter or a click takes
// it, Tab takes it too (else completes what they all start with), Escape closes the list; a
// folder taken goes on to what is in it. files: which files are offered too ('archives', or
// 'reference': those a reference dataset can be read from), else none.
const pathListings = new Map(); // `${files}|${folder}` -> {at, promise of the server's answer, value: it, once here}
const LISTED_FILES = { archives: '&archives=1', reference: '&files=reference' };
function tensorListing(folder, files) {
  const key = `${files || ''}|${folder}`, hit = pathListings.get(key);
  if (hit && Date.now() - hit.at < 60e3) return hit.promise;
  const entry = { at: Date.now(), value: undefined };
  entry.promise = api(`/api/tensor/list?path=${encodeURIComponent(folder)}${LISTED_FILES[files] || ''}`)
    .catch(() => null).then((res) => { entry.value = res; return res; });
  pathListings.set(key, entry);
  if (pathListings.size > 200) pathListings.delete(pathListings.keys().next().value);
  return entry.promise;
}

// a folder's listing, if it was read lately (as tensorListing gives it); else undefined
function cachedListing(folder, files) {
  const hit = pathListings.get(`${files || ''}|${folder}`);
  return hit && Date.now() - hit.at < 60e3 ? hit.value : undefined;
}

const pathSuggest = (() => {
  const box = document.createElement('div');
  box.className = 'path-suggest';
  box.id = 'path-suggest';
  box.setAttribute('role', 'listbox');
  box.hidden = true;
  document.body.appendChild(box);
  box.addEventListener('mousedown', (e) => e.preventDefault()); // (the field keeps the focus)
  return box;
})();

// (A field taking absolute paths on the server too says where tensor is on it, data-tensor-root:
// those under it are completed as from its top, the rest not at all.)
function wirePathComplete(input, { files = '' } = {}) {
  if (input._pathComplete) return;
  input._pathComplete = true;
  input.autocomplete = 'off';
  input.setAttribute('aria-autocomplete', 'list');
  input.setAttribute('aria-controls', pathSuggest.id);
  let seq = 0, shown = null; // {folder, items: [{name, dir}], at: the one chosen (-1: none), value: what was typed then}
  // what is typed: tensor's top as typed (`base`, if typed), then the rest (`rest`: the folder from there and what follows its last '/')
  const split = () => {
    let v = input.value.replace(/\\/g, '/'), base = '';
    const root = input.dataset.tensorRoot?.replace(/\/+$/, '');
    if (root && v.startsWith(`${root}/`)) { base = `${root}/`; v = v.slice(base.length); }
    const i = v.lastIndexOf('/');
    return { base, rest: v, folder: i < 0 ? '' : v.slice(0, i), part: v.slice(i + 1) };
  };
  const close = () => {
    shown = null;
    if (pathSuggest._owner === input) { pathSuggest.hidden = true; pathSuggest._owner = null; }
    input.setAttribute('aria-expanded', 'false');
  };
  const place = () => {
    const r = input.getBoundingClientRect();
    Object.assign(pathSuggest.style, { left: `${r.left}px`, top: `${r.bottom + 2}px`, minWidth: `${r.width}px` });
  };
  const render = () => {
    if (!shown?.items.length || document.activeElement !== input) { close(); return; }
    pathSuggest._owner = input;
    pathSuggest.innerHTML = shown.items.map((it, k) => `<div role="option" id="path-suggest-${k}" class="${k === shown.at ? 'active' : ''}"
      data-k="${k}" aria-selected="${k === shown.at}">${esc(it.name)}${it.dir ? '/' : files === 'archives' ? ' <span class="muted">archive</span>' : ''}</div>`).join('');
    pathSuggest.onclick = (e) => { const d = e.target.closest('[data-k]'); if (d) take(+d.dataset.k); };
    place();
    pathSuggest.hidden = false;
    input.setAttribute('aria-expanded', 'true');
    if (shown.at >= 0) {
      input.setAttribute('aria-activedescendant', `path-suggest-${shown.at}`);
      $(`#path-suggest-${shown.at}`)?.scrollIntoView({ block: 'nearest' });
    } else input.removeAttribute('aria-activedescendant');
  };
  const set = (value) => {
    input.value = value;
    input.dispatchEvent(new Event('input', { bubbles: true }));
  };
  const take = (k) => {
    const it = shown?.items[k];
    if (!it) return;
    const { base, folder } = split();
    set(`${base}${folder ? `${folder}/` : ''}${it.name}${it.dir ? '/' : ''}`);
    if (!it.dir) close(); // (input's listener lists what is in a folder taken)
  };
  // what is offered of a folder's listing (`res`, as tensorListing gives it) for what is typed now
  const offer = (res) => {
    const { folder, part } = split(), low = part.toLowerCase(), entries = res?.ok ? res.entries : [];
    const starts = entries.filter((e) => e.name.toLowerCase().startsWith(low));
    const items = [...starts, ...entries.filter((e) => !starts.includes(e) && low && e.name.toLowerCase().includes(low))];
    // (nothing to offer once what is typed is the one folder there is)
    shown = items.length === 1 && items[0].name === part ? null : { folder, items: items.slice(0, 300), at: -1, value: input.value };
  };
  const suggest = async () => {
    const { rest, folder } = split(), mine = ++seq;
    if (/^\s*([/~]|[A-Za-z]:)/.test(rest) || folder.split('/').includes('..')) { close(); return; }
    const res = await tensorListing(folder, files);
    if (mine !== seq) return;
    offer(res);
    render();
  };
  input.addEventListener('input', () => { clearTimeout(input._suggestTimer); input._suggestTimer = setTimeout(suggest, 80); });
  input.addEventListener('blur', close);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown' && !shown) { e.preventDefault(); suggest(); return; }
    // (typed on since the list was made, as a Tab right after typing is: made again now, from
    // the folder's listing if it was read, else none)
    if ((e.key === 'Tab' || e.key === 'Enter') && shown && shown.value !== input.value) {
      const res = cachedListing(split().folder, files);
      if (res === undefined) close(); else { seq++; offer(res); render(); }
    }
    if (!shown || pathSuggest.hidden) return;
    const n = shown.items.length;
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      // (from none, -1, through each, and round to none again)
      shown.at = ((shown.at + 1 + (e.key === 'ArrowDown' ? 1 : -1) + n + 1) % (n + 1)) - 1;
      render();
    } else if (e.key === 'Enter' && shown.at >= 0) {
      e.preventDefault(); // (not the form's submit)
      take(shown.at);
    } else if (e.key === 'Tab' && !e.shiftKey) {
      if (shown.at >= 0) { e.preventDefault(); take(shown.at); return; }
      if (n === 1) { e.preventDefault(); take(0); return; }
      // what they all start with, if it is more than is typed
      const names = shown.items.map((it) => it.name), { base, folder, part } = split();
      let common = names[0];
      for (const name of names) while (!name.toLowerCase().startsWith(common.toLowerCase())) common = common.slice(0, -1);
      if (common.length > part.length && names.every((name) => name.toLowerCase().startsWith(part.toLowerCase()))) {
        e.preventDefault();
        set(`${base}${folder ? `${folder}/` : ''}${names[0].slice(0, common.length)}`);
      }
    } else if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation(); // (not a dialog's or the page's)
      close();
    }
  });
  window.addEventListener('scroll', () => { if (pathSuggest._owner === input) place(); }, true);
  window.addEventListener('resize', () => { if (pathSuggest._owner === input) place(); });
}

// every field of a path on tensor (marked data-tensor-path; data-archives: archives too; data-files:
// which files, as wirePathComplete takes them), completed once focused
document.addEventListener('focusin', (e) => {
  if (!e.target.matches?.('input[data-tensor-path]')) return;
  const d = e.target.dataset;
  wirePathComplete(e.target, { files: d.files || ('archives' in d ? 'archives' : '') });
});

// shows a <dialog> of buttons; resolves to the value of the one chosen ('' if dismissed with Escape)
function askDialog(dialog) {
  return new Promise((resolve) => {
    dialog.returnValue = '';
    dialog.addEventListener('close', () => resolve(dialog.returnValue), { once: true });
    dialog.showModal();
  });
}

// <details class="menu"> dropdowns: onPick(button.dataset) for the chosen entry
function wireMenu(menu, onPick) {
  $$('.menu-list button', menu).forEach((b) => b.addEventListener('click', () => { menu.open = false; onPick(b.dataset); }));
}
document.addEventListener('click', (e) => { $$('details.menu[open]').forEach((m) => { if (!m.contains(e.target) && !pathSuggest.contains(e.target)) m.open = false; }); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') $$('details.menu[open]').forEach((m) => { m.open = false; }); });

// A menu at the pointer, for a right click: entries [{html, title, disabled, onPick}].
// A pick, a press elsewhere, Escape, scrolling or resizing closes it.
let closeContextMenu = () => {};
function showContextMenu(x, y, entries) {
  closeContextMenu();
  const menu = document.createElement('div');
  menu.className = 'menu-list ctx-menu';
  for (const e of entries) {
    const b = document.createElement('button');
    b.type = 'button';
    b.innerHTML = e.html;
    b.disabled = !!e.disabled;
    b.title = e.title || '';
    b.addEventListener('click', () => { closeContextMenu(); e.onPick(); });
    menu.appendChild(b);
  }
  (document.fullscreenElement || document.body).appendChild(menu); // (only that is shown, in full screen)
  const r = menu.getBoundingClientRect();
  menu.style.left = `${Math.max(4, Math.min(x, innerWidth - r.width - 4))}px`;
  menu.style.top = `${Math.max(4, Math.min(y, innerHeight - r.height - 4))}px`;
  const away = (e) => { if (!menu.contains(e.target)) closeContextMenu(); };
  const key = (e) => { if (e.key === 'Escape') closeContextMenu(); };
  const close = () => closeContextMenu();
  document.addEventListener('pointerdown', away, true);
  document.addEventListener('keydown', key);
  document.addEventListener('scroll', close, true);
  window.addEventListener('resize', close);
  window.addEventListener('blur', close);
  closeContextMenu = () => {
    menu.remove();
    document.removeEventListener('pointerdown', away, true);
    document.removeEventListener('keydown', key);
    document.removeEventListener('scroll', close, true);
    window.removeEventListener('resize', close);
    window.removeEventListener('blur', close);
    closeContextMenu = () => {};
  };
  menu.querySelector('button:not(:disabled)')?.focus();
}

// ------------------------------------------------------------- sorting helpers
function roiKey(roi) {
  return /^\d+$/.test(roi) ? [0, parseInt(roi, 10), ''] : [1, 0, roi.toLowerCase()];
}
function cmpRoi(a, b) {
  const ka = roiKey(a), kb = roiKey(b);
  return ka[0] - kb[0] || ka[1] - kb[1] || (ka[2] < kb[2] ? -1 : ka[2] > kb[2] ? 1 : 0);
}
function cmpFly(a, b) {
  return a.date < b.date ? -1 : a.date > b.date ? 1 : a.fly_num - b.fly_num;
}
// ROIs' other column levels (e.g. hemibrain): of the same fly, by them (each level in turn)
function cmpExtra(a, b) {
  for (const k of Object.keys(a.extra || {})) {
    const x = String(a.extra[k] ?? ''), y = String(b.extra?.[k] ?? '');
    const c = cmpRoi(x, y);
    if (c) return c;
  }
  return 0;
}
function odorComponents(odorStr) {
  if (odorStr === 'solvent') return [];
  return odorStr.split(' + ').map((c) => {
    const m = c.match(/^(.*?) @ (-?[\d.]+(?:e-?\d+)?)$/);
    return m ? { name: m[1].toLowerCase(), conc: parseFloat(m[2]) } : { name: c.toLowerCase(), conc: 0 };
  });
}
function cmpOdor(a, b) {
  const ca = odorComponents(a), cb = odorComponents(b);
  if (ca.length !== cb.length && (ca.length === 0 || cb.length === 0)) return ca.length - cb.length; // solvent first
  for (let i = 0; i < Math.max(ca.length, cb.length); i++) {
    if (!ca[i]) return -1; if (!cb[i]) return 1;
    if (ca[i].name !== cb[i].name) return ca[i].name < cb[i].name ? -1 : 1;
    if (ca[i].conc !== cb[i].conc) return ca[i].conc - cb[i].conc;
  }
  return 0;
}

// --------------------------------------------------------- neural data model
// data: {units, trials, values: Float32Array (units x trials)}
const flyKey = (u) => (u.date == null ? 'fly not given' : `${u.date} fly ${u.fly_num}`);
// a ROI's other column levels (e.g. 'L' of hemibrain L), as in its label: their values ('' if none)
const extraText = (u) => (u.extra ? Object.values(u.extra).join(' ') : '');
// a ROI as told apart from the others of its fly ('L 3': cell 3 of the left side), and the
// part of a fly it is of (its fly, and its other levels: 'YYYY-MM-DD fly 2 L')
const roiLabel = (u) => (extraText(u) ? `${extraText(u)} ${u.roi}` : u.roi);
const partKey = (u) => (extraText(u) ? `${flyKey(u)} ${extraText(u)}` : flyKey(u));
// a dataset's flies as a list of them says it (none: a file of ROIs alone), and its last one's date
const fliesText = (d) => (d.n_flies ? `${d.n_flies} ${d.n_flies === 1 ? 'fly' : 'flies'}` : 'flies not given');
const lastFlyText = (d) => (d.last_fly_date ? `; last fly ${esc(d.last_fly_date)}` : '');

// contiguous runs of equal key(item): [{key, start, end}]
function runsOf(items, key) {
  const out = [];
  items.forEach((it, i) => {
    const k = key(it);
    if (out.length && out[out.length - 1].key === k) out[out.length - 1].end = i + 1;
    else out.push({ key: k, start: i, end: i + 1 });
  });
  return out;
}

// conditions (panel, odor) grouped by panel, and units, in display order before any
// clustering ('ungrouped' rows use the fly order)
function neuralOrder(data, { rowOrder, roiSort, odorOrder }) {
  const { units, trials } = data;
  const condIndex = new Map();
  const conds = [];
  trials.forEach((t, j) => {
    const key = `${t.panel ?? ''}\u0000${t.odor}`;
    let c = condIndex.get(key);
    if (!c) { c = { key, panel: t.panel, odor: t.odor, trials: [] }; condIndex.set(key, c); conds.push(c); }
    c.trials.push(j);
  });
  const panelOrder = [];
  conds.forEach((c) => { if (!panelOrder.includes(c.panel)) panelOrder.push(c.panel); });
  const ordered = conds.map((c, i) => ({ c, i }));
  ordered.sort((x, y) => {
    const p = panelOrder.indexOf(x.c.panel) - panelOrder.indexOf(y.c.panel);
    if (p) return p;
    return odorOrder === 'name' ? cmpOdor(x.c.odor, y.c.odor) || x.i - y.i : x.i - y.i;
  });
  const firstRoi = new Map();
  units.forEach((u, i) => { if (!firstRoi.has(u.roi)) firstRoi.set(u.roi, i); });
  const unitIdx = units.map((u, i) => i);
  const roiCmp = (i, j) => (roiSort === 'sorted' ? cmpRoi(units[i].roi, units[j].roi) : firstRoi.get(units[i].roi) - firstRoi.get(units[j].roi));
  if (rowOrder === 'roi') unitIdx.sort((i, j) => roiCmp(i, j) || cmpFly(units[i], units[j]) || cmpExtra(units[i], units[j]) || i - j);
  else unitIdx.sort((i, j) => cmpFly(units[i], units[j]) || cmpExtra(units[i], units[j]) || roiCmp(i, j) || i - j);
  return { conds: ordered.map((x) => x.c), panelOrder, unitIdx };
}

// The order clustering starts from (ties keep it), whatever order is shown
const CLUSTER_INPUT_ORDER = { rowOrder: 'fly', roiSort: 'file', odorOrder: 'file' };
// Browse's order of ROIs to start with (as the viewer's options are at first), as Compare orders them
const ROI_ORDER = { rowOrder: 'fly', roiSort: 'file', odorOrder: 'file' };

// The items of one axis less those removed, in the order they were dragged into if they
// were. edit: {removed: Set of keys, order: [keys] or null}
function arrange(items, keyOf, { removed, order }) {
  const kept = removed.size ? items.filter((it) => !removed.has(keyOf(it))) : items.slice();
  if (!order) return kept;
  const pos = new Map(order.map((k, i) => [k, i]));
  const at = (it) => pos.get(keyOf(it)) ?? Infinity;
  return kept.map((it, i) => ({ it, i })).sort((a, b) => at(a.it) - at(b.it) || a.i - b.i).map((x) => x.it);
}

// units (in unitIdx order) x columns, each column the mean over its trials
function meanOver(values, nT, unitIdx, colTrials) {
  const nR = unitIdx.length, nC = colTrials.length;
  const out = new Float32Array(nR * nC);
  for (let r = 0; r < nR; r++) {
    const base = unitIdx[r] * nT;
    for (let c = 0; c < nC; c++) {
      const ts = colTrials[c];
      let s = 0, n = 0;
      for (let k = 0; k < ts.length; k++) { const v = values[base + ts[k]]; if (v === v) { s += v; n++; } }
      out[r * nC + c] = n ? s / n : NaN;
    }
  }
  return out;
}

// Orders ROIs and/or odors by hierarchical clustering of trial-averaged responses
// (whatever the display mode). ROIs are clustered all together, whichever fly they come
// from; odors within each panel, by their responses across all ROIs.
// input: {unitIdx, conds} (those not removed, in CLUSTER_INPUT_ORDER)
// -> {unitIdx, conds (each null unless clustered), rowTrees, colTrees, notes}
// kept: {cache (as serverClusterCache's), what: what the input is (of a stored dataset, the
// ROIs and odors left out)}, for clusterings to be looked for there first, and those made kept
async function clusterNeural(pool, data, input, o, onProgress, kept = null) {
  const { conds, unitIdx } = input;
  const nU = unitIdx.length, nC = conds.length;
  const means = meanOver(data.values, data.trials.length, unitIdx, conds.map((c) => c.trials));
  const jobs = [], plans = [], notes = [];
  const add = (plan, n, d, vectors) => {
    if (n < 2) return;
    if (n > MAX_CLUSTER_ITEMS) { notes.push(`${plan.what} not clustered (${n.toLocaleString()} is over the limit of ${MAX_CLUSTER_ITEMS.toLocaleString()})`); return; }
    const key = kept && JSON.stringify({ v: CLUSTER_VERSION, metric: o.metric, ...kept.what, axis: plan.kind, panel: plan.group.key ?? null, n });
    jobs.push({ vectors, n, d, key });
    plans.push(plan);
  };
  if (o.clusterRows) add({ kind: 'rows', group: { start: 0, end: nU }, what: 'ROIs' }, nU, nC, () => means);
  if (o.clusterCols) {
    for (const p of runsOf(conds, (c) => c.panel)) {
      const n = p.end - p.start;
      add({ kind: 'cols', group: p, what: p.key != null ? `odors of ${p.key}` : 'odors' }, n, nU, () => {
        const vecs = new Float32Array(n * nU);
        for (let c = 0; c < n; c++) for (let r = 0; r < nU; r++) vecs[c * nU + r] = means[r * nC + p.start + c];
        return vecs;
      });
    }
  }
  const found = kept && jobs.length ? await kept.cache.get(jobs.map((j) => j.key)) : {};
  const results = jobs.map((j) => (kept ? found[j.key] : null));
  const todo = jobs.map((_, k) => k).filter((k) => !results[k]);
  if (todo.length) {
    const made = await pool.run(todo.map((k) => ({ data: jobs[k].vectors(), n: jobs[k].n, d: jobs[k].d, metric: o.metric })), onProgress);
    todo.forEach((k, t) => { results[k] = made[t]; kept?.cache.put(jobs[k].key, made[t]); });
  }
  const out = { unitIdx: o.clusterRows ? unitIdx.slice() : null, conds: o.clusterCols ? conds.slice() : null, rowTrees: [], colTrees: [], notes };
  results.forEach((res, k) => {
    const plan = plans[k];
    const { start, end } = plan.group;
    const items = plan.kind === 'rows' ? unitIdx.slice(start, end) : conds.slice(start, end);
    const target = plan.kind === 'rows' ? out.unitIdx : out.conds;
    res.order.forEach((i, t) => { target[start + t] = items[i]; });
    (plan.kind === 'rows' ? out.rowTrees : out.colTrees).push({ merges: res.merges, leaves: items });
  });
  return out;
}

// Orders the rows and/or columns of a matrix (not neural data: a MatrixViewer's generic model,
// `b`) by hierarchical clustering of its values, as clusterNeural does a neural one's: its rows
// all together, its columns within each run of one group (if they have groups). rows, cols:
// indices in b of those not removed, in the order clustering starts from (ties keep it);
// names: what they are ({rows, cols}). -> {rows, cols (each null unless clustered), rowTrees,
// colTrees, notes}
async function clusterMatrix(pool, b, rows, cols, names, o, onProgress) {
  const nC = b.cols.length, jobs = [], plans = [], notes = [];
  const add = (plan, items, d, vectors) => {
    if (items.length < 2) return;
    if (items.length > MAX_CLUSTER_ITEMS) {
      notes.push(`${plan.what} not clustered (${items.length.toLocaleString()} is over the limit of ${MAX_CLUSTER_ITEMS.toLocaleString()})`);
      return;
    }
    jobs.push({ data: vectors(), n: items.length, d, metric: o.metric });
    plans.push({ ...plan, items });
  };
  // the values of items (rows or columns) across others, as vectors
  const vectorsOf = (items, others, at) => {
    const v = new Float32Array(items.length * others.length);
    items.forEach((x, a) => others.forEach((y, k) => { v[a * others.length + k] = at(x, y); }));
    return v;
  };
  if (o.clusterRows) add({ kind: 'rows', start: 0, what: names.rows }, rows, cols.length, () => vectorsOf(rows, cols, (i, j) => b.values[i * nC + j]));
  if (o.clusterCols) {
    for (const g of runsOf(cols, (j) => b.cols[j].group)) {
      const items = cols.slice(g.start, g.end);
      add({ kind: 'cols', start: g.start, what: g.key != null ? `${names.cols} of ${g.key}` : names.cols }, items, rows.length,
        () => vectorsOf(items, rows, (j, i) => b.values[i * nC + j]));
    }
  }
  const results = jobs.length ? await pool.run(jobs, onProgress) : [];
  const out = { rows: o.clusterRows ? rows.slice() : null, cols: o.clusterCols ? cols.slice() : null, rowTrees: [], colTrees: [], notes };
  results.forEach((res, k) => {
    const p = plans[k], target = p.kind === 'rows' ? out.rows : out.cols;
    res.order.forEach((i, t) => { target[p.start + t] = p.items[i]; });
    (p.kind === 'rows' ? out.rowTrees : out.colTrees).push({ merges: res.merges, leaves: p.items });
  });
  return out;
}

// order: {unitIdx, conds, panelOrder} as shown unless clustered
function buildNeuralModel(data, order, { mode, rowOrder }, clustering) {
  const { units, trials, values } = data;
  const conds = clustering?.conds ?? order.conds;
  const unitIdx = clustering?.unitIdx ?? order.unitIdx;
  const showGroups = order.panelOrder.length > 1 || order.panelOrder[0] != null;
  const cols = [], colTrials = [], condCenter = new Map();
  for (const c of conds) {
    const group = showGroups ? (c.panel ?? '(no panel)') : null;
    const start = cols.length;
    if (mode === 'trials') {
      const ts = c.trials.slice().sort((a, b) => trials[a].repeat - trials[b].repeat || a - b);
      for (const j of ts) { cols.push({ label: data.showOdor(c.odor), group, sub: trials[j].repeat, key: c.key }); colTrials.push([j]); }
    } else {
      cols.push({ label: data.showOdor(c.odor), group, sub: null, key: c.key });
      colTrials.push(c.trials);
    }
    condCenter.set(c, (start + cols.length) / 2);
  }
  const rows = unitIdx.map((i) => {
    const u = units[i];
    if (rowOrder === 'roi') return { label: partKey(u), group: u.roi, key: i };
    if (rowOrder === 'none') return { label: `${roiLabel(u)} (${flyKey(u)})`, group: null, key: i };
    return { label: roiLabel(u), group: flyKey(u), key: i };
  });
  const model = {
    rows, cols, values: meanOver(values, trials.length, unitIdx, colTrials),
    rowTitle: { fly: 'ROI', roi: 'fly', none: 'ROI (fly)' }[rowOrder],
    rowGroupTitle: { fly: 'fly', roi: 'ROI', none: null }[rowOrder],
    colTitle: 'odor', colGroupTitle: showGroups ? 'panel' : null,
    nConditions: conds.length, nPanels: order.panelOrder.length, nUnits: units.length, nTrials: trials.length,
    rowDendro: null, colDendro: null,
  };
  if (clustering?.rowTrees.length) {
    const rowOf = new Map(unitIdx.map((u, r) => [u, r + 0.5]));
    model.rowDendro = layoutDendrogram(clustering.rowTrees.map((t) => ({ merges: t.merges, leafPos: t.leaves.map((u) => rowOf.get(u)) })));
  }
  if (clustering?.colTrees.length) {
    model.colDendro = layoutDendrogram(clustering.colTrees.map((t) => ({ merges: t.merges, leafPos: t.leaves.map((c) => condCenter.get(c)) })));
  }
  return model;
}

// A chemical of a reference dataset labelled by its name or abbreviation in the odor table
// (as matched there; the abbreviation as `showAbbrev` shows it), or as in the file:
// {label, detail (the rest, for the tooltip)}. One written as datasets write odors keeps its
// concentration (`conc`).
function chemLabel(it, by, showAbbrev = (a) => a) {
  const c = it.chem, abbrev = showAbbrev(c.abbrev), at = c.conc != null ? ` @ ${c.conc}` : '';
  const named = (by === 'abbrev' && (abbrev || c.name)) || (by === 'name' && c.name);
  const label = named ? named + at : it.file;
  const others = [c.name, abbrev].filter((n) => n && n + at !== label);
  if (it.file.toLowerCase() !== label.toLowerCase() && !others.some((n) => n.toLowerCase() === it.file.toLowerCase())) others.push(`“${it.file}” in the file`);
  if (c.cid) others.push(`CID ${c.cid}`);
  if (!c.name) others.push('not in the Odors table');
  return { label, detail: others.join(' · ') };
}

// the axis of a reference dataset taken to be KCs: the other one, when one is glomeruli
// and that other is not its chemicals (null if none)
function kcAxisOf(ref) {
  const g = ref.glomeruli?.axis;
  if (!g) return null;
  const other = g === 'rows' ? 'cols' : 'rows';
  return ref.chemicals?.axis === other ? null : other;
}

// a model with the items of its `axis` (KCs) summed into one, missing values left out (a
// cell none of them has a value for, missing)
function sumOverAxis(m, axis) {
  const nC = m.cols.length, onRows = axis === 'rows', n = m[axis].length;
  const values = new Float32Array(onRows ? nC : m.rows.length);
  for (let k = 0; k < values.length; k++) {
    let sum = 0, any = false;
    for (let i = 0; i < n; i++) {
      const v = onRows ? m.values[i * nC + k] : m.values[k * nC + i];
      if (v === v) { sum += v; any = true; }
    }
    values[k] = any ? sum : NaN;
  }
  const item = { label: `sum of ${n.toLocaleString()} KC${n === 1 ? '' : 's'}`, group: null, sub: null, key: -1 };
  return { ...m, [axis]: [item], values, cellText: null, summed: n, [onRows ? 'rowGroupTitle' : 'colGroupTitle']: null };
}

// a neural model with each fly's ROIs (KCs) shown summed into one row, missing values left
// out (of each part of a fly apart, as its ROIs' other levels tell them: each side of its brain)
function sumOverFlies(m, units) {
  const nC = m.cols.length, flies = new Map();
  m.rows.forEach((r, i) => { const k = partKey(units[r.key]); flies.set(k, [...(flies.get(k) || []), i]); });
  const values = new Float32Array(flies.size * nC), rows = [];
  [...flies].forEach(([fly, idx], f) => {
    for (let c = 0; c < nC; c++) {
      let sum = 0, any = false;
      for (const i of idx) { const v = m.values[i * nC + c]; if (v === v) { sum += v; any = true; } }
      values[f * nC + c] = any ? sum : NaN;
    }
    rows.push({ label: `sum of ${idx.length.toLocaleString()} KC${idx.length === 1 ? '' : 's'}`, group: fly, key: -1 - f });
  });
  // how many flies, and by which other levels of the ROIs they were summed apart (if any)
  const shown = m.rows.map((r) => units[r.key]);
  const nFlies = new Set(shown.map(flyKey)).size;
  const by = [...new Set(shown.flatMap((u) => Object.keys(u.extra || {})))];
  return { ...m, rows, values, rowDendro: null, rowTitle: 'KCs', rowGroupTitle: 'fly', summed: m.rows.length, nFlies, summedBy: by };
}

// rows as columns and columns as rows, with their labels, titles and dendrograms
function transposeModel(m) {
  const nR = m.rows.length, nC = m.cols.length;
  const values = new Float32Array(nR * nC);
  for (let r = 0; r < nR; r++) for (let c = 0; c < nC; c++) values[c * nR + r] = m.values[r * nC + c];
  return {
    ...m, rows: m.cols, cols: m.rows, values, rowDendro: m.colDendro, colDendro: m.rowDendro, transposed: true,
    cellText: m.cellText && ((r, c) => m.cellText(c, r)),
    rowTitle: m.colTitle, rowGroupTitle: m.colGroupTitle, colTitle: m.rowTitle, colGroupTitle: m.rowGroupTitle,
  };
}

function dataRange(values, clip) {
  let vmin = Infinity, vmax = -Infinity, n = 0;
  for (let i = 0; i < values.length; i++) { const v = values[i]; if (v === v) { n++; if (v < vmin) vmin = v; if (v > vmax) vmax = v; } }
  if (!n) return { vmin: 0, vmax: 1 };
  if (!clip || n < 20) return { vmin, vmax };
  const finite = new Float32Array(n);
  for (let i = 0, k = 0; i < values.length; i++) { const v = values[i]; if (v === v) finite[k++] = v; }
  finite.sort();
  return { vmin: finite[Math.floor(0.005 * (n - 1))], vmax: finite[Math.ceil(0.995 * (n - 1))] };
}

// the range of the positive values (of a log color scale), clipped as dataRange is
function positiveRange(values, clip) {
  const pos = [];
  for (let i = 0; i < values.length; i++) { const v = values[i]; if (v > 0) pos.push(v); }
  return dataRange(Float32Array.from(pos), clip);
}

const LOG_DECADES = 3; // orders of magnitude the positive values span, at least, for a log color scale (when 'auto')

// How values are shown on a sequential color scale, as chosen (`scale`: 'auto', 'linear' or
// 'log'), and as 'auto' would show them: {scale, auto}, each 'linear', 'log' or 'log1p'. Auto
// is log if none are negative and the positive ones span `LOG_DECADES` or more, or the data
// says so (`preferred` 'log': LOTUS's counts). On a log scale, counts (none negative nor
// fractional, some 0) are 'log1p': of 1 + each, so 0 is apart from 1; else it is 'log'.
function seqScale(values, scale, preferred = null) {
  let lo = Infinity, hi = 0, negative = false, zero = false, whole = true;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v < 0) negative = true;
    else if (v > 0) { if (v < lo) lo = v; if (v > hi) hi = v; } else if (v === 0) zero = true;
    if (whole && v !== Math.round(v) && v === v) whole = false;
  }
  const log = !negative && zero && whole ? 'log1p' : 'log';
  const auto = hi > 0 && !negative && (preferred === 'log' || hi / lo >= 10 ** LOG_DECADES) ? log : 'linear';
  return { scale: scale === 'auto' ? auto : scale === 'log' && hi > 0 ? log : 'linear', auto };
}

// the indices of an axis's items sorted by their values over those of the other axis given
// (`valueAt(item, other)`): the highest mean, or largest (`how`: 'mean' | 'max'), first,
// those with none last; within their groups, in the order the groups come
function sortedByValues(idx, items, others, valueAt, how) {
  const score = new Map();
  for (const i of idx) {
    let s = how === 'max' ? -Infinity : 0, n = 0;
    for (const j of others) {
      const v = valueAt(i, j);
      if (v === v) { n++; s = how === 'max' ? Math.max(s, v) : s + v; }
    }
    score.set(i, n ? (how === 'max' ? s : s / n) : -Infinity);
  }
  const groupRank = new Map();
  for (const i of idx) if (!groupRank.has(items[i].group)) groupRank.set(items[i].group, groupRank.size);
  const byScore = (a, b) => (score.get(a) === score.get(b) ? 0 : score.get(b) > score.get(a) ? 1 : -1);
  return [...idx].sort((a, b) => groupRank.get(items[a].group) - groupRank.get(items[b].group) || byScore(a, b) || a - b);
}

// ------------------------------------------------------------- matrix viewer
// Edits of a viewer's rows and columns, kept for each matrix shown until reset: keys
// removed, and the order they were dragged into. For neural data, rows are the units and
// columns the odors, however they are shown.
const newEdits = () => ({ rows: { removed: new Set(), order: null }, cols: { removed: new Set(), order: null } });

// the clustering last chosen for a kind of viewer other than neural data's (`MatrixViewer.kind`):
// kept apart by kind, as neural data's is kept as it was before others could be clustered
const clusteredOf = (saved, kind) => ({ clusterRows: !!saved.clustered?.[kind]?.rows, clusterCols: !!saved.clustered?.[kind]?.cols });

class MatrixViewer {
  // cells: [width, height] of this viewer's cells to start with, not those of every viewer;
  // asUploaded: odors as named in the data, whatever Settings say (the upload preview);
  // similarity: whether it can show the odors' similarities to each other in place of the data
  // (its odors being its columns: those of neural data, of a model run's spike counts)
  constructor(container, { kind = 'neural', cells = null, asUploaded = false, similarity = false } = {}) {
    this.container = container;
    this.kind = kind;
    this.asUploaded = asUploaded;
    this.similarity = similarity;
    this.kc = false; // whether it shows KCs: then its ROIs marked bad can be hidden
    this.hideBad = false; // whether they are (for each new matrix, if it has any)
    container.classList.add('viewer');
    container.innerHTML = '';
    container.appendChild($('#viewer-toolbar').content.cloneNode(true));
    this.toolbar = $('.vt', container);
    this.wrap = document.createElement('div');
    this.wrap.className = 'hm-wrap';
    container.appendChild(this.wrap);
    this.hint = document.createElement('div');
    this.hint.className = 'vt-hint';
    container.appendChild(this.hint);
    this.heatmap = new Heatmap(this.wrap, {
      onReorder: (axis, keys) => this._reorder(axis, keys),
      onLabelMenu: (info) => this._labelMenu(info),
      onLabelRemove: ({ axis, keys }) => this._remove(axis, keys),
      onHover: (info) => this._linkHover(info),
    });
    this.heatmap.scroll.addEventListener('scroll', () => this._linkScroll(), { passive: true });
    this.colorbar = $('.colorbar', container);
    window.addEventListener('olfdb-theme', () => { if (this.lut) drawColorbar(this.colorbar, this.lut, this.norm); });
    this.colorbarLabel = $('.colorbar-label', container);
    this.responseCalc = null; // how the responses shown were calculated (as entered at upload), the colorbar's label
    const saved = LS.get('olfdb.viewer', {});
    this.opts = Object.assign(
      {
        mode: 'average', rowOrder: 'fly', roiSort: 'file', odorOrder: 'file', clusterRows: false, clusterCols: false, metric: 'correlation',
        cellW: 16, cellH: 16, colormap: 'oklab-div', range: 'twoslope', clip: false, chemLabels: 'name', sumKCs: false, hideControls: false,
        scale: 'auto', sortRows: 'file', sortCols: 'file', simMetric: 'pearson',
      },
      saved,
      { transpose: !!saved.transposed?.[kind] },
      kind === 'neural' ? {} : clusteredOf(saved, kind),
      cells ? { cellW: cells[0], cellH: cells[1] } : {},
      { scale: 'auto' }, // (as chosen for each matrix shown, see `_scaleFor`)
      { show: 'data' }, // (or 'sim': the odors' similarities, `_simModel`)
    );
    if (!(this.opts.simMetric in SIMILARITIES)) this.opts.simMetric = 'pearson';
    $('[data-role=sim]', this.toolbar).hidden = !similarity;
    $('select[data-opt=simMetric]', this.toolbar).innerHTML = Object.entries(SIMILARITIES).map(([k, x]) => `<option value="${k}">${esc(x.label)}</option>`).join('');
    this._simCache = null; // {input, nR, nC, metric, values}: the similarities last worked out (`_simModel`)
    this.ownCells = !!cells;
    this.tableExport = null; // () => {text, name}: the CSV the export menu offers, if any
    this.data = null;
    this.source = null; // the payload shown
    this.edits = newEdits();
    this.editsOf = new WeakMap(); // by payload, for when it is shown again
    this.title = '';
    this.fileStem = 'heatmap';
    this.clusterPool = new ClusterPool();
    this.clusterCache = new Map();
    this._seq = 0;
    this.onShow = null; // called once the matrix is drawn (as shown, or with cells of another size)
    // (axis, item) -> more entries of a label's menu ({html, onPick}), axis that of the
    // matrix as given (the same whether or not it is shown transposed)
    this.labelMenuExtra = null;
    // {others, cols}: viewers of the same rows in the same order (and with cols, the same
    // columns), shown beside this one: rows moved, removed or reset, cell sizes, transposing,
    // chemical labels and scrolling are kept the same in all, and what is hovered is marked
    this.linked = null;
    this._wire();
    this._syncControls();
  }

  _wire() {
    const tb = this.toolbar;
    $$('[data-mode]', tb).forEach((b) => b.addEventListener('click', () => { this.opts.mode = b.dataset.mode; this._syncToolbar(); this._rebuild(); }));
    $$('select[data-opt]', tb).forEach((s) => s.addEventListener('change', () => {
      this.opts[s.dataset.opt] = s.value;
      // an order chosen here replaces the one dragged into
      if (s.dataset.opt === 'rowOrder' || s.dataset.opt === 'roiSort') this.edits.rows.order = null;
      if (s.dataset.opt === 'odorOrder') this.edits.cols.order = null;
      if (s.dataset.opt === 'sortRows' || s.dataset.opt === 'sortCols') this.edits[this._editAxis(s.dataset.opt === 'sortRows' ? 'rows' : 'cols')].order = null;
      // (similarities colored as diverging values, and the data again as before)
      if (s.dataset.opt === 'show') {
        if (this.kind !== 'neural') this._genericColormap();
        this._syncToolbar();
        this._syncEnabled();
      }
      this._save();
      this._rebuild();
      if (s.dataset.opt === 'chemLabels') this._toLinked({ chemLabels: s.value });
    }));
    for (const k of ['cellW', 'cellH']) {
      const range = $(`input[data-opt=${k}]`, tb);
      range.addEventListener('input', () => {
        this.opts[k] = +range.value;
        $(`[data-out=${k}]`, tb).textContent = range.value;
        this._save();
        this.heatmap.setOptions({ cellW: this.opts.cellW, cellH: this.opts.cellH });
        this.onShow?.();
        this._toLinked({ [k]: this.opts[k] });
      });
    }
    $$('input[type=checkbox][data-opt]', tb).forEach((cb) => cb.addEventListener('change', () => {
      this.opts[cb.dataset.opt] = cb.checked;
      // KCs' binary values summed are counts, colored as such (and back)
      if (cb.dataset.opt === 'sumKCs' && COLORMAPS[this.opts.colormap]?.kind !== this._valueKind()) {
        this._genericColormap();
        this._syncToolbar();
      }
      this._save();
      this._syncEnabled();
      this._rebuild();
      if (cb.dataset.opt === 'transpose') this._toLinked({ transpose: cb.checked });
    }));
    $('[data-role=reset]', tb).addEventListener('click', () => { Object.assign(this.edits, newEdits()); this._rebuild(); this._linkEdits(); });
    $('[data-bad]', tb).addEventListener('change', (e) => { this.hideBad = e.target.checked; this._rebuild(); });
    $('[data-role=controls]', tb).addEventListener('click', () => {
      this.opts.hideControls = !this.opts.hideControls;
      this._save();
      this._syncControls();
      this._toLinked({ hideControls: this.opts.hideControls });
      this.onShow?.();
    });
    $('[data-role=fullscreen]', tb).addEventListener('click', () => this.toggleFullscreen());
    this.container._viewer = this; // (for full screen changes: see below the class)
    wireMenu($('[data-role=export]', tb), ({ export: format }) => this.exportFigure(format));
  }

  _save() {
    const o = this.opts, saved = LS.get('olfdb.viewer', {}), neural = this.kind === 'neural';
    LS.set('olfdb.viewer', {
      cellW: this.ownCells ? saved.cellW : o.cellW, cellH: this.ownCells ? saved.cellH : o.cellH, colormap: o.colormap, range: o.range, rowOrder: o.rowOrder, roiSort: o.roiSort, odorOrder: o.odorOrder,
      // (neural data's clustering as before; that of other kinds of matrix kept apart, by kind)
      clusterRows: neural ? o.clusterRows : saved.clusterRows, clusterCols: neural ? o.clusterCols : saved.clusterCols,
      clustered: neural ? saved.clustered : { ...saved.clustered, [this.kind]: { rows: o.clusterRows, cols: o.clusterCols } },
      metric: o.metric, chemLabels: o.chemLabels, sumKCs: o.sumKCs, simMetric: o.simMetric,
      hideControls: o.hideControls, transposed: { ...saved.transposed, [this.kind]: o.transpose }, sortRows: o.sortRows,
      sortCols: o.sortCols, scales: { ...saved.scales, [this.fileStem]: o.scale === 'auto' ? undefined : o.scale },
    });
  }

  // the Scale chosen for a matrix (by its file stem), else auto: a choice is kept for the
  // matrix it was made for (as log for LOTUS's counts would make MetaCyc's 0, 0.5 and 1 its 0.5 to 1)
  _scaleFor(fileStem) {
    const s = LS.get('olfdb.viewer', {}).scales?.[fileStem];
    return s === 'log' || s === 'linear' ? s : 'auto';
  }

  _setKind(kind) {
    if (kind === this.kind) return;
    this.kind = kind;
    const saved = LS.get('olfdb.viewer', {});
    this.opts.transpose = !!saved.transposed?.[kind];
    Object.assign(this.opts, kind === 'neural' ? { clusterRows: !!saved.clusterRows, clusterCols: !!saved.clusterCols } : clusteredOf(saved, kind));
  }

  _syncToolbar() {
    const tb = this.toolbar, o = this.opts;
    $$('[data-mode]', tb).forEach((b) => b.classList.toggle('active', b.dataset.mode === o.mode));
    const neural = this.kind === 'neural';
    for (const role of ['mode', 'rows', 'cols']) $(`[data-role=${role}]`, tb).hidden = !neural;
    const cg = $('[data-role=cluster]', tb), cl = neural ? { rows: 'ROIs', cols: 'odors' } : this.data?.cluster;
    cg.hidden = !cl;
    cg.dataset.neural ??= cg.title;
    if (cl) {
      $('[data-role=cluster-rows]', cg).textContent = cl.rows;
      $('[data-role=cluster-cols]', cg).textContent = cl.cols;
      cg.title = neural ? cg.dataset.neural : `Hierarchical clustering (average linkage) of the values, of the ${cl.rows} and ${cl.cols} not removed
        (whatever order they are shown in). ${cl.rows[0].toUpperCase() + cl.rows.slice(1)} are clustered all together (shown ungrouped while this is
        on), ${cl.cols} within each group of them, if they have groups.`;
    }
    $('[data-role=chem]', tb).hidden = neural || !this.data?.chemAxis;
    $('[data-role=sort]', tb).hidden = neural;
    $('[data-role=kc]', tb).hidden = neural ? !this.kc : !this.data?.kcAxis;
    $('[data-role=kc]', tb).title = neural ? "Each fly's KCs summed into one row (those not removed or hidden; missing values left out); a row for each part of a fly its ROIs' other column levels tell apart (e.g. each side of its brain)"
      : 'Of a table of glomeruli by something other than odors, that other axis is taken to be KCs: summed, each glomerulus\'s '
        + 'values over the KCs not removed (missing values left out)';
    const nBad = this._nBad(), bad = $('[data-bad]', tb);
    $('[data-role=bad]', tb).hidden = !this.kc;
    bad.checked = this.hideBad && nBad > 0;
    bad.disabled = !nBad;
    $('[data-out=bad]', tb).textContent = nBad ? `(${nBad.toLocaleString()})` : '(none marked)';
    const mapKind = this._valueKind();
    const cmSel = $('select[data-opt=colormap]', tb);
    const maps = colormapsOfKind(mapKind);
    cmSel.innerHTML = maps.map((m) => `<option value="${m.id}">${esc(m.label)}</option>`).join('');
    if (!maps.some((m) => m.id === o.colormap)) o.colormap = maps[0].id;
    cmSel.value = o.colormap;
    $('[data-role=range]', tb).hidden = mapKind !== 'diverging';
    $('[data-role=scale]', tb).hidden = mapKind !== 'sequential';
    $('input[data-opt=clip]', tb).parentElement.hidden = mapKind === 'binary';
    $('input[data-opt=transpose]', tb).parentElement.title = neural ? 'Odors as rows and ROIs as columns' : 'Rows as columns and columns as rows';
    for (const k of ['rowOrder', 'roiSort', 'odorOrder', 'metric', 'range', 'chemLabels', 'scale', 'sortRows', 'sortCols', 'show', 'simMetric']) { const s = $(`select[data-opt=${k}]`, tb); if (s) s.value = o[k]; }
    for (const k of ['cellW', 'cellH']) { $(`input[data-opt=${k}]`, tb).value = o[k]; $(`[data-out=${k}]`, tb).textContent = o[k]; }
    this._syncControls();
    $$('input[type=checkbox][data-opt]', tb).forEach((cb) => { cb.checked = !!o[cb.dataset.opt]; });
    this._syncEnabled();
  }

  // the controls above the matrix shown or hidden, as chosen (all but its colorbar and status line)
  _syncControls() {
    this.container.classList.toggle('controls-hidden', !!this.opts.hideControls);
    $('[data-role=controls]', this.toolbar).textContent = this.opts.hideControls ? 'Show controls' : 'Hide controls';
  }

  // the viewer filling the screen (the browser's full screen, else its window), or back
  toggleFullscreen() {
    const el = this.container;
    if (document.fullscreenElement === el) document.exitFullscreen();
    else if (el.classList.contains('full-window')) this._fullWindow(false);
    else if (el.requestFullscreen) el.requestFullscreen().catch(() => this._fullWindow(true));
    else this._fullWindow(true);
  }

  _fullWindow(on) {
    this.container.classList.toggle('full-window', on);
    this._syncFullscreen();
  }

  _syncFullscreen() {
    const full = document.fullscreenElement === this.container || this.container.classList.contains('full-window');
    $('[data-role=fullscreen]', this.toolbar).textContent = full ? 'Exit full screen' : 'Full screen';
  }

  // orderings that clustering replaces are disabled while it is on (rows show as
  // ungrouped then; the chosen grouping comes back when ROI clustering is turned off)
  _syncEnabled() {
    const tb = this.toolbar, o = this.opts;
    const rows = $('select[data-opt=rowOrder]', tb), roi = $('select[data-opt=roiSort]', tb), odor = $('select[data-opt=odorOrder]', tb);
    const summing = this.kind === 'neural' && this._summing();
    const summed = this.kind !== 'neural' && this._summing() ? this.data.kcAxis : null; // (its KCs summed: not clustered)
    rows.disabled = roi.disabled = o.clusterRows || summing;
    rows.value = o.clusterRows && !summing ? 'none' : summing ? 'fly' : o.rowOrder;
    odor.disabled = o.clusterCols;
    rows.title = roi.title = summing ? "Each fly's KCs are summed" : o.clusterRows ? 'ROIs are ordered by the clustering, across all flies' : '';
    const clusterRows = $('input[data-opt=clusterRows]', tb), clusterCols = $('input[data-opt=clusterCols]', tb);
    clusterRows.disabled = summing || summed === 'rows';
    clusterCols.disabled = summed === 'cols';
    clusterRows.parentElement.title = summing ? "Each fly's KCs are summed" : summed === 'rows' ? 'They are summed' : '';
    clusterCols.parentElement.title = summed === 'cols' ? 'They are summed' : '';
    odor.title = o.clusterCols ? 'odors are ordered by the clustering' : '';
    $('select[data-opt=metric]', tb).disabled = !(o.clusterRows || o.clusterCols);
    $('select[data-opt=simMetric]', tb).disabled = !this._simOn();
    $('[data-role=rows-label]', tb).textContent = o.transpose ? 'Columns' : 'Rows';
    // (an axis shared with a linked viewer keeps its order; the columns of a square matrix, its rows')
    for (const [opt, axis] of [['sortRows', 'rows'], ['sortCols', 'cols']]) {
      const sel = $(`select[data-opt=${opt}]`, tb), shared = this._sharedAxis(this._editAxis(axis));
      const mirrored = opt === 'sortCols' && !!this.data?.square;
      const clustered = this.kind !== 'neural' && !!this._clusterOpts()[this._editAxis(axis) === 'rows' ? 'clusterRows' : 'clusterCols'];
      sel.disabled = shared || mirrored || clustered;
      sel.title = mirrored ? 'In the order of the rows (the same, in the same order)' : shared ? 'In the order of the matrix beside it'
        : clustered ? 'In the order of the clustering' : '';
    }
  }

  // title: for the exported figure's metadata; fileStem: its file name; kc: whether it is of KCs;
  // serverCache: where its clusterings are kept (as serverClusterCache's: of a stored dataset);
  // responseCalc: how its responses were calculated (`setResponseCalc`)
  setNeuralData(payload, { title = '', fileStem = 'heatmap', kc = false, serverCache = null, responseCalc = null } = {}) {
    this._setKind('neural');
    this.kc = kc;
    this.serverCache = serverCache;
    this.setResponseCalc(responseCalc);
    if (payload !== this.source) {
      this.source = payload;
      this.hideBad = payload.units.some((u) => u.bad);
      this.data = { units: payload.units, trials: payload.trials, values: decodeValues(payload.values_b64),
        showOdor: this.asUploaded ? shortConcs : odorShower(payload.trials.map((t) => t.odor)) };
      this._editsFor(payload);
      this.clusterCache.clear();
    }
    this.title = title;
    this.fileStem = fileStem;
    this.opts.scale = this._scaleFor(fileStem);
    this.opts.colormap = this.opts.colormap in COLORMAPS && COLORMAPS[this.opts.colormap].kind === 'diverging' ? this.opts.colormap : 'oklab-div';
    this._syncToolbar();
    this._rebuild();
  }

  // ref: a reference dataset (as from /api/reference/<id>), or a matrix like one with its
  // `values` (Float32Array) given, and `square` if its columns are its rows (e.g. odor–odor
  // similarities: then in one order, the rows', grouped as they are, and moved or removed
  // together), its values distances if its `pairwise` is 'distance' or its meta's
  // `distance` is set (colored apart, see `_genericColormap`); kind: of the viewer, for its
  // transposing kept apart; responseCalc: of a dataset's responses, how they were
  // calculated (`setResponseCalc`)
  // it can be clustered (by rows and/or columns, as neural data can) if it says what its rows and
  // columns are: `cluster` ({rows, cols}, e.g. 'KCs' and 'odors'); its meta's `colormap`: the
  // sequential one to start with, and `row_group_label`, `col_group_label`: what its rows' and
  // columns' groups are ('group' if not said). Its columns' groups, if any, come each together.
  // Its rows and columns marked `bad` (ROIs not to be used) are hidden, if it is of KCs (`kc`), as chosen.
  setGenericData(ref, { title = '', fileStem = 'heatmap', kind: viewerKind = 'generic', kc = false, responseCalc = null } = {}) {
    this._setKind(viewerKind);
    this.title = title;
    this.fileStem = fileStem;
    this.opts.scale = this._scaleFor(fileStem);
    this.kc = kc;
    this.setResponseCalc(responseCalc);
    if (ref !== this.source) {
      this.source = ref;
      this.clusterCache = new Map();
      this.hideBad = ref.cols.some((c) => c.bad) || ref.rows.some((r) => r.bad);
      this._editsFor(ref);
      const values = matrixValues(ref), square = !!ref.square, nC = ref.cols.length;
      const hasGroups = ref.rows.some((r) => r.group != null), colGroups = !square && ref.cols.some((c) => c.group != null);
      let rows = ref.rows.map((r, i) => ({ label: r.label, group: hasGroups ? (r.group ?? '') : null, chem: r.chem, detail: r.detail, bad: r.bad, i }));
      let vals = values;
      if (hasGroups) {
        const first = new Map();
        rows.forEach((r) => { if (!first.has(r.group)) first.set(r.group, r.i); });
        rows = rows.slice().sort((a, b) => first.get(a.group) - first.get(b.group) || a.i - b.i);
      }
      const colIdx = square ? rows.map((r) => r.i) : ref.cols.map((_, j) => j);
      if (hasGroups || square) {
        vals = new Float32Array(values.length);
        rows.forEach((r, k) => colIdx.forEach((j, l) => { vals[k * nC + l] = values[r.i * nC + j]; }));
      }
      this.data = {
        square,
        distance: ref.pairwise === 'distance' || !!ref.meta.distance,
        meta: ref.meta,
        chemAxis: ref.chemicals?.matched ? ref.chemicals.axis : null,
        kcAxis: 'kcAxis' in ref ? ref.kcAxis : kcAxisOf(ref),
        cluster: ref.cluster || null, // {rows, cols}: what they are, of one that can be clustered
        model: {
          rows: rows.map((r) => ({ label: r.label, group: r.group, key: r.i, file: r.label, chem: r.chem, detail: r.detail, bad: r.bad })),
          cols: colIdx.map((j, l) => {
            const c = ref.cols[j];
            return { label: c.label, group: square ? rows[l].group : colGroups ? (c.group ?? '') : null, sub: null, key: j, file: c.label, chem: c.chem, detail: c.detail, bad: c.bad };
          }),
          values: vals,
          cellText: ref.cellText, // (row, col) of the matrix as given: text to write in that cell
          rowTitle: ref.meta.row_label || 'row',
          rowGroupTitle: hasGroups ? ref.meta.row_group_label || 'group' : null,
          colTitle: ref.meta.col_label || 'column',
          colGroupTitle: square && hasGroups ? ref.meta.row_group_label || 'group' : colGroups ? ref.meta.col_group_label || 'group' : null,
        },
      };
    }
    this._genericColormap();
    this._syncToolbar();
    this._rebuild();
  }

  // what the status line says of the ROIs marked bad, while they are hidden
  _badNote() {
    const n = this.kc && this.hideBad ? this._nBad() : 0;
    return n ? `${n.toLocaleString()} ROI${n === 1 ? '' : 's'} marked bad hidden` : '';
  }

  // whether it is of KCs, now known otherwise (the upload form's coding unit)
  setKc(kc) {
    if (kc === this.kc) return;
    this.kc = kc;
    this._syncToolbar();
    this._rebuild();
  }

  // the ROIs marked bad (of neural data, its units; else its rows and columns)
  _nBad() {
    if (!this.data) return 0;
    return (this.kind === 'neural' ? this.data.units : [...this.data.model.rows, ...this.data.model.cols]).filter((x) => x.bad).length;
  }

  // the edits of the rows, with the units marked bad removed too while they are hidden
  _rowEdits() {
    const { rows } = this.edits;
    if (!(this.kc && this.hideBad) || this.kind !== 'neural') return rows;
    const removed = new Set(rows.removed);
    this.data.units.forEach((u, i) => { if (u.bad) removed.add(i); });
    return { removed, order: rows.order };
  }

  // whether KCs are summed over (as chosen, if there are any)
  _summing() { return !!(this.opts.sumKCs && (this.kind === 'neural' ? this.kc : this.data?.kcAxis)); }

  // the kind of values shown, as colormaps are of: KCs' binary values summed are counts
  _valueKind() {
    if (this.kind === 'neural' || this._simOn()) return 'diverging';
    const kind = this.data?.meta?.kind || 'sequential';
    return kind === 'binary' && this._summing() ? 'sequential' : kind;
  }

  // the colormap of a matrix (not neural data) to start with: of its kind of values, the
  // sequential one last chosen for one; of distances, kept apart from the others' (the
  // lowest the brightest, unlike viridis, to start with)
  _genericColormap() {
    const kind = this._valueKind(), seq = this._seqKey();
    this.opts.colormap = kind === 'binary' ? 'binary' : kind === 'diverging' ? 'oklab-div'
      : COLORMAPS[this.opts[seq]]?.kind === 'sequential' ? this.opts[seq]
        : COLORMAPS[this.data?.meta?.colormap]?.kind === 'sequential' ? this.data.meta.colormap : this.data?.distance ? 'plasma-r' : 'viridis';
  }

  // the option of the sequential colormap last chosen for a matrix like the one shown
  _seqKey() { return this.data?.distance ? 'colormapDist' : 'colormapSeq'; }

  _editsFor(payload) {
    if (!this.editsOf.has(payload)) this.editsOf.set(payload, newEdits());
    this.edits = this.editsOf.get(payload);
  }

  // Of a matrix (not neural data), what is shown, for a download of it as shown: the keys of
  // its rows and columns (as given to setGenericData: their indices there) in the order they
  // are drawn (of an axis summed over, null: all of them), and whether it is transposed;
  // null if none is shown
  shownKeys() {
    const m = this.model?.sim ? this.model.sim.of : this.model; // (of the similarities, the data they are of, untransposed)
    if (!m || !this.data || this.kind === 'neural') return null;
    const keys = (items) => (items.some((it) => !(it.key >= 0)) ? null : items.map((it) => it.key));
    const [rows, cols] = m.transposed ? [m.cols, m.rows] : [m.rows, m.cols];
    return { rows: keys(rows), cols: keys(cols), transpose: !!m.transposed };
  }

  // the matrix less the rows and columns removed, in the order they were dragged into,
  // its chemicals labelled as chosen, and its KCs (those not removed) summed if chosen; the
  // columns of a square matrix as its rows
  _genericModel() {
    const b = this.data.model, nC = b.cols.length, square = this.data.square;
    const hidden = (j) => this.kc && this.hideBad && b.cols[j].bad, hiddenRow = (i) => this.kc && this.hideBad && b.rows[i].bad;
    let rowIdx = b.rows.map((_, i) => i), colIdx = b.cols.map((_, j) => j);
    // sorted by their values over those of the other axis shown, as chosen for the axis they are shown on
    const [byRows, byCols] = square ? [this.opts.sortRows, 'file'] : this.opts.transpose ? [this.opts.sortCols, this.opts.sortRows] : [this.opts.sortRows, this.opts.sortCols];
    const keptRows = rowIdx.filter((i) => !this.edits.rows.removed.has(b.rows[i].key) && !hiddenRow(i));
    const keptCols = colIdx.filter((j) => !this.edits.cols.removed.has(b.cols[j].key) && !hidden(j));
    if (byRows !== 'file' && !this._sharedAxis('rows')) rowIdx = sortedByValues(rowIdx, b.rows, keptCols, (i, j) => b.values[i * nC + j], byRows);
    if (byCols !== 'file' && !this._sharedAxis('cols')) colIdx = sortedByValues(colIdx, b.cols, keptRows, (j, i) => b.values[i * nC + j], byCols);
    // (of an axis clustered, the clustering's order: of those not removed, as made by `_clusterGeneric`)
    const cl = this.clustering;
    const rows = (cl?.rows ?? arrange(rowIdx, (i) => b.rows[i].key, this.edits.rows)).filter((i) => !hiddenRow(i));
    const cols = square ? rows : (cl?.cols ?? arrange(colIdx, (j) => b.cols[j].key, this.edits.cols)).filter((j) => !hidden(j));
    // (as given, if none are removed or moved: not copied, as it may be large)
    const same = rows.length === b.rows.length && cols.length === nC && rows.every((i, r) => i === r) && cols.every((j, c) => j === c);
    const values = same ? b.values : new Float32Array(rows.length * cols.length);
    if (!same) rows.forEach((i, r) => { cols.forEach((j, c) => { values[r * cols.length + c] = b.values[i * nC + j]; }); });
    const showAbbrev = abbrevShower([...b.rows, ...b.cols].map((it) => it.chem?.abbrev));
    const label = (it) => (it.chem ? { ...it, ...chemLabel(it, this.opts.chemLabels, showAbbrev) } : it);
    // (rows clustered all together are shown ungrouped, each with its group after its label)
    const ungroup = (it) => ({ ...it, group: null, label: it.group != null && it.group !== '' ? `${it.label} (${it.group})` : it.label });
    const dendro = (trees, items) => {
      if (!trees?.length) return null;
      const pos = new Map(items.map((x, k) => [x, k + 0.5]));
      return layoutDendrogram(trees.map((t) => ({ merges: t.merges, leafPos: t.leaves.map((x) => pos.get(x)) })));
    };
    const m = { ...b, rows: rows.map((i) => (cl?.rows ? ungroup(label(b.rows[i])) : label(b.rows[i]))), cols: cols.map((j) => label(b.cols[j])), values,
      cellText: b.cellText && ((r, c) => b.cellText(b.rows[rows[r]].key, b.cols[cols[c]].key)),
      rowGroupTitle: cl?.rows ? null : b.rowGroupTitle, rowDendro: dendro(cl?.rowTrees, rows), colDendro: dendro(cl?.colTrees, cols) };
    return this._summing() ? sumOverAxis(m, this.data.kcAxis) : m;
  }

  // the clustering chosen for a matrix (not neural data) that can be clustered, but of an axis
  // whose KCs are summed: {clusterRows, clusterCols, metric}
  _clusterOpts() {
    const o = this.opts, summed = this._summing() ? this.data.kcAxis : null;
    if (!this.data?.cluster) return { clusterRows: false, clusterCols: false, metric: o.metric };
    return { clusterRows: !!o.clusterRows && summed !== 'rows', clusterCols: !!o.clusterCols && summed !== 'cols', metric: o.metric };
  }

  // Of a matrix (not neural data) that can be clustered, its clustering as chosen (this.clustering,
  // used by `_genericModel`; null if none), made if need be: of its rows and columns not removed,
  // from the order they are given in, whatever order is shown; the matrix shown unclustered
  // meanwhile, with its progress, if that takes more than a moment. Notes of it added to `notes`.
  // False if another rebuild began meanwhile.
  async _clusterGeneric(seq, notes) {
    this.clustering = null;
    const o = this._clusterOpts();
    if (!o.clusterRows && !o.clusterCols) return true;
    const b = this.data.model, hidden = (j) => this.kc && this.hideBad && b.cols[j].bad;
    const rows = b.rows.map((_, i) => i).filter((i) => !this.edits.rows.removed.has(b.rows[i].key) && !(this.kc && this.hideBad && b.rows[i].bad));
    const cols = b.cols.map((_, j) => j).filter((j) => !this.edits.cols.removed.has(b.cols[j].key) && !hidden(j));
    const key = [o.clusterRows, o.clusterCols, o.metric, rows.join(','), cols.join(',')].join('|');
    let cl = this.clusterCache.get(key);
    if (!cl) {
      let shown = false, progress = 'clustering…';
      const timer = setTimeout(() => {
        if (seq !== this._seq) return;
        shown = true;
        this._show(this._genericModel(), progress);
      }, 150);
      try {
        cl = await clusterMatrix(this.clusterPool, b, rows, cols, this.data.cluster, o, ({ distances, linkage }) => {
          progress = distances < 1 ? `clustering… distances ${Math.floor(distances * 100)}%` : `clustering… linkage ${Math.floor(linkage * 100)}%`;
          if (shown && seq === this._seq) this._setNote(progress);
        });
        this.clusterCache.set(key, cl);
      } catch (e) {
        if (e.cancelled) return false;
        notes.push(`clustering failed: ${e.message}`);
      } finally {
        clearTimeout(timer);
      }
      if (seq !== this._seq) return false;
    }
    if (!cl) return true;
    this.clustering = cl;
    notes.push(...cl.notes);
    if (cl.rowTrees.length || cl.colTrees.length) notes.unshift(`clustered by ${o.metric === 'euclidean' ? 'Euclidean distance' : 'correlation'}`);
    return true;
  }

  async _rebuild() {
    if (!this.data) return;
    const seq = ++this._seq;
    this._syncEdits();
    // ROI clustering pools the ROIs of every fly, so the rows are then not grouped
    const summing = this.kind === 'neural' && this._summing();
    const o = summing ? { ...this.opts, clusterRows: false, rowOrder: 'fly' } : this.opts.clusterRows ? { ...this.opts, rowOrder: 'none' } : this.opts;
    const build = (cl) => { const m = buildNeuralModel(this.data, order, o, cl); return summing ? sumOverFlies(m, this.data.units) : m; };
    if (this.kind !== 'neural') {
      if (COLORMAPS[o.colormap]?.kind === 'sequential') { this.opts[this._seqKey()] = o.colormap; this._save(); }
      const notes = [this._badNote()].filter(Boolean);
      if (await this._clusterGeneric(seq, notes)) this._show(this._genericModel(), notes.join(' · '));
      return;
    }
    const { cols } = this.edits, rows = this._rowEdits();
    // an order dragged into is not used while its axis is clustered, but comes back after
    const order = neuralOrder(this.data, o);
    order.unitIdx = arrange(order.unitIdx, (u) => u, { removed: rows.removed, order: o.clusterRows ? null : rows.order });
    order.conds = arrange(order.conds, (c) => c.key, { removed: cols.removed, order: o.clusterCols ? null : cols.order });
    let clustering = null;
    const notes = [this._badNote()].filter(Boolean);
    if (o.clusterRows || o.clusterCols) {
      const removed = (e) => [...e.removed].sort().join('\u0001');
      const key = [o.clusterRows, o.clusterCols, o.metric, removed(rows), removed(cols)].join('|');
      clustering = this.clusterCache.get(key);
      if (!clustering) {
        // show the matrix unclustered, with progress, if clustering takes more than a moment
        let shown = false, progress = 'clustering…';
        const timer = setTimeout(() => {
          if (seq !== this._seq) return;
          shown = true;
          this._show(build(null), progress);
        }, 150);
        const onProgress = ({ distances, linkage }) => {
          progress = distances < 1 ? `clustering… distances ${Math.floor(distances * 100)}%` : `clustering… linkage ${Math.floor(linkage * 100)}%`;
          if (shown && seq === this._seq) this._setNote(progress);
        };
        try {
          // from the same order whatever is shown, as that decides ties
          const input = neuralOrder(this.data, CLUSTER_INPUT_ORDER);
          // (of a stored dataset, looked for on the server first, and kept there once made)
          const kept = this.serverCache && { cache: this.serverCache,
            what: { units: [...rows.removed].sort((a, b) => a - b), conds: [...cols.removed].sort() } };
          clustering = await clusterNeural(this.clusterPool, this.data, {
            unitIdx: arrange(input.unitIdx, (u) => u, { removed: rows.removed, order: null }),
            conds: arrange(input.conds, (c) => c.key, { removed: cols.removed, order: null }),
          }, o, onProgress, kept);
          this.clusterCache.set(key, clustering);
        } catch (e) {
          if (e.cancelled) return;
          notes.push(`clustering failed: ${e.message}`);
        } finally {
          clearTimeout(timer);
        }
        if (seq !== this._seq) return;
      }
      if (clustering) {
        notes.push(...clustering.notes);
        if (clustering.rowTrees.length || clustering.colTrees.length) notes.unshift(`clustered by ${o.metric === 'euclidean' ? 'Euclidean distance' : 'correlation'}`);
      }
    }
    this._show(build(clustering), notes.join(' · '));
  }

  // whether the odors' similarities are shown in place of the data
  _simOn() { return this.similarity && this.opts.show === 'sim'; }

  // The odor–odor similarities (by opts.simMetric, as the Compare tab works them out) of a
  // model as built: of its columns (odors, or each trial of them), by their values over its
  // rows, in their order (and with their dendrogram) on both axes; kept for the same values
  _simModel(m) {
    const nR = m.rows.length, nC = m.cols.length, metric = this.opts.simMetric, c = this._simCache;
    let values;
    if (c && c.metric === metric && c.nR === nR && c.nC === nC && (c.input === m.values || c.input.every((v, k) => Object.is(v, m.values[k])))) {
      values = c.values;
    } else {
      const vectors = [];
      for (let j = 0; j < nC; j++) {
        const v = new Float32Array(nR);
        for (let i = 0; i < nR; i++) v[i] = m.values[i * nC + j];
        vectors.push(v);
      }
      values = similarityMatrix(vectors, metric);
      this._simCache = { input: m.values, nR, nC, metric, values };
    }
    return { ...m, rows: m.cols, values, rowDendro: m.colDendro, rowTitle: m.colTitle, rowGroupTitle: m.colGroupTitle, cellText: null,
      sim: { metric, across: nR, of: m } };
  }

  _show(model, note = '') {
    const o = this.opts;
    const neural = this.kind === 'neural';
    if (this._simOn()) model = this._simModel(model);
    const sim = model.sim;
    const cm = COLORMAPS[o.colormap] || COLORMAPS['oklab-div'];
    const fixed = !neural && !model.summed && !sim && this.data.meta.value_range; // [vmin, vmax] whatever the values
    const { vmin, vmax } = fixed ? { vmin: fixed[0], vmax: fixed[1] } : dataRange(model.values, o.clip);
    let norm;
    const seq = cm.kind === 'sequential' ? seqScale(model.values, o.scale, neural || model.summed || sim ? null : this.data.meta?.scale) : null;
    const scale = seq?.scale || 'linear';
    // (the Scale menu's auto says what it would choose for these values)
    $('select[data-opt=scale] option[value=auto]', this.toolbar).textContent = seq ? `auto (${seq.auto === 'linear' ? 'linear' : 'log'})` : 'auto';
    if (cm.kind === 'diverging') norm = makeNorm(o.range === 'symmetric' ? 'symmetric' : 'twoslope', vmin, vmax);
    else if (cm.kind === 'binary') norm = makeNorm('linear', 0, 1);
    else if (scale === 'log') {
      const pos = positiveRange(model.values, o.clip);
      norm = makeNorm('log', fixed ? Math.max(vmin, pos.vmin) : pos.vmin, vmax);
    } else norm = makeNorm(scale, vmin, vmax);
    const nSim = sim && `${model.cols.length.toLocaleString()} ${neural ? (o.mode === 'trials' ? 'trials' : 'odors') : this.data.cluster?.cols || 'columns'}`;
    const dims = sim ? [nSim, nSim] : neural
      ? [model.summed ? `${model.nFlies.toLocaleString()} ${model.nFlies === 1 ? 'fly' : 'flies'}${model.rows.length !== model.nFlies
          ? ` (${model.rows.length.toLocaleString()} sums, by ${model.summedBy.join(' and ')})` : ''}`
          : `${model.rows.length.toLocaleString()} ROIs`,
        `${model.cols.length} ${o.mode === 'trials' ? 'trials' : 'odors'}`]
      : [model.rows.length, model.cols.length];
    // labels can be dragged along axes not clustered (nor summed)
    const drag = { rows: !(neural && (o.clusterRows || model.summed)), cols: !(neural && o.clusterCols) };
    if (sim) drag.rows = drag.cols; // (both the odors)
    if (o.transpose) {
      model = transposeModel(model);
      dims.reverse();
      Object.assign(drag, { rows: drag.cols, cols: drag.rows });
    }
    this.model = model;
    this.norm = norm;
    this.lut = cm.lut;
    this.heatmap.setModel(model, { cellW: o.cellW, cellH: o.cellH, lut: cm.lut, norm, reorder: drag });
    drawColorbar(this.colorbar, cm.lut, norm);
    this._syncLabel();
    this.statsText = `${dims.join(' × ')}` + (sim ? ` · ${SIMILARITIES[sim.metric].label} over ${this._simAcross(sim)}` : '') + (neural && model.nPanels > 1 ? ` in ${model.nPanels} panels` : '') + ` · range ${fmtNum(vmin)} to ${fmtNum(vmax)}` +
      (scale === 'log' ? ' · log color scale' : scale === 'log1p' ? ' · log color scale (of 1 + each count)' : '');
    this._setNote(note);
    const grouped = (drag.rows && model.rows.some((r) => r.group != null)) || (drag.cols && model.cols.some((c) => c.group != null));
    const which = drag.rows && drag.cols ? 'a label' : drag.rows ? 'a row label' : 'a column label';
    this.hint.textContent = this.hint.title = [
      drag.rows || drag.cols ? `Drag ${which} to move it${grouped ? ' within its group (a group’s name: the group)' : ''}` : '',
      'Ctrl-click a label to remove it, or right-click it for a menu',
      'click a cell to pin its tooltip.',
    ].filter(Boolean).join('; ');
    this.onShow?.();
  }

  // what the values shown are, if said (of a matrix, not neural data), and whether summed over KCs
  _valueLabel() {
    const sim = this.model?.sim;
    if (sim) return `${SIMILARITIES[sim.metric].label} (over ${this._simAcross(sim)})`;
    const label = this.kind === 'neural' ? '' : this.data?.meta?.value_label || '';
    return this.model?.summed ? `${label ? `${label}, ` : ''}summed over ${this.model.summed.toLocaleString()} KCs` : label;
  }

  // what the similarities shown are over: the rows of the data (`_simModel`'s sim)
  _simAcross({ across, of }) {
    const many = of.summed ? (this.kind === 'neural' ? 'flies\' KCs summed' : 'KCs summed')
      : this.kind === 'neural' ? 'ROIs' : this.data.cluster?.rows || 'rows';
    return `${across.toLocaleString()} ${many}`;
  }

  // How the responses shown were calculated (as entered at upload: text with LaTeX math, see
  // latex.js), the label of the colorbar (and of an exported figure's); null for none.
  setResponseCalc(calc) {
    calc = calc?.trim() || null;
    if (calc === this.responseCalc) return;
    this.responseCalc = calc;
    this._syncLabel();
  }

  // the label of the colorbar (parts, as `labelParts` gives them), on screen and in an
  // exported figure: how the responses were calculated, if said, else what the values are
  // (`_valueLabel`); [] for neither
  _figureLabel() {
    if (!this.responseCalc || this.model?.sim) { const text = this._valueLabel(); return text ? [{ text }] : []; }
    const summed = this.model?.summed ? [{ text: `, summed over ${this.model.summed.toLocaleString()} KCs` }] : [];
    return [...labelParts(this.responseCalc), ...summed];
  }

  // the colorbar's label shown as it now is (`_figureLabel`)
  _syncLabel() {
    const parts = this._figureLabel(), text = labelText(parts), el = this.colorbarLabel;
    if (text === this._labelShown) return;
    this._labelShown = text;
    el.hidden = !text;
    el.title = !text ? '' : this.responseCalc ? `How the responses were calculated (as entered at upload): ${text}` : `What the values are: ${text}`;
    if (!text) el.replaceChildren();
    else renderLabel(el, parts).then(() => { if (this.model) this.onShow?.(); }); // (its height may have changed)
  }

  _setNote(note) {
    const el = $('[data-role=stats]', this.toolbar);
    el.textContent = note ? `${this.statsText} · ${note}` : this.statsText;
    el.title = el.textContent; // in full, as it is cut short when it does not fit
  }

  // the reset button, shown while anything is removed or dragged
  _syncEdits() {
    const { rows, cols } = this.edits;
    const nouns = this.kind === 'neural' ? ['ROI', 'odor'] : ['row', 'column'];
    const bits = [rows, cols].flatMap((e, k) => (e.removed.size ? [`${e.removed.size} ${nouns[k]}${e.removed.size === 1 ? '' : 's'} removed`] : []));
    if (rows.order || cols.order) bits.push('reordered');
    const btn = $('[data-role=reset]', this.toolbar);
    btn.hidden = !bits.length;
    btn.title = `Show every ${nouns.join(' and ')} again, in the order chosen above (now: ${bits.join(', ')})`;
  }

  // axis of the heatmap -> axis of the edits (of a square matrix, its rows': its columns follow them;
  // of the odors' similarities, the data's columns)
  _editAxis(axis) { return this._simOn() ? 'cols' : this.data?.square ? 'rows' : this.opts.transpose ? (axis === 'rows' ? 'cols' : 'rows') : axis; }

  _reorder(axis, keys) {
    this.edits[this._editAxis(axis)].order = keys;
    this._rebuild();
    this._linkEdits();
  }

  // how many items of the heatmap's axis are shown (the trials of an odor being one)
  _nShown(axis) { return new Set(this.model[axis].map((it) => it.key)).size; }

  // removes keys of the heatmap's axis, unless none would be left (ctrl-click on a label)
  _remove(axis, keys) {
    if (keys.length >= this._nShown(axis) || (this.kind === 'neural' && this.model?.summed && this._editAxis(axis) === 'rows')) return;
    const { removed } = this.edits[this._editAxis(axis)];
    keys.forEach((k) => removed.add(k));
    this._rebuild();
    this._linkEdits();
  }

  // whether an axis of the edits (of the data, however shown) is in the order of a linked viewer's
  _sharedAxis(axis) { return !!this.linked && (axis === 'rows' || this.linked.cols); }

  // ------------------------------------------------------- linked viewers
  // this viewer's edits of its rows (and columns, if they are the same too) made the others'
  _linkEdits() {
    const l = this.linked;
    if (!l) return;
    for (const other of l.others) {
      for (const ax of l.cols ? ['rows', 'cols'] : ['rows']) {
        const e = this.edits[ax];
        other.edits[ax] = { removed: new Set(e.removed), order: e.order && [...e.order] };
      }
      other._rebuild();
    }
  }

  // options just set here set in the linked viewers too (`_setLinkedOpts`)
  _toLinked(patch) { for (const other of this.linked?.others || []) other._setLinkedOpts(patch); }

  // options as a linked viewer's were just set: cell size, transposing, chemical labels
  _setLinkedOpts(patch) {
    Object.assign(this.opts, patch);
    this._syncToolbar();
    if ('transpose' in patch || 'chemLabels' in patch) this._rebuild();
    else { this.heatmap.setOptions({ cellW: this.opts.cellW, cellH: this.opts.cellH }); this.onShow?.(); }
  }

  // scrolled along the shared axis (both, when rows and columns are shared), so are the others
  _linkScroll() {
    const l = this.linked;
    if (!l) return;
    const from = this.heatmap.scroll;
    for (const other of l.others) {
      const to = other.heatmap.scroll;
      if (l.cols || !this.opts.transpose) to.scrollTop = from.scrollTop;
      if (l.cols || this.opts.transpose) to.scrollLeft = from.scrollLeft;
    }
  }

  // what is hovered here marked in the others: the row (and with shared columns, the column)
  _linkHover(info) {
    const l = this.linked;
    if (!l) return;
    const at = (i) => (i >= 0 ? i : null);
    let mark = null;
    if (info && l.cols) mark = { rows: at(info.rowIndex), cols: at(info.colIndex) };
    else if (info) mark = this.opts.transpose ? { rows: null, cols: at(info.colIndex) } : { rows: at(info.rowIndex), cols: null };
    for (const other of l.others) other.heatmap.setMark(mark);
  }

  // right-click on a label: remove what it labels (a glomerulus also from every fly)
  _labelMenu({ axis, level, items, keys, x, y }) {
    const ax = this._editAxis(axis);
    if (this.kind === 'neural' && this.model?.summed && ax === 'rows') return; // (each fly's KCs summed)
    const [one, many] = { neural: { rows: ['ROI', 'ROIs'], cols: ['odor', 'odors'] }, generic: { rows: ['row', 'rows'], cols: ['column', 'columns'] } }[this.kind === 'neural' ? 'neural' : 'generic'][ax];
    const shown = this._nShown(axis);
    const it = items[0];
    const muted = (s) => ` <span class="muted">${esc(s)}</span>`;
    const entries = [level === 'group'
      ? { html: `Remove ${esc(it.group)}${muted(`${keys.length} ${keys.length === 1 ? one : many}`)}`, keys }
      : { html: `Remove ${esc(it.label)}${it.group != null ? muted(it.group) : ''}`, keys }];
    if (this.kind === 'neural' && ax === 'rows' && level === 'item') {
      const roi = this.data.units[it.key].roi;
      const same = this.model[axis].filter((r) => this.data.units[r.key].roi === roi).map((r) => r.key);
      if (!/^\d+$/.test(roi) && same.length > 1) entries.push({ html: `Remove ${esc(roi)} from every fly${muted(`${same.length} ROIs`)}`, keys: same });
    }
    const extra = level === 'item' && this.labelMenuExtra ? this.labelMenuExtra(this._givenAxis(axis), it) || [] : [];
    showContextMenu(x, y, [...extra, ...entries.map((e) => ({
      html: e.html,
      disabled: e.keys.length >= shown,
      title: e.keys.length >= shown ? `At least one ${one} has to stay` : '',
      onPick: () => this._remove(axis, e.keys),
    }))]);
  }

  // an axis of the matrix shown as that of the matrix given (its rows its columns, if transposed)
  _givenAxis(axis) { return this.model?.sim ? 'cols' : this.model?.transposed ? (axis === 'rows' ? 'cols' : 'rows') : axis; }

  // a cell clicked (as the heatmap gives it) as the matrix given has it: {row, col} (each
  // its index there), or null if it is not one of its cells (e.g. KCs summed)
  givenCell({ row, col }) {
    if (this.model?.sim) return null;
    const [r, c] = this.model?.transposed ? [col, row] : [row, col];
    return r?.key >= 0 && c?.key >= 0 ? { row: r.key, col: c.key } : null;
  }

  // the matrix as shown, as a CSV table: its row labels (and groups) then a column each, its
  // group after its label where the labels alone would not tell the columns apart (e.g. ROIs of flies)
  tableCsv() {
    const m = this.model, groups = m.rows.some((r) => r.group != null);
    const labels = m.cols.map((c) => c.label), same = new Set(labels).size < labels.length;
    const head = [...(groups ? [m.rowGroupTitle || 'group'] : []), m.rowTitle || 'row',
      ...m.cols.map((c) => (same && c.group != null && c.group !== '' ? `${c.label} (${c.group})` : c.label))];
    const lines = [head, ...m.rows.map((r, i) => [...(groups ? [r.group ?? ''] : []), r.label,
      ...Array.from(m.values.subarray(i * m.cols.length, (i + 1) * m.cols.length), (v) => (v === v ? String(v) : ''))])];
    return lines.map((cells) => cells.map(csvCell).join(',')).join('\n') + '\n';
  }

  async exportFigure(format) {
    if (!this.model) return;
    const status = $('[data-role=export-status]', this.toolbar);
    if (format === 'csv') {
      const t = this.tableExport?.() ?? { text: this.tableCsv(), name: `${this.fileStem}${this.model.sim ? `_${this.model.sim.metric}` : ''}.csv` };
      saveBlob(new Blob([t.text], { type: 'text/csv' }), t.name);
      setStatus(status, '');
      return;
    }
    setStatus(status, `Exporting ${format.toUpperCase()}…`);
    try {
      const { blob, note } = await exportFigure(format, this.model, {
        cellW: this.opts.cellW, cellH: this.opts.cellH, lut: this.lut, norm: this.norm, nanColor: this.heatmap.options.nanColor,
        valueLabel: this._figureLabel(), title: this.title,
      });
      const suffix = (this.kind === 'neural' && this.opts.mode === 'trials' ? '_trials' : '') + (this.model.sim ? `_${this.model.sim.metric}` : '');
      saveBlob(blob, `${this.fileStem}${suffix}.${format}`);
      setStatus(status, note);
    } catch (e) {
      setStatus(status, `Export failed: ${e.message}`, 'error');
    }
  }
}

// a viewer leaving or entering full screen: its button says so; Esc leaves the window filled without it
document.addEventListener('fullscreenchange', () => $$('.viewer').forEach((el) => el._viewer?._syncFullscreen()));
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') $('.viewer.full-window')?._viewer?._fullWindow(false); });

// a cell of a CSV table, quoted if need be
const csvCell = (v) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));

// ------------------------------------------------------------- tiny markdown
function renderMarkdown(md) {
  const lines = md.replace(/\r\n?/g, '\n').split('\n');
  const out = [];
  let i = 0;
  const inline = (s) => esc(s)
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>')
    .replace(/(^|[^*])\*([^*]+)\*/g, '$1<i>$2</i>')
    .replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2">$1</a>')
    .replace(/(^|\s)(https?:\/\/[^\s<]+)/g, '$1<a href="$2">$2</a>');
  while (i < lines.length) {
    const l = lines[i];
    if (/^#{1,6}\s/.test(l)) { const n = l.match(/^#+/)[0].length; out.push(`<h${n}>${inline(l.slice(n).trim())}</h${n}>`); i++; continue; }
    if (/^\|/.test(l)) {
      const rows = [];
      while (i < lines.length && /^\|/.test(lines[i])) { rows.push(lines[i]); i++; }
      const cells = (r) => r.replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
      const body = rows.filter((r) => !/^\|\s*-{2,}/.test(r) && cells(r).some((c) => c !== '')).map((r) => `<tr>${cells(r).map((c) => `<td>${inline(c)}</td>`).join('')}</tr>`).join('');
      out.push(`<table>${body}</table>`); continue;
    }
    if (/^\s*[-*]\s/.test(l)) {
      const items = [];
      while (i < lines.length && /^\s*[-*]\s/.test(lines[i])) { items.push(lines[i].replace(/^\s*[-*]\s/, '')); i++; }
      out.push(`<ul>${items.map((x) => `<li>${inline(x)}</li>`).join('')}</ul>`); continue;
    }
    if (l.trim() === '') { i++; continue; }
    const para = [];
    while (i < lines.length && lines[i].trim() !== '' && !/^(#|\||\s*[-*]\s)/.test(lines[i])) { para.push(lines[i]); i++; }
    out.push(`<p>${inline(para.join(' '))}</p>`);
  }
  return out.join('\n');
}

// =================================================================== UPLOAD
// where a value in the upload form came from, when it was not typed in (shown as its color)
const SOURCES = { settings: 'from your settings', nas: 'found on tensor', file: 'read from the files you added' };
// fields that can be filled in automatically; once the user changes one, it is left alone
const AUTO_FIELDS = ['uploader_name', 'indicator', 'driver', 'coding_unit', 'genotype', 'age_min_days', 'age_max_days', 'wavelength_nm',
  'power_mw', 'power_tolerance_mw', 'power_measured_same_day', 'recording_system', 'panel_names', 'source_code_url', 'response_calc',
  'raw_data_path', 'mocorr_data_path', 'notes'];
// fields about one dataset only, emptied for each new file
const DATASET_FIELDS = ['raw_data_path', 'mocorr_data_path'];
// a row of a manipulation ({key, value}) to enter, as the upload form and the Edit panel have them
function manipRow(m = {}) {
  const row = document.createElement('div');
  row.className = 'row manip-row';
  row.innerHTML = `<input class="manip-key" list="dl-manip-keys" placeholder="name, e.g. drug" aria-label="Manipulation name">
    <span class="dash">=</span><input class="manip-value" list="dl-manip-values" placeholder="value (optional), e.g. CNO" aria-label="Its value">
    <button type="button" class="btn manip-remove" aria-label="Remove this manipulation" title="Remove">×</button>`;
  row.querySelector('.manip-key').value = m.key || '';
  row.querySelector('.manip-value').value = m.value ?? '';
  return row;
}

// A field of a label that may have LaTeX math (latex.js), as the upload form and the Edit
// panel have the response calculation: shown under it as it will be drawn (in its
// `.tex-preview`), with what MathJax could not read. Returns {show: to call after its value is
// set otherwise than by typing, errors: what MathJax could not read in it, when last shown}.
function texPreview(input) {
  const out = input.parentElement.querySelector('.tex-preview');
  out.innerHTML = 'Colorbar label: <span class="tex-label"></span> <span class="tex-msg"></span>';
  const label = $('.tex-label', out), msg = $('.tex-msg', out);
  let seq = 0;
  const state = {
    errors: [],
    async show() {
      const v = input.value.trim(), mine = ++seq;
      out.hidden = !v;
      state.errors = [];
      if (!v) return;
      const errors = await renderLabel(label, v);
      if (mine !== seq) return;
      state.errors = errors;
      msg.textContent = errors.length ? `MathJax could not read it: ${errors.join('; ')}` : '';
    },
  };
  input.addEventListener('input', () => state.show());
  return state;
}

// the manipulations entered in rows (of `manipRow`): [{key, value (null if none)}], rows with neither left out
function manipulationsIn(rows) {
  return $$('.manip-row', rows).map((row) => ({ key: row.querySelector('.manip-key').value.trim(), value: row.querySelector('.manip-value').value.trim() || null }))
    .filter((m) => m.key || m.value);
}

// ---- the upload form's fields, wherever they are
// The upload form's fields are the only ones written in the page: the Edit panel (Browse) and
// the upload form defaults (Settings) are made of copies of them (`fieldsFrom`), read, filled
// in and checked by the same functions, so that each field is entered and checked alike in all
// three. Each field of the upload form (`[data-field]`) is copied into the forms its `data-in`
// names ('edit', 'defaults').

// every field of a dataset's metadata as entered at upload, as said of it (e.g. what an edit changed)
const METADATA_FIELDS = {
  uploader_name: 'uploaded by', indicator: 'calcium indicator', driver: 'driver', coding_unit: 'coding unit', genotype: 'genotype',
  manipulations: 'manipulations', age_min_days: 'fly age (min)', age_max_days: 'fly age (max)', wavelength_nm: 'wavelength',
  power_mw: 'power', power_tolerance_mw: 'power tolerance', power_measured_same_day: 'whether power was measured on the day',
  recording_system: 'recording system', panel_names: 'panel names', source_code_url: 'analysis code link',
  response_calc: 'response calculation', raw_data_path: 'raw data path', mocorr_data_path: 'motion-corrected data path', notes: 'notes',
};
// those an upload needs, as said when missing
const REQUIRED_FIELDS = { uploader_name: 'your first name', indicator: 'calcium indicator', driver: 'driver', coding_unit: 'coding unit' };
const NUMBER_FIELDS = ['age_min_days', 'age_max_days', 'wavelength_nm', 'power_mw', 'power_tolerance_mw'];
// <select> + "Other…" input pairs, named <field>_select and <field>_other
const COMBO_FIELDS = ['indicator', 'coding_unit', 'recording_system'];
const comboEls = (form, key) => [form[`${key}_select`], form[`${key}_other`]];
// the field a form element belongs to
const fieldKey = (el) => (el.name || '').replace(/_(select|other)$/, '');
// the forms made of the upload form's fields
const FIELD_FORMS = ['#step-meta', '#ds-edit', '#settings-defaults'];

// Copies the upload form's fields for `name` (in their `data-in`) into `form`, in their order:
// those of its first grid (those it requires) into the form's first `.grid[data-fields]`, the
// rest into its last. A field's `data-label-<name>` is its label there. `optional`: none of them
// required (no `required`, no '*' in their labels, an empty choice in each dropdown), and a value
// an input starts with in the upload form its placeholder instead (left empty, the upload form
// keeps it).
function fieldsFrom(form, name, { optional = false } = {}) {
  const grids = $$('.grid[data-fields]', form);
  $$('#step-meta .grid').forEach((grid, i) => {
    for (const field of $$(':scope > [data-field]', grid)) {
      if (!(field.dataset.in || '').split(' ').includes(name)) continue;
      const copy = field.cloneNode(true);
      const label = copy.firstElementChild;
      if (field.getAttribute(`data-label-${name}`)) label.textContent = field.getAttribute(`data-label-${name}`);
      for (const a of [...copy.attributes]) if (a.name === 'data-in' || a.name.startsWith('data-label-')) copy.removeAttribute(a.name);
      $$('[id]', copy).forEach((el) => el.removeAttribute('id'));
      if (optional) {
        $$('[required]', copy).forEach((el) => { el.required = false; });
        if (label.firstChild?.nodeType === Node.TEXT_NODE) label.firstChild.textContent = label.firstChild.textContent.replace(' *', '');
        $$('select', copy).forEach((el) => { el.dataset.blank = ''; });
        $$('input[value]:not([type=radio])', copy).forEach((el) => { el.placeholder = el.getAttribute('value'); el.removeAttribute('value'); el.value = ''; });
      }
      grids[Math.min(i, grids.length - 1)].appendChild(copy);
    }
  });
}

// the fields (of `METADATA_FIELDS`) a form of the upload form's fields has
const fieldsIn = (form) => Object.keys(METADATA_FIELDS).filter((k) => (COMBO_FIELDS.includes(k) ? form[`${k}_select`]
  : k === 'manipulations' ? $('[data-role=manip-rows]', form) : form[k]));

// A field's value in a form of the upload form's fields, as an upload sends it: text trimmed
// (null if empty), a dropdown's choice or what was typed for Other…, a power's tolerance and day
// none without a power.
function fieldValue(form, key) {
  if (COMBO_FIELDS.includes(key)) {
    const [s, other] = comboEls(form, key);
    return (s.value === '__other__' ? other.value.trim() : s.value) || null;
  }
  if (key === 'manipulations') return manipulationsIn($('[data-role=manip-rows]', form));
  const hasPower = form.power_mw.value !== '';
  if (key === 'power_measured_same_day') {
    const r = $(`input[name=${key}]:checked`, form)?.value;
    return hasPower && r ? r === 'true' : null;
  }
  if (key === 'power_tolerance_mw' && !hasPower) return null;
  const v = form[key].value;
  if (NUMBER_FIELDS.includes(key)) return v === '' ? null : Number(v);
  return v.trim() || null;
}

const fieldValues = (form, keys = fieldsIn(form)) => Object.fromEntries(keys.map((k) => [k, fieldValue(form, k)]));

// Sets a field of a form of the upload form's fields (null: empty; a list: joined with ', ';
// for a dropdown, a value not one of its choices as Other…, typed in).
function setFieldValue(form, key, value) {
  const v = value == null ? '' : Array.isArray(value) ? value.join(', ') : String(value);
  if (COMBO_FIELDS.includes(key)) {
    const [s, other] = comboEls(form, key);
    const known = v !== '__other__' && [...s.options].some((o) => o.value === v);
    s.value = known ? v : v ? '__other__' : s.options[0]?.value ?? '';
    other.value = known ? '' : v;
    other.hidden = s.value !== '__other__';
  } else if (key === 'manipulations') {
    $('[data-role=manip-rows]', form).replaceChildren(...(value?.length ? value : [{}]).map((m) => manipRow(m)));
  } else if (key === 'power_measured_same_day') {
    $$(`input[name=${key}]`, form).forEach((r) => { r.checked = r.value === v; });
  } else {
    form[key].value = v;
  }
  if (key === 'power_mw') syncPower(form);
}

// a power's tolerance, and whether it was measured on the day, entered only with a power
function syncPower(form) {
  const has = form.power_mw.value !== '';
  form.power_tolerance_mw.disabled = !has;
  $$('input[name=power_measured_same_day]', form).forEach((r) => { r.disabled = !has; });
}

// Fills the dropdowns of every form of the upload form's fields with their choices (from
// /api/options), and Other…, keeping what each had; first an empty one (—) where none need be chosen.
function fillCombos(options) {
  const choices = { indicator: options.indicators, coding_unit: options.coding_units, recording_system: options.recording_systems };
  for (const form of FIELD_FORMS.map((sel) => $(sel))) {
    for (const key of COMBO_FIELDS) {
      const [s] = comboEls(form, key);
      if (!s) continue;
      const had = fieldValue(form, key);
      s.innerHTML = (s.dataset.blank !== undefined ? '<option value="">—</option>' : '')
        + choices[key].map((v) => `<option value="${esc(v)}">${esc(v)}</option>`).join('') + '<option value="__other__">Other…</option>';
      setFieldValue(form, key, had);
    }
  }
}

// What a form of the upload form's fields does as they are entered (its own checks aside): a
// power's tolerance and day only with a power, Other… of a dropdown to type in, manipulations
// added and removed (then `onManipulations()`), data paths checked on tensor when left (then
// `onPath(key)`), and the response calculation drawn as it will be: returns its `texPreview`.
function wireFields(form, { onPath = null, onManipulations = null } = {}) {
  form.power_mw?.addEventListener('input', () => syncPower(form));
  for (const key of COMBO_FIELDS) {
    const [s, other] = comboEls(form, key);
    s?.addEventListener('change', () => { other.hidden = s.value !== '__other__'; if (!other.hidden) other.focus(); });
  }
  const rows = $('[data-role=manip-rows]', form);
  if (rows) {
    $('[data-role=manip-add]', form).addEventListener('click', () => {
      const row = manipRow();
      rows.appendChild(row);
      row.querySelector('.manip-key').focus();
    });
    rows.addEventListener('click', (e) => {
      const b = e.target.closest('.manip-remove');
      if (!b) return;
      b.closest('.manip-row').remove();
      if (!rows.children.length) rows.appendChild(manipRow());
      onManipulations?.();
    });
  }
  for (const key of DATASET_FIELDS) {
    form[key]?.addEventListener('change', async () => {
      await checkPathInput(form[key], form[key].nextElementSibling);
      onPath?.(key);
    });
  }
  return form.response_calc ? texPreview(form.response_calc) : null;
}

// why a response calculation is refused (as `texPreview` last drew it), if it is
const calcProblem = (calc) => (calc?.errors.length ? `response calculation: MathJax could not read its math (${calc.errors.join('; ')})` : '');

// What is wrong with metadata as a form of the upload form's fields gives it (`fieldValues`),
// as far as can be told in the browser (the server checks it all again): `required` fields left
// empty, a name not a first name alone (but `keptName`, an edited dataset's as stored), the fly
// age range, and math MathJax could not read in the response calculation (`calc`).
function metadataProblems(meta, { required = true, keptName = null, calc = null } = {}) {
  const errs = [];
  if (required) for (const [key, label] of Object.entries(REQUIRED_FIELDS)) if (!meta[key]) errs.push(`${label} is required`);
  if (meta.uploader_name && normName(meta.uploader_name) !== normName(keptName) && firstNameProblem(meta.uploader_name)) errs.push(FIRST_NAME_PROBLEM);
  if (meta.age_min_days != null && meta.age_max_days != null && meta.age_max_days < meta.age_min_days) errs.push('fly age range: max is smaller than min');
  if (calcProblem(calc)) errs.push(calcProblem(calc));
  return errs;
}

function markSource(el, src, detail = '') {
  if (src) { el.dataset.src = src; el.title = detail ? `${SOURCES[src]}: ${detail}` : SOURCES[src]; } else { delete el.dataset.src; el.removeAttribute('title'); }
}

// An attached odor YAML's own check (`_yaml_files` on the server), shown under it: its odors
// against the odor table, and what looks wrong in the file. A warning only, unlike the check
// of the matrix's odors against the YAMLs, which saving waits for.
function yamlFileCheck(f) {
  const n = f.odors.length;
  const odd = f.table_empty ? [] : f.odors.filter((o) => o.problem);
  const notIn = odd.filter((o) => o.odor_id == null).length;
  const items = [...f.problems.map(esc), ...odd.map((o) => `<b>${esc(o.name)}</b>${o.abbrev ? ` (${esc(o.abbrev)})` : ''}: ${esc(o.problem)}`)];
  const table = '<a href="#odors">odor table</a>';
  const empty = f.table_empty ? `<div class="yaml-file-check muted">The ${table} is empty: its odors were not checked against it.</div>` : '';
  if (!items.length) return empty || `<div class="yaml-file-check ok">✓ All ${n} odors are in the ${table}, named and abbreviated as there.</div>`;
  const head = [notIn ? `${notIn} of ${n} odors not in the ${table}` : '', odd.length - notIn ? `${odd.length - notIn} unlike the ${table}` : '',
    f.problems.length ? `${f.problems.length} problem${f.problems.length === 1 ? '' : 's'} in the file` : ''].filter(Boolean).join('; ');
  return `<details class="yaml-file-check warn"${items.length <= 5 ? ' open' : ''}><summary>⚠ ${head}</summary>
    <ul>${items.map((x) => `<li>${x}</li>`).join('')}</ul></details>${empty}`;
}

// the upload under way, kept in this browser to be continued (see UploadFlow.resume)
const UPLOAD_KEY = 'olfdb.upload';

// A dataset's manipulations (as entered at upload: [{key, value}]) as written after its name: 'drug=CNO; starved'.
const manipText = (ms) => (ms || []).map((m) => (m.value == null ? m.key : `${m.key}=${m.value}`)).join('; ');

// a dataset's response calculation as written, spaces collapsed ('' if not given)
const calcText = (d) => (d.response_calc || '').trim().replace(/\s+/g, ' ');

// A dataset as named in the lists of Browse and Compare (HTML): driver > indicator (coding
// unit), then any manipulations in brackets and its response calculation (as its title has
// them, metadata.dataset_title), but for an entry of the same recordings calculated
// otherwise (`listedDatasets`), whose calculations end its last line instead (`calcsText`;
// in Compare, a menu under it), or with `withCalc` false.
function datasetName(d, withCalc = !d.calcs) {
  const calc = withCalc ? calcText(d) : '';
  return `${esc(d.driver)} &gt; ${esc(d.indicator)} <span class="muted">(${esc(d.coding_unit)})</span>`
    + (d.manipulations?.length ? ` [${esc(manipText(d.manipulations))}]` : '') + (calc ? `, ${esc(calc)}` : '');
}

// Data files as said of an upload: the name of one, else how many ('10 CSVs').
function filesLabel(names) {
  if (names.length === 1) return names[0];
  return `${names.length} ${names.every((n) => /\.csv$/i.test(n)) ? 'CSVs' : 'files'}`;
}

// The stem of files saved from a preview of data files: of one, its name's; of several,
// what their names start with, up to a separator ('TNT3c' of 'TNT3c_20240710_…'), else 'preview'.
function filesStem(names) {
  if (names.length === 1) return names[0].replace(/\.[^.]*$/, '') || 'preview';
  let prefix = names[0];
  for (const n of names) while (!n.startsWith(prefix)) prefix = prefix.slice(0, -1);
  return prefix.replace(/[^-_. ]*$/, '').replace(/[-_. ]+$/, '') || 'preview';
}

// The ROI names of a data file not accepted (`rois` of a rejected upload: each with the
// accepted glomerulus name it is but for case), and the glomerulus names accepted.
function roiNamesBox({ not_accepted: bad, accepted }) {
  const items = bad.map((b) => `<code>${esc(b.roi)}</code>${b.same_but_case ? ` <span class="muted">(write <code>${esc(b.same_but_case)}</code>)</span>` : ''}`);
  return msgBox('info', `<b>${bad.length} ROI name${bad.length === 1 ? ' is' : 's are'} not accepted:</b> ${items.join(', ')}.
    <p>Each ROI must be one of the ${accepted.length} glomerulus names accepted (as written: upper and lower case matter), or a
    non-negative integer ROI id (<code>0</code>, <code>1</code>, …):</p>
    <p class="roi-names">${accepted.map((g) => `<code>${esc(g)}</code>`).join(' ')}</p>
    <p class="small">The list is <code>config/glomeruli.txt</code> on the server, which can be edited to add names.</p>`);
}

class UploadFlow {
  constructor() {
    this.options = null;
    this.stage = null;
    this.data = null;
    this.fileName = '';
    this.generatedReadme = '';
    this.viewer = null;
    this.yamlCheck = null;
    this.odorCheck = null; // its odors against the odor table (GET /api/stage/<id>/odors)
    this.syncNote = ''; // what syncing the odor sheet from here last did
    this._odorSeq = 0;
    this._saveTimer = 0;
    this.nas = null; // what the last lookup found on tensor
    this.user = null; // the uploader's folders on tensor, as saved in Settings (from the last lookup)
    this.manual = new Set(); // fields the user changed
    this.auto = new Set(); // fields filled in automatically
    this._lookupSeq = 0;
    this._wire();
  }

  async init() {
    try {
      this.options = await api('/api/options');
    } catch (e) {
      $('#file-result').replaceChildren(msgBox('error', `Could not load form options: ${esc(e.message)}`));
      this.options = { indicators: ['GCaMP6f', 'GCaMP6s'], coding_units: ['glomeruli', 'KCs'], recording_systems: [], drivers: [], panels: [], uploaders: [], genotypes: [], default_wavelength_nm: 925 };
    }
    this._fillOptions();
    await this.resume();
  }

  _fillOptions() {
    const o = this.options;
    fillCombos(o);
    const glomeruli = o.glomeruli || [];
    $('#glom-names').hidden = $('#glom-names-show').hidden = !glomeruli.length;
    $('#glom-names-n').textContent = `(${glomeruli.length})`;
    $('#glom-names-list').innerHTML = glomeruli.map((g) => `<code>${esc(g)}</code>`).join(' ');
    const dl = (id, values) => { $(id).innerHTML = values.map((v) => `<option value="${esc(v)}">`).join(''); };
    dl('#dl-uploaders', o.uploaders); dl('#dl-drivers', o.drivers); dl('#dl-genotypes', o.genotypes); dl('#dl-panels', o.panels);
    dl('#dl-response-calcs', o.response_calcs || []);
    dl('#dl-manip-keys', o.manipulation_keys || []); dl('#dl-manip-values', o.manipulation_values || []);
    $('#step-meta').wavelength_nm.value = o.default_wavelength_nm ?? 925;
    this._autofill();
  }

  _wire() {
    // the glomerulus names accepted, at the end of the expected file format (opened from its mention of them)
    $('#glom-names-show').addEventListener('click', () => {
      $('#glom-names').open = true;
      $('#glom-names').scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    });
    $('#glom-names-copy').addEventListener('click', async (e) => {
      const names = this.options?.glomeruli || [], status = e.target.nextElementSibling;
      try { await copyText(names.join('\n')); setStatus(status, `✓ Copied ${names.length}`); } catch (err) {
        setStatus(status, `Could not copy them: ${err.message}`, 'error');
      }
    });
    const dz = $('#dropzone'), fi = $('#file-input');
    dz.addEventListener('click', () => fi.click());
    dz.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fi.click(); } });
    dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('over'); });
    dz.addEventListener('dragleave', () => dz.classList.remove('over'));
    dz.addEventListener('drop', (e) => { e.preventDefault(); dz.classList.remove('over'); if (e.dataTransfer.files.length) this.stageFiles([...e.dataTransfer.files]); });
    fi.addEventListener('change', () => { if (fi.files.length) this.stageFiles([...fi.files]); fi.value = ''; });
    // the example file saved from GitHub (which allows that from any site), rather than shown
    // there: browsers ignore `download` on a link to another site
    const example = $('.example-file a');
    example.addEventListener('click', async (e) => {
      e.preventDefault();
      const out = example.nextElementSibling;
      setStatus(out, 'Downloading…');
      try {
        const res = await fetch(example.href);
        if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
        saveBlob(new Blob([await res.blob()], { type: 'text/csv' }), example.textContent.trim());
        setStatus(out, '');
      } catch (err) {
        setStatus(out, `Could not download it (${err.message}): opened instead`, 'error');
        window.open(example.href, '_blank', 'noopener');
      }
    });

    const form = $('#step-meta');
    this.calcPreview = wireFields(form, {
      onPath: (key) => { if (key === 'raw_data_path' && this.stage) this.lookup(); }, // its flies are looked for there
      onManipulations: () => this._saveSoon(),
    });
    // capturing, to know a field was changed by the user before its own listeners run
    form.addEventListener('input', (e) => this._changedByUser(e.target), true);
    form.addEventListener('change', (e) => this._changedByUser(e.target), true);
    form.uploader_name.addEventListener('input', () => this._checkName());
    form.uploader_name.addEventListener('change', () => { if (this.stage) this.lookup(); });
    for (const el of comboEls(form, 'coding_unit')) el.addEventListener('change', () => this.viewer?.setKc(this._kc()));
    // the preview's colorbar labelled with it as it is typed
    form.response_calc.addEventListener('input', () => this.viewer?.setResponseCalc(form.response_calc.value));
    form.addEventListener('submit', (e) => { e.preventDefault(); this.generateReadme(); });
    form.addEventListener('input', () => this._saveSoon());
    form.addEventListener('change', () => this._saveSoon());
    $('#odor-table-check').addEventListener('click', async (e) => {
      const sync = e.target.closest('[data-sync-sheet]');
      if (sync) { this.syncSheet(sync); return; }
      const b = e.target.closest('[data-copy-sheet]');
      if (b) copySheetRows(b, this.odorCheck);
    });

    setFieldValue(form, 'manipulations', []);

    $('#yaml-btn').addEventListener('click', () => $('#yaml-input').click());
    $('#yaml-input').addEventListener('change', (e) => { if (e.target.files.length) this.addYaml([...e.target.files]); e.target.value = ''; });
    $('#xml-btn').addEventListener('click', () => $('#xml-input').click());
    $('#xml-input').addEventListener('change', (e) => { if (e.target.files[0]) this.addXml(e.target.files[0]); e.target.value = ''; });

    $('#readme-text').addEventListener('input', () => { $('#readme-preview').innerHTML = renderMarkdown($('#readme-text').value); this._saveSoon(); });
    $('#readme-regenerate').addEventListener('click', () => this.generateReadme());
    $('#commit-btn').addEventListener('click', () => this.commit());
    $('#done-another').addEventListener('click', () => this.reset());
  }

  // ------------------------------------------------- automatically filled fields
  _changedByUser(el) {
    const key = fieldKey(el);
    if (!AUTO_FIELDS.includes(key) || this.manual.has(key)) return;
    this.manual.add(key);
    this.auto.delete(key);
    this._mark(key, null);
  }

  _setField(key, value) {
    const form = $('#step-meta');
    setFieldValue(form, key, value);
    if (key === 'coding_unit') this.viewer?.setKc(this._kc());
    if (key === 'response_calc') { this.calcPreview.show(); this.viewer?.setResponseCalc(form.response_calc.value); }
    if (DATASET_FIELDS.includes(key)) showPathCheck(form[key], form[key].nextElementSibling, null);
  }

  _fieldEls(key) {
    const form = $('#step-meta');
    if (COMBO_FIELDS.includes(key)) return comboEls(form, key);
    if (key === 'power_measured_same_day') return [$('[data-role=power-sameday]', form)];
    return [form[key]];
  }

  _mark(key, src, detail = '') {
    for (const el of this._fieldEls(key)) markSource(el, src, detail);
  }

  // Fills each field the user has not changed with the most specific value there is for
  // it: the uploader's data folders in Settings (for the data paths), then found on
  // tensor, then read from the dataset's files, then the defaults in Settings (a guess from
  // the files comes last). A field filled in before that has nothing now goes back to how
  // it started.
  _autofill() {
    const best = new Map();
    const offer = (key, value, src, rank, detail = '') => {
      if (value == null || value === '' || (best.get(key)?.rank ?? 0) >= rank) return;
      best.set(key, { value, src, rank, detail });
    };
    const s = settings.current();
    offer('uploader_name', s.name, 'settings', 2);
    for (const [k, v] of Object.entries(s.defaults)) offer(k, v, 'settings', 2);
    const sum = this.data?.summary;
    if (sum?.panel_names?.length) offer('panel_names', sum.panel_names.join(', '), 'file', 3, 'the panel level of the data file');
    if (sum?.roi_kind === 'glomeruli') offer('coding_unit', 'glomeruli', 'file', 3, 'the ROIs are glomeruli');
    if (sum?.col_levels?.includes('cells') && this.options?.coding_units.includes('KCs')) offer('coding_unit', 'KCs', 'file', 3, "its columns are 'cells' (KC ids)");
    else if (sum?.roi_kind === 'integers' && this.options?.coding_units.includes('KCs')) offer('coding_unit', 'KCs', 'file', 1, 'numbered ROIs');
    for (const [key, kind, flies, what] of [['raw_data_path', 'raw_dirs', 'raw', 'raw data'], ['mocorr_data_path', 'mocorr_dirs', 'mocorr', 'motion-corrected data']]) {
      const dirs = this.user?.[kind] || [];
      if (!dirs.length || (sum && !sum.n_flies)) continue; // (of data without flies, nothing is known to be in them)
      // of several, the one with the most of these flies (as found on tensor), else the first
      const inside = (d) => (this.nas?.flies || []).filter((f) => f[flies].some((p) => p === d || p.startsWith(`${d}/`))).length;
      const best = dirs.reduce((a, d) => (inside(d) > inside(a) ? d : a), dirs[0]);
      offer(key, best, 'settings', 5, dirs.length === 1 ? `your ${what} folder`
        : inside(best) ? `the one of your ${what} folders with these flies` : `the first of your ${what} folders`);
    }
    if (this.nas) {
      offer('raw_data_path', this.nas.raw_data_path, 'nas', 4, 'the folder with the flies found');
      offer('mocorr_data_path', this.nas.mocorr_data_path, 'nas', 4, 'the folder with the flies found');
    }
    for (const key of AUTO_FIELDS) {
      if (this.manual.has(key)) continue;
      const b = best.get(key);
      if (b) {
        this._setField(key, b.value);
        this._mark(key, b.src, b.detail);
        this.auto.add(key);
      } else if (this.auto.has(key)) {
        this._setField(key, key === 'wavelength_nm' ? this.options?.default_wavelength_nm ?? 925 : null);
        this._mark(key, null);
        this.auto.delete(key);
      }
    }
    this._checkName();
  }

  _checkName() {
    const input = $('#step-meta').uploader_name;
    showNameCheck(input, firstNameProblem(input.value));
  }

  // the uploader's folders were saved in Settings
  foldersChanged() {
    if (this.stage && $('#step-meta').uploader_name.value.trim().toLowerCase() === settings.name.toLowerCase()) this.lookup();
  }

  // the name or the defaults in Settings changed
  settingsChanged() {
    if (!this.options) return;
    const name = $('#step-meta').uploader_name.value;
    this._autofill();
    if (this.stage && $('#step-meta').uploader_name.value !== name) this.lookup();
  }

  // Looks for the dataset's flies on tensor: in the raw data path as entered, else in the
  // uploader's raw data folders (from Settings), and for odor YAMLs in their odor YAML
  // folders. Attaches the most recent Experiment.xml found (unless one was added or chosen
  // by hand), and the odor YAMLs describing every odor (unless some are attached already).
  async lookup() {
    const seq = ++this._lookupSeq;
    const box = $('#nas-lookup'), form = $('#step-meta');
    const typed = form.uploader_name.value.trim(), name = firstNameProblem(typed) ? '' : typed;
    this._checkName();
    // as typed in, not as filled in from an earlier lookup
    const raw = this.manual.has('raw_data_path') ? form.raw_data_path.value.trim() : '';
    const stageId = this.stage.stage_id;
    const done = (html, kind = 'info') => {
      this.nas = null; this.looking = false;
      box.replaceChildren(msgBox(kind, html)); this._autofill(); this._renderYamlStatus();
    };
    if (!name && !raw) {
      this.user = null;
      done('Set your first name and data folders in <a href="#settings">Settings</a>, or enter the raw data path below, to have the files of this dataset found on tensor.');
      return;
    }
    this.looking = true;
    this._renderYamlStatus();
    const what = this.data?.summary?.n_flies ? 'these flies' : 'odor YAMLs';
    box.replaceChildren(msgBox('info', raw ? `Looking for ${what} in <code>${esc(raw)}</code> on tensor…` : `Looking for ${what} in the folders of ${esc(name)} on tensor…`));
    let res;
    try {
      res = await api(`/api/stage/${stageId}/lookup`, { method: 'POST', json: { name, raw_data_path: raw } });
    } catch (e) {
      if (seq === this._lookupSeq) done(`Could not look on tensor: ${esc(e.message)}`, 'error');
      return;
    }
    if (seq !== this._lookupSeq || this.stage?.stage_id !== stageId) return;
    this.user = res.user || null;
    if (res.raw_error) { done(`Could not look in the raw data path: ${esc(res.raw_error)}`, 'error'); return; }
    if (!res.user && !raw) {
      done(`No data folders are saved for <b>${esc(name)}</b>. Add them in <a href="#settings">Settings</a>, or enter the raw data path below, to have the raw data, Experiment.xml and odor YAML of your uploads found on tensor.`);
      return;
    }
    this.nas = res;
    const xml = res.experiment_xmls.at(-1); // the most recent recording
    if (xml && (!this.stage.experiment_xml || (this.xmlAuto && this.stage.experiment_xml_tensor_path !== xml))) await this.addXml({ tensorPath: xml }, { auto: true });
    if (res.odor_yamls.selected.length && !this.stage?.odor_yamls.length) await this.addYaml({ tensorPaths: res.odor_yamls.selected });
    if (seq !== this._lookupSeq || this.stage?.stage_id !== stageId) return;
    this.looking = false;
    this._renderLookup();
    this._autofill();
    this._renderYamlStatus();
  }

  // Next to the YAML button: the YAMLs attached and whether they describe every odor, or
  // why none is (found on tensor).
  _renderYamlStatus() {
    const status = $('#yaml-status'), yamls = this.stage?.odor_yamls || [], c = this.yamlCheck;
    status.className = 'xml-status';
    if (!this.stage) { status.textContent = ''; return; }
    if (yamls.length) {
      status.classList.add(c?.ok ? 'ok' : 'bad');
      status.innerHTML = `${c?.ok ? '✓' : '✗'} ${yamls.map((y) => `<code>${esc(y.name)}</code>`).join(', ')} attached`
        + (c ? (c.ok ? `: all ${c.n_matrix_odors} odors described` : `: ${c.missing.length} of ${c.n_matrix_odors} odors not described (below)`) : '');
      return;
    }
    if (this.looking) { status.classList.add('muted'); status.textContent = 'None attached yet: looking on tensor…'; return; }
    const n = this.nas, y = n?.odor_yamls;
    let why;
    if (!n?.user?.odor_dirs.length) why = 'no odor YAML folders in your <a href="#settings">Settings</a> to find one in on tensor; add one here';
    else if (y.candidates.length) {
      why = `the ${y.candidates.length} found on tensor do not describe ${esc(y.missing.slice(0, 4).join(', '))}${y.missing.length > 4 ? ', …' : ''}`
        + ' (they are listed above, to attach); add one here';
    } else why = 'none in your odor YAML folders on tensor describes these odors; add one here';
    status.classList.add('warn');
    status.innerHTML = `⚠ No odor YAML attached: ${why}.`;
  }

  _renderLookup() {
    const n = this.nas, st = this.stage, box = $('#nas-lookup');
    const flyName = (f) => `${f.date} fly ${f.fly_num}`;
    const plural = (k, word) => `${k} ${word}${k === 1 ? '' : 's'}`;
    const dirsOf = (k) => (k === 'raw_dirs' && n.raw_data_path_given ? [n.raw_data_path_given] : n.user?.[k] || []);
    const flies = (key, folders, path) => {
      if (!n.flies.length) return '<span class="muted">not looked for: the data names no flies (no date or fly_num)</span>';
      if (!dirsOf(folders).length) return '<span class="muted">no such folders in your settings</span>';
      const missing = n.flies.filter((f) => !f[key].length);
      const found = n.flies.length - missing.length;
      let s = `${found} of ${n.flies.length} ${n.flies.length === 1 ? 'fly' : 'flies'}`;
      if (path) s += ` in <code>${esc(path)}</code>`;
      if (found && missing.length) s += ` <span class="muted">(not ${esc(missing.slice(0, 4).map(flyName).join(', '))}${missing.length > 4 ? ', …' : ''})</span>`;
      return s;
    };
    const short = (p) => p.replace(/\/Experiment\.xml$/, '').replace(n.raw_data_path ? `${n.raw_data_path}/` : '', '');
    let xml = n.experiment_xmls.length ? plural(n.experiment_xmls.length, 'recording') : '<span class="muted">none</span>';
    if (n.experiment_xmls.length) {
      const current = st.experiment_xml_tensor_path;
      const opts = (n.experiment_xmls.includes(current) ? [] : [`<option value="">${st.experiment_xml ? 'the one you added' : 'none'}</option>`])
        .concat(n.experiment_xmls.map((p) => `<option value="${esc(p)}"${p === current ? ' selected' : ''}>${esc(short(p))}</option>`));
      xml += `; <label>Experiment.xml attached: <select data-xml>${opts.join('')}</select></label>`;
    }
    const y = n.odor_yamls;
    const attached = new Set(st.odor_yamls.map((a) => a.tensor_path).filter(Boolean));
    let yaml;
    if (!dirsOf('odor_dirs').length) yaml = '<span class="warn">not looked for: no odor YAML folders in your settings</span>';
    else if (y.selected.length) {
      yaml = `${plural(y.selected.length, 'file')} describing all ${y.n_matrix_odors} odors`;
      yaml += y.selected.every((p) => attached.has(p)) ? ', attached' : ' <span class="muted">(not attached, as other YAML was attached already)</span>';
    } else if (y.candidates.length) {
      yaml = `${plural(y.candidates.length, 'file')} describing some of the odors, but none for ${esc(y.missing.slice(0, 6).join(', '))}${y.missing.length > 6 ? ', …' : ''}; attach any of them below`;
    } else yaml = '<span class="muted">none describing these odors</span>';
    // what was found for each panel (YAMLs are looked for panel by panel)
    const file = (path) => `<code title="${esc(path)}">${esc(path.split('/').pop())}</code>`;
    if (dirsOf('odor_dirs').length && y.panels?.length && (y.panels.length > 1 || y.panels[0].panel != null)) {
      yaml += `<ul>${y.panels.map((p) => `<li><b>${esc(p.panel ?? 'its odors')}</b> (${p.n_odors} odors): ${p.complete
        ? `${p.selected.map(file).join(', ')} <span class="muted">(${esc(p.how)})</span>`
        : `<span class="warn">${p.missing.length} described by no YAML found</span> (${esc(p.missing.slice(0, 4).join(', '))}${p.missing.length > 4 ? ', …' : ''})${
          p.selected.length ? `; the rest by ${p.selected.map(file).join(', ')}` : ''}`}${p.remarks?.length
        ? `<ul class="muted small">${p.remarks.slice(0, 5).map((r) => `<li>${esc(r)}</li>`).join('')}${p.remarks.length > 5 ? `<li>and ${p.remarks.length - 5} more like these</li>` : ''}</ul>`
        : ''}</li>`).join('')}</ul>`;
    }
    const flyRows = n.flies.map((f) => `<tr><td>${esc(flyName(f))}</td><td>${f.raw.map((p) => `<code>${esc(p)}</code>`).join('<br>') || '—'}</td>
      <td>${f.mocorr.map((p) => `<code>${esc(p)}</code>`).join('<br>') || '—'}</td><td>${f.recordings.length}</td></tr>`).join('');
    const yamlRows = y.candidates.map((c) => `<tr><td><code>${esc(c.path)}</code></td><td class="muted">${esc(c.reason)}</td>
      <td>${c.n_covered} of ${y.n_matrix_odors} odors</td><td>${attached.has(c.path) ? '<span class="muted">attached</span>'
        : `<button type="button" class="btn small" data-attach-yaml="${esc(c.path)}">attach</button>`}</td></tr>`).join('');
    box.innerHTML = `<div class="msg info lookup">
      <div class="lookup-head"><b>Found on tensor</b><span>${n.raw_data_path_given ? `in <code>${esc(n.raw_data_path_given)}</code> (the raw data path)${n.user ? `, and the folders of ${esc(n.user.name)}` : ''}`
        : `in the folders of ${esc(n.user.name)}`} <span class="muted">(<a href="#settings">settings</a>)</span></span>
        <button type="button" class="btn small" data-again>Look again</button></div>
      <ul><li>Raw data: ${flies('raw', 'raw_dirs', n.raw_data_path)}</li>
        <li>Motion-corrected data: ${flies('mocorr', 'mocorr_dirs', n.mocorr_data_path)}</li>
        <li>ThorImage recordings: ${xml}</li>
        <li>Odor YAML: ${yaml}</li></ul>
      ${flyRows || yamlRows ? `<details><summary>${[flyRows ? 'Each fly' : '', yamlRows ? 'the odor YAMLs tried' : ''].filter(Boolean).join(', and ').replace(/^t/, 'T')}</summary>
        ${flyRows ? `<table class="odor-table"><thead><tr><th>Fly</th><th>Raw data</th><th>Motion-corrected</th><th>Recordings</th></tr></thead><tbody>${flyRows}</tbody></table>` : ''}
        ${yamlRows ? `<table class="odor-table"><thead><tr><th>Odor YAML</th><th>Found by</th><th>Describes</th><th></th></tr></thead><tbody>${yamlRows}</tbody></table>` : ''}
      </details>` : ''}</div>`;
    $('[data-again]', box).addEventListener('click', () => this.lookup());
    $('[data-xml]', box)?.addEventListener('change', (e) => { if (e.target.value) this.addXml({ tensorPath: e.target.value }); }); // chosen
    $$('[data-attach-yaml]', box).forEach((b) => b.addEventListener('click', () => this.addYaml({ tensorPaths: [b.dataset.attachYaml] })));
  }

  // ------------------------------------------------------------------- staging
  reset() {
    this.stage = null; this.data = null; this.yamlCheck = null; this.generatedReadme = ''; this.fileName = '';
    this.nas = null; this.user = null; this._lookupSeq++; this.looking = false; this.xmlAuto = false;
    this.odorCheck = null; this.syncNote = ''; this._odorSeq++;
    clearTimeout(this._saveTimer);
    LS.set(UPLOAD_KEY, null);
    for (const key of DATASET_FIELDS) {
      this._setField(key, null);
      this._mark(key, null);
      this.manual.delete(key);
      this.auto.delete(key);
    }
    $('#nas-lookup').innerHTML = '';
    $('#file-result').innerHTML = '';
    $('#preview').hidden = true;
    $('#step-meta').hidden = true;
    $('#step-readme').hidden = true;
    $('#step-done').hidden = true;
    $('#yaml-list').innerHTML = ''; $('#yaml-check').innerHTML = ''; $('#xml-info').innerHTML = ''; this._renderXml(); this._renderYamlStatus();
    $('#odor-table-check').innerHTML = '';
    $('#meta-errors').innerHTML = ''; $('#commit-errors').innerHTML = '';
    this.permalinkProceed = null;
    this._showPermalink(null);
    window.scrollTo(0, 0);
  }

  // One data file, or several (with the same metadata: their ROIs combined into one dataset).
  async stageFiles(files) {
    this.reset();
    const result = $('#file-result');
    const one = files.length === 1;
    const mb = (files.reduce((n, f) => n + f.size, 0) / 1e6).toFixed(1);
    result.replaceChildren(msgBox('info', `Reading <b>${one ? esc(files[0].name) : `${files.length} files`}</b> (${mb} MB)…`));
    const form = new FormData();
    for (const f of files) form.append('file', f, f.name);
    let res;
    try { res = await api('/api/stage', { method: 'POST', form }); } catch (e) { result.replaceChildren(msgBox('error', `Upload failed: ${esc(e.message)}`)); return; }
    if (!res.ok && res.files) { // (of several, those not accepted, each with its problems)
      const n = res.files.length;
      result.replaceChildren(msgBox('error', `<b>${n === res.n_files ? `None of the ${n} files was accepted`
        : `${n} of the ${res.n_files} files ${n === 1 ? 'was' : 'were'} not accepted`}.</b> Fix these and choose all ${res.n_files} files again:`));
      for (const f of res.files) {
        result.appendChild(msgBox('error', `<b>${esc(f.filename)}</b>:${listHtml(f.errors)}`));
        if (f.rois) result.appendChild(roiNamesBox(f.rois));
        if (f.warnings?.length) result.appendChild(msgBox('warn', `Also, of ${esc(f.filename)}:${listHtml(f.warnings)}`));
      }
      return;
    }
    if (!res.ok) {
      result.replaceChildren(msgBox('error', `<b>${one ? `${esc(files[0].name)} was` : `The ${files.length} files were`} not accepted.</b>
        Fix these and choose ${one ? 'the file' : 'them'} again:${listHtml(res.errors || [res.error])}`));
      if (res.rois) result.appendChild(roiNamesBox(res.rois));
      if (res.warnings?.length) result.appendChild(msgBox('warn', `Also:${listHtml(res.warnings)}`));
      return;
    }
    this.stage = res.stage;
    this.data = res.data;
    this.fileName = filesLabel(res.stage.data_files.map((f) => f.name));
    this._showStaged();
    this._autofill();
    this.lookup();
    this.checkOdors();
    this._save();
    $('#step-meta').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  // the data file(s) staged: a summary and preview, then the form
  _showStaged() {
    const result = $('#file-result'), name = this.fileName;
    const s = this.data.summary;
    const warn = this.data.warnings || [];
    const names = (this.stage.data_files || [{ name }]).map((f) => f.name);
    result.innerHTML = '';
    const okBox = msgBox('ok', names.length === 1 ? `<b>${esc(name)}</b> passed validation (${esc(s.source_format)}).`
      : `<b>All ${esc(name)}</b> passed validation (${esc(s.source_format)}), their ROIs combined into one dataset.`);
    okBox.insertAdjacentHTML('beforeend', `<div class="summary-grid">
      <div><span>flies</span>${s.n_flies ? `${s.n_flies} (${esc(s.first_date)}${s.first_date !== s.last_date ? ' to ' + esc(s.last_date) : ''})` : 'not given'}</div>
      <div><span>ROI columns</span>${s.n_units.toLocaleString()} (${esc(s.roi_kind)})</div>
      ${Object.entries(s.extra_levels || {}).map(([k, vs]) => `<div><span>${esc(k)} <span class="muted">(of each ROI)</span></span>${vs.map(esc).join(', ')}</div>`).join('')}
      <div><span>odors</span>${s.n_odors} in ${s.panels.length} panel${s.panels.length === 1 ? '' : 's'}</div>
      <div><span>trials per odor</span>${!s.has_repeat_level ? 'not given (a row each)' : s.repeats_min === s.repeats_max ? s.repeats_min : s.repeats_min + '–' + s.repeats_max}</div>
      <div><span>missing cells</span>${(s.nan_fraction * 100).toFixed(1)}%</div>
      <div><span>value range</span>${fmtNum(s.vmin)} to ${fmtNum(s.vmax)}</div>
    </div>`);
    if (names.length > 1) {
      okBox.insertAdjacentHTML('beforeend', `<details class="data-files"><summary>The ${names.length} files</summary>
        <ul>${names.map((n) => `<li><code>${esc(n)}</code></li>`).join('')}</ul></details>`);
    }
    result.appendChild(okBox);
    if (warn.length) result.appendChild(msgBox('warn', `Worth a look:${listHtml(warn)}`));

    $('#preview').hidden = false;
    $('#preview-caption').textContent = 'This is exactly what will be shown after saving. Hover a cell for its value.';
    if (!this.viewer) this.viewer = new MatrixViewer($('#preview-viewer'), { asUploaded: true });
    this.viewer.setNeuralData(this.data, { title: name, fileStem: filesStem(names), kc: this._kc(), responseCalc: $('#step-meta').response_calc.value });
    $('#step-meta').hidden = false;
  }

  // ------------------------------------------------------- continuing it later
  _saveSoon() {
    clearTimeout(this._saveTimer);
    this._saveTimer = setTimeout(() => this._save(), 300);
  }

  // the upload under way (its stage on the server, the form as filled in) kept in this
  // browser, to be continued when the tab is opened again (`resume`)
  _save() {
    if (!this.stage) return;
    const fields = {};
    for (const el of $('#step-meta').elements) {
      if (el.name && el.type !== 'file' && (el.type !== 'radio' || el.checked)) fields[el.name] = el.value;
    }
    const readme = $('#step-readme').hidden ? null : { text: $('#readme-text').value, generated: this.generatedReadme };
    LS.set(UPLOAD_KEY, { stage_id: this.stage.stage_id, file: this.fileName, saved_at: Date.now() / 1000, fields,
      manipulations: fieldValue($('#step-meta'), 'manipulations'), manual: [...this.manual], xml_auto: this.xmlAuto, readme });
  }

  // Continues the upload kept in this browser (`_save`), while the server still has it.
  async resume() {
    const saved = LS.get(UPLOAD_KEY, null);
    if (!saved?.stage_id || this.stage) return;
    let res;
    try { res = await api(`/api/stage/${encodeURIComponent(saved.stage_id)}`); } catch (e) {
      if (!e.message.startsWith('cannot reach')) LS.set(UPLOAD_KEY, null);
      $('#file-result').replaceChildren(msgBox('warn', `Your upload of <b>${esc(saved.file)}</b> could not be continued: ${esc(e.message)}.`));
      return;
    }
    if (this.stage) return; // a file was dropped meanwhile
    this.stage = res.stage;
    this.data = res.data;
    this.fileName = saved.file;
    this._showStaged();
    const form = $('#step-meta');
    for (const el of form.elements) {
      if (!el.name || !(el.name in saved.fields)) continue;
      if (el.type === 'radio') el.checked = el.value === saved.fields[el.name]; else el.value = saved.fields[el.name];
    }
    for (const key of COMBO_FIELDS) { const [s, other] = comboEls(form, key); other.hidden = s.value !== '__other__'; }
    setFieldValue(form, 'manipulations', saved.manipulations || []);
    this.calcPreview.show();
    this.viewer?.setResponseCalc(form.response_calc.value);
    this.manual = new Set(saved.manual);
    this.xmlAuto = !!saved.xml_auto;
    syncPower(form);
    for (const key of DATASET_FIELDS) if (form[key].value.trim()) checkPathInput(form[key], form[key].nextElementSibling);
    this._renderYaml(res);
    this._renderXml();
    if (saved.readme) {
      this.generatedReadme = saved.readme.generated;
      $('#readme-text').value = saved.readme.text;
      $('#readme-preview').innerHTML = renderMarkdown(saved.readme.text);
      $('#step-readme').hidden = false;
    }
    const note = msgBox('info', `Continuing your upload of <b>${esc(saved.file)}</b>, as you left it ${esc(fmtEpoch(saved.saved_at))}.
      <button type="button" class="btn small" data-start-over>Start over</button>`);
    $('[data-start-over]', note).addEventListener('click', () => this.reset());
    $('#file-result').prepend(note);
    this._autofill();
    this.lookup();
  }

  // ------------------------------------------------- its odors in the odor table
  async checkOdors() {
    const stageId = this.stage?.stage_id, seq = ++this._odorSeq;
    if (!stageId) return;
    if (!this.odorCheck) this._renderOdorCheck();
    let res;
    try { res = await api(`/api/stage/${stageId}/odors`); } catch (e) {
      if (seq === this._odorSeq) $('#odor-table-check').replaceChildren(msgBox('error', `Could not check its odors against the odor table: ${esc(e.message)}`));
      return;
    }
    if (seq !== this._odorSeq || this.stage?.stage_id !== stageId) return;
    this.odorCheck = res;
    this._renderOdorCheck();
  }

  // whether its data is of KCs: its coding unit in the form, or its ROI level 'cells'
  _kc() {
    return isKcData(fieldValue($('#step-meta'), 'coding_unit') || '', this.data?.summary?.col_levels);
  }

  // the odors of the data not one odor in the odor table (as in the data)
  _unmatchedOdors() { return [...new Set((this.odorCheck?.rows || []).filter((r) => r.odor_id == null).map((r) => r.odor))]; }

  // Under the odor YAMLs: whether each of the dataset's odors is one in the odor table
  // (matched as in Browse, through the YAMLs attached), which saving waits for; if not,
  // their rows for the odor sheet to copy, and a button syncing the odor table from it.
  _renderOdorCheck() {
    const box = $('#odor-table-check'), c = this.odorCheck;
    if (!this.stage) { box.replaceChildren(); return; }
    if (!c) { box.innerHTML = '<p class="muted small">Checking its odors against the odor table…</p>'; return; }
    const table = '<a href="#odors">odor table</a>';
    const n = new Set(c.rows.map((r) => r.odor)).size, k = this._unmatchedOdors().length;
    const note = this.syncNote ? ` <span class="muted">(${esc(this.syncNote)})</span>` : '';
    const upper = c.case?.uppercase || [], codes = (names) => names.map((x) => `<code>${esc(x)}</code>`).join(', ');
    const caps = upper.length ? `<p><b>${upper.length} of its odor names ${upper.length === 1 ? 'has' : 'have'} capital letters</b> (${codes(upper)}),
      and new odor names must be lowercase (set in the Admin tab): rename ${upper.length === 1 ? 'it' : 'them'} in the data file, and add it again.</p>` : '';
    const clashes = (c.case?.clashes || []).length ? `<p class="small">${c.case.clashes.map((g) => codes(g)).join('; ')} differ only in case: where
      odor names are shown in lowercase (Settings), they are shown as they are, so as not to look the same.</p>` : '';
    if (!k) {
      box.innerHTML = upper.length ? `<div class="msg error">${caps}${clashes}</div>`
        : `<div class="yaml-file-check ok">✓ Each of its ${n} odors is in the ${table}.${note}</div>${clashes ? `<div class="msg info">${clashes}</div>` : ''}`;
      return;
    }
    const hours = this.options?.stage_ttl_hours ?? 48;
    box.innerHTML = odorSheetHelp(c, `<p><b>${k} of its ${n} odors ${k === 1 ? 'is' : 'are'} not in the ${table}</b>: the dataset can be saved once ${k === 1 ? 'it is' : 'they are'}.</p>${caps}${clashes}`, {
      note: this.syncNote, fold: 'upload',
      ambiguousFix: 'attach an odor YAML naming the dataset\'s (above), or give them abbreviations of their own in the sheet and sync it here.',
      after: ` You can leave this page meanwhile: this upload is kept for ${hours} hours after you last worked on it, and continues where you
        left it when you open the Upload tab again in this browser.`,
    });
  }

  // Syncs the odor table from the odor sheet (`syncOdorSheet`), then checks its odors again
  async syncSheet(btn) {
    const note = await syncOdorSheet(btn);
    if (note == null) return;
    this.syncNote = note;
    setStatus(btn.nextElementSibling, 'Checking its odors again…');
    await this.checkOdors();
  }

  // files: File objects, or {tensorPaths} for files on tensor
  async addYaml(files) {
    const stageId = this.stage.stage_id;
    let req;
    if (files.tensorPaths) req = { method: 'POST', json: { tensor_paths: files.tensorPaths } };
    else {
      const form = new FormData();
      for (const f of files) form.append('file', f, f.name);
      req = { method: 'POST', form };
    }
    const box = $('#yaml-check');
    box.replaceChildren(msgBox('info', 'Checking the odors against the YAML…'));
    let res;
    try { res = await api(`/api/stage/${stageId}/odor_yaml`, req); } catch (e) { box.replaceChildren(msgBox('error', esc(e.message))); return; }
    if (this.stage?.stage_id === stageId) this._renderYaml(res);
  }

  async removeYaml(name) {
    const res = await api(`/api/stage/${this.stage.stage_id}/odor_yaml/${encodeURIComponent(name)}`, { method: 'DELETE' });
    this._renderYaml(res);
  }

  _renderYaml(res) {
    this.stage = res.stage;
    this.yamlCheck = res.check;
    const list = $('#yaml-list');
    const fresh = new Set((res.added || []).map((a) => a.name));
    const files = new Map((res.files || []).map((f) => [f.name, f]));
    list.innerHTML = res.stage.odor_yamls.map((y) => `<div class="yaml-file${fresh.has(y.name) ? ' fresh' : ''}">
      <div class="file"${y.tensor_path ? ` data-src="nas" title="${esc(`${SOURCES.nas}: ${y.tensor_path}`)}"` : ''}>
      <code>${esc(y.name)}</code><span class="muted">${y.n_odors} odors${y.tensor_path ? `, from <code>${esc(y.tensor_path)}</code>` : ''}</span>
      <button type="button" class="btn small" data-remove="${esc(y.name)}">remove</button></div>
      ${files.has(y.name) ? yamlFileCheck(files.get(y.name)) : ''}</div>`).join('');
    $$('[data-remove]', list).forEach((b) => b.addEventListener('click', () => this.removeYaml(b.dataset.remove)));
    const box = $('#yaml-check');
    box.innerHTML = '';
    // what this request did, as a file of the same name replaces one looks the same in the list
    const done = (res.added || []).map((a) => `${a.replaced ? 'Replaced' : 'Added'} <code>${esc(a.name)}</code>`
      + `${a.tensor_path ? `, from tensor (<code>${esc(a.tensor_path)}</code>),` : a.replaced ? ' with the file uploaded' : ''} (${a.n_odors} odors).`);
    if (res.removed) done.push(`Removed <code>${esc(res.removed)}</code>.`);
    if (done.length) box.appendChild(msgBox('info', done.join('<br>')));
    if (res.errors?.length) box.appendChild(msgBox('error', `Not added:${listHtml(res.errors)}`));
    if (this.nas) this._renderLookup();
    this._renderYamlStatus();
    this.checkOdors(); // matched through the YAMLs
    this._saveSoon();
    const c = res.check;
    if (!c) return;
    if (c.ok) {
      box.appendChild(msgBox('ok', `All ${c.n_matrix_odors} odors in the matrix are described in the YAML${c.unused_yaml.length ? ` (${c.unused_yaml.length} YAML odors are not in the matrix: ${esc(c.unused_yaml.join(', '))})` : ''}.`));
    } else {
      const rows = c.missing.map((m) => `<tr><td><code>${esc(m.odor)}</code></td><td class="muted">${esc(m.hint)}</td></tr>`).join('');
      box.appendChild(msgBox('error', `<b>${c.missing.length} of ${c.n_matrix_odors} odors in the matrix are not in the YAML</b> (name and concentration must both match). Add the right YAML, remove this one, or fix the file; saving is blocked until the check passes.<table class="check-table">${rows}</table>`));
    }
  }

  // file: a File, or {tensorPath} for one on tensor; auto: attached by a lookup, not by hand
  async addXml(file, { auto = false } = {}) {
    const stageId = this.stage.stage_id;
    let req;
    if (!(file instanceof File)) req = { method: 'POST', json: { tensor_path: file.tensorPath } };
    else {
      const form = new FormData();
      form.append('file', file, file.name);
      req = { method: 'POST', form };
    }
    $('#xml-status').textContent = 'Reading…';
    let res;
    try { res = await api(`/api/stage/${stageId}/experiment_xml`, req); } catch (e) { this._renderXml(); $('#xml-info').replaceChildren(msgBox('error', esc(e.message))); return; }
    if (this.stage?.stage_id !== stageId) return;
    if (!res.ok) { this._renderXml(); $('#xml-info').replaceChildren(msgBox('error', `Not added:${listHtml(res.errors)}`)); return; }
    this.stage = res.stage;
    this.xmlAuto = auto;
    this._saveSoon();
    this._renderXml();
    if (this.nas) this._renderLookup();
  }

  _renderXml() {
    const st = this.stage, status = $('#xml-status');
    markSource(status, null);
    if (!st?.experiment_xml) { status.textContent = ''; return; }
    const from = st.experiment_xml_tensor_path;
    status.innerHTML = `<code>${esc(st.experiment_xml)}</code> added${from ? ` from <code>${esc(from)}</code>` : ''}`;
    if (from) markSource(status, 'nas');
    const info = st.experiment_xml_info || {};
    const kv = [];
    if (info.date) kv.push(['date', info.date]);
    if (info.software_version) kv.push(['ThorImage', info.software_version]);
    if (info.lsm) kv.push(['frame', `${info.lsm.pixelX ?? '?'} × ${info.lsm.pixelY ?? '?'} px${info.lsm.frameRate ? `, ${info.lsm.frameRate} fps` : ''}${info.lsm.pixelSizeUM ? `, ${info.lsm.pixelSizeUM} µm/px` : ''}`]);
    if (info.zstage?.steps) kv.push(['z planes', `${info.zstage.steps}${info.zstage.stepSizeUM ? ` × ${info.zstage.stepSizeUM} µm` : ''}`]);
    if (info.pockels?.start != null) kv.push(['pockels', `${info.pockels.start}%`]);
    $('#xml-info').innerHTML = kv.length ? `<div class="kv">${kv.map(([k, v]) => `<span>${esc(k)}</span><span>${esc(v)}</span>`).join('')}</div>` : '';
  }

  collectMetadata() { return fieldValues($('#step-meta'), Object.keys(METADATA_FIELDS)); }

  _localChecks(meta) {
    const errs = metadataProblems(meta, { calc: this.calcPreview });
    if (this.yamlCheck && !this.yamlCheck.ok) errs.push('the odor YAML check has not passed');
    const upper = this.odorCheck?.case?.uppercase || [];
    if (upper.length) errs.push(`${upper.length} of its odor names ${upper.length === 1 ? 'has' : 'have'} capital letters, and new ones must be lowercase (see under the odor YAML)`);
    const unmatched = this._unmatchedOdors();
    if (unmatched.length) {
      errs.push(`${unmatched.length} of its odors ${unmatched.length === 1 ? 'is' : 'are'} not in the odor table (see under the odor YAML): `
        + `add ${unmatched.length === 1 ? 'it' : 'them'} to the odor sheet and sync it there`);
    }
    return errs;
  }

  async generateReadme() {
    const meta = this.collectMetadata();
    const errs = this._localChecks(meta);
    const box = $('#meta-errors');
    box.innerHTML = '';
    if (errs.length) { box.appendChild(msgBox('error', `Before generating the README:${listHtml(errs)}`)); return; }
    settings.rememberName(meta.uploader_name);
    let res;
    try { res = await api(`/api/stage/${this.stage.stage_id}/readme`, { method: 'POST', json: { metadata: meta } }); } catch (e) { box.appendChild(msgBox('error', esc(e.message))); return; }
    if (!res.ok) { box.appendChild(msgBox('error', `The server rejected the details:${listHtml(res.errors)}`)); this._showPermalink(null); return; }
    if (res.warnings?.length) box.appendChild(msgBox('warn', `Worth a look:${listHtml(res.warnings)}`));
    this._showPermalink(res.permalink);
    this.generatedReadme = res.readme;
    $('#readme-text').value = res.readme;
    $('#readme-preview').innerHTML = renderMarkdown(res.readme);
    $('#step-readme').hidden = false;
    this._save();
    $('#step-readme').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  // The orphaned permalink this upload takes over once saved, if any (the server's
  // _permalink_check: {slug, exact, was, orphaned_at, differences}), said above the Save
  // button; if it is not the same as the dataset it was of, what differs, and Proceed, to be
  // pressed before it can be saved. A Proceed pressed is kept while it is the same one.
  _showPermalink(p) {
    this.permalink = p || null;
    this.permalinkProceed = p && (p.exact || this.permalinkProceed === p.slug) ? p.slug : null;
    this._renderPermalink();
  }

  _renderPermalink() {
    const box = $('#upload-permalink'), p = this.permalink, btn = $('#commit-btn');
    btn.disabled = !!p && this.permalinkProceed !== p.slug;
    btn.title = btn.disabled ? 'Press Proceed (above) first' : '';
    if (!p) { box.replaceChildren(); return; }
    const link = `<a href="/d/${encodeURIComponent(p.slug)}" target="_blank" rel="noopener"><code>${esc(p.slug)}</code></a>`;
    const was = `It was of dataset ${esc(p.was)}, deleted ${esc(fmtDay(p.orphaned_at))}.`;
    if (p.exact) {
      box.replaceChildren(msgBox('info', `This is the dataset the orphaned permalink ${link} was of. ${was} Once this is saved, the permalink points to it.`));
    } else if (this.permalinkProceed === p.slug) {
      box.replaceChildren(msgBox('warn', `Once this is saved, the orphaned permalink ${link} points to it, though they differ:${listHtml(p.differences)}${was}`));
    } else {
      const m = msgBox('warn', `<b>This is like the dataset the orphaned permalink ${link} was of, but not the same.</b> ${was} What differs:${listHtml(p.differences)}
        <div class="actions"><button type="button" class="btn warn" data-proceed>Proceed</button><span>The permalink will then point to this dataset, once it is saved.</span></div>`);
      $('[data-proceed]', m).addEventListener('click', () => { this.permalinkProceed = p.slug; this._renderPermalink(); });
      box.replaceChildren(m);
    }
  }

  async commit() {
    const meta = this.collectMetadata();
    const errs = this._localChecks(meta);
    const box = $('#commit-errors');
    box.innerHTML = '';
    if (errs.length) { box.appendChild(msgBox('error', `Not saved:${listHtml(errs)}`)); return; }
    const readme = $('#readme-text').value;
    const btn = $('#commit-btn');
    btn.disabled = true; btn.textContent = 'Saving…';
    let res;
    try {
      res = await api(`/api/stage/${this.stage.stage_id}/commit`, { method: 'POST', json: { metadata: meta, readme, readme_edited: readme !== this.generatedReadme,
        permalink_proceed: this.permalinkProceed } });
    } catch (e) { box.appendChild(msgBox('error', esc(e.message))); btn.textContent = 'Save to database'; this._renderPermalink(); return; }
    btn.textContent = 'Save to database';
    if (!res.ok) {
      box.appendChild(msgBox('error', `Not saved:${listHtml(res.errors)}`));
      if ('permalink' in res) this._showPermalink(res.permalink); else this._renderPermalink();
      return;
    }
    this._showPermalink(null);
    settings.rememberName(meta.uploader_name);
    LS.set(UPLOAD_KEY, null);
    $('#step-done').hidden = false;
    $('#done-text').innerHTML = `Dataset <b>#${res.dataset_id}</b> — ${esc(res.title)} — is in the database.`
      + (res.permalink ? ` Its permalink, taken over: <a href="/d/${encodeURIComponent(res.permalink)}">${esc(permalinkUrl(res.permalink))}</a>.` : '');
    $('#done-link').href = `#browse/${res.dataset_id}`;
    $('#step-done').scrollIntoView({ behavior: 'smooth', block: 'start' });
    browse.invalidate();
  }
}

// =================================================================== BROWSE
// a coding unit matched as the Merge tab matches it: in any case, spaces collapsed
const unitKey = (u) => (u || '').trim().replace(/\s+/g, ' ').toLowerCase();

// whether data is of KCs: by its coding unit (as metadata.is_kc), or its ROI level being 'cells' (KC ids)
const KC_UNITS = ['kc', 'kcs', 'kenyon cell', 'kenyon cells'];
const isKcData = (codingUnit, colLevels) => KC_UNITS.includes(unitKey(codingUnit)) || (colLevels || []).includes('cells');

// The coding unit menu `sel` (each unit spelled as first uploaded, the most common first,
// as in the Merge tab), with `unit` (a unitKey, '' for all) chosen; returns the datasets to
// list: all of them if that unit is no longer uploaded.
function filterByUnit(datasets, sel, unit) {
  const units = new Map();
  for (const d of datasets.slice().sort((a, b) => a.id - b.id)) {
    const k = unitKey(d.coding_unit);
    if (!units.has(k)) units.set(k, { label: d.coding_unit.trim().replace(/\s+/g, ' '), n: 0 });
    units.get(k).n++;
  }
  const keys = [...units.keys()].sort((a, b) => units.get(b).n - units.get(a).n || a.localeCompare(b));
  const html = `<option value="">All (${datasets.length})</option>`
    + keys.map((k) => `<option value="${esc(k)}">${esc(units.get(k).label)} (${units.get(k).n})</option>`).join('');
  if (sel.innerHTML !== html) sel.innerHTML = html;
  const chosen = units.has(unit) ? unit : '';
  sel.value = chosen;
  return chosen ? datasets.filter((d) => unitKey(d.coding_unit) === chosen) : datasets;
}

// The datasets as listed in Browse and Compare: of the same recordings calculated otherwise
// (`sets`: GET /api/datasets' calculations, Database.default_calculations), one entry, their
// default, with `calcs` (all of them, in order of upload) and the `created_at` of the first
// uploaded (where it is listed by upload, whichever is the default).
function listedDatasets(datasets, sets) {
  const byId = new Map(datasets.map((d) => [d.id, d])), others = new Set(), entries = new Map();
  for (const s of sets || []) {
    const calcs = s.ids.map((i) => byId.get(i)).filter(Boolean);
    if (calcs.length < 2 || !byId.has(s.default)) continue;
    const first = calcs.reduce((a, b) => (Date.parse(b.created_at) < Date.parse(a.created_at) ? b : a)).created_at;
    for (const d of calcs) if (d.id !== s.default) others.add(d.id);
    entries.set(s.default, { calcs, created_at: first });
  }
  return datasets.filter((d) => !others.has(d.id)).map((d) => (entries.has(d.id) ? { ...d, ...entries.get(d.id) } : d));
}

// a listed entry (`listedDatasets`) as the calculation of it ticked (`has(id)`), if only
// others than its default are (ticked before another was made the default), else as it is
const listedAs = (d, has) => {
  const c = has(d.id) ? null : d.calcs?.find((x) => x.id !== d.id && has(x.id));
  return c ? { ...c, created_at: d.created_at, calcs: d.calcs } : d;
};

// the end of the last line of a listed entry of the same recordings calculated otherwise, in
// Browse: its response calculation, then the others' (HTML)
const calcsText = (d) => (!d.calcs ? '' : `, ${esc(calcText(d) || 'response calculation not given')}; other response calcs.: `
  + d.calcs.filter((c) => c.id !== d.id).map((c) => esc(calcText(c) || 'not given')).join(', '));

// The other sets of the same recordings calculated otherwise (`sets`: GET /api/datasets'
// calculations) calculated the same ways as dataset `id`'s set (as metadata.same_response_calc
// matches them): of each, [{id: its dataset calculated as `id` is, default}]
function sameCalcSets(id, datasets, sets) {
  const byId = new Map(datasets.map((d) => [d.id, d]));
  const mine = sets.find((s) => s.ids.includes(id));
  if (!mine || !byId.has(id)) return [];
  const key = (s) => JSON.stringify(s.ids.map((i) => calcText(byId.get(i))).sort()), k = key(mine), calc = calcText(byId.get(id));
  return sets.filter((s) => s !== mine && s.ids.every((i) => byId.has(i)) && key(s) === k)
    .map((s) => ({ id: s.ids.find((i) => calcText(byId.get(i)) === calc), default: s.default }));
}

// sets of the same recordings calculated otherwise with those saved (`saved`) in place of theirs
const withCalcSets = (sets, saved) => [...sets.filter((s) => !saved.some((x) => s.ids.some((i) => x.ids.includes(i)))), ...saved];

// How dataset `d`'s responses were calculated, as Browse shows it right of its title and
// Compare in its list (HTML: its label over it). Of the same recordings calculated
// otherwise (`calcs`, each a dataset of its own; `def`, their default), a menu of them, and
// right of it a button to make `d` their default (`default_calc`: the one listed in Browse
// and Compare, and merged), `extra` (more buttons), then a status
function calcControls(d, calcs, def, extra = '') {
  const text = (c) => esc(calcText(c) || 'not given'), label = '<span class="muted">Response calculation:</span>';
  if (!calcs) return `<span class="ds-calc-text">${label}<span>${text(d)}</span></span>`;
  const sorted = [...calcs].sort((a, b) => a.id - b.id);
  return `<label class="ds-calc-text">${label}<select data-calcs="${sorted.map((c) => c.id).join(',')}"
      title="The same recordings calculated otherwise, each a dataset of its own">${sorted.map((c) => `<option value="${c.id}"${c.id === d.id ? ' selected' : ''}>${
        text(c)}${c.id === def ? ' (default)' : ''}</option>`).join('')}</select></label>
    <button type="button" class="btn" data-act="default" data-id="${d.id}"${d.id === def ? ' disabled title="It is the default of its recordings\' calculations already"'
      : ' title="List this calculation of its recordings, in Browse and Compare, instead of the others, and merge it by default"'}><span>Set Default<br>Response Calc.</span></button>
    ${extra}<span class="dl-status" data-role="status"></span>`;
}

// Makes dataset `id` the default calculation of its recordings; and, if asked to
// (`askCalcDefaults`), the same calculation of other recordings calculated the same ways
// (`sameCalcSets`) the default of each. loaded: GET /api/datasets as last loaded (if it
// cannot be read again). Browse and Compare are told of the sets saved (`calcsSaved`).
// Resolves to them ([{ids, default}]), or null if asked to set none; throws with why if
// they could not be set.
async function saveDefaultCalc(id, loaded) {
  let all = loaded;
  try { all = await api('/api/datasets'); } catch { /* (as last loaded) */ }
  const byId = new Map(all.datasets.map((d) => [d.id, d]));
  const sets = all.calculations || [], mine = sets.find((s) => s.ids.includes(id))?.ids || [id];
  const others = sameCalcSets(id, all.datasets, sets), change = others.filter((s) => s.id !== s.default);
  let also = [];
  if (change.length) {
    const answer = await askCalcDefaults(id, mine, change, others.filter((s) => s.id === s.default), byId);
    if (answer === 'all') also = change.map((s) => s.id);
    else if (answer !== 'one') return null;
  }
  let res;
  try { res = await api(`/api/datasets/${id}/default_calc`, { method: 'PUT', json: { others: also } }); } catch (e) { res = { errors: [e.message] }; }
  if (!res.ok) throw new Error(res.errors.join('; '));
  const saved = [{ ids: res.ids, default: res.default }, ...res.others];
  browse.calcsSaved(saved);
  comparePage.calcsSaved(saved);
  return saved;
}

// Asks whether to make dataset `id`'s calculation the default of other recordings calculated
// the same ways (as its own, `mine`: their ids) too: `change`, [{id, default}] of those of
// another default (if their defaults differ, a line for each), `already` those of it.
// Resolves to 'all', 'one' (only its own recordings), or else (none).
function askCalcDefaults(id, mine, change, already, byId) {
  const calc = (i) => `“${esc(calcText(byId.get(i)) || 'not given')}”`;
  const names = (ids) => ids.map((i) => `#${i} ${datasetName(byId.get(i), false)}, ${esc(byId.get(i).uploader_name)}`).join('; ');
  const byDefault = new Map();
  for (const s of change) { const k = calcText(byId.get(s.default)); byDefault.set(k, [...(byDefault.get(k) || []), s.default]); }
  const cases = [...byDefault.values()], n = change.length, they = n === 1 ? 'It now defaults' : 'They now default';
  $('#calc-default-confirm-q').innerHTML = `Also make ${calc(id)} the default response calculation of the ${n === 1 ? 'other set' : `${n} other sets`}
    of recordings calculated the same ways? ${cases.length === 1 ? `${they} to ${calc(cases[0][0])}: ${names(cases[0])}.` : `${they} to:`}`;
  $('#calc-default-confirm-cases').innerHTML = cases.length === 1 ? ''
    : cases.map((c) => `<li>${calc(c[0])} (${c.length}): ${names(c)}</li>`).join('');
  const calcs = mine.map(calc);
  $('#calc-default-confirm-detail').innerHTML = `Each set is calculated as ${calcs.slice(0, -1).join(', ')} and ${calcs.at(-1)}.`
    + (already.length ? ` Already defaulting to ${calc(id)}: ${names(already.map((s) => s.id))}.` : '');
  return askDialog($('#calc-default-confirm'));
}

// when a dataset was uploaded, said in lists grouped by who uploaded them or when
const uploadedText = (d, group) => (['uploader', 'uploaded'].includes(group) && d.created_at ? `, uploaded ${esc(d.created_at.slice(0, 10))}` : '');
// the panels of datasets that are of diagnostic odors (e.g. glomeruli_diagnostics), as the
// server tells (each panel's `diagnostic`), listed last
const diagnosticPanels = (datasets) => new Set(datasets.flatMap((d) => d.panels.filter((p) => p.diagnostic).map((p) => p.panel)));
// panels in the order of a list by panel: by name but for case, those of `diag` last
const panelOrder = (diag) => (a, b) => diag.has(a) - diag.has(b) || a.localeCompare(b, undefined, { sensitivity: 'base' });
// All of a dataset's panels, each once and in that order, as a line of its item in a list
// not grouped by panel (HTML; nothing if it has none). Comma-separated, wrapping after a comma.
function panelsLine(d, group) {
  if (group === 'panel' || !d.panels.length) return '';
  const names = [...new Set(d.panels.map((p) => p.panel))].sort(panelOrder(diagnosticPanels([d])));
  return `<span class="s panels">${names.map(esc).join(',<wbr>')}</span>`;
}

// Datasets in the groups of a list (`group`: 'panel', by the panels the form gave, else
// the file's, diagnostics last (and `diag`); 'date', by the month of their last fly;
// 'uploader', by who uploaded them; or 'uploaded', by the month they were uploaded), each
// newest first (by their last fly, or when uploaded for those two): [{label, datasets, diag}]
function datasetGroups(datasets, group) {
  const newest = (ds, key = 'last_fly_date') => ds.slice().sort((a, b) => (b[key] || '').localeCompare(a[key] || '') || b.id - a.id);
  if (group === 'date' || group === 'uploaded') {
    const key = group === 'date' ? 'last_fly_date' : 'created_at';
    const ds = newest(datasets, key);
    return runsOf(ds, (d) => (d[key] || '').slice(0, 7) || 'unknown date').map((m) => ({ label: m.key, datasets: ds.slice(m.start, m.end) }));
  }
  const groups = new Map(); // (label as first written, by its key)
  const add = (key, label, d) => {
    if (!groups.has(key)) groups.set(key, { label, datasets: [] });
    groups.get(key).datasets.push(d);
  };
  if (group === 'uploader') {
    for (const d of datasets) add((d.uploader_name || '').trim().toLowerCase(), d.uploader_name || '(no uploader)', d);
    return [...groups.values()].sort((a, b) => a.label.localeCompare(b.label, undefined, { sensitivity: 'base' }))
      .map((g) => ({ ...g, datasets: newest(g.datasets, 'created_at') }));
  }
  for (const d of datasets) {
    const panels = (d.panels.some((p) => p.source === 'form') ? d.panels.filter((p) => p.source === 'form') : d.panels).map((p) => p.panel);
    for (const p of panels.length ? panels : ['(no panel name)']) add(p, p, d);
  }
  const diag = diagnosticPanels(datasets);
  return [...groups.values()]
    .map((g) => ({ ...g, datasets: newest(g.datasets), diag: diag.has(g.label) }))
    .sort((a, b) => panelOrder(diag)(a.label, b.label));
}

class Browse {
  constructor() {
    this.datasets = null;
    this.group = LS.get('olfdb.browse_group', 'panel');
    this.unit = LS.get('olfdb.browse_unit', ''); // unitKey of the one coding unit listed, '' for all
    this.selected = null;
    this.calcSets = []; // the same recordings calculated otherwise, each set's ids and default (GET /api/datasets' calculations)
    this.picked = new Set(); // ticked for download
    this.viewer = null;
    this.cache = new Map();
    $('#ds-calc').addEventListener('change', (e) => { if (e.target.matches('select')) location.hash = `#browse/${e.target.value}`; });
    $('#ds-calc').addEventListener('click', (e) => { if (e.target.closest('[data-act=default]')) this._setDefaultCalc(); });
    $$('#tab-browse .seg button').forEach((b) => b.addEventListener('click', () => { this.group = b.dataset.group; LS.set('olfdb.browse_group', this.group); this.renderList(); }));
    $('#browse-unit').addEventListener('change', (e) => { this.unit = e.target.value; LS.set('olfdb.browse_unit', this.unit); this.renderList(); });
    $('#ds-temp-delete').addEventListener('click', () => this._deleteTemporary(this.selected));
    $('#ds-readme-toggle').addEventListener('click', () => {
      const p = $('#ds-readme');
      p.hidden = !p.hidden;
      $('#ds-readme-toggle').setAttribute('aria-expanded', String(!p.hidden));
    });
    this.readmeDrafts = new Map(); // dataset id -> its README as being edited (kept while another is shown)
    $('#ds-readme-edit').addEventListener('click', () => this.editReadme());
    $('#ds-readme-save').addEventListener('click', () => this.saveReadme());
    $('#ds-readme-text').addEventListener('input', (e) => {
      if (this.selected != null) this.readmeDrafts.set(this.selected, e.target.value);
      $('#ds-readme-preview').innerHTML = renderMarkdown(e.target.value);
    });
    window.addEventListener('beforeunload', (e) => {
      if ([...this.readmeDrafts].some(([id, text]) => text !== this.cache.get(id)?.d.readme_md) || this._editChanged().length) {
        e.preventDefault(); e.returnValue = '';
      }
    });
    this.editOf = null; // {id, start}: the dataset in the Edit panel, and its values as filled in
    const edit = $('#ds-edit');
    $('#ds-edit-toggle').addEventListener('click', () => {
      edit.hidden = !edit.hidden;
      $('#ds-edit-toggle').setAttribute('aria-expanded', String(!edit.hidden));
      if (!edit.hidden && this.cache.has(this.selected) && this.editOf?.id !== this.selected) this._fillEdit(this.selected);
    });
    $('[data-role=cancel]', edit).addEventListener('click', () => {
      this.editOf = null;
      edit.hidden = true;
      $('#ds-edit-toggle').setAttribute('aria-expanded', 'false');
    });
    this.editCalc = wireFields(edit);
    const link = $('#ds-permalink');
    link.addEventListener('click', (e) => {
      const act = e.target.closest('[data-act]')?.dataset.act, d = this.cache.get(this.selected)?.d;
      if (!act || !d) return;
      if (act === 'copy') navigator.clipboard?.writeText(permalinkUrl(d.permalink.slug)).then(() => { e.target.textContent = 'Copied'; }, () => {});
      if (act === 'edit') this._editPermalink(d);
      if (act === 'cancel') this._showPermalink(d);
    });
    link.addEventListener('input', (e) => {
      if (e.target.name !== 'slug') return;
      const problem = slugProblem(e.target.value), why = $('[data-role=why]', link);
      why.textContent = problem;
      why.className = problem ? 'bad small' : 'muted small';
      $('button[type=submit]', link).disabled = !!problem;
    });
    link.addEventListener('submit', (e) => { e.preventDefault(); this._savePermalink(e.target.slug.value); });
    edit.uploader_name.addEventListener('input', () => showNameCheck(edit.uploader_name, this._editNameProblem()));
    edit.addEventListener('submit', (e) => { e.preventDefault(); this.saveEdit(); });
    this.odorCache = new Map();
    $('#ds-odors-toggle').addEventListener('click', () => {
      const p = $('#ds-odors');
      p.hidden = !p.hidden;
      $('#ds-odors-toggle').setAttribute('aria-expanded', String(!p.hidden));
      if (!p.hidden && this.selected != null) this.showOdors(this.selected);
    });
    $('#ds-mismatches').addEventListener('click', () => this.showMismatches());
    $('#ds-odors').addEventListener('click', async (e) => {
      const b = e.target.closest('[data-copy-sheet]');
      if (!b) return;
      const out = b.nextElementSibling;
      try {
        await copyText(this.odorCache.get(this.selected).sheet.paste);
        setStatus(out, '✓ Copied');
      } catch (err) { setStatus(out, `Could not copy: ${err.message}`, 'error'); }
    });
    const downloadUrl = (ids, format) => `/api/download?ids=${ids.join(',')}&format=${format}${format === 'files' ? '' : lowerQuery()}`;
    wireMenu($('#ds-download'), ({ format }) => { if (this.selected != null) download(downloadUrl([this.selected], format), $('#ds-download-status')); });
    wireMenu($('#pick-download'), ({ format }) => download(downloadUrl([...this.picked].sort((a, b) => a - b), format), $('#pick-status')));
    $$('.data-link').forEach((menu) => {
      menu.addEventListener('click', async (e) => {
        if (e.target.closest('[data-save-path]')) { this.saveDataPath(menu); return; }
        if (e.target.closest('[data-movies]')) {
          menu.open = false;
          player.open(this.selected, this.cache.get(this.selected).d.title, menu.dataset.kind);
          return;
        }
        const b = e.target.closest('[data-copy]');
        if (!b) return;
        try { await copyText(b.dataset.copy); b.textContent = 'Copied'; } catch (err) { b.textContent = `Could not copy: ${err.message}`; }
        setTimeout(() => { b.textContent = 'Copy'; }, 1500);
      });
      // a path entered here is checked as in the upload form
      menu.addEventListener('input', (e) => {
        if (!e.target.matches('.data-path-input')) return;
        const problem = e.target.value.trim() ? localDirProblem(e.target.value) : null;
        showPathCheck(e.target, $('.path-msg', menu), problem ? { ok: false, error: problem } : null);
      });
      menu.addEventListener('change', (e) => { if (e.target.matches('.data-path-input')) checkPathInput(e.target, $('.path-msg', menu)); });
      menu.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && e.target.matches('.data-path-input')) { e.preventDefault(); this.saveDataPath(menu); }
      });
    });
    $('#pick-clear').addEventListener('click', () => { this.picked.clear(); this._syncPicks(); });
    $('#dataset-list').addEventListener('change', (e) => {
      const cb = e.target;
      const ids = cb.matches('.pick') ? [+cb.dataset.id] : cb.matches('.pick-group') ? cb.dataset.ids.split(',').map(Number) : [];
      for (const id of ids) { if (cb.checked) this.picked.add(id); else this.picked.delete(id); }
      if (ids.length) this._syncPicks();
    });
  }

  invalidate() { this.datasets = null; this.cache.clear(); }

  // Deletes a temporary dataset of whoever is named in Settings (made of extracted signals), once that is confirmed;
  // one of someone else's (or with no name in Settings) says whose it is instead
  async _deleteTemporary(id) {
    const d = (this.datasets || []).find((x) => x.id === id);
    if (!d?.temporary) return;
    const by = String(d.temporary.by || '');
    if (by.toLowerCase() !== (settings.current().name || '').trim().toLowerCase()) {
      const box = msgBox('error', `#${id} is ${esc(by)}'s temporary dataset: only ${esc(by)} can delete it (with that name in
        <a href="#settings">Settings</a>${settings.current().name ? `, not ${esc(settings.current().name)}` : ''}), or an admin, in the Admin tab.`);
      (this.selected === id ? $('#ds-temp-msg') : $('#dataset-list')).prepend(box);
      box.scrollIntoView({ block: 'nearest' });
      return;
    }
    $('#delete-confirm-q').textContent = `Delete the temporary dataset #${id}, “${d.title}”?`;
    $('#delete-confirm-detail').textContent = 'It is gone from the site at once, for everyone (its files are kept on the server, as the Admin tab keeps those it deletes). The extractions it was made of stay.';
    $('#delete-confirm-warn').replaceChildren();
    if (await askDialog($('#delete-confirm')) !== 'delete') return;
    // (one of millions of responses takes half a minute or so: a bar on it meanwhile, `_showDeleting`)
    d.deleting = { done: 0, total: 0 };
    (this._asked ||= new Set()).add(id);
    this._showDeleting(id);
    try {
      await api(`/api/datasets/${id}/temporary?name=${encodeURIComponent(settings.current().name || '')}`, { method: 'DELETE' });
    } catch (e) {
      delete d.deleting;
      this._asked.delete(id);
      this._showDeleting(id);
      (this.selected === id ? $('#ds-temp-msg') : $('#dataset-list')).prepend(msgBox('error', `#${id} was not deleted: ${esc(e.message)}`));
      return;
    }
    delete d.deleting;
    this._asked.delete(id);
    this._showDeleting(id);
    this.forget(id);
    if (this.selected === id) location.hash = '#browse';
    this.load();
  }

  // A dataset being deleted (its `deleting`, {done, total}: as listed, or as this page asked): a red bar across the top of
  // it in the list and on its page, its delete buttons disabled, followed (/deleting) until it is gone; none once it is not
  _showDeleting(id) {
    const d = (this.datasets || []).find((x) => x.id === id);
    const p = d?.deleting;
    const frac = p?.total ? p.done / p.total : 0;
    const label = p ? `Deleting… ${p.total ? `${Math.round(frac * 100)}% (${p.done.toLocaleString()} of ${p.total.toLocaleString()} ROIs' responses)` : ''}` : '';
    const bar = () => Object.assign(document.createElement('div'), { className: 'ds-del-bar', title: label,
      innerHTML: `<progress max="1" value="${frac}" aria-label="${esc(label)}"></progress><span>${esc(label)}</span>` });
    $$(`.ds-item[data-ds="${id}"]`).forEach((it) => {
      it.querySelector('.ds-del-bar')?.remove();
      if (p) it.prepend(bar());
      it.classList.toggle('deleting', !!p);
    });
    if (this.selected === id || $('#ds-head-del')?.dataset.ds === String(id)) {
      $('#ds-head-del')?.remove();
      if (p && this.selected === id) {
        const b = Object.assign(bar(), { id: 'ds-head-del' });
        b.dataset.ds = id;
        $('#ds-title').before(b);
      }
    }
    $$(`[data-temp-del="${id}"]`).forEach((b) => { b.disabled = !!p; });
    if (this.selected === id) $('#ds-temp-delete').disabled = !!p;
    if (p && !this._deletingPoll) this._deletingPoll = setTimeout(() => this._pollDeleting(), 400);
  }

  async _pollDeleting() {
    this._deletingPoll = null;
    const being = (this.datasets || []).filter((d) => d.deleting);
    let gone = false;
    for (const d of being) {
      try {
        d.deleting = await api(`/api/datasets/${d.id}/deleting`);
      } catch (e) {
        if (e.status !== 404) continue;
        if (!this._asked?.has(d.id)) gone = true; // (one this page did not ask to delete: the list again, without it)
        continue;
      }
      if (d.deleting) this._showDeleting(d.id);
    }
    if (gone) { this.invalidate(); this.load(); return; }
    if (being.some((d) => d.deleting) && !this._deletingPoll) this._deletingPoll = setTimeout(() => this._pollDeleting(), 400);
  }

  // a dataset deleted (in the Admin tab)
  forget(id) {
    this.invalidate();
    this.picked.delete(id);
    this.readmeDrafts.delete(id);
  }

  async load() {
    if (!this.datasets) {
      let res;
      try { res = await api('/api/datasets'); } catch (e) { $('#dataset-list').replaceChildren(msgBox('error', esc(e.message))); return; }
      this.datasets = res.datasets;
      this.calcSets = res.calculations || [];
      const ids = new Set(this.datasets.map((d) => d.id));
      for (const id of this.picked) if (!ids.has(id)) this.picked.delete(id);
    }
    this.renderList();
  }

  // checkboxes (a dataset can be listed under several panels) and the selection bar
  _syncPicks() {
    const list = $('#dataset-list');
    $$('.pick', list).forEach((cb) => { cb.checked = this.picked.has(+cb.dataset.id); });
    $$('.pick-group', list).forEach((cb) => {
      const ids = cb.dataset.ids.split(',').map(Number);
      const n = ids.filter((id) => this.picked.has(id)).length;
      cb.checked = n === ids.length;
      cb.indeterminate = n > 0 && n < ids.length;
    });
    const n = this.picked.size;
    const units = (this.datasets || []).filter((d) => this.picked.has(d.id)).reduce((s, d) => s + d.n_units, 0);
    const listed = new Set($$('.pick', list).map((cb) => +cb.dataset.id));
    const unlisted = [...this.picked].filter((id) => !listed.has(id)).length; // ticked under another coding unit
    const text = $('#pick-text');
    text.textContent = n ? `${n} selected${unlisted ? ` (${unlisted} not listed)` : ''} · ${units.toLocaleString()} ROIs` : 'Tick datasets to download several together.';
    text.classList.toggle('muted', !n);
    $('#pick-download').hidden = !n;
    $('#pick-clear').hidden = !n;
  }

  renderList() {
    $$('#tab-browse .seg button').forEach((b) => b.classList.toggle('active', b.dataset.group === this.group));
    const list = $('#dataset-list');
    if (!this.datasets) return;
    $('.unit-filter').hidden = !this.datasets.length;
    if (!this.datasets.length) { list.innerHTML = '<div class="empty">Nothing uploaded yet. Use the Upload tab.</div>'; this._syncPicks(); return; }
    const datasets = this._unitFilter().map((d) => listedAs(d, (id) => this.picked.has(id)));
    // (an entry of several calculations is the one shown whichever of them it is)
    const shown = (d) => this.selected === d.id || !!d.calcs?.some((c) => c.id === this.selected);
    const me = (settings.current().name || '').trim().toLowerCase();
    const mine = (d) => d.temporary && me && String(d.temporary.by || '').toLowerCase() === me;
    const item = (d) => `<div class="ds-item${shown(d) ? ' active' : ''}" data-ds="${d.id}">
        <input type="checkbox" class="pick" data-id="${d.id}" aria-label="Select dataset #${d.id} for download">
        ${d.temporary ? `<button type="button" class="ds-temp-x${mine(d) ? '' : ' theirs'}" data-temp-del="${d.id}" aria-label="Delete temporary dataset #${d.id}"
          title="${mine(d) ? 'Delete this temporary dataset (yours: made of extracted signals)' : `${esc(d.temporary.by)}'s temporary dataset: only they can delete it (as named in Settings)`}">×</button>` : ''}
        <button type="button" class="list-item" data-id="${d.id}">
          <span class="t">${datasetName(d)}</span>
          ${panelsLine(d, this.group)}
          <span class="s">${fliesText(d)}, ${d.n_units.toLocaleString()} ROIs, ${d.n_odors} odors${lastFlyText(d)}</span>
          <span class="s">#${d.id}, ${esc(d.uploader_name)}${d.recording_system ? ', ' + esc(d.recording_system) : ''}${uploadedText(d, this.group)}${calcsText(d)}</span>
          ${d.temporary ? `<span class="ds-temp">temporary: the signals of ${d.temporary.batch != null ? `batch #${d.temporary.batch}'s predictions`
    : `extraction #${d.temporary.extraction}${d.temporary.fly ? ` (${esc(d.temporary.fly)})` : ''}`}, ${esc(d.temporary.by)}'s</span>` : ''}
        </button>
      </div>`;
    const groupHead = (label, ds) => `<div class="list-group"><label><input type="checkbox" class="pick-group" data-ids="${ds.map((d) => d.id).join(',')}"
        aria-label="Select all of ${esc(label)} for download"> ${esc(label)} <span class="muted">(${ds.length})</span></label></div>`;
    list.innerHTML = datasetGroups(datasets, this.group).map((g) => `<div class="list-section${g.diag ? ' diag' : ''}">`
      + groupHead(g.label, g.datasets) + g.datasets.map(item).join('') + '</div>').join('');
    $$('.list-item', list).forEach((b) => b.addEventListener('click', () => { location.hash = `#browse/${b.dataset.id}`; }));
    $$('[data-temp-del]', list).forEach((b) => b.addEventListener('click', () => this._deleteTemporary(+b.dataset.tempDel)));
    this.datasets.filter((d) => d.deleting).forEach((d) => this._showDeleting(d.id));
    this._syncPicks();
  }

  // The coding unit menu, each unit spelled as first uploaded, the most common first (as in
  // the Merge tab); returns the datasets to list (one of the same recordings calculated
  // otherwise: `listedDatasets`). A unit no longer uploaded lists them all.
  _unitFilter() { return filterByUnit(listedDatasets(this.datasets, this.calcSets), $('#browse-unit'), this.unit); }

  async show(id) {
    this.selected = id;
    if (this.datasets) this.renderList();
    $('#browse-empty').hidden = true;
    $('#dataset-view').hidden = false;
    $$('#dataset-view details.menu').forEach((menu) => { menu.open = false; }); // they were about another dataset
    $('#ds-title').textContent = 'Loading…';
    $('#ds-sub').textContent = '';
    $('#ds-calc').replaceChildren();
    $('#ds-permalink').replaceChildren();
    let d, m;
    try {
      if (!this.cache.has(id)) {
        const [dd, mm] = await Promise.all([api(`/api/datasets/${id}`), api(`/api/datasets/${id}/matrix`)]);
        this.cache.set(id, { d: dd, m: mm });
      }
      ({ d, m } = this.cache.get(id));
    } catch (e) { $('#ds-title').textContent = 'Could not load this dataset'; $('#ds-sub').textContent = e.message; return; }
    if (this.selected !== id) return;
    $('#ds-title').textContent = d.title;
    $('#ds-temp-delete').hidden = !d.metadata?.temporary;
    $('#ds-temp-msg').replaceChildren();
    this._showDeleting(id);
    const md = d.metadata;
    const bits = [`uploaded by ${d.uploader_name} on ${fmtDay(d.created_at)}`];
    if (md.genotype) bits.push(md.genotype);
    if (md.wavelength_nm) bits.push(`${md.wavelength_nm} nm`);
    if (md.power_mw) bits.push(`${md.power_mw} mW${md.power_tolerance_mw != null ? ' ±' + md.power_tolerance_mw : ''}`);
    if (md.recording_system) bits.push(md.recording_system);
    $('#ds-sub').textContent = bits.join('; ');
    this._showCalc(d);
    this._showPermalink(d);
    setStatus($('#ds-readme-status'), '');
    this._showReadme(id);
    $('#ds-files').innerHTML = d.files.map((f) => `<a href="/api/datasets/${id}/files/${encodeURI(f)}" download>${esc(f)}</a>`).join('');
    if (!this.viewer) this.viewer = new MatrixViewer($('#dataset-viewer'), { similarity: true });
    this.viewer.setNeuralData(m, { title: d.title, fileStem: `olfdb_dataset-${id}`, kc: isKcData(md.coding_unit, d.summary?.col_levels),
      serverCache: serverClusterCache(id), responseCalc: md.response_calc });
    if (!$('#ds-odors').hidden) this.showOdors(id);
    if (!$('#ds-edit').hidden && this.editOf?.id !== id) this._fillEdit(id);
    this.showDataPaths(id);
  }

  // How a dataset's responses were calculated, right of its title (`calcControls`: of the same
  // recordings calculated otherwise, a menu of them, to show another)
  _showCalc(d) {
    $('#ds-calc').innerHTML = calcControls(d, d.calculations?.length ? [d, ...d.calculations] : null, d.default_calc);
  }

  // The dataset shown made the default calculation of its recordings (`saveDefaultCalc`)
  async _setDefaultCalc() {
    const id = this.selected, button = $('#ds-calc [data-act=default]');
    button.disabled = true; // (until set, or not: one at a time)
    try { await saveDefaultCalc(id, { datasets: this.datasets, calculations: this.calcSets }); } catch (e) {
      if (this.selected === id) setStatus($('#ds-calc [data-role=status]'), `Not set: ${e.message}`, 'error');
    } finally { if (button.isConnected) button.disabled = false; }
  }

  // the default calculations of sets of recordings saved (`saveDefaultCalc`, here or in Compare)
  calcsSaved(saved) {
    this.calcSets = withCalcSets(this.calcSets, saved);
    for (const s of saved) for (const i of s.ids) { const c = this.cache.get(i); if (c) c.d.default_calc = s.default; }
    if (!this.datasets) return;
    this.renderList();
    if (saved.some((s) => s.ids.includes(this.selected)) && this.cache.has(this.selected)) this._showCalc(this.cache.get(this.selected).d);
  }

  // A dataset's permalink (permalinks.py): its link, with Copy and Rename…; or a button to make one
  _showPermalink(d) {
    const p = d.permalink, el = $('#ds-permalink');
    el.innerHTML = p
      ? `<span>Permalink</span> <a href="/d/${encodeURIComponent(p.slug)}">${esc(permalinkUrl(p.slug))}</a>
         <button type="button" class="btn small" data-act="copy">Copy</button>
         <button type="button" class="btn small" data-act="edit">Rename…</button>`
      : `<button type="button" class="btn small" data-act="edit">Make a permalink…</button>
         <span>a link to it that stays, whatever its number</span>`;
  }

  // its name being entered (as it is, else as it would be by default), checked as it is typed
  _editPermalink(d) {
    const el = $('#ds-permalink'), name = d.permalink?.slug || d.default_permalink;
    el.innerHTML = `<form autocomplete="off"><label>Permalink <span>${esc(location.origin)}/d/</span><input name="slug" spellcheck="false" value="${esc(name)}"
        aria-label="Permalink's name"></label>
      <button type="submit" class="btn small primary">Save</button><button type="button" class="btn small" data-act="cancel">Cancel</button>
      <span class="muted small" data-role="why"></span></form>
      <span class="muted small">Lowercase letters, digits and '-'; by default <code>${esc(d.default_permalink)}</code>, as its downloads are named.
      ${d.permalink ? 'Links to its old name will no longer work.' : ''}</span>`;
    el.querySelector('input').focus();
  }

  async _savePermalink(slug) {
    const id = this.selected, el = $('#ds-permalink'), why = $('[data-role=why]', el);
    let res;
    try { res = await api(`/api/datasets/${id}/permalink`, { method: 'PUT', json: { slug } }); } catch (e) {
      why.textContent = `Not saved: ${e.message}`; why.className = 'bad small'; return;
    }
    if (!res.ok) { why.textContent = `Not saved: ${res.errors.join('; ')}`; why.className = 'bad small'; return; }
    const c = this.cache.get(id);
    if (c) c.d.permalink = res.permalink;
    if (this.selected === id && c) this._showPermalink(c.d);
  }

  // A permalink followed (#browse/<name>): its dataset shown, or what it was of, if orphaned
  async openPermalink(slug) {
    let p;
    try { p = await api(`/api/permalinks/${encodeURIComponent(slug)}`); } catch (e) {
      this._noDataset(`There is no permalink <code>${esc(slug)}</code> (${esc(e.message)}).`);
      return;
    }
    if (p.dataset_id != null) { this.show(p.dataset_id); return; }
    this._noDataset(`<b>The permalink <code>${esc(slug)}</code> no longer points to a dataset.</b> It was of dataset ${esc(p.summary)},
      deleted ${esc(fmtDay(p.orphaned_at))}. An upload like that dataset takes it over (Upload tab); it can be deleted in the Admin tab.`);
  }

  _noDataset(html) {
    this.selected = null;
    if (this.datasets) this.renderList();
    $('#dataset-view').hidden = true;
    const el = $('#browse-empty');
    el.innerHTML = html;
    el.hidden = false;
  }

  // The Edit panel filled in with a dataset's metadata as entered at upload (as shown)
  _fillEdit(id) {
    const f = $('#ds-edit'), md = this.cache.get(id).d.metadata;
    for (const key of fieldsIn(f)) setFieldValue(f, key, md[key]);
    for (const key of DATASET_FIELDS) showPathCheck(f[key], f[key].nextElementSibling, null);
    showNameCheck(f.uploader_name, '');
    this.editCalc.show();
    $('[data-role=errors]', f).replaceChildren();
    setStatus($('#ds-edit-status'), '');
    this.editOf = { id, start: this._editValues() };
  }

  // why the uploader's name as edited is refused, if it is: a name entered before names
  // were first names alone is kept, but not one changed to
  _editNameProblem() {
    const name = $('#ds-edit').uploader_name.value;
    return this.editOf && normName(name) !== normName(this.editOf.start.uploader_name) ? firstNameProblem(name) : '';
  }

  // the Edit panel's values, as the upload form sends them
  _editValues() { return fieldValues($('#ds-edit')); }

  // the fields changed in the Edit panel since it was filled in
  _editChanged() {
    if (!this.editOf || $('#ds-edit').hidden) return [];
    const now = this._editValues(), { start } = this.editOf;
    return Object.keys(now).filter((k) => JSON.stringify(now[k]) !== JSON.stringify(start[k]));
  }

  // Saves the Edit panel's changes, once asked whether to (No by default); then everything
  // shown of the dataset is read again (its title, panels and README follow them)
  async saveEdit() {
    const f = $('#ds-edit'), id = this.editOf?.id, status = $('#ds-edit-status'), errors = $('[data-role=errors]', f);
    if (id == null || !f.reportValidity()) return;
    const changed = this._editChanged();
    errors.replaceChildren();
    if (!changed.length) { setStatus(status, 'Nothing was changed.'); return; }
    const problems = metadataProblems(this._editValues(), { keptName: this.editOf.start.uploader_name, calc: this.editCalc });
    if (problems.length) { errors.replaceChildren(msgBox('error', `Not saved:${listHtml(problems)}`)); return; }
    const { d } = this.cache.get(id);
    $('#edit-confirm-q').textContent = `Are you sure you want to save these changes to dataset #${id}?`;
    $('#edit-confirm-detail').textContent = `Changed: ${changed.map((k) => METADATA_FIELDS[k]).join(', ')}. `
      + (d.readme_edited ? 'Its README was edited by hand, so it will stay as it is.' : 'Its README will be written again from them.');
    if (await askDialog($('#edit-confirm')) !== 'yes') return;
    await this._sendEdit(id, d, null);
  }

  // The Edit panel's changes sent; if they would rename its permalink, as its default name
  // changes (and it has that name), what to, with Proceed to send them again for it to be
  async _sendEdit(id, d, proceed) {
    const f = $('#ds-edit'), status = $('#ds-edit-status'), errors = $('[data-role=errors]', f);
    setStatus(status, 'Saving…');
    let res;
    try {
      res = await api(`/api/datasets/${id}/metadata`, { method: 'PUT', json: { metadata: this._editValues(), base: d.metadata, permalink_proceed: proceed } });
    } catch (e) {
      setStatus(status, `Not saved: ${e.message}`, 'error');
      return;
    }
    if (res.permalink_change) {
      setStatus(status, '');
      const { from, to } = res.permalink_change;
      const m = msgBox('warn', `<b>This changes the name its permalink has by default:</b> <code>${esc(from)}</code> would become
        <code>${esc(to)}</code>, and links to <code>${esc(from)}</code> would no longer work.
        <div class="actions"><button type="button" class="btn warn" data-proceed>Proceed</button><span>Save these changes, with the permalink renamed.</span></div>`);
      $('[data-proceed]', m).addEventListener('click', () => { errors.replaceChildren(); this._sendEdit(id, d, to); });
      errors.replaceChildren(m);
      return;
    }
    if (!res.ok) {
      setStatus(status, '');
      errors.replaceChildren(msgBox('error', `Not saved:${listHtml(res.errors)}`));
      for (const [key, c] of Object.entries(res.checks || {})) showPathCheck(f[key], f[key].nextElementSibling, c);
      return;
    }
    this.invalidate();
    comparePage.invalidate();
    await this.load();
    if (this.selected === id) {
      this.editOf = null;
      await this.show(id);
    }
    const what = res.changed.map((k) => METADATA_FIELDS[k]).join(', ');
    setStatus(status, !res.changed.length ? 'Nothing was changed.'
      : `✓ Saved: ${what}. ${res.readme === 'generated' ? 'Its README was written again.' : 'Its README, edited by hand, was left as it was.'}`
        + (proceed ? ` Its permalink is now ${res.permalink}.` : ''));
  }

  // The links to the dataset's raw and motion-corrected data on tensor, red with the
  // reason when there is none to follow: looked up afresh each time (tensor may come and
  // go, and so may the folders set in the Admin tab), after the rest is shown.
  async showDataPaths(id) {
    const menus = $$('.data-link');
    menus.forEach((m) => this._dataLink(m, null));
    this.recordings = null;
    $('#ds-mismatches').hidden = true;
    $('#ds-all-data').hidden = true;
    let res;
    try { res = await api(`/api/datasets/${id}/data_paths`); } catch (e) {
      if (this.selected === id) menus.forEach((m) => this._dataLink(m, { status: 'unchecked', error: `could not ask the server (${e.message})` }));
      return;
    }
    if (this.selected !== id) return;
    menus.forEach((m) => this._dataLink(m, res[m.dataset.kind]));
    // recordings in one of the folders and not the other: all of them side by side, on asking
    this.recordings = res.recordings;
    this.dataFound = { raw: res.raw.found, mocorr: res.mocorr.found };
    this.dataSkipped = { raw: res.raw.skipped, mocorr: res.mocorr.skipped };
    const n = (kind) => res[kind].unmatched?.length || 0;
    const btn = $('#ds-mismatches');
    btn.hidden = !(n('raw') + n('mocorr'));
    btn.title = `${n('raw')} recording${n('raw') === 1 ? '' : 's'} only in the raw data, ${n('mocorr')} only in the motion-corrected data`;
    // both looked in, and every recording in both (but anatomical ones)
    const all = $('#ds-all-data');
    all.hidden = !(res.raw.compared && btn.hidden);
    all.title = 'Every recording of its flies is in both the raw and the motion-corrected data (anatomical ones need not be)';
  }

  // every recording of the dataset's flies in its raw and motion-corrected data folders,
  // side by side in the order they were recorded, those in one only highlighted
  showMismatches() {
    const rows = this.recordings || [], d = this.cache.get(this.selected)?.d;
    const only = (kind) => rows.filter((r) => !r.matched && !r.anatomical && r[kind]).length;
    $('#mismatches-title').textContent = `Raw and motion-corrected data${d ? ` of ${d.title}` : ''}`;
    // how each folder's movies were found: in its flies' folders, or by the folders in their paths
    const how = Object.entries(this.dataFound || {}).filter(([, f]) => f && (f.path || f.none)).map(([kind, f]) => ` ${DATA_LINKS[kind]}: `
      + `none of this dataset's flies has a folder (<date>/<fly>) in its folder, so its movies were matched to them by the `
      + `folders in their paths${f.none ? `; ${f.none} are not in a folder of one of its flies (listed after them)` : ''}.`).join('');
    const left = Object.entries(this.dataSkipped || {}).filter(([, f]) => f?.length).map(([kind, f]) => ` ${DATA_LINKS[kind]}: `
      + `left out, the folders of flies not in this dataset: ${f.map((x) => `${x.date} fly ${x.fly_num}`).join(', ')}.`).join('');
    // the dataset's own flies, to tell those of other flies (or numbered otherwise) from them
    const theirs = (rows.some((r) => !r.of_dataset) || left) && d?.summary?.flies
      ? ` This dataset's flies (by its data's date and fly_num): ${d.summary.flies.map((f) => `${f.date} fly ${f.fly_num}`).join(', ')}.` : '';
    $('#mismatches-note').textContent = `${rows.length} recordings: ${only('raw')} only in the raw data, ${only('mocorr')} only in the `
      + 'motion-corrected data (highlighted). In the order they were recorded, as their Experiment.xml says (else by when it was '
      + 'written: "file time"); one with no raw data after the one before it by name. Anatomical recordings are not expected to '
      + 'be motion corrected. A recording redone (<recording>_redo) is in place of the one it is named for, left out of both.'
      + `${how}${left}${theirs}`;
    const cell = (r, kind) => (r[kind]
      ? `<code>${esc(r.recording ?? "(the fly's folder)")}</code> <span class="muted">${esc(r[kind].slice(0, 3).join(', '))}${r[kind].length > 3 ? `, and ${r[kind].length - 3} more` : ''}</span>`
      : `<span class="absent">${r.anatomical ? '— (anatomical)' : '— not here'}</span>`);
    let fly = null;
    $('#mismatches tbody').innerHTML = rows.map((r) => {
      const group = !r.date ? 'In no fly\'s folder (by the folder they are in)'
        : `${r.date} fly ${r.fly_num}${r.of_dataset ? '' : ' (by its folders: not one of this dataset\'s flies)'}`;
      const head = group !== fly ? `<tr class="group"><td colspan="3">${esc((fly = group))}</td></tr>` : '';
      const cls = r.matched ? '' : r.anatomical ? ' class="anatomical"' : ' class="mismatch"';
      const when = r.recorded ? esc(r.recorded.slice(0, 16)) : r.time != null ? `${esc(fmtEpoch(r.time))} <span class="muted">(file time)</span>` : '—';
      return `${head}<tr${cls}><td class="when">${when}</td>
        <td>${cell(r, 'raw')}</td><td>${cell(r, 'mocorr')}</td></tr>`;
    }).join('');
    $('#mismatches').showModal();
  }

  // r: as from tensor.find_data, or null while it is looked up
  _dataLink(menu, r) {
    const label = DATA_LINKS[menu.dataset.kind], list = $('.menu-list', menu);
    const only = r?.status === 'ok' ? r.unmatched || [] : [], [onlyWhy, onlyHead] = DATA_ONLY[menu.dataset.kind];
    menu.classList.toggle('missing', !!r && r.status !== 'ok');
    menu.classList.toggle('warn', only.length > 0);
    const recordings = (n) => `${n} recording${n === 1 ? '' : 's'}`;
    const why = r ? (only.length ? `${recordings(only.length)} ${onlyWhy}` : DATA_WHY[r.status]) : 'checking…';
    $('summary', menu).innerHTML = `<span class="data-label"><span>${label}</span>${why ? `<span class="why">${why}</span>` : ''}</span>`;
    $('summary', menu).title = r && r.status !== 'ok' ? `${label}: ${r.error}` : only.length ? `${label}: ${recordings(only.length)} ${onlyWhy}` : '';
    // those recordings, by fly
    const byFly = new Map();
    for (const u of only) {
      const fly = `${u.date} fly ${u.fly_num}`;
      byFly.set(fly, [...(byFly.get(fly) || []), u.recording == null ? "(in the fly's folder)" : u.recording]);
    }
    const onlyHtml = only.length ? `<div class="msg warn data-only"><b>${onlyHead}</b> (${recordings(only.length)}, listed apart under Play movies…):
      <ul>${[...byFly].map(([fly, recs]) => `<li>${esc(fly)}: ${recs.map((x) => `<code>${esc(x)}</code>`).join(', ')}</li>`).join('')}</ul></div>` : '';
    if (!r) { list.innerHTML = '<p class="menu-note">Looking for it on the server…</p>'; return; }
    const kind = menu.dataset.kind;
    const edit = `<div class="data-edit">
        <label class="data-edit-label" for="data-path-${kind}">${r.status === 'none' ? 'Enter its path' : 'Its path'} on tensor, from the top (as at upload)</label>
        <div class="data-edit-row"><input id="data-path-${kind}" class="data-path-input" data-tensor-path spellcheck="false" autocomplete="off"
          placeholder="e.g. tom/${kind === 'raw' ? 'raw_data' : 'analysis'}/2023-11-19" value="${esc(r.input || '')}">
          <button type="button" class="btn small primary" data-save-path>Save</button></div>
        <span class="path-msg"></span>
        <p class="menu-note">Saving changes the dataset's details, not its README: edit that too if it gives the path.</p>
      </div>`;
    if (r.status !== 'ok') {
      list.innerHTML = (r.status === 'none'
        ? `<p class="menu-note">No ${label.toLowerCase()} path was entered for this dataset.</p>`
        : `<p class="menu-note">Entered: <code>${esc(r.input || '')}</code></p><p class="menu-note data-error">${esc(r.error)}</p>`) + edit;
      this._showDataSaved(menu);
      return;
    }
    const shown = r.tensor_path ?? r.path;
    const entries = r.entries.map((x) => `<li${x.dir ? ' class="dir"' : ''}>${esc(x.name)}${x.dir ? '/' : ''}${x.size != null ? ` <span class="muted">${fmtBytes(x.size)}</span>` : ''}</li>`).join('');
    list.innerHTML = `${onlyHtml}<div class="kv data-where">
        <span>${r.tensor_path != null ? 'On tensor' : 'On the server'}</span><span><code>${esc(shown)}</code> <button type="button" class="btn small" data-copy="${esc(shown)}">Copy</button></span>
        ${r.tensor_path != null ? `<span>On the server</span><span><code>${esc(r.path)}</code></span>` : ''}
      </div>
      ${r.is_dir ? `<div class="data-movies"><button type="button" class="btn small" data-movies>Play movies…</button>
        <span class="muted">${kind === 'mocorr' ? 'the TIFFs in it, with their ImageJ ROIs' : 'the ThorImage .raw files in it'}</span></div>` : ''}
      ${r.is_dir ? (r.n_entries ? `<ul class="data-entries">${entries}</ul>${r.n_entries > r.entries.length ? `<p class="menu-note">… and ${r.n_entries - r.entries.length} more</p>` : ''}` : '<p class="menu-note">The folder is empty.</p>') : '<p class="menu-note">A file, not a folder.</p>'}
      <p class="menu-note">Browsers cannot open folders on your computer from a web page: open it from where tensor is mounted on yours.</p>
      ${edit}`;
    this._showDataSaved(menu);
  }

  _showDataSaved(menu) {
    if (this._dataSaved !== menu.dataset.kind) return;
    this._dataSaved = null;
    const msg = $('.path-msg', menu);
    msg.className = 'path-msg ok';
    msg.textContent = 'Saved.';
  }

  // Saves the path entered in a data menu as the dataset's (checked by the server as at upload).
  async saveDataPath(menu) {
    const id = this.selected, key = `${menu.dataset.kind}_data_path`;
    const input = $('.data-path-input', menu), msg = $('.path-msg', menu);
    const value = input.value.trim();
    const problem = value ? localDirProblem(value) : null;
    if (problem) { showPathCheck(input, msg, { ok: false, error: problem }); return; }
    msg.className = 'path-msg';
    msg.textContent = 'Saving…';
    let res;
    try {
      res = await api(`/api/datasets/${id}/data_paths`, { method: 'PUT', json: { [key]: value } });
    } catch (e) {
      showPathCheck(input, msg, { ok: false, error: `not saved: ${e.message}` });
      return;
    }
    if (!res.ok) { showPathCheck(input, msg, res.checks[key] || { ok: false, error: res.errors.join('; ') }); return; }
    const entry = this.cache.get(id);
    if (entry) entry.d.metadata = res.metadata;
    this._dataSaved = menu.dataset.kind;
    if (this.selected === id) await this.showDataPaths(id);
  }

  // the README of the dataset shown, or the edit of it under way
  _showReadme(id) {
    const { d } = this.cache.get(id), draft = this.readmeDrafts.get(id), editing = draft != null;
    $('#ds-readme').classList.toggle('editing', editing);
    $('#ds-readme-html').hidden = editing;
    $('#ds-readme-editor').hidden = !editing;
    $('#ds-readme-edit').hidden = editing;
    $('#ds-readme-save').hidden = !editing;
    $('#ds-readme-html').innerHTML = d.readme_html;
    if (editing) {
      $('#ds-readme-text').value = draft;
      $('#ds-readme-preview').innerHTML = renderMarkdown(draft);
    }
  }

  editReadme() {
    const id = this.selected;
    if (id == null) return;
    this.readmeDrafts.set(id, this.cache.get(id).d.readme_md);
    setStatus($('#ds-readme-status'), '');
    this._showReadme(id);
    $('#ds-readme-text').focus();
  }

  // Asks whether to overwrite the README on the server with the edit, or to discard the edit.
  async saveReadme() {
    const id = this.selected, status = $('#ds-readme-status');
    const { d } = this.cache.get(id);
    const text = $('#ds-readme-text').value;
    const done = (msg) => { this.readmeDrafts.delete(id); this._showReadme(id); setStatus(status, msg); };
    if (text === d.readme_md) { done('Nothing was changed.'); return; }
    $('#readme-confirm-path').textContent = d.readme_path;
    const answer = await askDialog($('#readme-confirm'));
    if (answer === 'discard') { done('Your edits were discarded.'); return; }
    if (answer !== 'overwrite') return;
    setStatus(status, 'Saving…');
    let res;
    try {
      res = await api(`/api/datasets/${id}/readme`, { method: 'PUT', json: { readme: text, base: d.readme_md } });
    } catch (e) {
      setStatus(status, `Not saved: ${e.message}`, 'error');
      return;
    }
    Object.assign(d, { readme_md: res.readme_md, readme_html: res.readme_html });
    if (this.selected === id) done(`Saved to ${res.readme_path}.`);
    else this.readmeDrafts.delete(id);
  }

  async showOdors(id) {
    const panel = $('#ds-odors');
    if (!this.odorCache.has(id)) {
      panel.innerHTML = '<p class="muted">Loading…</p>';
      try { this.odorCache.set(id, await api(`/api/datasets/${id}/odors`)); } catch (e) { panel.replaceChildren(msgBox('error', esc(e.message))); return; }
    }
    if (this.selected !== id) return;
    panel.innerHTML = datasetOdorTable(this.odorCache.get(id));
    wireMenu($('#ds-odors-download', panel), ({ odorFormat }) => download(`/api/datasets/${id}/odors.${odorFormat}${lowerQuery('?')}`,
      $('#ds-odors-status', panel)));
  }
}

// the metadata entered at upload, in the order of the Edit panel (metadata.Metadata): as it names them
const DATA_LINKS = { raw: 'Raw data', mocorr: 'Motion corrected / traces' };
// recordings with movies in one of a dataset's data folders and none in the other: said so on that one
const DATA_ONLY = { raw: ['not motion corrected', 'Not in the motion-corrected data'], mocorr: ['not in the raw data', 'Not in the raw data'] };
const DATA_WHY = { ok: '', none: 'not entered', not_found: 'not found', not_allowed: 'not allowed', unreadable: 'not readable', unchecked: 'not checked' };

// ==================================================================== ODORS
const ODOR_FIELDS = {
  name: 'name', abbrev: 'abbreviation', aliases: 'aliases', cid: 'CID', cas: 'CAS', solvent: 'solvent', supplier: 'supplier',
  catalog_no: 'catalog no.', catalog_url: 'catalog URL', metacyc: 'MetaCyc', lotus: 'LOTUS', inventory: 'inventory', notes: 'notes',
};
// whether a change of the odor sheet's to an odor only adds to it (aliases, or a value where it had none): nothing unlinked, nothing lost
const isBlank = (v) => v == null || v === '' || (Array.isArray(v) && !v.length);
const onlyAdds = (c) => !c.rename && !c.unlinked && c.fields.every((f) => isBlank(f.old)
  || (f.field === 'aliases' && Array.isArray(f.new) && f.old.every((a) => f.new.includes(a))));
// the list of reference datasets: one request for whoever asks while it is under way (the page
// asks for it as it opens, for the Admin tab's badge, as the tab shown may too), not kept after
let referenceListing = null;
function referenceList() {
  referenceListing ??= api('/api/reference').finally(() => { referenceListing = null; });
  return referenceListing;
}
const extLink = (url, text) => (url ? `<a href="${esc(url)}" target="_blank" rel="noopener">${esc(text)}</a>` : esc(text ?? ''));
const structureImg = (o) => (o.links?.structure
  ? `<img class="structure" src="${esc(o.links.structure)}" alt="structure of ${esc(o.name)}" loading="lazy" onerror="this.remove()">` : '');
// an odor's vapor pressure (kPa, looked up through chemutils), linked to where it is from: to 3
// significant figures, but whole from 100, and as a power of ten under 0.001 (as in .tex downloads)
function vaporHtml(o) {
  const v = o?.vapor_pressure_kpa;
  if (v == null) return '';
  let text;
  if (v >= 100 || v === 0) text = String(Math.round(v));
  else if (v >= 0.001) text = v.toPrecision(3);
  else {
    const [m, e] = v.toExponential(2).split('e');
    text = `${m} × 10<sup>${String(+e).replace('-', '−')}</sup>`;
  }
  const url = o.links?.vapor_pressure;
  return url ? `<a href="${esc(url)}" target="_blank" rel="noopener">${text}</a>` : text;
}
const VAPOR_TH = `<th title="The mean of the experimental values on the odor's PubChem page at or near 25 °C (else of those with no temperature given),
  looked up through chemutils once the odor is added; blank if PubChem has none.">Vapor pressure (kPa)</th>`;
// an odor's molar mass (g/mol, PubChem's, looked up through chemutils), linked to where it is from
const molarMassHtml = (o) => (o?.molar_mass_g_mol == null ? ''
  : o.links?.molar_mass ? `<a href="${esc(o.links.molar_mass)}" target="_blank" rel="noopener">${o.molar_mass_g_mol.toFixed(2)}</a>`
    : o.molar_mass_g_mol.toFixed(2));
const MOLAR_MASS_TH = '<th title="PubChem\'s molecular weight, looked up through chemutils once the odor is added">Molar mass (g/mol)</th>';
const fmtValue = (v) => (Array.isArray(v) ? v.join('; ') : String(v ?? ''));
// a time as 'YYYY-MM-DD HH:MM' in the browser's time zone
const fmtDate = (d) => {
  const p = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
};
// a time from the server (ISO) so: in the browser's time zone if it says its own (…Z,
// …-07:00), else as it is (the server's)
const fmtWhen = (iso) => {
  if (!/(Z|[+-]\d\d:?\d\d)$/.test(iso)) return iso.replace('T', ' ').slice(0, 16);
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso.replace('T', ' ').slice(0, 16) : fmtDate(d);
};
// the day of a time from the server, as fmtWhen gives it
const fmtDay = (iso) => fmtWhen(iso).slice(0, 10);
// a time in seconds since 1970 as fmtWhen gives one, in the browser's time zone
const fmtEpoch = (s) => fmtDate(new Date(s * 1000));
const usedBy = (n) => (n ? `used by ${n} dataset${n === 1 ? '' : 's'}` : 'not used by any dataset');
const syncCounts = (s) => `${s.n_added} new, ${s.n_changed} changed, ${s.n_deleted} deleted`;
// sort names ignoring leading stereo descriptors / locants: (+)-pulegone, 1,4-diaminobutane, p-cresol
const odorSortKey = (name) => name.toLowerCase().replace(/^(\([^)]*\)-|[\d,]+-|[a-z]-(?=[a-z]))+/, '');
function setOdorBadge(changed) { $('#odors-badge').hidden = !changed; }

// linked identifier cells, shared by the Odors tab and the dataset odor tables
function idCells(o) {
  const l = o.links || {};
  const catalog = o.catalog_no || l.catalog ? extLink(l.catalog, o.catalog_no || 'product page') : '';
  return {
    cid: extLink(l.pubchem, o.cid), cas: extLink(l.cas, o.cas), metacyc: extLink(l.metacyc, o.metacyc), lotus: extLink(l.lotus, o.lotus),
    catalog: [o.supplier ? `<span class="muted">${esc(o.supplier)}</span>` : '', catalog].filter(Boolean).join(' '),
  };
}

// a dataset's odors not in the odor table (`missing`, `sheet`: GET /api/datasets/<id>/odors or
// /api/stage/<id>/odors), with a button copying their rows for the odor sheet and how to paste
// them; `sync`: how to sync the sheet then
function missingRowsHtml(missing, sheet, sync) {
  const items = missing.map((m) => `<li>${m.name ? `<b>${esc(m.name)}</b>` : '<b>no name</b> <span class="muted">(no odor YAML names it)</span>'}:
    ${m.odors.map((o) => `<code>${esc(o)}</code>`).join(', ')}</li>`).join('');
  const k = missing.length, rowsText = `${k} row${k === 1 ? '' : 's'}`;
  const order = sheet.columns_from === 'sheet' ? `in the order of the odor sheet's columns (as read ${esc(fmtWhen(sheet.checked_at))})`
    : `in the order of the template's columns (<code>${esc(Object.keys(ODOR_FIELDS).join(', '))}</code>), as ${sheet.url
      ? `the odor sheet could not be read (${esc(sheet.error || 'not yet')})` : 'no odor sheet is set (Admin tab)'}: check that the sheet's are in this order`;
  const unnamed = missing.filter((m) => !m.name).length;
  const naming = !unnamed ? '' : unnamed < k ? `, give the ${unnamed} without a name one (the sheet needs it)`
    : `, give ${k === 1 ? 'it a name' : 'each a name'} (the sheet needs one)`;
  return `<ul class="missing-odors">${items}</ul>
    <div class="actions"><button type="button" class="btn small" data-copy-sheet>Copy ${rowsText} for the odor sheet</button><span class="status"></span></div>
    <p class="small">Tab-separated, ${order}. Paste them into the first column of the first empty row of
    ${sheet.url ? extLink(sheet.url, 'the odor sheet') : 'the odor sheet'}${naming}, fill in what else you know, then ${sync}.</p>`;
}

// Syncs the odor table from the odor sheet as far as needs no one to confirm it: the odors
// new in the sheet (changes and deletions wait for the Odors tab), saying how it goes by
// `btn` (in the element after it). Resolves to what to say of it once done (as an upload's
// odor check says it), or null if it was not synced.
async function syncOdorSheet(btn) {
  const out = btn.nextElementSibling;
  btn.disabled = true;
  setStatus(out, 'Reading the odor sheet…');
  try {
    const p = await api('/api/odors/preview', { method: 'POST', json: {} });
    odorsPage.loadStatus();
    if (p.errors.length) {
      setStatus(out, `Not synced: the sheet has ${p.errors.length} error${p.errors.length === 1 ? '' : 's'} to fix first (${p.errors.slice(0, 2).join('; ')}${p.errors.length > 2 ? '; …' : ''})`, 'error');
      return null;
    }
    let added = 0;
    if (p.added.length) {
      setStatus(out, `Adding ${p.added.length} new odor${p.added.length === 1 ? '' : 's'} to the odor table…`);
      const r = await api('/api/odors/apply', { method: 'POST', json: { fingerprint: p.fingerprint, changes: [], deletions: [] } });
      if (!r.ok) { setStatus(out, `Not synced: ${r.errors.join('; ')}`, 'error'); return null; }
      added = r.added;
      browse.odorCache.clear();
      comparePage.invalidate(); // its odors' matches to the table
      reference.invalidate();
      headspacePage.invalidate();
      odorsPage.odors = null; // read again when the Odors tab is opened
    }
    const waiting = p.changed.length + p.missing.length;
    return `${added ? `${added} new odor${added === 1 ? '' : 's'} added from the odor sheet` : 'nothing new in the odor sheet'}`
      + `${waiting ? `; ${waiting} other change${waiting === 1 ? '' : 's'} to the odor table wait${waiting === 1 ? 's' : ''} for the Odors tab` : ''}`;
  } catch (e) { setStatus(out, `Not synced: ${e.message}`, 'error'); return null; } finally { btn.disabled = false; }
}

// Long lists in a message box (more than FOLD_AT) are folded away under a summary, `foldHtml`
const FOLD_AT = 6;
const foldOpen = new Set(['upload']); // the folds (by where they are) open: an upload's odor check at first, as it is what to do next
document.addEventListener('toggle', (e) => { // (toggle does not bubble: caught on the way down)
  const d = e.target;
  if (d.matches?.('details.msg-fold')) foldOpen[d.open ? 'add' : 'delete'](d.dataset.fold);
}, true);
const foldHtml = (fold, summary, body) => `<details class="msg-fold" data-fold="${esc(fold)}"${foldOpen.has(fold) ? ' open' : ''}>
  <summary>${summary}</summary>${body}</details>`;

// a reference dataset's `unresolved_warning`, its odors folded away (`foldHtml`) when many
function unresolvedBox(w) {
  const at = w.indexOf(': '), n = parseInt(w, 10);
  if (at < 0 || !(n > FOLD_AT)) return msgBox('warn', `<b>${esc(w)}</b>`);
  return msgBox('warn', `<b>${esc(w.slice(0, at))}.</b>${foldHtml('unresolved', `Which they are (${n} odors), and what may be wrong with each`,
    `<p>${esc(w.slice(at + 2))}</p>`)}`);
}

// What a matrix's odors not each one odor in the odor table need, as an upload's check says
// it (`c`: the server's _odor_matches of them): those not in it as rows for the odor sheet (a
// button copying them: data-copy-sheet), those more than one odor in it goes by (`ambiguousFix`:
// what to do), and a button syncing it (data-sync-sheet, `note` after it: how the last went).
// head: what is said first (and anything after it); after: said under the sync button.
// With more than FOLD_AT not in it, all but `head` is folded away (`fold`: where, as `foldHtml` takes it).
function odorSheetHelp(c, head, { note = '', ambiguousFix = '', after = '', fold = '' } = {}) {
  const rest = [], k = c.missing.length, folded = k > FOLD_AT;
  if (k) rest.push(`${folded ? '' : '<p>Not in it:</p>'}${missingRowsHtml(c.missing, c.sheet, 'sync it here (below)')}`);
  const ambiguous = ambiguousOdors(c.rows);
  if (ambiguous.length) rest.push(`<p>More than one odor in it goes by ${odorLabels(ambiguous)}: ${ambiguousFix}</p>`);
  rest.push(`<div class="actions"><button type="button" class="btn" data-sync-sheet>Sync from the odor sheet</button><span class="status">${esc(note)}</span></div>
    <p class="small">Adds the odors new in the sheet to the odor table, then checks these again (changes to odors already in it are
    left for the <a href="#odors">Odors tab</a>).${after}</p>`);
  if (!folded) return `<div class="msg error">${head}${rest.join('')}</div>`;
  return `<div class="msg error">${head}${foldHtml(fold, `Which they are (${k} odor names), and how to add them${note ? ` <span class="muted">(${esc(note)})</span>` : ''}`,
    rest.join(''))}</div>`;
}

// A reference dataset's odors (as datasets write them: `chem`, its chemicals) not each one
// odor in the odor table, said as an upload's are (`check`: the server's _odor_matches of
// them; `note`: how the last sync went), as an element: the Reference data tab, and the Admin
// tab's form adding one (`fold`: which, as `odorSheetHelp` takes it)
function referenceOdorHelp(check, chem, note = '', fold = 'reference') {
  const n = chem.n, k = chem.n - chem.matched;
  const box = document.createElement('div');
  box.innerHTML = odorSheetHelp(check, `<p><b>${k} of its ${n} odors ${k === 1 ? 'is' : 'are'} not in the <a href="#odors">odor table</a></b>
    (${chem.ids_given ? 'by the CIDs and InChIs it gives, else' : ''} by their abbreviations, as a dataset's odors are): ${k === 1 ? 'it is' : 'they are'} left out of comparisons with datasets until then.</p>`,
  { note, fold, ambiguousFix: 'give them abbreviations of their own in the sheet and sync it here.' });
  return box.firstElementChild;
}

// copies the rows for the odor sheet of an odor check (`c`, as `odorSheetHelp` shows it), saying so by `btn`
async function copySheetRows(btn, c) {
  try { await copyText(c.sheet.paste); setStatus(btn.nextElementSibling, '✓ Copied'); } catch (err) {
    setStatus(btn.nextElementSibling, `Could not copy: ${err.message}`, 'error');
  }
}

// the odors (`dataset_odors` rows, one per label) more than one odor in the odor table goes by
const ambiguousOdors = (rows) => [...new Map(rows.filter((r) => r.match === 'ambiguous').map((r) => [r.label, r])).values()];
const odorLabels = (rows) => rows.map((r) => `<code>${esc(r.label)}</code>`).join(', ');

// what a dataset's odors not in the odor table would need in the odor sheet (Browse)
function missingOdorsHtml({ rows, missing, sheet }) {
  const parts = [];
  if (missing.length) {
    parts.push(`<p>Not in the odor table (highlighted below):</p>${missingRowsHtml(missing, sheet, 'sync the sheet in the <a href="#odors">Odors tab</a>')}`);
  }
  const ambiguous = ambiguousOdors(rows);
  if (ambiguous.length) {
    parts.push(`<p>More than one odor in the odor table goes by ${odorLabels(ambiguous)} (highlighted below):
      an odor YAML naming the dataset's, or abbreviations of their own in the sheet, would tell which.</p>`);
  }
  return parts.length ? `<div class="msg warn">${parts.join('')}</div>` : '';
}

// a dataset's odors (GET /api/datasets/<id>/odors), per panel, like the thesis odor tables
function datasetOdorTable(data) {
  const { rows, odors } = data;
  const showOdor = odorShower(rows.map((r) => r.odor));
  const hasGlom = rows.some((r) => r.yaml?.glomerulus);
  const nCols = hasGlom ? 14 : 13;
  const body = runsOf(rows, (r) => r.panel).map((g) => {
    const title = g.key != null ? `<tr class="group"><td colspan="${nCols}">${esc(g.key)}</td></tr>` : '';
    return title + rows.slice(g.start, g.end).map((r) => {
      const o = r.odor_id != null ? odors[r.odor_id] : null;
      const c = o ? idCells(o) : {};
      let name;
      if (o) name = `<a href="#odors/${o.id}">${esc(o.name)}</a>`;
      else if (r.match === 'ambiguous') name = `<span class="muted">ambiguous: ${r.candidates.map((i) => `<a href="#odors/${i}">${esc(odors[i].name)}</a>`).join(' or ')}</span>`;
      else name = `<span class="muted">${r.yaml?.name ? `${esc(r.yaml.name)}, ` : ''}not in the odor table</span>`;
      const cls = o ? '' : r.match === 'ambiguous' ? ' class="ambiguous"' : ' class="missing"';
      return `<tr${cls}><td><code>${esc(showOdor(r.odor))}</code></td><td>${name}</td><td>${esc(shortConc(r.log10_conc))}</td><td>${c.cid || ''}</td>
        <td class="inchi">${esc(o?.inchi || '')}</td><td>${esc(r.yaml?.solvent || o?.solvent || '')}</td><td class="num">${vaporHtml(o)}</td>
        <td class="num">${molarMassHtml(o)}</td>
        ${hasGlom ? `<td>${esc(r.yaml?.glomerulus || '')}</td>` : ''}<td>${c.catalog || ''}</td><td>${c.metacyc || ''}</td><td>${c.lotus || ''}</td>
        <td class="structure-cell">${o ? structureImg(o) : ''}</td><td>${c.cas || ''}</td></tr>`;
    }).join('');
  }).join('');
  const n = rows.filter((r) => r.odor_id != null).length;
  return `<div class="odors-head"><p class="muted">${n === rows.length ? `All ${n}` : `${n} of ${rows.length}`} odors are in the <a href="#odors">odor table</a> (matched through the dataset's odor YAML where it has one, otherwise by abbreviation).</p>
    <span class="dl-status" id="ds-odors-status"></span>
    <details class="menu menu-right" id="ds-odors-download">
      <summary class="btn small">Download table</summary>
      <div class="menu-list">
        <button type="button" data-odor-format="csv">CSV</button>
        <button type="button" data-odor-format="tex">LaTeX (.tex)</button>
        <p class="menu-note">CSV: every odor with what the odor table has on it (IDs, InChI, supplier, vapor pressure, molar mass, links), as in downloads of several datasets.<br><br>LaTeX: a booktabs longtable to <code>\\input</code>, by panel, linked as here; InChI and structures left out.</p>
      </div>
    </details></div>
    ${missingOdorsHtml(data)}<table class="odor-table"><thead><tr><th>Odor</th><th>Name</th><th>log<sub>10</sub> conc.</th><th>CID</th><th>InChI</th><th>Solvent</th>${VAPOR_TH}${MOLAR_MASS_TH}
    ${hasGlom ? '<th>Target glomerulus</th>' : ''}<th>Catalog no.</th><th>MetaCyc</th><th>LOTUS</th><th>Structure</th><th>CAS</th></tr></thead><tbody>${body}</tbody></table>`;
}

class OdorsPage {
  constructor() {
    this.odors = null;
    this.syncs = [];
    this.preview = null;
    this.highlightId = null;
    $('#sheet-check').addEventListener('click', () => this.runPreview());
    $('#odor-csv-btn').addEventListener('click', () => $('#odor-csv-input').click());
    $('#odor-csv-input').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) this.runPreview(f); });
    $('#odor-filter').addEventListener('input', () => this.renderTable());
    wireMenu($('#odors-download'), ({ odorFormat }) => download(
      `/api/odors.${odorFormat}?q=${encodeURIComponent($('#odor-filter').value.trim())}${lowerQuery('&')}`, $('#odors-dl-status')));
  }

  async load({ force = false } = {}) {
    this.loadStatus();
    if (this.odors && !force) { this.renderTable(); return; }
    try {
      ({ odors: this.odors, syncs: this.syncs } = await api('/api/odors'));
    } catch (e) { $('#odor-table').replaceChildren(msgBox('error', esc(e.message))); return; }
    this.odors.sort((a, b) => odorSortKey(a.name).localeCompare(odorSortKey(b.name)) || a.name.localeCompare(b.name));
    this.renderTable();
    this.renderSyncs();
  }

  async loadStatus() {
    try { this.status = await api('/api/odors/status'); } catch (e) { $('#sheet-status').replaceChildren(msgBox('error', esc(e.message))); return; }
    setOdorBadge(this.status.changed);
    const s = this.status, box = $('#sheet-status');
    $('#sheet-check').parentElement.hidden = !s.configured;
    if (!s.configured) {
      box.innerHTML = `<p class="muted">No odor sheet is set up yet: its link goes in the <a href="#admin">Admin tab</a>, which can also import a CSV with the sheet's columns
        (its template has the odors from the thesis tables, and can start a new Google sheet).</p>`;
      return;
    }
    let state = '';
    if (s.error) state = `<span class="pill error">can't read it</span> ${esc(s.error)}`;
    else if (s.changed) state = `<span class="pill warn">${s.last_sync ? 'changed since the last sync' : 'never synced'}</span>`;
    else if (s.fingerprint) state = '<span class="pill ok">in sync</span>';
    const last = s.last_sync;
    box.innerHTML = `<p><b>Odor sheet:</b> <a href="${esc(s.url)}" target="_blank" rel="noopener">Google sheet</a> ${state}</p>
      <p class="muted">Read ${s.checked_at ? `${esc(fmtWhen(s.checked_at))}${s.n_rows != null ? ` (${s.n_rows} odors)` : ''}` : 'not yet'};
      last synced ${last ? `${esc(fmtWhen(last.applied_at))} (${syncCounts(last)})` : 'never'}.
      The sheet is looked at again every few minutes while the app is in use, to tell whether it changed.</p>`;
  }

  // a CSV is imported from the Admin tab, the sheet synced from the Odors tab; one preview at a time
  async runPreview(file) {
    const box = $(file ? '#admin-odor-preview' : '#odor-preview');
    $(file ? '#odor-preview' : '#admin-odor-preview').replaceChildren();
    this.previewBox = box;
    box.replaceChildren(msgBox('info', file ? `Reading <b>${esc(file.name)}</b>…` : 'Reading the sheet…'));
    try {
      let form;
      if (file) { form = new FormData(); form.append('file', file, file.name); }
      this.preview = await api('/api/odors/preview', file ? { method: 'POST', form } : { method: 'POST', json: {} });
    } catch (e) { box.replaceChildren(msgBox('error', esc(e.message))); return; }
    this.renderPreview();
    if (!file) this.loadStatus();
  }

  renderPreview() {
    const p = this.preview, box = this.previewBox;
    const where = p.source === 'Google sheet' ? 'sheet' : 'file';
    const nothing = !p.added.length && !p.changed.length && !p.missing.length;
    const empty = '<span class="muted">(empty)</span>';
    const parts = [`<h3 class="subhead">${esc(p.source)}: ${p.n_rows} odors</h3>`];
    const tab = p.aliases_tab; // (of the sheet, not of a file: its tab of more aliases, one per row)
    if (tab) {
      parts.push(`<p class="muted small">${tab.found ? `Its <code>${esc(tab.name)}</code> tab lists ${tab.n} alias${tab.n === 1 ? '' : 'es'}, added to those of the odors' own rows.`
        : `It has no tab named <code>${esc(tab.name)}</code>: one can list more aliases, one per row, under the headers <code>abbrev</code> (the odor) and <code>alias</code>.`}</p>`);
    }
    if (p.errors.length) parts.push(`<div class="msg error"><b>Fix these in the ${where} first</b> (nothing is synced until they are):${listHtml(p.errors)}</div>`);
    if (p.warnings.length) parts.push(`<div class="msg warn">Worth a look:${listHtml(p.warnings)}</div>`);
    if (nothing && !p.errors.length) parts.push(`<div class="msg ok">The odor table already matches the ${where} (${p.unchanged} odors).</div>`);
    if (p.added.length) {
      parts.push(`<h4>New odors (${p.added.length}) <span class="muted">added when you apply</span></h4>
        <table class="odor-table"><thead><tr><th>Name</th><th>Abbrev.</th><th>Aliases</th><th>CID</th><th>CAS</th><th>Solvent</th><th>Supplier</th><th>Catalog no.</th></tr></thead><tbody>
        ${p.added.map((r) => `<tr><td><b>${esc(r.name)}</b></td>${['abbrev', 'aliases', 'cid', 'cas', 'solvent', 'supplier', 'catalog_no'].map((f) => `<td>${esc(fmtValue(r[f]))}</td>`).join('')}</tr>`).join('')}
        </tbody></table>`);
    }
    if (p.changed.length) {
      parts.push(`<h4>Changes to odors already in the table (${p.changed.length})</h4>
        <div class="msg warn">Only the changes you tick are applied. Those that only add (aliases, or a value where there was none) are ticked already.
        Renaming an odor or changing its abbreviation can unlink datasets that refer to it by the old name or abbreviation;
        keeping the old one in its aliases keeps them linked.</div>
        <label class="check"><input type="checkbox" data-all-changes${p.changed.every(onlyAdds) ? ' checked' : ''}> tick all</label>`);
      parts.push(p.changed.map((c) => `<div class="change">
        <label class="check"><input type="checkbox" data-change="${c.id}"${onlyAdds(c) ? ' checked' : ''}> <b>${esc(c.rename ? `${c.old_name} → ${c.name}` : c.name)}</b></label>
        <span class="muted">${usedBy(c.datasets)}</span>${c.unlinked ? ` <span class="pill warn">${c.unlinked} would no longer be linked to it</span>` : ''}
        <table class="diff">${c.fields.map((f) => `<tr><td>${esc(ODOR_FIELDS[f.field] || f.field)}</td><td class="old">${esc(fmtValue(f.old)) || empty}</td>
          <td>→</td><td class="new">${esc(fmtValue(f.new)) || empty}</td></tr>`).join('')}</table></div>`).join(''));
    }
    if (p.missing.length) {
      parts.push(`<h4>In the table but not in the ${where} (${p.missing.length}) <span class="muted">kept unless you tick them</span></h4>`);
      parts.push(p.missing.map((o) => `<div class="change"><label class="check"><input type="checkbox" data-delete="${o.id}"> delete <b>${esc(o.name)}</b>${o.abbrev ? ` (${esc(o.abbrev)})` : ''}</label>
        <span class="muted">${usedBy(o.datasets)}</span>${o.datasets ? ' <span class="pill warn">deleting it unlinks them</span>' : ''}</div>`).join(''));
    }
    if (p.unchanged && !nothing) parts.push(`<p class="muted">${p.unchanged} odors unchanged.</p>`);
    if (!nothing && !p.errors.length) {
      parts.push(`<div class="actions">
        <button type="button" class="btn primary" id="odor-apply"></button><button type="button" class="btn" id="odor-cancel">Cancel</button></div>
        <div id="odor-apply-result"></div>`);
    }
    box.innerHTML = parts.join('');
    $('[data-all-changes]', box)?.addEventListener('change', (e) => { $$('[data-change]', box).forEach((x) => { x.checked = e.target.checked; }); this._syncApply(); });
    $$('[data-change], [data-delete]', box).forEach((x) => x.addEventListener('change', () => this._syncApply()));
    $('#odor-apply', box)?.addEventListener('click', () => this.apply());
    $('#odor-cancel', box)?.addEventListener('click', () => { this.preview = null; box.innerHTML = ''; });
    this._syncApply();
  }

  _syncApply() {
    const btn = $('#odor-apply');
    if (!btn) return;
    const p = this.preview, box = this.previewBox;
    const nc = $$('[data-change]:checked', box).length, nd = $$('[data-delete]:checked', box).length;
    btn.textContent = `Apply: ${p.added.length} new, ${nc} of ${p.changed.length} changes${p.missing.length ? `, ${nd} deletions` : ''}`;
    btn.disabled = !p.added.length && !nc && !nd;
  }

  async apply() {
    const box = this.previewBox, out = $('#odor-apply-result');
    const json = {
      fingerprint: this.preview.fingerprint,
      changes: $$('[data-change]:checked', box).map((x) => +x.dataset.change),
      deletions: $$('[data-delete]:checked', box).map((x) => +x.dataset.delete),
    };
    let res;
    try { res = await api('/api/odors/apply', { method: 'POST', json }); } catch (e) { out.replaceChildren(msgBox('error', esc(e.message))); return; }
    if (!res.ok) { out.replaceChildren(msgBox('error', `Not applied:${listHtml(res.errors)}`)); return; }
    this.preview = null;
    box.replaceChildren(msgBox('ok', `Synced: ${res.added} new, ${res.changed} changed, ${res.deleted} deleted.`));
    browse.odorCache.clear();
    comparePage.invalidate(); // its odors' matches to the table
    reference.invalidate(); // their chemicals' names
    headspacePage.invalidate();
    await this.load({ force: true });
  }

  renderTable() {
    const all = this.odors || [];
    const q = $('#odor-filter').value.trim().toLowerCase();
    const shown = q ? all.filter((o) => [o.name, o.abbrev, ...o.aliases, o.cid, o.cas, o.catalog_no, o.supplier, o.inventory]
      .some((v) => v != null && String(v).toLowerCase().includes(q))) : all;
    $('#odor-count').textContent = all.length ? `(${q ? `${shown.length} of ` : ''}${all.length})` : '';
    if (!all.length) {
      $('#odor-table').innerHTML = '<div class="empty">The odor table is empty. Sync it from the odor sheet, or import a CSV in the Admin tab (its template has the odors from the thesis).</div>';
      return;
    }
    const showAbbrev = abbrevShower(all.map((o) => o.abbrev));
    $('#odor-table').innerHTML = `<table class="odor-table"><thead><tr><th>Structure</th><th>Name</th><th>Abbrev.</th><th>CID</th><th>CAS</th><th>Solvent</th>
      ${VAPOR_TH}${MOLAR_MASS_TH}<th>Catalog no.</th><th>MetaCyc</th><th>LOTUS</th><th>Inventory</th><th>Datasets</th><th>Notes</th></tr></thead><tbody>
      ${shown.map((o) => {
        const c = idCells(o);
        return `<tr id="odor-${o.id}"><td class="structure-cell">${structureImg(o)}</td>
          <td><b>${esc(o.name)}</b>${o.aliases.length ? `<div class="muted small">${esc(o.aliases.join('; '))}</div>` : ''}</td>
          <td>${esc(showAbbrev(o.abbrev) || '')}</td><td>${c.cid}</td><td>${c.cas}</td><td>${esc(o.solvent || '')}</td><td class="num">${vaporHtml(o)}</td>
          <td class="num">${molarMassHtml(o)}</td><td>${c.catalog}</td>
          <td>${c.metacyc}</td><td>${c.lotus}</td><td>${esc(o.inventory || '')}</td>
          <td>${o.datasets.map((i) => `<a href="#browse/${i}">#${i}</a>`).join(' ')}</td><td class="notes">${esc(o.notes || '')}</td></tr>`;
      }).join('')}</tbody></table>`;
    if (this.highlightId != null) this.highlight(this.highlightId);
  }

  highlight(id) {
    this.highlightId = id;
    const tr = $(`#odor-${id}`);
    if (!tr) return;
    $$('.odor-table tr.hl').forEach((x) => x.classList.remove('hl'));
    tr.classList.add('hl');
    tr.scrollIntoView({ block: 'center' });
  }

  renderSyncs() {
    const names = (xs) => esc(xs.join(', '));
    $('#odor-syncs').innerHTML = this.syncs.length ? `<table class="odor-table"><thead><tr><th>When</th><th>From</th><th>What</th></tr></thead><tbody>
      ${this.syncs.map((s) => {
        const d = s.details || {};
        const what = [
          d.added?.length ? `<div><b>new:</b> ${names(d.added)}</div>` : '',
          d.changed?.length ? `<div><b>changed:</b> ${d.changed.map((c) => `${esc(c.name)} <span class="muted">(${c.fields.map((f) => esc(ODOR_FIELDS[f.field] || f.field)).join(', ')})</span>`).join(', ')}</div>` : '',
          d.deleted?.length ? `<div><b>deleted:</b> ${names(d.deleted)}</div>` : '',
          d.not_applied?.length ? `<div class="muted">changes not applied: ${names(d.not_applied)}</div>` : '',
        ].join('');
        return `<tr><td>${esc(fmtWhen(s.applied_at))}</td><td>${esc(s.source)}</td><td>${what || syncCounts(s)}</td></tr>`;
      }).join('')}</tbody></table>` : '<p class="muted">No syncs yet.</p>';
  }
}

// ================================================================ REFERENCE
// Reference datasets that cannot be read (or not yet) are listed by their names alone, with why;
// those with chemicals not identified by a CID or InChI, with a warning.
function setAdminBadge(items) {
  const broken = items.filter((it) => it.state === 'error');
  const badge = $('#admin-badge');
  badge.hidden = !broken.length;
  badge.title = `${broken.length} reference dataset${broken.length === 1 ? '' : 's'} cannot be read (see the Admin tab)`;
}

// whether a reference dataset's chemicals can be shown as only those in the Odors table: some are, and some not
function canOnlyOdors(ref) { const c = ref.chemicals; return !!c?.axis && c.matched > 0 && c.matched < c.n; }

// vectors of one length made one, cell by cell ('mean' | 'sum' | 'max' of those not missing,
// missing where all are; 'first': the first)
function mergeVectors(vectors, how) {
  if (vectors.length === 1 || how === 'first') return vectors[0];
  return Float32Array.from(vectors[0], (_, j) => {
    let s = how === 'max' ? -Infinity : 0, n = 0;
    for (const v of vectors) { const x = v[j]; if (x === x) { n++; s = how === 'max' ? Math.max(s, x) : s + x; } }
    return n ? (how === 'mean' ? s / n : s) : NaN;
  });
}

// a reference dataset with only some of its chemicals: those not identified (no CID or
// InChI) left out unless `unidentified`; with `onlyOdors`, those not in the Odors table
// too, and of its other axis (unless its columns are its rows) each item where all of
// them are 0 or missing (e.g. the pathways none of them is in). Itself if none is left out.
function refSubset(ref, { unidentified = true, onlyOdors = false } = {}) {
  const c = ref.chemicals;
  if (!c?.axis) return ref;
  const onRows = c.axis === 'rows', items = onRows ? ref.rows : ref.cols, nR = ref.rows.length, nC = ref.cols.length;
  const keep = items.flatMap((it, k) => ((it.chem?.identified === false && !unidentified) || (onlyOdors && it.chem?.odor_id == null) ? [] : [k]));
  const all = matrixValues(ref), at = onRows ? (k, j) => all[k * nC + j] : (k, j) => all[j * nC + k];
  let others = (onRows ? ref.cols : ref.rows).map((_, j) => j);
  if (ref.square) others = keep;
  else if (onlyOdors) others = others.filter((j) => keep.some((k) => { const v = at(k, j); return v !== 0 && v === v; }));
  if (keep.length === items.length && others.length === (onRows ? nC : nR)) return ref;
  const [rows, cols] = onRows ? [keep, others] : [others, keep], values = new Float32Array(rows.length * cols.length);
  if (cols.length === nC) rows.forEach((r, i) => values.set(all.subarray(r * nC, (r + 1) * nC), i * nC));
  else rows.forEach((r, i) => cols.forEach((j, k) => { values[i * cols.length + k] = all[r * nC + j]; }));
  return { ...ref, values, shape: [rows.length, cols.length], rows: rows.map((k) => ref.rows[k]), cols: cols.map((k) => ref.cols[k]) };
}

// the Reference data list's entry for ECFP (not a dataset: `Reference._showEcfp`), an id no
// reference dataset can have (those added in the Admin tab are only a-z, 0-9 and '-')
const ECFP_REF = '_ecfp';
const ECFP_GROUP = 'Chemical'; // (the group ECFP is listed under)
// (localStorage: the groups collapsed, of the Reference data list and of Compare to)
const REF_GROUPS_CLOSED = { list: 'olfdb.refGroupsClosed', compare: 'olfdb.cmpRefGroupsClosed' };
function refGroupsClosed(where) {
  try { return new Set(JSON.parse(localStorage.getItem(REF_GROUPS_CLOSED[where]) || '[]')); } catch { return new Set(); }
}

// reference data's entries ([{group, html, open: shown open even if collapsed before, note}])
// as HTML: those of no group, then each group (by name) a collapsible section of its own,
// headed by its name, how many, and its `note`s; `where`: which list (`REF_GROUPS_CLOSED`)
function refGroupsHtml(entries, where, cls) {
  const groups = [...new Set(entries.map((e) => e.group).filter(Boolean))].sort((a, b) => a.localeCompare(b));
  const closed = refGroupsClosed(where);
  return entries.filter((e) => !e.group).map((e) => e.html).join('') + groups.map((g) => {
    const of = entries.filter((e) => e.group === g), notes = of.map((e) => e.note).filter(Boolean);
    return `<details class="${cls} ref-group" data-group="${esc(g)}"${!closed.has(g) || of.some((e) => e.open) ? ' open' : ''}>
      <summary class="list-group">${esc(g)} <span class="muted">(${of.length}${notes.length ? `, ${notes.length} ticked` : ''})</span></summary>
      ${of.map((e) => e.html).join('')}</details>`;
  }).join('');
}

// each group of `refGroupsHtml` in `el` remembered collapsed or not
function wireRefGroups(el, where) {
  $$('details.ref-group', el).forEach((d) => d.addEventListener('toggle', () => {
    const now = refGroupsClosed(where), g = d.dataset.group;
    const next = d.open ? [...now].filter((x) => x !== g) : [...now, g];
    try { localStorage.setItem(REF_GROUPS_CLOSED[where], JSON.stringify([...new Set(next)])); } catch { /* (as it was, next time) */ }
  }));
}
const REF_BUNDLE_RE = /\.(sqlite3?|db)$/i; // a reference dataset's file that is a bundle (MetaCyc or LOTUS: their SUFFIXES)

class Reference {
  constructor() {
    this.items = null; this.viewer = null; this.selected = null; this.cache = new Map();
    this.showUnidentified = false; // chemicals with no CID or InChI shown in the matrix
    this.onlyOdors = false; // only the chemicals in the Odors table shown (where some are not)
    this.shownOf = new WeakMap(); // a dataset as loaded -> {[how it is shown]: it as shown so}
    this.syncNote = ''; // how the last sync from the odor sheet went (`referenceOdorHelp`)
    $('#ref-msgs').addEventListener('click', async (e) => {
      const copy = e.target.closest('[data-copy-sheet]'), sync = e.target.closest('[data-sync-sheet]');
      if (copy) copySheetRows(copy, this.cache.get(this.selected)?.odor_check);
      if (!sync) return;
      const note = await syncOdorSheet(sync);
      if (note == null) return;
      this.syncNote = note;
      this.cache.delete(this.selected); // (its odors matched to the odor table again)
      this.show(this.selected);
    });
    wireMenu($('#ref-download'), ({ format }) => this.save(format));
  }

  // the dataset shown, to save: its files, or its matrix as shown (`MatrixViewer.shownKeys`,
  // as indices in it as loaded: the viewer is given a subset of it, `_shown`)
  save(format) {
    const id = this.selected, ref = this.cache.get(id);
    if (!ref || ref.state !== 'ok') return;
    const json = { format }, shown = this.viewer?.source;
    const k = format === 'wide' && shown === this._shown(ref) ? this.viewer.shownKeys() : null;
    if (k) {
      const at = (all) => new Map(all.map((it, i) => [it, i])), rows = at(ref.rows), cols = at(ref.cols);
      // (of an axis summed over, all of those shown, in their order in it)
      const index = (keys, given, of) => (keys ? keys.map((i) => given[i]) : given).map((it) => of.get(it));
      Object.assign(json, { rows: index(k.rows, shown.rows, rows), cols: index(k.cols, shown.cols, cols), transpose: k.transpose });
    }
    download(`/api/reference/${encodeURIComponent(id)}/download`, $('#ref-download-status'), { json });
  }

  // ECFP: not a dataset kept here, but how to compare with it in the Compare tab
  _showEcfp() {
    $('#ref-view-title').textContent = 'ECFP: chemical structure';
    $('#ref-desc').textContent = 'Not a table kept here: each chemical of the Odors table with a structure (its InChI, as PubChem gives it '
      + 'for its CID) as an ECFP fingerprint (extended-connectivity: RDKit\'s Morgan fingerprints with ECFP\'s atom invariants), made '
      + 'when asked for. Two odors are as alike as their fingerprints: their Jaccard similarity, 1 − their Jaccard distance.';
    for (const el of ['#reference-viewer', '#ref-metacyc', '#ref-lotus', '#ref-lotus-made']) $(el).hidden = true;
    $('#ref-msgs').replaceChildren(msgBox('info', `<b>To compare your data with ECFP6</b>, in the <a href="#compare">Compare tab</a>:
      <ol>
        <li>Tick your datasets on the left (with <i>Compare on</i>: odors).</li>
        <li>Under <i>Compare to</i>, tick <i>Chemical structure: ECFP fingerprints</i>, of <i>Diameter</i> 6 (ECFP6, the default).</li>
        <li>Set <i>Each space as</i> to its odor–odor similarity: each dataset's, by the measure under <i>Odor–odor similarity</i>
          (Pearson correlation by default), is shown with ECFP6's.</li>
        <li>Tick <i>Correlate the similarities of each two</i> (under <i>Between similarities</i>): how alike each dataset's are to ECFP6's,
          with p-values. Click a cell to see the two side by side. Similarities being 1 − distances, these are the correlations of
          their distances too (ECFP6's Jaccard distances, and your data's correlation distances).</li>
      </ol>
      <a class="btn small" href="#compare/ecfp">Open the Compare tab with ECFP6 ticked</a>`));
  }

  // a dataset as shown (`refSubset`): but for its chemicals not identified, unless chosen;
  // and if chosen, only those in the Odors table
  _shown(ref) {
    const only = this.onlyOdors && canOnlyOdors(ref), how = `${this.showUnidentified}|${only}`;
    if (!this.shownOf.has(ref)) this.shownOf.set(ref, new Map());
    const memo = this.shownOf.get(ref);
    if (!memo.has(how)) memo.set(how, refSubset(ref, { unidentified: this.showUnidentified, onlyOdors: only }));
    return memo.get(how);
  }

  // after reference datasets were added or deleted, or the odor table changed
  invalidate() { this.items = null; this.cache.clear(); referenceListing = null; }

  async load() {
    if (!this.items) {
      try { this.items = (await referenceList()).datasets; } catch (e) { $('#reference-list').replaceChildren(msgBox('error', esc(e.message))); return; }
      setAdminBadge(this.items);
    }
    const list = $('#reference-list');
    // (each by its title alone: its description and warnings are shown atop it once chosen)
    const item = (it) => {
      const why = it.state === 'ok' ? '' : `<span class="s ${it.state === 'error' ? 'bad' : 'muted'}">${
        esc(it.state === 'error' ? `Cannot be read: ${it.error}` : 'Read once the server restarts')}</span>`;
      return `<button type="button" class="list-item${this.selected === it.id ? ' active' : ''}" data-id="${esc(it.id)}">
        <span class="t">${esc(it.title)}</span>${why}</button>`;
    };
    const items = [...this.items, { id: ECFP_REF, title: 'ECFP', state: 'ok', group: ECFP_GROUP }];
    list.innerHTML = (this.items.length ? '' : '<div class="empty">No reference data yet: it is added in the Admin tab.</div>')
      + refGroupsHtml(items.map((it) => ({ group: it.group, html: item(it), open: it.id === this.selected })), 'list', 'list-section');
    $$('.list-item', list).forEach((b) => b.addEventListener('click', () => { location.hash = `#reference/${b.dataset.id}`; }));
    wireRefGroups(list, 'list');
  }

  async show(id) {
    this.selected = id;
    if (this.items) this.load();
    $('#reference-empty').hidden = true;
    $('#reference-view').hidden = false;
    $('#ref-actions').hidden = true; // (until it is shown)
    if (id === ECFP_REF) { this._showEcfp(); return; }
    $('#ref-view-title').textContent = 'Loading…';
    $('#ref-desc').textContent = '';
    $('#ref-msgs').replaceChildren();
    let ref;
    try {
      // kept, so that rows and columns removed or moved stay so when it is shown again
      if (!this.cache.has(id)) this.cache.set(id, await api(`/api/reference/${encodeURIComponent(id)}`));
      ref = this.cache.get(id);
    } catch (e) { $('#ref-view-title').textContent = 'Could not load'; $('#ref-desc').textContent = e.message; return; }
    if (this.selected !== id) return;
    const m = ref.meta;
    $('#ref-view-title').textContent = m.title;
    $('#reference-viewer').hidden = ref.state !== 'ok';
    if (ref.state !== 'ok') {
      this.cache.delete(id); // looked at again next time
      $('#ref-msgs').replaceChildren(ref.state === 'error'
        ? msgBox('error', `<b>It cannot be read:</b> ${esc(ref.error)}.${m.origin === 'admin' ? ` <span class="small">(<code>${esc(m.path)}</code>; see the Admin tab)</span>` : ''}`)
        : msgBox('info', 'It is read once the server restarts (Admin tab).'));
      return;
    }
    $('#ref-desc').textContent = [m.description, m.source ? `Source: ${m.source}` : ''].filter(Boolean).join(' ');
    $('#ref-actions').hidden = false;
    const c = ref.chemicals, msgs = [];
    if (ref.warning) {
      // (of odors as datasets write them: what the odor sheet needs, as an upload's check says it)
      const box = c.odors && ref.odor_check && c.matched < c.n ? referenceOdorHelp(ref.odor_check, c, this.syncNote)
        : unidentifiedBox(ref.warning, c.unidentified, 'Add them to the Odors table (with their CID), or give their CIDs or InChIs in the file.', 30);
      if (c.axis && c.identified < c.n) {
        const n = c.n - c.identified, toggle = document.createElement('label');
        toggle.className = 'check ref-unidentified';
        toggle.innerHTML = `<input type="checkbox"${this.showUnidentified ? ' checked' : ''}> Show ${n === 1 ? 'it' : `these ${n.toLocaleString()}`} in the matrix
          <span class="muted">(left out of it unless so)</span>`;
        $('input', toggle).addEventListener('change', (e) => { this.showUnidentified = e.target.checked; this.show(id); });
        box.appendChild(toggle);
      }
      msgs.push(box);
    }
    if (ref.stereo_warning) msgs.push(msgBox('warn', `<b>${esc(ref.stereo_warning)}</b>`));
    if (ref.unresolved_warning) msgs.push(unresolvedBox(ref.unresolved_warning));
    const notes = [];
    if (c.axis && c.odors) {
      notes.push(`Its ${c.axis === 'rows' ? 'rows' : 'columns'} are odors as datasets write them (<code>&lt;abbreviation&gt; @ &lt;log10 conc&gt;</code>):
        ${c.matched.toLocaleString()} of ${c.n.toLocaleString()} in the Odors table, ${c.ids_given ? 'by the CIDs and InChIs it gives (else by abbreviation)' : "by abbreviation as a dataset's are"}, and labelled as there.`);
    } else if (c.axis) notes.push(`Its ${c.axis === 'rows' ? 'rows' : 'columns'} are chemicals: ${c.matched.toLocaleString()} of ${c.n.toLocaleString()} matched to the Odors table, labelled as there.`);
    const g = ref.glomeruli;
    const kc = kcAxisOf(ref), axisName = (a) => (a === 'rows' ? 'rows' : 'columns');
    if (g?.axis) notes.push(`Its ${axisName(g.axis)} are glomeruli (${g.matched} of ${g.n})${kc ? `, and its ${axisName(kc)} taken to be KCs (<i>Sum over KCs</i> sums them)` : ''}: it can be compared with datasets on their glomeruli (Compare tab).`);
    if (c.ambiguous.length) notes.push(`More than one odor in the Odors table matches ${c.ambiguous.map(esc).join(', ')}.`);
    notes.push(...ref.notes.map((n) => `${esc(n[0].toUpperCase() + n.slice(1))}.`));
    if (m.origin === 'admin') notes.push(`Read from <code>${esc(m.path)}</code> on ${esc(fmtWhen(ref.imported_at))}.`);
    if (notes.length) msgs.push(Object.assign(document.createElement('p'), { className: 'muted small ref-notes', innerHTML: notes.join(' ') }));
    if (canOnlyOdors(ref)) {
      const toggle = document.createElement('label'), other = (c.axis === 'rows' ? m.col_label : m.row_label) || (c.axis === 'rows' ? 'column' : 'row');
      toggle.className = 'check ref-only-odors';
      toggle.innerHTML = `<input type="checkbox"${this.onlyOdors ? ' checked' : ''}> Only the ${c.matched.toLocaleString()} ${c.odors ? 'odors' : 'chemicals'} in the Odors table
        <span class="muted">(${ref.square ? `of its ${c.n.toLocaleString()}` : `and each ${esc(other)} where any of them is not 0 or missing`})</span>`;
      $('input', toggle).addEventListener('change', (e) => { this.onlyOdors = e.target.checked; this.show(id); });
      msgs.push(toggle);
    }
    $('#ref-msgs').replaceChildren(...msgs);
    if (!this.viewer) this.viewer = new MatrixViewer($('#reference-viewer'), { kind: 'generic' });
    this.viewer.setGenericData(this._shown(ref), { title: m.title, fileStem: `olfdb_reference-${id}` });
    this._metacyc(id, ref);
    this._lotus(id, ref);
  }

  // a LOTUS bundle's view: under the matrix, how it was made, and a cell clicked looked into
  _lotus(id, ref) {
    const box = $('#ref-lotus');
    box.hidden = $('#ref-lotus-made').hidden = !ref.meta.lotus;
    if (!ref.meta.lotus) return; // (the handlers left as _metacyc set them)
    const v = this.viewer, el = $('#reference-viewer');
    v.onShow = () => fitViewer(el, v);
    fitViewer(el, v);
    if (!this.lotus) this.lotus = new LotusPanel(box, $('#ref-lotus-made'), { api, esc, msgBox });
    this.lotus.setRef(id, ref);
    const item = (axis, k) => v.source[axis][k]; // (of the matrix shown: some may be left out, see _shown)
    v.heatmap.options.onCellClick = (info) => {
      const cell = v.givenCell(info);
      if (cell) this.lotus.show(item('rows', cell.row), item('cols', cell.col));
    };
    v.labelMenuExtra = null;
  }

  // a MetaCyc bundle's view: its panel under the matrix, shown what a cell or a label is of
  _metacyc(id, ref) {
    const box = $('#ref-metacyc'), v = this.viewer, el = $('#reference-viewer');
    box.hidden = !ref.meta.metacyc;
    if (!ref.meta.metacyc) { v.heatmap.options.onCellClick = null; v.labelMenuExtra = null; v.onShow = null; el.style.height = ''; return; }
    v.onShow = () => fitViewer(el, v);
    fitViewer(el, v);
    if (!this.metacyc) this.metacyc = new MetacycPanel(box, { api, esc, msgBox });
    this.metacyc.setRef(id, ref);
    const item = (axis, k) => v.source[axis][k]; // (of the matrix shown: some may be left out, see _shown)
    v.heatmap.options.onCellClick = (info) => {
      const cell = v.givenCell(info);
      if (!cell) return;
      const r = item('rows', cell.row), c = item('cols', cell.col);
      if (ref.pairwise) this.metacyc.show({ kind: 'lca', a: r.metacyc, b: c.metacyc, labels: [r.label, c.label] });
      else this.metacyc.show({ kind: 'pathway', id: c.metacyc, mark: [r.metacyc] });
    };
    v.labelMenuExtra = (axis, it) => {
      const x = item(axis, it.key);
      if (!x?.metacyc) return [];
      const pathway = !ref.pairwise && axis === 'cols';
      return [{ html: `${pathway ? 'Draw the pathway' : 'Show in MetaCyc'} <span class="muted">${esc(x.metacyc)}</span>`,
        onPick: () => this.metacyc.show(pathway ? { kind: 'pathway', id: x.metacyc } : { kind: 'compound', id: x.metacyc }) }];
    };
  }
}

// ================================================================= SETTINGS
// The user's name and data folders on tensor (saved on the server, which looks for the
// files of their uploads there), and their defaults for the upload form (kept in this browser).
const DIR_KINDS = ['raw_dirs', 'mocorr_dirs', 'odor_dirs'];

// what is wrong with a folder as typed, as far as can be told without the server
function localDirProblem(path) {
  if (/^\s*([/\\~]|[A-Za-z]:)/.test(path)) return 'absolute paths are not accepted: give the folder relative to the top of tensor';
  if (path.split(/[/\\]/).includes('..')) return "'..' is not allowed: give the folder from the top of tensor";
  return null;
}

// a row of a .dirlist (folders, one per input, with a last empty one to add another)
function dirRow(list, value) {
  const row = document.createElement('div');
  row.className = 'dir-row';
  row.innerHTML = `<input class="dir" spellcheck="false" autocomplete="off">
    <span class="dir-mark" aria-hidden="true"></span><button type="button" class="btn small" data-remove title="Remove this folder">×</button>
    <div class="dir-msg"></div>`;
  const input = $('input', row);
  input.placeholder = list.dataset.placeholder;
  input.setAttribute('aria-label', list.dataset.label || 'Folder on tensor');
  if ('tensor' in list.dataset) input.dataset.tensorPath = ''; // (completed: a folder on tensor, not one of the server's)
  input.value = value;
  return row;
}

// c: a check from the server (or a local one), or null to clear it; one with a warning is still ok
function showDirCheck(row, c) {
  const warn = !!c?.ok && !!c.warning;
  row.classList.toggle('ok', !!c?.ok && !warn);
  row.classList.toggle('warn', warn);
  row.classList.toggle('bad', !!c && !c.ok);
  $('.dir-mark', row).textContent = c ? (c.ok ? (warn ? '!' : '✓') : '✗') : '';
  const msg = $('.dir-msg', row);
  msg.textContent = c ? (c.ok ? c.warning || '' : c.error) : '';
  // what to change on the server for it to see the folder (Admin tab: HTML from the server)
  if (c?.fix) msg.insertAdjacentHTML('beforeend', `<div class="dir-fix">${c.fix}</div>`);
}

class SettingsPage {
  constructor() {
    this.name = LS.get('olfdb.uploader_name', '');
    this.defaults = LS.get('olfdb.defaults', {});
    this.user = null; // the folders as saved on the server
    this.owner = ''; // whose folders are shown ('' if not saved under any name yet)
    this.loaded = false;
    this._checking = false;
    this._defaultsSeq = 0;
    const box = $('#settings-folders');
    $('#settings-name').addEventListener('change', (e) => this.setName(e.target.value));
    box.addEventListener('input', (e) => { if (e.target.matches('input.dir')) this._dirEdited(e.target); });
    box.addEventListener('change', (e) => { if (e.target.matches('input.dir')) this.check(); });
    box.addEventListener('click', (e) => {
      const row = e.target.closest('[data-remove]')?.closest('.dir-row');
      if (!row) return;
      if (row.nextElementSibling) row.remove(); else { $('input', row).value = ''; showDirCheck(row, null); }
      this.check();
    });
    const f = $('#settings-defaults');
    this.defaultsCalc = wireFields(f);
    f.addEventListener('change', () => this.checkDefaults());
    f.addEventListener('submit', (e) => e.preventDefault());
    $('#defaults-clear').addEventListener('click', () => { this._fillDefaults({}); this.checkDefaults(); });
    const lower = $('#settings-lower-odors');
    lower.checked = display.lowerOdors;
    lower.addEventListener('change', () => { display.lowerOdors = lower.checked; displayChanged(); });
    const draws = $('#settings-click-draws');
    draws.checked = display.clickDraws;
    draws.addEventListener('change', () => { display.clickDraws = draws.checked; LS.set(DISPLAY_KEY, display); });
    const theme = $('#settings-theme');
    theme.value = display.theme;
    theme.addEventListener('change', () => { display.theme = theme.value; LS.set(DISPLAY_KEY, display); applyTheme(); });
  }

  // what the upload form is filled in from
  current() { return { name: this._validName(), defaults: this.defaults }; }

  // the name as entered, if it is a first name alone (as the server saves folders under), else ''
  _validName() { return firstNameProblem(this.name) ? '' : this.name; }

  // a name entered elsewhere (upload form, odor sync) is kept only while none is set here
  rememberName(name) {
    if (this.name || !name || firstNameProblem(name)) return;
    this.name = name;
    LS.set('olfdb.uploader_name', name);
    $('#settings-name').value = name;
  }

  // the name field, ready to type in (#settings/name: from where a name is asked for, e.g. a fit)
  focusName() {
    const input = $('#settings-name');
    input.scrollIntoView({ block: 'center' });
    input.focus();
    input.select();
  }

  async load() {
    if (this.loaded) return;
    this.loaded = true;
    $('#settings-name').value = this.name;
    showNameCheck($('#settings-name'), firstNameProblem(this.name));
    $('#tensor-root').textContent = upload.options?.tensor_root || '?';
    this._fillDefaults(this.defaults);
    if (this._validName()) {
      try { this.user = (await api(`/api/user?name=${encodeURIComponent(this.name)}`)).user; } catch { /* check() says so */ }
    }
    // folders that could not be saved yet are kept in this browser until they can
    const draft = LS.get('olfdb.dirs_draft', null);
    const dirs = draft && draft.name === this.name ? draft.dirs : this.user || {};
    this.owner = draft && draft.name === this.name ? draft.name : this.user?.name || '';
    this._setDirs(dirs);
    if (this.name || DIR_KINDS.some((k) => dirs[k]?.length)) this.check();
    else this._status('none', 'No Folders Yet', 'Enter your first name and your folders above.');
  }

  async setName(value) {
    const name = value.trim().replace(/\s+/g, ' ');
    $('#settings-name').value = name;
    showNameCheck($('#settings-name'), firstNameProblem(name));
    if (name === this.name) return;
    this.name = name;
    LS.set('olfdb.uploader_name', name);
    upload.settingsChanged();
    if (this._validName()) {
      let user = null;
      try { user = (await api(`/api/user?name=${encodeURIComponent(name)}`)).user; } catch { /* check() says so */ }
      if (this.name !== name) return;
      // the folders saved under this name before (perhaps on another computer); someone
      // else's are not carried over to a new name, but ones entered before any name are
      this.user = user;
      if (user || this.owner) {
        this._setDirs(user || {});
        this.owner = user?.name || '';
      }
    }
    this.check();
  }

  _setDirs(dirs) {
    for (const kind of DIR_KINDS) {
      const list = $(`.dirlist[data-kind=${kind}]`);
      list.replaceChildren(...[...(dirs[kind] || []), ''].map((p) => dirRow(list, p)));
    }
  }

  _dirEdited(input) {
    const row = input.closest('.dir-row');
    const problem = localDirProblem(input.value);
    showDirCheck(row, problem ? { ok: false, error: problem } : null);
    if (!row.nextElementSibling && input.value.trim()) row.parentElement.appendChild(dirRow(row.parentElement, ''));
    this._status('pending', 'Not Checked Yet', 'Folders are checked on the server when you leave their field.');
  }

  _status(kind, label, detail = '') {
    $('#paths-status').innerHTML = `<span class="indicator ${kind}">${esc(label)}</span>${detail ? ` <span class="muted">${detail}</span>` : ''}`;
  }

  // Checks every folder on the server, which saves them under the name once all are found
  // there. One check at a time, so that saves reach the server in order; edits made during
  // one are checked right after it.
  async check() {
    if (this._checking) { this._checkAgain = true; return; }
    this._checking = true;
    try {
      do {
        this._checkAgain = false;
        await this._check();
      } while (this._checkAgain);
    } finally {
      this._checking = false;
    }
  }

  async _check() {
    const rows = {}, dirs = {};
    for (const kind of DIR_KINDS) {
      rows[kind] = $$(`.dirlist[data-kind=${kind}] .dir-row`).filter((r) => $('input', r).value.trim());
      dirs[kind] = rows[kind].map((r) => $('input', r).value.trim());
    }
    this._status('pending', 'Checking…');
    let res;
    try {
      res = await api('/api/user', { method: 'POST', json: { name: this._validName(), ...dirs } });
    } catch (e) {
      if (!this._checkAgain) this._status('bad', 'Could Not Check', esc(e.message));
      return;
    }
    if (this._checkAgain) return;
    for (const kind of DIR_KINDS) {
      res.dirs[kind].forEach((c, i) => {
        const input = $('input', rows[kind][i]);
        if (input.value.trim() !== c.input) return; // changed since
        if (c.ok && document.activeElement !== input) input.value = c.path;
        showDirCheck(rows[kind][i], c);
      });
    }
    if (res.saved) {
      this.user = res.user;
      this.owner = res.user.name;
      LS.set('olfdb.dirs_draft', null);
      upload.foldersChanged();
    } else LS.set('olfdb.dirs_draft', { name: this.name, dirs });
    const all = DIR_KINDS.flatMap((k) => res.dirs[k]);
    const bad = all.filter((c) => !c.ok).length;
    const saved = res.saved ? `Saved on the server for <b>${esc(res.user.name)}</b>.` : 'Enter your first name above to save them on the server.';
    if (!res.root.ok) this._status('bad', 'Tensor Not Accessible', `${esc(res.root.error)}. Nothing is saved until the server can read tensor.`);
    else if (bad) this._status('bad', `${bad} of ${all.length} Paths Not Accessible`, 'Fix or remove the folders marked above; they are saved on the server once all of them are found there.');
    else if (!all.length) this._status('none', 'No Folders Yet', this._validName() ? '' : 'Enter your first name and your folders above.');
    else this._status('ok', 'All Paths Accessible', saved);
  }

  // ------------------------------------------------------------------ defaults
  _fillDefaults(values) {
    const f = $('#settings-defaults');
    for (const key of fieldsIn(f)) setFieldValue(f, key, values[key]);
    this.defaultsCalc.show();
  }

  // the defaults entered, as the upload form would send them (empty ones left out)
  _collectDefaults() {
    return Object.fromEntries(Object.entries(fieldValues($('#settings-defaults'))).filter(([, v]) => v != null));
  }

  // Checks the defaults as an upload is checked (by the browser for the same kinds of
  // inputs, then by the server); they are kept, and used, once they pass.
  async checkDefaults() {
    const seq = ++this._defaultsSeq;
    const f = $('#settings-defaults'), box = $('#defaults-status');
    const values = this._collectDefaults();
    const problems = new Map();
    for (const el of $$('input[name], textarea[name]', f)) {
      if (!el.disabled && !el.checkValidity()) problems.set(fieldKey(el), `${el.closest('.field').firstElementChild.textContent}: ${el.validationMessage}`);
    }
    await this.defaultsCalc.show();
    if (seq !== this._defaultsSeq) return;
    if (calcProblem(this.defaultsCalc)) problems.set('response_calc', calcProblem(this.defaultsCalc));
    let res;
    try {
      const checkable = Object.fromEntries(Object.entries(values).filter(([k]) => !problems.has(k)));
      res = await api('/api/metadata/check', { method: 'POST', json: { metadata: checkable } });
    } catch (e) {
      if (seq === this._defaultsSeq) box.replaceChildren(msgBox('error', `Could not check the defaults: ${esc(e.message)}`));
      return;
    }
    if (seq !== this._defaultsSeq) return;
    for (const e of res.errors) if (!problems.has(e.field)) problems.set(e.field, e.message);
    $$('[name]', f).forEach((el) => el.classList.toggle('invalid', problems.has(fieldKey(el))));
    if (problems.size) { box.replaceChildren(msgBox('error', `Not kept until fixed:${listHtml([...problems.values()])}`)); return; }
    this.defaults = values;
    LS.set('olfdb.defaults', values);
    const n = Object.keys(values).length;
    box.replaceChildren(msgBox('ok', n ? `${n} default${n === 1 ? '' : 's'} kept on this computer.` : 'No defaults set.'));
    upload.settingsChanged();
  }
}

// ===================================================================== MERGE
// Every dataset of a coding unit in one download, groups of them optionally scaled to each
// other first (app/merge.py): how they would be scaled is shown as the options change.
class MergePage {
  constructor() {
    this._seq = 0;
    $('#tab-merge').addEventListener('change', (e) => {
      if (e.target.matches('#merge-unit, #merge-calc, [name=merge-mode], [name=merge-by], #merge-target, #merge-tol, #merge-power-tol')) this.preview();
    });
    $('#merge-plan').addEventListener('click', (e) => {
      if (e.target.closest('[data-scales]')) download(`/api/merge/scales?${this._query()}`, $('#merge-status'));
    });
    $$('#merge-download button').forEach((b) => b.addEventListener('click', () => {
      if ($('#merge-unit').value) download(`/api/merge/download?${this._query(b.dataset.format)}`, $('#merge-status'));
    }));
  }

  // each time the tab is opened (datasets may have been uploaded since)
  async load() {
    let res;
    try { res = await api('/api/merge'); } catch (e) { $('#merge-plan').replaceChildren(msgBox('error', esc(e.message))); return; }
    const sel = $('#merge-unit'), keep = sel.value || LS.get('olfdb.merge_unit', '');
    // (with how many are other calculations of another's recordings: one of each is merged)
    const others = (u) => (u.n_other_calcs ? `, ${u.n_other_calcs} of them other calculations` : '');
    sel.innerHTML = res.coding_units.map((u) => `<option value="${esc(u.coding_unit)}">${esc(u.coding_unit)} (${u.ids.length} dataset${u.ids.length === 1 ? '' : 's'}${others(u)})</option>`).join('');
    $$('#merge-download button').forEach((b) => { b.disabled = !res.coding_units.length; });
    if (!res.coding_units.length) { $('#merge-plan').replaceChildren(msgBox('info', 'Nothing has been uploaded yet.')); return; }
    if (res.coding_units.some((u) => u.coding_unit === keep)) sel.value = keep;
    this.preview();
  }

  _options() {
    return {
      coding_unit: $('#merge-unit').value, mode: $('[name=merge-mode]:checked').value,
      by: $$('[name=merge-by]:checked').map((c) => c.value), target: $('#merge-target').value || 'average',
      tolerance: Number($('#merge-tol').value), power_tolerance: Number($('#merge-power-tol').value),
      calc: $('#merge-calc').value,
    };
  }

  _query(format) {
    const o = this._options();
    return new URLSearchParams({ ...o, by: o.by.join(','), ...(format ? { format } : {}), ...(format && display.lowerOdors ? { lower: '1' } : {}) }).toString();
  }

  async preview() {
    const seq = ++this._seq, o = this._options(), box = $('#merge-plan');
    LS.set('olfdb.merge_unit', o.coding_unit);
    $('#merge-options').disabled = o.mode === 'none';
    if (!o.coding_unit) return;
    $('#merge-power-tol').disabled = !o.by.includes('power');
    if (!(o.tolerance >= 0 && o.tolerance <= 10)) { box.replaceChildren(msgBox('error', 'The distance between concentrations must be between 0 and 10 log10 units.')); return; }
    if (!(o.power_tolerance >= 0 && o.power_tolerance <= 1000)) { box.replaceChildren(msgBox('error', 'The distance between power ranges must be between 0 and 1000 mW.')); return; }
    let p;
    try { p = await api('/api/merge/preview', { method: 'POST', json: o }); } catch (e) {
      if (seq === this._seq) box.replaceChildren(msgBox('error', esc(e.message)));
      return;
    }
    if (seq !== this._seq) return;
    // the response calculations of this unit's recordings calculated more than one way, to merge one of
    const calcSel = $('#merge-calc');
    if (o.calc && !p.calcs.includes(o.calc)) { calcSel.value = ''; this.preview(); return; } // (one of another unit)
    calcSel.innerHTML = [['', 'the default of each'], ...p.calcs.map((c) => [c, `those of ${c}, where there are`])]
      .map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join('');
    calcSel.value = o.calc;
    $('#merge-calc-field').hidden = $('#merge-calc-note').hidden = !p.calcs.length;
    const sel = $('#merge-target');
    sel.innerHTML = [['average', 'the average of the groups'], ...p.groups.map((g) => [g.key, `the group ${g.key}`])]
      .map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join('');
    sel.value = p.target || 'average';
    box.innerHTML = this._planHtml(p);
  }

  _planHtml(p) {
    const link = (id) => `<a href="#browse/${id}">#${id}</a>`;
    const factor = (s) => `× ${+s.toPrecision(3)}`;
    const groupOf = new Map(p.groups.flatMap((g) => g.ids.map((i) => [i, g])));
    const why = new Map(p.unscaled.map((u) => [u.id, u.reason]));
    const power = (d) => (d.power_mw == null ? '<span class="muted">not measured</span>'
      : `${d.power_mw} ± ${d.power_tolerance_mw ?? '0.5 <span class="muted">(assumed)</span>'} mW`);
    const parts = [];
    if (p.mode === 'groups' && !p.groups.length) {
      parts.push(msgBox('warn', 'None of these datasets can be grouped this way (why is in the table below), so none is scaled.').outerHTML);
    } else if (p.mode === 'groups') {
      const target = p.target === 'average' ? 'the average of the groups' : `the group <b>${esc(p.target)}</b>`;
      parts.push(`<p>${p.groups.length} group${p.groups.length === 1 ? '' : 's'}, each scaled to ${target}; responses compared
        ${p.by_roi ? 'per glomerulus' : 'averaged over ROIs (they are not all glomeruli)'}.</p>`);
      if (p.groups.length < 2) parts.push(msgBox('warn', 'With a single group, nothing is scaled: group the datasets by something that tells them apart.').outerHTML);
      parts.push(`<table class="odor-table"><thead><tr><th>Group</th><th>Datasets</th><th>Scale</th><th>Compared on</th><th>r</th><th></th></tr></thead><tbody>
        ${p.groups.map((g) => `<tr><td><b>${esc(g.key)}</b></td><td>${g.ids.map(link).join(' ')}</td>
          <td class="scale">${g.scale == null ? '<span class="muted">× 1</span>' : factor(g.scale)}</td>
          <td>${g.n_points ? `${g.n_stimuli} stimul${g.n_stimuli === 1 ? 'us' : 'i'}, ${g.n_points} responses` : ''}</td>
          <td class="scale">${g.r == null ? '' : g.r.toFixed(2)}</td><td class="muted">${esc(g.note || '')}</td></tr>`).join('')}
        </tbody></table>`);
    } else parts.push('<p>Every dataset stays at its own scale.</p>');
    // with scaling, the factor each dataset is multiplied by (as in scaling.csv, which can be downloaded on its own)
    const scaled = p.mode === 'groups';
    parts.push(`<div class="merge-scales-head"><h3>${scaled ? 'Scale factor of each dataset' : `Datasets (${p.datasets.length})`}</h3>
      ${scaled ? '<button type="button" class="btn small" data-scales title="scaling.csv: one row per dataset, by dataset_id as in the matrices">Download as CSV</button>' : ''}</div>
      <table class="odor-table merge-scales"><thead><tr><th>Dataset</th><th>Experimenter</th><th>Recording system</th><th>Power</th>
      ${scaled ? '<th>Group</th><th>Scale</th>' : ''}</tr></thead><tbody>
      ${p.datasets.map((d) => {
        const g = groupOf.get(d.id);
        return `<tr><td>${link(d.id)} ${esc(d.title)}</td><td>${esc(d.uploader || '')}</td><td>${esc(d.system || '')}</td><td>${power(d)}</td>
          ${scaled ? `<td>${g ? esc(g.key) : `<span class="muted">${esc(why.get(d.id) || '')}</span>`}</td>
          <td class="scale">${factor(p.scales[d.id])}</td>` : ''}</tr>`;
      }).join('')}</tbody></table>`);
    // the other calculations of recordings merged once (merge.one_calculation)
    if (p.left_out?.length) {
      parts.push(`<div class="merge-scales-head"><h3>Left out: other calculations of the same recordings (${p.left_out.length})</h3></div>
        <table class="odor-table"><thead><tr><th>Dataset</th><th>Why</th></tr></thead><tbody>
        ${p.left_out.map((x) => `<tr><td>${link(x.id)} ${esc(x.title)}</td><td class="muted">${esc(x.reason)}</td></tr>`).join('')}
        </tbody></table>`);
    }
    return parts.join('');
  }
}

// ===================================================================== ADMIN
// Site-wide settings: the folders on the server the app may read and write (fixed when
// the server starts, so saved changes wait for a restart, which can be asked for here
// too), the reference data; deleting datasets; the odor sheet's link; the server's name
// and addresses.
// Shown each time the tab is opened, once the user says they may change these settings.
const ADMIN_KINDS = ['read_dirs', 'write_dirs'];

// A reference dataset's file as checked (see /api/admin/references/check), under its field;
// note: how the last sync from the odor sheet went (of odors as datasets write them)
function showRefCheck(c, note = '') {
  const input = $('#ref-path'), msg = $('#ref-path-msg'), box = $('#ref-check');
  input.classList.toggle('invalid', !!c && !c.ok);
  input.classList.toggle('path-warn', !!c?.restart);
  msg.className = `path-msg${c && !c.checking ? (c.ok ? (c.restart ? ' warn' : ' ok') : ' bad') : ''}`;
  if (c?.checking) { msg.textContent = 'Checking…'; return; } // (what was checked kept till then: the form does not jump)
  box.replaceChildren();
  if (!c) { msg.textContent = ''; return; }
  if (!c.ok) { msg.textContent = c.error; return; }
  if (c.restart) {
    msg.textContent = c.grant ? 'outside the folders the server may read now: adding it adds this file to them (to read only)'
      : 'in the folders the server may read once it restarts';
    box.appendChild(msgBox('warn', `The server reads it once it restarts, after adding it:<ol class="steps">${c.steps.map((s) => `<li>${s}</li>`).join('')}</ol>`));
    return;
  }
  const p = c.preview, ch = p.chemicals;
  const fromTensor = c.input && !c.input.trim().startsWith('/'); // (said where that is)
  msg.textContent = `✓ read${fromTensor ? ` ${c.path}` : ''}: ${p.shape[0].toLocaleString()} rows × ${p.shape[1].toLocaleString()} columns, ${p.kind}`;
  const lines = [];
  if (p.metacyc) lines.push(`Its values: ${esc(p.metacyc.described)}.`);
  if (p.lotus) lines.push(esc(p.lotus.summary));
  if (ch.axis && ch.odors) {
    lines.push(`Its ${ch.axis === 'rows' ? 'rows' : 'columns'} are odors as datasets write them (<code>&lt;abbreviation&gt; @ &lt;log10 conc&gt;</code>):
      ${ch.matched} of ${ch.n} in the Odors table, by abbreviation as a dataset's are.`);
  } else if (ch.axis) lines.push(`Its ${ch.axis === 'rows' ? 'rows' : 'columns'} are chemicals: ${ch.matched} of ${ch.n} matched to the Odors table, ${ch.identified} identified by CID or InChI.`);
  const g = p.glomeruli;
  if (g?.axis) lines.push(`Its ${g.axis === 'rows' ? 'rows' : 'columns'} are glomeruli (${g.matched} of ${g.n}, by name): it can be compared with datasets on their glomeruli.`);
  lines.push(...p.notes.map((n) => `${esc(n[0].toUpperCase() + n.slice(1))}.`));
  if (lines.length) box.appendChild(Object.assign(document.createElement('p'), { className: 'muted small', innerHTML: lines.join(' ') }));
  if (p.lotus) {
    box.appendChild(Object.assign(document.createElement('div'), { className: 'lt-check',
      innerHTML: `<b>How its matrix is made</b> (shown with it in the Reference data tab):${decisionsHtml(p.lotus, esc)}` }));
  }
  if (p.warning && ch.odors && c.odor_check && ch.matched < ch.n) {
    const help = referenceOdorHelp(c.odor_check, ch, note, 'reference-add');
    help.insertAdjacentHTML('beforeend', '<p class="small">It can be added anyway: the Reference data tab says so by it, with this.</p>');
    box.appendChild(help);
  } else if (p.warning) {
    box.appendChild(unidentifiedBox(p.warning, ch.unidentified || [], 'It can be added anyway, with a warning by it in the Reference data tab, where they are listed too.'));
  }
  if (p.stereo_warning) box.appendChild(msgBox('warn', `<b>${esc(p.stereo_warning)}</b> It is said by it in the Reference data tab too.`));
  if (p.value_warning) box.appendChild(msgBox('warn', `<b>${esc(p.value_warning)}</b>`));
  const hs = p.headspace; // (VCF's file: as the Headspace calculator would take it)
  if (hs?.used) {
    box.appendChild(msgBox('info', `The Headspace calculator searches it (its file is VCF's, with Henry's law constants and vapor pressures):
      its values, <code>${esc(hs.value)}</code>, taken as mg/kg of the sample, and its chemicals that are one odor ${esc(HS_VCF_MERGED[hs.merge] || hs.merge)} in each sample.`));
  } else if (hs) {
    box.appendChild(msgBox('warn', `Its file is VCF's (with Henry's law constants and vapor pressures), but the Headspace calculator searches it only
      if it is one value per line, with a field of values: as chosen, it would not.`));
  }
}

// what is wrong with a folder as typed, as far as can be told without the server (tensor: a
// path from tensor's top is taken too, else only absolute ones)
function localServerDirProblem(path, { tensor = false } = {}) {
  if (!tensor && !/^\s*\//.test(path)) return 'give the absolute path on the server, starting with /';
  if (tensor && /^\s*(~|[A-Za-z]:)/.test(path)) return "give the path from tensor's top, or the absolute path on the server";
  if (path.split('/').includes('..')) return "'..' is not allowed: give the folder itself";
  return null;
}

// The files the server has read or written in its own folders (as from /api/admin/files)
// as a tree: {dirs: Map(name: node), files}
function fileTree(files) {
  const top = { dirs: new Map(), files: [] };
  for (const f of files) {
    const parts = f.path.split('/');
    let node = top;
    for (const part of parts.slice(0, -1)) {
      if (!node.dirs.has(part)) node.dirs.set(part, { dirs: new Map(), files: [] });
      node = node.dirs.get(part);
    }
    node.files.push({ ...f, name: parts.at(-1) });
  }
  return top;
}

function fileTreeTotals(node) {
  const t = { n: node.files.length, gone: 0, size: 0 };
  for (const f of node.files) { if (f.size === null) t.gone++; else t.size += f.size; }
  for (const child of node.dirs.values()) {
    const c = fileTreeTotals(child);
    t.n += c.n; t.gone += c.gone; t.size += c.size;
  }
  return t;
}

// a folder of `fileTree` (named `label`), folders first, each closed but for this one if `open`
function fileTreeHtml(node, label, open) {
  while (!node.files.length && node.dirs.size === 1) { // a folder holding just a folder: on one line
    const [[name, child]] = node.dirs;
    label += `${name}/`;
    node = child;
  }
  const t = fileTreeTotals(node), present = t.n - t.gone;
  const files = (n) => `${n.toLocaleString()} file${n === 1 ? '' : 's'}`;
  const counts = [files(t.n), t.gone && `${t.gone.toLocaleString()} deleted since`, t.size && fmtBytes(t.size)].filter(Boolean).join(', ');
  // (and as counted with those deleted hidden: the tree's .hide-gone)
  const shown = [files(present), t.gone && `${t.gone.toLocaleString()} deleted hidden`, t.size && fmtBytes(t.size)].filter(Boolean).join(', ');
  const dirs = [...node.dirs].sort(([a], [b]) => a.localeCompare(b)).map(([name, child]) => {
    const c = fileTreeTotals(child);
    return `<li${c.n && c.gone === c.n ? ' class="gone"' : ''}>${fileTreeHtml(child, `${name}/`, false)}</li>`;
  });
  const leaves = node.files.map((f) => {
    const did = [f.read && 'read', f.wrote && 'written'].filter(Boolean).join(', ');
    const state = f.size === null ? 'deleted since' : `${f.size ? fmtBytes(f.size) : 'empty'} · modified ${fmtEpoch(f.mtime)}`;
    const when = f.first_at ? `first read or written ${fmtWhen(f.first_at)}` : 'in the data folder when this record began';
    return `<li class="file${f.size === null ? ' gone' : ''}" title="${esc(when)}"><code>${esc(f.name)}</code> <span class="muted">${state} · ${did}</span></li>`;
  });
  return `<details${open ? ' open' : ''}><summary><code>${esc(label)}</code> <span class="muted"><span class="tree-all">${counts}</span><span
    class="tree-present">${shown}</span></span></summary><ul>${[...dirs, ...leaves].join('')}</ul></details>`;
}

class AdminPage {
  constructor() {
    this.state = null; // as from GET /api/admin
    this.datasets = null; // as from GET /api/datasets
    this.refs = null; // as from GET /api/reference
    this._refSeq = 0;
    this._refTimer = 0;
    this.back = 'browse'; // where to go if the user may not change these settings
    this._checkSeq = 0;
    const box = $('#admin-folders');
    box.addEventListener('input', (e) => { if (e.target.matches('input.dir')) this._dirEdited(e.target); });
    box.addEventListener('change', (e) => { if (e.target.matches('input.dir')) this.check(); });
    box.addEventListener('click', (e) => {
      const row = e.target.closest('[data-remove]')?.closest('.dir-row');
      if (!row) return;
      if (row.nextElementSibling) row.remove(); else { $('input', row).value = ''; showDirCheck(row, null); }
      this.check();
    });
    $('#admin-save').addEventListener('click', () => this.save());
    $('#admin-backup-btn').addEventListener('click', () => this.backup());
    $('#admin-backup-status').addEventListener('toggle', (e) => { // (toggle does not bubble)
      if (e.target.matches('.backup-changes')) this._backupChangesOpen = e.target.open;
    }, true);
    $('#admin-files-hide-gone').addEventListener('change', (e) => $('#admin-files').classList.toggle('hide-gone', e.target.checked));
    this._backupTimer = 0;
    this._watchingBackup = false; // a backup started here is being made
    $('#admin-sheet-save').addEventListener('click', () => this.saveSheet());
    $('#admin-lowercase').addEventListener('change', (e) => this.saveCase(e.target.checked));
    $('#admin-sheet-url').addEventListener('keydown', (e) => { if (e.key === 'Enter') this.saveSheet(); });
    $('#admin-restart').addEventListener('click', () => this.restart());
    $('#admin-restart-full').addEventListener('click', (e) => this.restart(e.currentTarget, $('#admin-restart-full-status'), { full: true }));
    $('#admin-chemutils-btn').addEventListener('click', () => this.relookup());
    $('#admin-memory-save').addEventListener('click', () => this.saveMemory());
    $('#admin-memory-refresh').addEventListener('click', () => this.loadMemory());
    $('#admin-panel-add').addEventListener('click', () => { this._renameRow('', ''); $('#admin-panel-renames .rename-row:last-child .from').focus(); });
    $('#admin-panel-save').addEventListener('click', () => this.savePanels());
    $('#admin-panel-renames').addEventListener('click', (e) => { if (e.target.closest('[data-remove]')) e.target.closest('.rename-row').remove(); });
    $('#admin-chemutils-table').addEventListener('change', () => this._syncRelookup());
    this._chemutilsTimer = 0;
    $('#admin-confirm').addEventListener('close', () => this._answered());
    $('#ref-path').addEventListener('input', () => {
      clearTimeout(this._refTimer);
      const problem = $('#ref-path').value.trim() ? localServerDirProblem($('#ref-path').value, { tensor: true }) : null;
      showRefCheck(problem ? { ok: false, error: problem } : null);
      if (!problem && $('#ref-path').value.trim()) this._refTimer = setTimeout(() => this.checkRef(), 500);
    });
    $('#ref-path').addEventListener('change', () => { // (as last checked: not again, so what was done by it stays, e.g. a sync)
      clearTimeout(this._refTimer);
      if ($('#ref-path').value.trim() !== this._refChecking) this.checkRef();
    });
    $('#ref-path').addEventListener('input', () => { this.refFields = null; this.refSyncNote = ''; }); // another file: as suggested for it
    $('#ref-fields').addEventListener('change', () => { this.refFields = this._readFields(); this.checkRef(); });
    for (const sel of ['#ref-axis', '#ref-kind']) $(sel).addEventListener('change', () => this.checkRef());
    this.refSyncNote = '';
    $('#ref-check').addEventListener('click', async (e) => {
      const copy = e.target.closest('[data-copy-sheet]'), sync = e.target.closest('[data-sync-sheet]');
      if (copy) copySheetRows(copy, this.refCheck?.odor_check);
      if (!sync) return;
      const note = await syncOdorSheet(sync);
      if (note == null) return;
      this.refSyncNote = note;
      this.checkRef();
    });
    $('#ref-add').addEventListener('click', () => (this.editing ? this.saveRef() : this.addRef()));
    $('#ref-cancel').addEventListener('click', () => { this._resetRefForm(); $('#ref-result').replaceChildren(); });
    $('#admin-refs-list').addEventListener('click', (e) => {
      const b = e.target.closest('[data-delete-ref]');
      if (b) this.deleteRef(b.dataset.deleteRef);
      const c = e.target.closest('[data-edit-ref]');
      if (c) this.editRef(c.dataset.editRef);
      if (e.target.closest('[data-delete-all-refs]')) this.deleteAllRefs();
    });
    $('#admin-refs-list').addEventListener('change', (e) => {
      const g = e.target.closest('[data-ref-group]');
      if (g) this.setRefGroup(g.dataset.refGroup, g);
    });
    // MetaCyc and LOTUS imported here (bundle_import.py)
    const helpers = { api, postForm, esc, msgBox, listHtml, fmtBytes, fmtWhen,
      refTitle: (id) => this.refs?.find((r) => r.id === id)?.title || id, onAdded: () => { reference.invalidate(); this.loadRefs(); } };
    this.imports = [
      new BundleImport('mc', 'metacyc', { ...helpers, noLabel: '(no version given)',
        fields: (form) => form.append('version', $('#mc-import-version').value.trim()) }),
      new BundleImport('lt', 'lotus', { ...helpers, noLabel: '(no date in its names)',
        done: ' Its settings (columns, cells, stereochemistry, taxonomy) can be changed by <i>Change settings…</i>, above.' }),
    ];
    // folders of model data, for the Models tab (model_data.py)
    this.modelSources = null;
    this.editingModel = null; // the id of the folder whose lists are being changed
    this._modelTimer = 0;
    // (a path checked already is not again as the field is left, e.g. for Add: its message would
    // go and come back, moving the button from under the click)
    const checkModelPath = () => {
      clearTimeout(this._modelTimer);
      const v = $('#model-path').value.trim();
      if (v === this._modelChecked) return;
      this._modelChecked = v;
      checkPathInput($('#model-path'), $('#model-path-msg'));
    };
    $('#model-path').addEventListener('input', () => { clearTimeout(this._modelTimer); this._modelTimer = setTimeout(checkModelPath, 500); });
    $('#model-path').addEventListener('change', checkModelPath);
    $('#model-add').addEventListener('click', () => this.saveModels());
    $('#model-cancel').addEventListener('click', () => { this._resetModelForm(); $('#model-result').replaceChildren(); });
    $('#admin-models-list').addEventListener('click', (e) => {
      const c = e.target.closest('[data-edit-model]');
      if (c) this.editModels(+c.dataset.editModel);
      const d = e.target.closest('[data-delete-model]');
      if (d) this.deleteModels(+d.dataset.deleteModel);
    });
    $('#admin-baseline-find').addEventListener('input', () => this._pickBaselines());
    $('#admin-baseline-add').addEventListener('click', () => this.addBaseline());
    $('#admin-baselines-list').addEventListener('click', (e) => {
      const b = e.target.closest('[data-unbase]');
      if (b) this.removeBaseline(+b.dataset.unbase);
      const r = e.target.closest('[data-reimport]');
      if (r) this.importBaseline(+r.dataset.reimport);
    });
    $('#admin-collections-list').addEventListener('click', (e) => {
      const b = e.target.closest('[data-import-coll]');
      if (b) this.importCollection(b.dataset.importColl);
    });
    $('#admin-ds-filter').addEventListener('input', () => this._showDatasets());
    $('#admin-ds-list').addEventListener('click', (e) => {
      const b = e.target.closest('[data-delete]');
      if (b) this.deleteDataset(+b.dataset.delete);
    });
    $('#admin-permalinks').addEventListener('click', (e) => {
      const b = e.target.closest('[data-delete-permalink]');
      if (b) this.deletePermalink(b.dataset.deletePermalink);
    });
  }

  // the tab was opened; `back`: the place to return to if the answer is not yes
  enter(back) {
    this.back = back;
    $('#admin-page').hidden = true;
    const dialog = $('#admin-confirm');
    if (dialog.open) return;
    dialog.returnValue = '';
    dialog.showModal();
  }

  // another tab was opened (with the browser's back button, while the question was asked)
  leave() {
    const dialog = $('#admin-confirm');
    if (dialog.open) dialog.close('left');
  }

  _answered() {
    const answer = $('#admin-confirm').returnValue; // '' if dismissed with Escape
    if (answer === 'left') return;
    if (answer === 'yes') { $('#admin-page').hidden = false; this.load(); } else location.replace(`#${this.back}`);
  }

  async load() {
    this.loadHost();
    this.loadFiles();
    this.loadBackups();
    this.loadChemutils(true);
    this.loadMemory();
    this.loadPanels();
    this.loadDatasets();
    this.loadRefs();
    this.loadModels();
    for (const i of this.imports) i.load();
    $('#ref-result').replaceChildren();
    $('#admin-result').replaceChildren();
    $('#admin-sheet-result').replaceChildren();
    $('#admin-ds-result').replaceChildren();
    let s;
    try { s = await api('/api/admin'); } catch (e) { $('#admin-result').replaceChildren(msgBox('error', `Could not load the settings: ${esc(e.message)}`)); return; }
    this._show(s);
  }

  _show(s) {
    this.state = s;
    $('#admin-data-dir').textContent = s.data_dir;
    $('#admin-data-dir-where').textContent = s.in_container ? ' in the container; on the server, the folder docker-compose.yml mounts there' : '';
    $('#admin-tensor-root').textContent = s.tensor_root;
    $('#ref-path').dataset.tensorRoot = s.tensor_root; // (completed under it too)
    $('#admin-deleted-dir').textContent = s.deleted_dir;
    for (const kind of ADMIN_KINDS) {
      const list = $(`#admin-folders .dirlist[data-kind=${kind}]`);
      list.dataset.label = 'Folder on the server';
      list.replaceChildren(...[...s.saved[kind], ''].map((p) => dirRow(list, p)));
      s.checks[kind].forEach((c, i) => showDirCheck(list.children[i], c));
    }
    this._showSheet();
    $('#admin-lowercase').checked = !!s.lowercase_only;
    this._showServer();
  }

  _rows(kind) { return $$(`#admin-folders .dirlist[data-kind=${kind}] .dir-row`).filter((r) => $('input', r).value.trim()); }

  _dirEdited(input) {
    const row = input.closest('.dir-row');
    const problem = input.value.trim() ? localServerDirProblem(input.value) : null;
    showDirCheck(row, problem ? { ok: false, error: problem } : null);
    if (!row.nextElementSibling && input.value.trim()) row.parentElement.appendChild(dirRow(row.parentElement, ''));
    $('#admin-result').replaceChildren();
  }

  // checks of the server (rows: by kind, those with a folder in them, as sent)
  _showChecks(rows, checks) {
    for (const kind of ADMIN_KINDS) {
      checks[kind].forEach((c, i) => {
        const input = $('input', rows[kind][i]);
        if (input.value.trim() !== c.input) return; // changed since
        if (c.ok && document.activeElement !== input) input.value = c.path;
        showDirCheck(rows[kind][i], c);
      });
    }
  }

  _collect() {
    const rows = Object.fromEntries(ADMIN_KINDS.map((k) => [k, this._rows(k)]));
    return { rows, dirs: Object.fromEntries(ADMIN_KINDS.map((k) => [k, rows[k].map((r) => $('input', r).value.trim())])) };
  }

  async check() {
    const seq = ++this._checkSeq;
    const { rows, dirs } = this._collect();
    let res;
    try { res = await api('/api/admin/check', { method: 'POST', json: dirs }); } catch { return; }
    if (seq === this._checkSeq) this._showChecks(rows, res.checks);
  }

  async save() {
    const out = $('#admin-result');
    const { rows, dirs } = this._collect();
    let res;
    try { res = await api('/api/admin', { method: 'POST', json: dirs }); } catch (e) { out.replaceChildren(msgBox('error', `Not saved: ${esc(e.message)}`)); return; }
    if (!res.ok) {
      this._showChecks(rows, res.checks);
      out.replaceChildren(msgBox('error', `Not saved:${listHtml(res.errors)}`));
      return;
    }
    this._show(res);
    if (!res.pending) { out.replaceChildren(msgBox('ok', 'Saved: these are the folders in effect now.')); return; }
    // restarting from here, rather than from Restart below
    const box = msgBox('ok', `Saved. These folders take effect when the server restarts${res.restart.possible
      ? ': <button type="button" class="btn small primary" data-restart>Restart now</button> <span class="dl-status" aria-live="polite"></span>'
      : '. It is not run by Docker or systemd, which would start it again: restart it by hand on the server (DEPLOY.md).'}`);
    $('[data-restart]', box)?.addEventListener('click', (e) => this.restart(e.target, e.target.nextElementSibling, { here: true }));
    out.replaceChildren(box);
  }

  _showSheet() {
    const o = this.state.odor_sheet, input = $('#admin-sheet-url');
    if (document.activeElement !== input) input.value = o.url || '';
    $('#admin-sheet-source').innerHTML = o.saved ? `Set here ${esc(fmtWhen(o.updated_at))}.`
      : o.url ? 'Set on the server (<code>OLFDB_ODOR_SHEET_URL</code>); saving a link here replaces it.'
        : 'None yet: until there is one, the odor table can only be synced from CSVs imported below.';
  }

  // movies held in memory for the player's plots (movie_memory.py): how many players may, and each one's
  async loadMemory(res) {
    const msg = $('#admin-memory-msg');
    if (!res) {
      try { res = await api('/api/admin/movie_memory'); } catch (e) { msg.textContent = `Could not load them: ${e.message}`; return; }
    }
    $('#admin-memory-slots').value = res.slots;
    $('#admin-memory-slots').max = res.max;
    const state = (h) => (h.state === 'failed' ? `failed: ${esc(h.error || '')}` : h.state === 'loading'
      ? `reading: ${fmtBytes(h.read)} of ${h.bytes ? fmtBytes(h.bytes) : '…'}` : `held: ${fmtBytes(h.bytes)}`);
    const rows = res.held.map((h) => `<tr><td><code>${esc(h.fly)}</code></td><td>${h.movies}</td><td>${state(h)}</td>
      <td>${h.frees_in_s != null ? `closed: let go of in ${Math.ceil(h.frees_in_s)} s` : `open, used ${Math.round(h.idle_s)} s ago`}</td>
      <td>${esc(h.who || '')}</td></tr>`).join('');
    $('#admin-memory-held').innerHTML = res.held.length ? `<table class="odor-table"><thead><tr><th>Fly</th><th>Movies</th><th>State</th>
      <th>Player</th><th>From</th></tr></thead><tbody>${rows}</tbody></table>` : `<p class="muted small">None held now (of ${res.slots}).</p>`;
  }

  async saveMemory() {
    const msg = $('#admin-memory-msg'), n = Number($('#admin-memory-slots').value);
    let res;
    try { res = await api('/api/admin/movie_memory', { method: 'POST', json: { slots: n } }); } catch (e) { msg.textContent = `Not saved: ${e.message}`; return; }
    msg.textContent = 'Saved.';
    this.loadMemory(res);
  }

  async saveCase(only) {
    const out = $('#admin-lowercase-result');
    let res;
    try { res = await api('/api/admin/odor_case', { method: 'POST', json: { lowercase_only: only } }); } catch (e) {
      out.replaceChildren(msgBox('error', `Not saved: ${esc(e.message)}`));
      $('#admin-lowercase').checked = !only;
      return;
    }
    this.state.lowercase_only = res.lowercase_only;
    out.replaceChildren(msgBox('ok', res.lowercase_only ? 'Saved: new odor names with capital letters are refused from now on.' : 'Saved: odor names may have capital letters.'));
  }

  async saveSheet() {
    const out = $('#admin-sheet-result'), url = $('#admin-sheet-url').value.trim();
    out.replaceChildren(msgBox('info', url ? 'Saving, and reading the sheet…' : 'Clearing…'));
    let res;
    try { res = await api('/api/admin/odor_sheet', { method: 'POST', json: { url } }); } catch (e) { out.replaceChildren(msgBox('error', `Not saved: ${esc(e.message)}`)); return; }
    if (!res.ok) { out.replaceChildren(msgBox('error', `Not saved:${listHtml(res.errors)}`)); return; }
    this.state.odor_sheet = res.odor_sheet;
    this._showSheet();
    const r = res.read;
    if (!url) out.replaceChildren(msgBox('ok', res.odor_sheet.url ? 'Cleared here: the sheet set on the server (OLFDB_ODOR_SHEET_URL) is used again.' : 'Cleared: there is no odor sheet now.'));
    else if (r.error) out.replaceChildren(msgBox('warn', `Saved, but it cannot be read: ${esc(r.error)}`));
    else out.replaceChildren(msgBox('ok', `Saved: the Odors tab syncs from this sheet, which has ${r.n_rows} odors.`));
    odorsPage.loadStatus();
  }

  async loadHost() {
    const box = $('#admin-host-info');
    let h;
    try { h = await api('/api/admin/host'); } catch (e) { box.innerHTML = `<span>Name</span><span class="muted">could not be found (${esc(e.message)})</span>`; return; }
    $('#admin-server-name').textContent = ` (${h.name})`; // (in the heading of the folders, at the top)
    const name = h.source === 'container'
      ? `${esc(h.name)} <span class="muted">(the Docker container's; for the server's, mount its /etc/hostname as docker-compose.yml does)</span>`
      : esc(h.name);
    const none = h.source === 'mounted' ? `none: the network's DNS does not know ${esc(h.name)}` : 'none found';
    const addresses = h.addresses.length ? h.addresses.map((a) => `<code>${esc(a)}</code>`).join(' ') : `<span class="muted">${none}</span>`;
    box.innerHTML = [
      ['Name', name],
      [h.source === 'mounted' ? 'IP addresses (by DNS)' : 'IP addresses', addresses],
      ['Reached here at', `<code>${esc(location.origin)}</code>`],
    ].map(([a, b]) => `<span>${a}</span><span>${b}</span>`).join('');
  }

  async loadFiles() {
    const box = $('#admin-files');
    box.replaceChildren(Object.assign(document.createElement('p'), { className: 'muted', textContent: 'Listing…' }));
    let res;
    try { res = await api('/api/admin/files'); } catch (e) { box.replaceChildren(msgBox('error', `Could not list them: ${esc(e.message)}`)); return; }
    $('#admin-files-root').textContent = res.root;
    $('#admin-files-since').textContent = res.since ? ` since ${fmtWhen(res.since)}` : '';
    const gone = res.files.filter((f) => f.size === null).length;
    $('#admin-files-gone').textContent = `(${gone ? gone.toLocaleString() : 'none'})`;
    const tree = document.createElement('div');
    tree.innerHTML = res.files.length ? fileTreeHtml(fileTree(res.files), `${res.root.replace(/\/$/, '')}/`, true) : '<p class="muted">None yet.</p>';
    box.replaceChildren(...(res.note ? [msgBox('warn', `Paths as in the Docker container: ${esc(res.note)}.`)] : []), ...tree.childNodes);
  }

  async loadBackups() {
    clearTimeout(this._backupTimer);
    let s;
    try { s = await api('/api/admin/backups'); } catch (e) {
      $('#admin-backup-status').replaceChildren(msgBox('error', `Could not read the backups: ${esc(e.message)}`));
      return;
    }
    this._showBackups(s);
  }

  // what changed since the last backup (`current` of /api/admin/backups), in a dropdown: the
  // database's tables, and the files new, changed and removed
  _backupChanges(c) {
    const list = (paths, n) => `<ul class="backup-files">${paths.map((p) => `<li><code>${esc(p)}</code></li>`).join('')}${n > paths.length
      ? `<li class="muted">and ${(n - paths.length).toLocaleString()} more</li>` : ''}</ul>`;
    const rows = (t) => (t.before == null ? `new: ${t.now.toLocaleString()} rows` : t.now == null ? 'gone'
      : t.before === t.now ? `${t.now.toLocaleString()} rows, some changed` : `${t.before.toLocaleString()} → ${t.now.toLocaleString()} rows`);
    const parts = [];
    if (c.database) {
      parts.push(c.tables ? `<p>The database's tables: ${c.tables.map((t) => `<code>${esc(t.table)}</code> (${rows(t)})`).join(', ')}.</p>`
        : '<p>The database (which of its tables is not known: the last backup does not say, and its copy of it could not be read).</p>');
    }
    for (const [k, what] of [['added', 'New files'], ['changed', 'Files changed'], ['removed', 'Files removed']]) {
      if (c[k]) parts.push(`<p>${what} (${c[k].toLocaleString()}), in the data folder:</p>${list(c.files[k], c[k])}`);
    }
    return `<details class="backup-changes"${this._backupChangesOpen ? ' open' : ''}><summary>What changed</summary>${parts.join('')}</details>`;
  }

  // the backups (as from /api/admin/backups): whether the last is current, the folders to
  // make one into, and every backup in them; checked again every second while one is made
  _showBackups(s) {
    const { job, last, current: c } = s, out = $('#admin-backup-msg');
    const select = $('#admin-backup-folder'), chosen = select.value;
    select.innerHTML = s.folders.map((f) => `<option value="${esc(f.path)}"${f.ok ? '' : ' disabled'}>${esc(f.path)}${f.ok ? '' : ` (${esc(f.error)})`}</option>`).join('');
    const ok = s.folders.filter((f) => f.ok);
    if (ok.some((f) => f.path === chosen)) select.value = chosen; else if (ok.length) select.value = ok[0].path;
    $('.backup-folder').hidden = !s.folders.length;
    select.disabled = job.running;
    $('#admin-backup-btn').disabled = job.running || !ok.length;

    let kind, label, detail;
    if (job.running) {
      [kind, label] = ['pending', 'Backing Up…'];
      detail = `into <code>${esc(job.folder)}</code>: ${job.total ? `${job.done.toLocaleString()} of ${job.total.toLocaleString()} files` : 'the database'}`;
    } else if (!last) [kind, label, detail] = ['none', 'No Backup Yet', ''];
    else if (c.ok) [kind, label, detail] = ['ok', 'Backup Current', 'nothing has changed since the last backup'];
    else {
      const files = (n, what) => n && `${n.toLocaleString()} file${n === 1 ? '' : 's'} ${what}`;
      [kind, label] = ['bad', 'Backup Not Current'];
      detail = `changed since the last backup: ${[c.database && 'the database', files(c.added, 'new'), files(c.changed, 'changed'),
        files(c.removed, 'removed')].filter(Boolean).join(', ')}`;
    }
    const parts = [`<p><span class="indicator ${kind}">${label}</span>${detail ? ` <span class="muted">${detail}</span>` : ''}</p>`];
    if (last && !job.running && !c.ok) parts.push(this._backupChanges(c));
    if (last) {
      parts.push(`<p>Last backup: <b>${esc(fmtWhen(last.created_at))}</b>, into <code>${esc(last.folder)}</code>
        (${last.database.datasets} dataset${last.database.datasets === 1 ? '' : 's'}, ${last.n_files.toLocaleString()} files, ${fmtBytes(last.bytes)}).</p>`);
    }
    if (!s.folders.length) {
      const pending = s.pending.length ? ` <code>${s.pending.map(esc).join('</code>, <code>')}</code> ${s.pending.length === 1 ? 'is' : 'are'} saved there: in effect once the server restarts (below).` : '';
      parts.push(msgBox('info', `No folder to back up into: add one above, under <i>May also write</i> (in Docker, also mounted writable in
        <code>docker-compose.yml</code>), save, then restart the server.${pending}`).outerHTML);
    } else if (!ok.length) {
      parts.push(msgBox('error', 'None of the folders it may write can be written now: see under <i>May also write</i>, above, for what it takes.').outerHTML);
    }
    if (!job.running && job.error && !this._watchingBackup) parts.push(msgBox('error', `The last backup failed: ${esc(job.error)}`).outerHTML);
    $('#admin-backup-status').innerHTML = parts.join('');

    if (this._watchingBackup && !job.running) {
      this._watchingBackup = false;
      setStatus(out, job.error ? `Failed: ${job.error}` : `✓ Backed up as ${job.name}`, job.error ? 'error' : '');
    }
    if (job.running) this._backupTimer = setTimeout(() => this.loadBackups(), 1000);

    const rows = s.folders.flatMap((f) => f.backups.map((b) => ({ ...b, folder: f.path }))).sort((a, b) => b.name.localeCompare(a.name));
    const many = s.folders.length > 1;
    $('#admin-backup-list').innerHTML = !rows.length ? '' : `<table class="odor-table backups"><thead><tr><th>Backup</th><th>Made</th>
      <th>Datasets</th><th>Files</th><th>Size</th><th title="what it does not share with the backup before it">New in it</th>${many ? '<th>Folder</th>' : ''}</tr></thead>
      <tbody>${rows.map((b) => `<tr${b === rows.find((r) => r.complete) ? ' class="hl"' : ''}><td><code>${esc(b.name)}</code></td>${b.complete
        ? `<td>${esc(fmtWhen(b.created_at))}</td><td>${b.database.datasets}</td><td>${b.n_files.toLocaleString()}</td><td>${fmtBytes(b.bytes)}</td>
          <td>${fmtBytes(b.copied_bytes)}</td>`
        : `<td colspan="5" class="muted">${job.running && job.folder === b.folder ? 'being made' : 'unfinished (interrupted): removed by the next backup into this folder'}</td>`}
        ${many ? `<td><code>${esc(b.folder)}</code></td>` : ''}</tr>`).join('')}</tbody></table>`;
  }

  async backup() {
    const out = $('#admin-backup-msg');
    setStatus(out, '');
    let s;
    try { s = await api('/api/admin/backups', { method: 'POST', json: { folder: $('#admin-backup-folder').value } }); } catch (e) {
      setStatus(out, `Not started: ${e.message}`, 'error');
      return;
    }
    this._watchingBackup = true;
    this._showBackups(s);
  }

  async loadPanels() {
    $('#admin-panel-result').replaceChildren();
    setStatus($('#admin-panel-msg'), '');
    try { this._showPanels(await api('/api/admin/panels')); } catch (e) {
      $('#admin-panel-renames').replaceChildren(msgBox('error', `Could not read the panels: ${esc(e.message)}`));
    }
  }

  // a row of a rename: the panel's name in the data, the name to show
  _renameRow(from, to) {
    const row = document.createElement('div');
    row.className = 'rename-row';
    row.innerHTML = `<input class="from" list="dl-data-panels" spellcheck="false" autocomplete="off" placeholder="as in the data, e.g. glomeruli_diagnostics"
        aria-label="Panel, as named in the data" value="${esc(from)}"><span class="arrow" aria-hidden="true">→</span>
      <input class="to" spellcheck="false" autocomplete="off" placeholder="shown as, e.g. diagnostics" aria-label="Shown as" value="${esc(to)}">
      <button type="button" class="btn small" data-remove>Remove</button>`;
    $('#admin-panel-renames').appendChild(row);
  }

  // the renames saved (as from /api/admin/panels), a row each (one empty row if none), and
  // the panels of the datasets, with how many datasets have each and how each is shown
  _showPanels(s) {
    $('#admin-panel-renames').replaceChildren();
    for (const r of s.renames) this._renameRow(r.from, r.to);
    if (!s.renames.length) this._renameRow('', '');
    $('#dl-data-panels').innerHTML = s.panels.map((p) => `<option value="${esc(p.name)}">`).join('');
    $('#admin-panel-list').innerHTML = s.panels.length ? `<table class="odor-table"><thead><tr><th>Panel, as in the data</th><th>Datasets</th><th>Shown as</th></tr></thead>
      <tbody>${s.panels.map((p) => `<tr><td><code>${esc(p.name)}</code></td><td class="num">${p.datasets}</td>
        <td>${p.shown !== p.name ? `<code>${esc(p.shown)}</code>` : '<span class="muted">as it is</span>'}</td></tr>`).join('')}</tbody></table>`
      : '<p class="muted">No datasets yet.</p>';
  }

  async savePanels() {
    const renames = $$('#admin-panel-renames .rename-row').map((r) => ({ from: $('.from', r).value, to: $('.to', r).value }));
    const out = $('#admin-panel-msg'), result = $('#admin-panel-result');
    result.replaceChildren();
    let s;
    try { s = await api('/api/admin/panels', { method: 'POST', json: { renames } }); } catch (e) { setStatus(out, `Not saved: ${e.message}`, 'error'); return; }
    if (!s.ok) {
      setStatus(out, '');
      result.replaceChildren(msgBox('error', `Not saved:${listHtml(s.errors)}`));
      return;
    }
    this._showPanels(s);
    setStatus(out, `✓ Saved: ${s.renames.length ? `${s.renames.length} panel${s.renames.length === 1 ? '' : 's'} shown renamed` : 'no panel renamed'}`);
    // (everything shown with panels, read again)
    browse.invalidate();
    browse.odorCache.clear();
    comparePage.invalidate();
    headspacePage.invalidate();
  }

  async loadChemutils(fresh = false) {
    clearTimeout(this._chemutilsTimer);
    let s;
    try { s = await api('/api/admin/chemutils'); } catch (e) {
      $('#admin-chemutils-table').replaceChildren(msgBox('error', `Could not read what was looked up: ${esc(e.message)}`));
      return;
    }
    this._showChemutils(s, fresh);
  }

  // what was looked up through chemutils (as from /api/admin/chemutils), those looked up with
  // an older one than changed how it looks them up ticked (but as they were ticked, unless
  // `fresh` or once a re-lookup is done); checked again every second while one is under way
  _showChemutils(s, fresh = false) {
    const { installed, job } = s, short = (c) => c.slice(0, 7);
    $('#admin-chemutils-installed').innerHTML = !installed ? '<span class="indicator bad">chemutils is not installed</span>'
      : `Installed: chemutils ${installed.commit ? `<a href="${esc(installed.url)}" target="_blank" rel="noopener"><code>${short(installed.commit)}</code></a>`
        : `${esc(installed.version)} <span class="muted">(not from git, so taken to be the newest)</span>`}.`;
    const ticked = new Set($$('#admin-chemutils-table input:checked').map((x) => x.value));
    const first = fresh || !$('#admin-chemutils-table table') || (this._job?.running && !job.running);
    $('#admin-chemutils-table').innerHTML = `<table class="odor-table"><thead><tr><th></th><th>Property</th><th>Looked up</th><th>Found</th>
      <th>Looked up with an older chemutils</th></tr></thead><tbody>${s.properties.map((p) => {
        const change = p.change ? ` <span class="muted">(before <a href="${esc(p.change.url)}" target="_blank" rel="noopener"><code>${short(p.change.commit)}</code></a>:
          ${esc(p.change.how)})</span>` : '';
        const on = first ? p.outdated > 0 : ticked.has(p.prop);
        return `<tr><td><input type="checkbox" value="${p.prop}" aria-label="Look up ${esc(p.label)} again"${on ? ' checked' : ''}${p.looked_up ? '' : ' disabled'}></td>
          <td>${esc(p.label)}</td><td class="num">${p.looked_up.toLocaleString()}</td><td class="num">${p.found.toLocaleString()}</td>
          <td>${p.outdated ? `<b>${p.outdated.toLocaleString()}</b>${change}` : '<span class="muted">none</span>'}</td></tr>`;
      }).join('')}</tbody></table>`;
    this._job = job;
    this._syncRelookup();
    // how far it got, of what it looks up (unknown while waiting for lookups under way)
    const bar = $('#admin-chemutils-progress');
    bar.hidden = !job.running;
    if (job.running && job.total) { bar.max = job.total; bar.value = job.done; } else bar.removeAttribute('value');
    const out = $('#admin-chemutils-msg');
    if (job.running) {
      setStatus(out, job.total == null ? 'Waiting for lookups under way…'
        : `Looking up ${job.props.map((p) => s.properties.find((x) => x.prop === p)?.label.toLowerCase() || p).join(', ')} again: ${job.done.toLocaleString()} of ${job.total.toLocaleString()}…`);
      this._chemutilsTimer = setTimeout(() => this.loadChemutils(), 1000);
    } else if (job.finished_at) {
      setStatus(out, job.error && !job.failed ? `Stopped: ${job.error}`
        : `Looked up again ${fmtWhen(job.finished_at)}: ${(job.done - job.failed).toLocaleString()} of ${(job.total ?? 0).toLocaleString()}`
          + (job.failed ? `; ${job.failed.toLocaleString()} could not be (kept as they were), e.g.: ${job.error}` : ''), job.failed || job.error ? 'error' : '');
    }
  }

  _syncRelookup() {
    $('#admin-chemutils-btn').disabled = !!this._job?.running || !$$('#admin-chemutils-table input:checked').length;
  }

  async relookup() {
    const props = $$('#admin-chemutils-table input:checked').map((x) => x.value);
    const out = $('#admin-chemutils-msg');
    let s;
    try { s = await api('/api/admin/chemutils/relookup', { method: 'POST', json: { props } }); } catch (e) {
      setStatus(out, `Not started: ${e.message}`, 'error');
      return;
    }
    this._showChemutils(s);
  }

  // the folders and restart state again (after a reference dataset added a folder, say),
  // leaving messages shown
  async _reloadState() {
    try { this._show(await api('/api/admin')); } catch { /* shown when the tab is opened again */ }
  }

  async loadRefs() {
    try { this.refs = (await referenceList()).datasets; } catch (e) {
      $('#admin-refs-list').replaceChildren(msgBox('error', `Could not load the reference data: ${esc(e.message)}`));
      return;
    }
    setAdminBadge(this.refs);
    for (const i of this.imports) i.showImports();
    const broken = this.refs.filter((r) => r.state === 'error');
    $('#admin-refs-status').replaceChildren(...(broken.length ? [msgBox('error',
      `<b>${broken.length} reference dataset${broken.length === 1 ? '' : 's'} cannot be read</b>, and ${broken.length === 1 ? 'is' : 'are'} listed by name alone in the Reference data tab: ${broken.map((r) => esc(r.title)).join(', ')} (why: below).`)] : []));
    // those added here (the built-in examples are only in the Reference data tab), and any that cannot be read
    $('#dl-ref-groups').innerHTML = [...new Set([ECFP_GROUP, ...this.refs.map((r) => r.group).filter(Boolean)])]
      .sort((a, b) => a.localeCompare(b)).map((g) => `<option value="${esc(g)}">`).join('');
    const listed = this.refs.filter((r) => r.origin === 'admin' || r.state === 'error');
    if (!listed.length) { $('#admin-refs-list').innerHTML = '<p class="muted">None added yet.</p>'; return; }
    // (a LOTUS bundle's settings, or a file's fields; a MetaCyc bundle's view is added again)
    const editable = (r) => !!r.lotus || !REF_BUNDLE_RE.test(r.path);
    const stateHtml = (r) => {
      if (r.state === 'error') return `<span class="bad">Cannot be read: ${esc(r.error)}</span>`;
      if (r.state === 'pending') return '<span class="warn">Read once the server restarts (below)</span>';
      const [nr, nc] = r.shape;
      return `${nr.toLocaleString()} × ${nc.toLocaleString()}, ${esc(r.kind)}${r.imported_at ? `, read ${esc(fmtWhen(r.imported_at))}` : ''}`
        + (r.warning ? `<br><span class="warn">⚠ ${esc(r.warning)}</span>${r.chemicals?.axis && r.chemicals.identified < r.chemicals.n
          ? ` <a href="#reference/${esc(r.id)}">(which)</a>` : ''}` : '')
        + (r.stereo ? `<br><span class="warn">⚠ ${esc(r.stereo)}</span> <a href="#reference/${esc(r.id)}">(which)</a>` : '');
    };
    $('#admin-refs-list').innerHTML = `<table class="odor-table"><thead><tr><th>Title</th><th>Group</th><th>File</th><th>State</th><th></th></tr></thead><tbody>
      ${listed.map((r) => `<tr><td><a href="#reference/${esc(r.id)}">${esc(r.title)}</a></td>
        <td>${r.origin === 'admin' ? `<input class="ref-group-input" list="dl-ref-groups" spellcheck="false" autocomplete="off" data-ref-group="${esc(r.id)}"
          value="${esc(r.group || '')}" placeholder="none" aria-label="Group of ${esc(r.title)}">` : esc(r.group || '')}</td>
        <td><code>${esc(r.path)}</code>${r.origin === 'builtin' ? ' <span class="muted">(built in)</span>' : ''}</td><td>${stateHtml(r)}</td>
        <td>${r.origin === 'admin' ? `${editable(r) ? `<button type="button" class="btn small" data-edit-ref="${esc(r.id)}">Change settings…</button> ` : ''}<button type="button" class="btn small" data-delete-ref="${esc(r.id)}">Delete…</button>`
          : '<span class="muted small" title="Remove it from reference_data/manifest.json on the server">built in</span>'}</td></tr>`).join('')}</tbody></table>
      ${listed.filter((r) => r.origin === 'admin').length > 1 ? `<div class="actions"><button type="button" class="btn small" data-delete-all-refs>Delete all…</button></div>` : ''}`;
  }

  _refBody() {
    const v = (id) => $(id).value.trim(), f = this.refFields, chosen = f && f.layout !== 'matrix';
    if (f?.layout === 'lotus') { // (labels left empty: as suggested for its settings, see _lotusSuggest)
      return {
        path: v('#ref-path'), title: v('#ref-title'), group: v('#ref-group'), description: v('#ref-description'), source: v('#ref-source') || this._ltSource || '',
        chemical_axis: $('#ref-axis').value, kind: $('#ref-kind').value, fields: f,
        value_label: v('#ref-value-label') || this._ltValueLabel || '', row_label: v('#ref-row-label') || 'chemical',
        col_label: v('#ref-col-label') || f.level || '',
      };
    }
    if (f?.layout === 'metacyc') {
      const lca = f.view === 'lca';
      return {
        path: v('#ref-path'), title: v('#ref-title'), group: v('#ref-group'), description: v('#ref-description'), source: v('#ref-source'),
        chemical_axis: $('#ref-axis').value, kind: $('#ref-kind').value, fields: f,
        value_label: v('#ref-value-label') || (lca ? 'steps to their lowest common ancestor' : 'in the pathway'),
        row_label: v('#ref-row-label') || 'chemical', col_label: v('#ref-col-label') || (lca ? 'chemical' : 'pathway'),
      };
    }
    return {
      path: v('#ref-path'), title: v('#ref-title'), group: v('#ref-group'), description: v('#ref-description'), source: v('#ref-source'),
      chemical_axis: $('#ref-axis').value, kind: $('#ref-kind').value, fields: f,
      // by default, the fields chosen
      value_label: v('#ref-value-label') || (chosen && f.layout === 'list' ? (f.value || 'presence') : ''),
      row_label: v('#ref-row-label') || (chosen ? f.rows?.label || '' : ''),
      col_label: v('#ref-col-label') || (chosen ? f.cols?.label || '' : ''),
    };
  }

  // Which of the file's fields make its matrix (as checked: c.fields, see
  // /api/admin/references/check): a table laid out as it is, or one value per line (a
  // list), made into a matrix by the fields chosen for its rows, columns and values; a
  // DataArray's coordinates labelling and describing its rows and columns. The rest are
  // ignored. Drawn again only for another file; each choice checks it again.
  _renderFields(c) {
    const box = $('#ref-fields'), f = c?.fields;
    if (!f) { box.replaceChildren(); this._fieldsKey = ''; return; }
    this.refFields = f.used;
    const key = JSON.stringify([c.path, f.kind, f.fields.map((x) => [x.name, x.dim])]);
    if (key === this._fieldsKey) return;
    this._fieldsKey = key;
    if (f.kind === 'metacyc') { this._renderMetacyc(box, f); return; }
    if (f.kind === 'lotus') { this._renderLotus(box, f); return; }
    const u = f.used, dims = f.dims || [];
    const named = (x) => `${esc(x.name)} <span class="muted">(${x.distinct.toLocaleString()}${x.numeric ? `, ${Math.round(x.numeric * 100)}% numbers` : ''})</span>`;
    const tip = (x) => esc(x.samples.length ? `e.g. ${x.samples.join(' · ')}` : 'empty');
    const axis = (which, title, of) => {
      const spec = u[which] || {}, keep = new Set(spec.keep || []);
      return `<div class="ref-role" data-axis="${which}"><b>${title}</b> labelled by
        <select data-label aria-label="${title} labelled by"><option value="">${f.kind === 'dataarray' ? 'their numbers' : '—'}</option>
          ${of.map((x) => `<option value="${esc(x.name)}"${spec.label === x.name ? ' selected' : ''}>${esc(x.name)}</option>`).join('')}</select>
        ${of.length ? `<span class="muted">and</span> ${of.map((x) => `<label class="chip" title="${tip(x)}"><input type="checkbox" data-keep value="${esc(x.name)}"${keep.has(x.name) ? ' checked' : ''}${x.name === spec.label ? ' disabled' : ''}> ${named(x)}</label>`).join('')}` : ''}</div>`;
    };
    const parts = ['<h4>Its fields</h4>'];
    if (f.recognized === 'vcf') {
      parts.push(`<p class="small">VCF's CSV (as the vcf repo makes it): its fields suggested for it, each chemical's lines a row, each product as one
        paper gives it a column, its values the midpoints of ranges (<code>mid_ppm</code>, if it has them; ppm), and its chemicals that are one odor summed.</p>`);
      if (!this.editing && !$('#ref-value-label').value.trim()) $('#ref-value-label').value = 'ppm';
    }
    if (f.kind === 'table') {
      parts.push(`<div class="ref-role"><b>Layout</b>
        <label class="chip"><input type="radio" name="ref-layout" value="matrix"${u.layout !== 'list' ? ' checked' : ''}> a matrix, as laid out (labels in its first column)</label>
        <label class="chip"><input type="radio" name="ref-layout" value="list"${u.layout === 'list' ? ' checked' : ''}> one value per line, made into a matrix</label></div>`);
    }
    const list = `<div class="ref-list"${f.kind === 'table' && u.layout !== 'list' ? ' hidden' : ''}>
      ${axis('rows', 'Rows', f.kind === 'dataarray' ? f.fields.filter((x) => x.dim === dims[0]) : f.fields)}
      ${axis('cols', 'Columns', f.kind === 'dataarray' ? f.fields.filter((x) => x.dim === dims[1]) : f.fields)}
      ${f.kind === 'table' ? `<div class="ref-role"><b>Values</b> <select data-value aria-label="Values">
          <option value="">presence: 1 where a line lists the row and column, else 0</option>
          ${f.fields.map((x) => `<option value="${esc(x.name)}"${u.value === x.name ? ' selected' : ''}${x.id || !x.numeric ? ' disabled' : ''}>${esc(x.name)}
            (${x.id ? `identifies chemicals: not values` : `${Math.round(x.numeric * 100)}% numbers; several lines' the mean`})</option>`).join('')}</select>
        <select data-empty aria-label="Cells no line lists"><option value="missing">cells no line lists: missing</option>
          <option value="zero"${u.empty === 'zero' ? ' selected' : ''}>cells no line lists: 0</option></select></div>` : ''}
      <p class="muted small">${f.kind === 'dataarray' ? `Its dimensions: rows <code>${esc(dims[0])}</code>, columns <code>${esc(dims[1])}</code>. `
        : 'Every combination of the fields chosen for a row (or a column) is one. '}Each is labelled by the first field chosen;
        those labelled alike are told apart by the others (all shown on hover), and fields named as identifiers (<code>cid</code>,
        <code>inchi</code>, <code>name</code>, …) identify chemicals. Fields not chosen are ignored.</p></div>`;
    parts.push(list);
    parts.push(`<div class="ref-role"><b>Its chemicals that are one odor</b> <select data-merge aria-label="Its chemicals that are one odor">
        <option value="mean">averaged</option><option value="sum">summed (amounts, e.g. of an odor's stereoisomers in a sample)</option>
        <option value="max">the highest (e.g. of presence)</option></select>
      <span class="muted small">in the Compare tab, cell by cell, of those not missing (e.g. one named two ways, or stereoisomers of an odor
        whose stereochemistry the Odors table leaves unspecified)</span></div>`);
    box.innerHTML = `<div class="ref-fields">${parts.join('')}</div>`;
    const values = $('[data-value]', box);
    if (values) values.value = u.value || '';
    $('[data-merge]', box).value = u.merge || 'mean';
  }

  // A MetaCyc bundle (metacyc.py): which of its views, and its options; its title suggested
  _renderMetacyc(box, f) {
    const u = f.used, a = f.about || {}, n = a.counts || {}, v = a.version ? ` ${a.version}` : '';
    box.innerHTML = `<div class="ref-fields"><h4>MetaCyc${esc(v)}</h4>
      <p class="muted small">A bundle of MetaCyc's SmartTables (app/metacyc_build.py) of ${(n.compounds || 0).toLocaleString()} compounds,
        ${(n.pathways || 0).toLocaleString()} pathways, ${(n.reactions || 0).toLocaleString()} reactions and ${(n.species || 0).toLocaleString()} species,
        built ${esc(fmtWhen(a.built_at))}. It is shown over the odor table's chemicals that are in it (made again whenever the odor table changes),
        each looked into below its matrix (pathways drawn, with their organisms). Add it once for each view.</p>
      <div class="ref-role"><b>Shown as</b>
        <label class="chip"><input type="radio" name="ref-mc-view" value="pathways"${u.view !== 'lca' ? ' checked' : ''}> chemicals by the pathways they are in</label>
        <label class="chip"><input type="radio" name="ref-mc-view" value="lca"${u.view === 'lca' ? ' checked' : ''}> their pathway LCA distance (odor × odor)</label></div>
      <div class="ref-role"><b>Through classes</b> <select data-mc="classes" aria-label="Through classes">
        <option value="fallback">a chemical in none itself: as the classes it is of (e.g. an alcohol)</option>
        <option value="always">always as the classes it is of, too</option><option value="never">never</option></select></div>
      <div class="ref-role mc-lca-opts"${u.view === 'lca' ? '' : ' hidden'}><b>Network</b> <select data-mc="via" aria-label="Network">
          <option value="reactions">compounds and reactions (as computed for the thesis, ch. 2)</option>
          <option value="pathways">compounds and pathways (as the thesis's Methods describe)</option></select>
        <label>without compounds in more than <input type="number" data-mc="max_pathways" min="1" step="1" placeholder="any number of" class="mc-max"> pathways</label></div></div>`;
    $('[data-mc=classes]', box).value = u.classes || 'fallback';
    if (u.view === 'lca') { $('[data-mc=via]', box).value = u.via || 'reactions'; $('[data-mc=max_pathways]', box).value = u.max_pathways ?? ''; }
    this._mcVersion = a.version;
    this._mcVia = u.via || 'reactions';
    if (!$('#ref-title').value.trim()) $('#ref-title').value = this._metacycTitle(u.view, a.version);
    this._mcTitle = $('#ref-title').value;
  }

  // A LOTUS bundle (lotus.py): its view's settings, each value of each said (as the server
  // says them, `choices`), the defaults marked; its title suggested once checked
  _renderLotus(box, f) {
    const u = f.used, a = f.about || {}, n = a.counts || {}, r = a.release || {}, ch = f.choices;
    this._ltChoices = ch;
    const opts = (key) => ch[key].map((o) => `<option value="${esc(o.value)}"${u[key] === o.value ? ' selected' : ''}>${esc(o.label)}${o.default ? ' (default)' : ''}</option>`).join('');
    const num = (x) => (x || 0).toLocaleString();
    box.innerHTML = `<div class="ref-fields"><h4>LOTUS${r.pairs ? ` ${esc(r.pairs)}` : ''}</h4>
      <p class="muted small">A bundle of LOTUS (app/lotus_build.py) of ${num(n.records)} structure–organism–paper records (${num(n.structures)} structures,
        ${num(n.organisms)} organisms, ${num(n.papers)} papers): its frozen export of Wikidata${r.pairs ? ` of ${esc(r.pairs)}` : ''}${r.metadata ? `, with its metadata of ${esc(r.metadata)}` : ''}${r.lts ? `,
        and LOTUS IDs from its release of ${esc(r.lts)}` : ''}; built ${esc(fmtWhen(a.built_at))}. It is shown over the odor table's chemicals that are in it
        (made again whenever the odor table changes), then its other chemicals as chosen below, a cell clicked for the papers behind it. These settings are shown with its matrix, and can be
        changed once it is added (<i>Change settings…</i>, in the list above).</p>
      <div class="ref-role"><b>Columns</b> <select data-lt="level" aria-label="Columns">${opts('level')}</select></div>
      <div class="ref-role"><b>Cells</b> <select data-lt="value" aria-label="Cells">${opts('value')}</select></div>
      <div class="ref-role"><b>Stereochemistry</b> ${ch.stereo.map((o) => `<label class="chip"><input type="radio" name="ref-lt-stereo" value="${esc(o.value)}"${u.stereo === o.value ? ' checked' : ''}> ${esc(o.label)}${o.default ? ' (default)' : ''}</label>`).join('')}
        <p class="muted small lt-stereo-detail"></p></div>
      <div class="ref-role"><b>Taxonomy</b> <select data-lt="taxonomy" aria-label="Taxonomy first">${opts('taxonomy')}</select>
        <span class="muted small">first: its lineage of each organism, the others after it in turn where it has none (or none at the level)</span></div>
      <div class="ref-role"><b>Other chemicals</b> <select data-lt="others" aria-label="Other chemicals">${opts('others')}</select>
        <span class="muted small">after the odor table's (a box above the matrix shows only those)</span></div></div>`;
    this._ltSource = `LOTUS (lotus.naturalproducts.net; Rutz et al., eLife 2022)${r.pairs ? `, its frozen Wikidata export of ${r.pairs}` : ''}`;
    this._syncLotus(box);
  }

  // of organisms, how many is presence: not offered; the stereochemistry chosen said in full
  _syncLotus(box) {
    const val = $('[data-lt=value]', box), organism = $('[data-lt=level]', box).value === 'organism';
    $('option[value=organisms]', val).disabled = organism;
    if (organism && val.value === 'organisms') { val.value = 'papers'; this._ltAuto = true; }
    else if (!organism && this._ltAuto) { if (val.value === 'papers') val.value = 'organisms'; this._ltAuto = false; }
    const st = $('input[name=ref-lt-stereo]:checked', box)?.value;
    $('.lt-stereo-detail', box).textContent = this._ltChoices.stereo.find((o) => o.value === st)?.detail || '';
  }

  // as checked: the title (unless typed over) and value label suggested for its settings
  _lotusSuggest(lt) {
    if (!$('#ref-title').value.trim() || $('#ref-title').value === this._ltTitle) $('#ref-title').value = lt.title;
    this._ltTitle = lt.title;
    this._ltValueLabel = lt.value_label;
  }

  _metacycTitle(view, version) {
    const v = version ? ` ${version}` : '';
    return view === 'lca' ? `MetaCyc${v}: pathway LCA distance between odors` : `MetaCyc${v}: compounds by the pathways they are in`;
  }

  // the choices of fields as the controls say
  _readFields() {
    const box = $('#ref-fields'), layout = $('input[name=ref-layout]:checked', box)?.value;
    if ($('[data-lt=level]', box)) {
      this._syncLotus(box);
      return { layout: 'lotus', level: $('[data-lt=level]', box).value, value: $('[data-lt=value]', box).value,
        stereo: $('input[name=ref-lt-stereo]:checked', box)?.value, taxonomy: $('[data-lt=taxonomy]', box).value,
        others: $('[data-lt=others]', box).value };
    }
    if ($('input[name=ref-mc-view]', box)) {
      const view = $('input[name=ref-mc-view]:checked', box).value, lca = view === 'lca';
      $('.mc-lca-opts', box).hidden = !lca;
      // the title suggested follows the view, unless typed over
      if ($('#ref-title').value === this._mcTitle) $('#ref-title').value = this._mcTitle = this._metacycTitle(view, this._mcVersion);
      // (through pathways, by default without those in more than 240, as the thesis's Methods say)
      const via = $('[data-mc=via]', box).value, maxIn = $('[data-mc=max_pathways]', box);
      if (via !== this._mcVia) { maxIn.value = via === 'pathways' ? 240 : ''; this._mcVia = via; }
      const max = parseInt(maxIn.value, 10);
      return { layout: 'metacyc', view, classes: $('[data-mc=classes]', box).value,
        ...(lca ? { via: $('[data-mc=via]', box).value, max_pathways: max > 0 ? max : null } : {}) };
    }
    if ($('.ref-list', box)) $('.ref-list', box).hidden = layout === 'matrix';
    const axis = (which) => {
      const el = $(`[data-axis=${which}]`, box), label = $('[data-label]', el).value || null;
      $$('input[data-keep]', el).forEach((i) => { i.disabled = i.value === label; }); // (the label's own: it is already)
      return { label, keep: $$('input[data-keep]:checked', el).map((i) => i.value).filter((k) => k !== label) };
    };
    const out = { rows: axis('rows'), cols: axis('cols') };
    if (layout) Object.assign(out, { layout, value: $('[data-value]', box)?.value || null, empty: $('[data-empty]', box)?.value || 'missing' });
    const merge = $('[data-merge]', box)?.value;
    if (merge) out.merge = merge;
    return out;
  }

  // the file, checked on the server: read now if it may be, else what adding it would take
  async checkRef() {
    const seq = ++this._refSeq, body = this._refBody();
    if (!body.path || localServerDirProblem(body.path, { tensor: true })) return;
    this._refChecking = body.path;
    showRefCheck({ ok: true, checking: true });
    let c;
    try { c = await api('/api/admin/references/check', { method: 'POST', json: body }); } catch (e) { c = { ok: false, error: e.message }; }
    if (seq === this._refSeq && $('#ref-path').value.trim() === body.path) {
      this.refCheck = c;
      showRefCheck(c, this.refSyncNote);
      this._renderFields(c);
      if (c.preview?.lotus) this._lotusSuggest(c.preview.lotus);
      this._editNotes(c);
    }
  }

  // of a reference dataset being changed, as checked (`c`): what its fields chosen change,
  // under its check (its value field: and its colorbar label, if typed, which does not follow)
  _editNotes(c) {
    const was = this.editing && this.editingFields, now = c?.ok && c.preview && c.fields?.used;
    if (!was || !now) return;
    const values = (f) => (f.layout === 'list' ? (f.value ? `<code>${esc(f.value)}</code>` : 'presence') : null);
    const merged = (f) => esc(HS_VCF_MERGED[f.merge || 'mean'] || f.merge);
    const notes = [];
    if (values(was) !== values(now) && values(now)) {
      const label = $('#ref-value-label').value.trim();
      notes.push(`Its values were ${values(was) || 'its matrix as laid out'}, and are to be ${values(now)}${label
        ? `, still labelled “${esc(label)}” (<i>Values are</i>, above): change that if it no longer fits` : ''}.`);
    }
    if ((was.merge || 'mean') !== (now.merge || 'mean')) {
      notes.push(`Its chemicals that are one odor were ${merged(was)}, and are to be ${merged(now)} (in the Compare tab and the Headspace calculator).`);
    }
    if (notes.length) $('#ref-check').appendChild(msgBox('warn', `${notes.join(' ')} <i>Save changes</i> reads its file again by them.`));
  }

  async addRef() {
    const out = $('#ref-result');
    let res;
    try { res = await api('/api/admin/references', { method: 'POST', json: this._refBody() }); } catch (e) {
      out.replaceChildren(msgBox('error', `Not added: ${esc(e.message)}`));
      return;
    }
    if (!res.ok) {
      if (res.check) showRefCheck(res.check);
      out.replaceChildren(msgBox('error', `Not added:${listHtml(res.errors)}`));
      return;
    }
    const title = esc(this._refBody().title);
    if (res.restart) {
      const added = res.grant ? ` Its file was added to the folders it may read (above), to read only.` : '';
      out.replaceChildren(msgBox('warn', `<b>Added “${title}”. The server reads it once it restarts.</b>${added}<ol class="steps">${res.steps.map((s) => `<li>${s}</li>`).join('')}</ol>`
        + 'After the restart, it is listed above as read, or with why it cannot be.'));
    } else if (res.state === 'ok') {
      out.replaceChildren(msgBox('ok', `Added “${title}”: it is in the Reference data tab.`));
    } else {
      out.replaceChildren(msgBox('error', `Added “${title}”, but it cannot be read: ${esc(res.error)}`));
    }
    this._resetRefForm();
    reference.invalidate();
    this._reloadState();
    this.loadRefs();
  }

  // the form above emptied, to add another (no longer changing one)
  _resetRefForm() {
    for (const id of ['#ref-path', '#ref-title', '#ref-group', '#ref-description', '#ref-source', '#ref-value-label', '#ref-row-label', '#ref-col-label']) $(id).value = '';
    for (const id of ['#ref-axis', '#ref-kind']) $(id).value = 'detect';
    showRefCheck(null);
    this._renderFields(null);
    this.refFields = null;
    this.editing = this.editingFields = null;
    this._ltTitle = this._ltValueLabel = this._ltSource = null;
    $('#ref-path').readOnly = false;
    $('#ref-add').textContent = 'Add';
    $('#ref-cancel').hidden = true;
    $('#ref-form-head').textContent = 'Add one';
  }

  // an added reference dataset's settings (a LOTUS bundle's, or the fields of a file's: e.g.
  // its value field), in the form to change (Save changes) or not (Cancel); labels as
  // suggested for its settings left empty, to follow them (`_refBody`)
  // the group of an added reference dataset changed in its row of the table (`input`)
  async setRefGroup(id, input) {
    const out = $('#admin-refs-status');
    input.disabled = true;
    try {
      const res = await api(`/api/admin/references/${encodeURIComponent(id)}`, { method: 'PATCH', json: { group: input.value } });
      if (!res.ok) throw new Error(res.errors.join('; '));
    } catch (e) {
      out.replaceChildren(msgBox('error', `Could not change its group: ${esc(e.message)}`));
      input.disabled = false;
      return;
    }
    reference.invalidate();
    this.loadRefs();
  }

  editRef(id) {
    const r = this.refs.find((x) => x.id === id), lt = r?.lotus;
    if (!r) return;
    this._resetRefForm();
    this.editing = id;
    const f = lt ? null : r.fields || null, chosen = !!f && f.layout !== 'matrix';
    const follows = lt ? { value: lt.value_label, row: 'chemical', col: lt.level }
      : { value: chosen && f.layout === 'list' ? f.value || 'presence' : '', row: chosen ? f.rows?.label || '' : '', col: chosen ? f.cols?.label || '' : '' };
    $('#ref-path').value = r.path;
    $('#ref-path').readOnly = true;
    $('#ref-title').value = r.title || '';
    this._ltTitle = lt && r.title === lt.title ? r.title : null;
    $('#ref-group').value = r.group || '';
    $('#ref-description').value = r.description || '';
    $('#ref-source').value = r.source || '';
    $('#ref-value-label').value = r.value_label && r.value_label !== follows.value ? r.value_label : '';
    $('#ref-row-label').value = r.row_label && r.row_label !== follows.row ? r.row_label : '';
    $('#ref-col-label').value = r.col_label && r.col_label !== follows.col ? r.col_label : '';
    $('#ref-axis').value = r.chemical_axis || 'detect';
    $('#ref-kind').value = r.kind_setting || 'detect';
    this.refFields = lt ? { layout: 'lotus', level: lt.level, value: lt.value, stereo: lt.stereo, taxonomy: lt.taxonomy, others: lt.others } : f;
    this.editingFields = f; // (as saved: what changing them changes is said, `_editNotes`)
    $('#ref-add').textContent = 'Save changes';
    $('#ref-cancel').hidden = false;
    $('#ref-form-head').textContent = `Change “${r.title}”`;
    $('#ref-form-head').scrollIntoView({ block: 'start', behavior: 'smooth' });
    this.checkRef();
  }

  async saveRef() {
    const id = this.editing, out = $('#ref-result'), { path, ...body } = this._refBody();
    let res;
    try { res = await api(`/api/admin/references/${encodeURIComponent(id)}`, { method: 'PATCH', json: body }); } catch (e) {
      out.replaceChildren(msgBox('error', `Not changed: ${esc(e.message)}`));
      return;
    }
    if (!res.ok) {
      if (res.check) showRefCheck(res.check);
      out.replaceChildren(msgBox('error', `Not changed:${listHtml(res.errors)}`));
      return;
    }
    const title = esc(body.title);
    out.replaceChildren(res.state === 'ok' ? msgBox('ok', `Changed “${title}”: <a href="#reference/${esc(id)}">see it in the Reference data tab</a>.`)
      : msgBox(res.state === 'pending' ? 'warn' : 'error', `Changed “${title}”, but ${res.state === 'pending' ? 'it is read once the server restarts' : `it cannot be read: ${esc(res.error)}`}.`));
    this._resetRefForm();
    reference.invalidate();
    this.loadRefs();
  }

  async deleteRef(id) {
    const r = this.refs.find((x) => x.id === id), out = $('#ref-result');
    if (!r) return;
    // (of a bundle imported here: its files go with the last of its reference datasets)
    const by = this.imports.find((i) => i.importOf(id)), imp = by?.importOf(id), last = imp?.refs.length === 1, name = by?.state.name;
    $('#delete-confirm-q').textContent = `Delete the reference dataset “${r.title}”?`;
    $('#delete-confirm-detail').innerHTML = (last
      ? `It is the last of ${esc(name)} imported here: its bundle and the files uploaded for it, <code>${esc(imp.dir)}</code>, are moved to
         <code>${esc(by.state.deleted_dir)}</code> (delete them there to free the space).`
      : `Only the app's copy of it is deleted: its file, <code>${esc(r.path)}</code>, is left as it is${imp ? ` (for the other reference datasets of ${esc(name)} imported here)` : ''}.`)
      + (r.read_grant ? ' It was added to the folders the server may read for it; it is taken off them again, unless another reference dataset needs it.' : '');
    $('#delete-confirm-warn').replaceChildren();
    if (await askDialog($('#delete-confirm')) !== 'delete') return;
    let res;
    try { res = await api(`/api/admin/references/${encodeURIComponent(id)}`, { method: 'DELETE' }); } catch (e) {
      out.replaceChildren(msgBox('error', `Not deleted: ${esc(e.message)}`));
      this.loadRefs();
      return;
    }
    out.replaceChildren(msgBox('ok', `Deleted “${esc(r.title)}”; ${res.moved ? `the ${esc(name)} imported for it was moved to <code>${esc(res.moved)}</code>` : 'its file was left as it is'}.`
      + (res.revoked ? ` <code>${esc(res.revoked)}</code> was taken off the folders the server may read: it can read it until it restarts.` : '')));
    reference.invalidate();
    if (res.revoked) this._reloadState();
    this.loadRefs();
    by?.load();
  }

  // every reference dataset added here (as listed now) deleted, after one question, each as
  // `deleteRef` deletes one: its copy, never its file; a bundle imported here moved to
  // deleted/ with the last of its reference datasets
  async deleteAllRefs() {
    const refs = (this.refs || []).filter((r) => r.origin === 'admin'), out = $('#ref-result');
    if (!refs.length) return;
    const imported = this.imports.filter((by) => refs.some((r) => by.importOf(r.id)));
    $('#delete-confirm-q').textContent = `Delete all ${refs.length} reference datasets added here?`;
    $('#delete-confirm-detail').innerHTML = `${refs.map((r) => `“${esc(r.title)}”`).join(', ')}. Only the app's copies of them are deleted:
      their files are left as they are${imported.length ? `, but for the ${imported.map((by) => esc(by.state.name)).join(' and ')} imported here, whose
      bundles and the files uploaded for them are moved to ${imported.map((by) => `<code>${esc(by.state.deleted_dir)}</code>`).join(' and ')}
      (delete them there to free the space)` : ''}.${refs.some((r) => r.read_grant)
      ? ' Files added to the folders the server may read for them are taken off them again.' : ''}`;
    $('#delete-confirm-warn').replaceChildren(msgBox('warn', 'They are gone from the Reference data, Compare and Headspace calculator tabs until they are added again.'));
    if (await askDialog($('#delete-confirm')) !== 'delete') return;
    let res;
    try { res = await api('/api/admin/references', { method: 'DELETE', json: { ids: refs.map((r) => r.id) } }); } catch (e) {
      out.replaceChildren(msgBox('error', `Not deleted: ${esc(e.message)}`));
      this.loadRefs();
      return;
    }
    const title = (id) => refs.find((r) => r.id === id)?.title || id; // (listHtml escapes)
    const moved = res.deleted.filter((d) => d.moved), revoked = res.deleted.filter((d) => d.revoked);
    out.replaceChildren(msgBox(res.errors.length ? 'error' : 'ok', `Deleted ${hsPlural(res.deleted.length, 'reference dataset')}; their files were left as they are`
      + (moved.length ? `, but for those imported here, moved to ${moved.map((d) => `<code>${esc(d.moved)}</code>`).join(', ')}` : '') + '.'
      + (revoked.length ? ` Taken off the folders the server may read (it can read them until it restarts): ${revoked.map((d) => `<code>${esc(d.revoked)}</code>`).join(', ')}.` : '')
      + (res.errors.length ? ` Not deleted:${listHtml(res.errors.map((x) => `${title(x.id)}: ${x.error}`))}` : '')));
    if (res.deleted.some((d) => d.id === this.editing)) this._resetRefForm();
    reference.invalidate();
    if (revoked.length) this._reloadState();
    this.loadRefs();
    for (const by of imported) by.load();
  }

  // the folders of model data added, each with what it has (as the Models tab reads it); the baselines, and the models to
  // choose them from; the collections of models
  async loadModels() {
    const box = $('#admin-models-list');
    this.loadBaselines();
    this.loadCollections();
    try { this.modelListing = await api('/api/models'); } catch (e) {
      box.replaceChildren(msgBox('error', `Could not load the model data: ${esc(e.message)}`));
      return;
    }
    this.modelSources = this.modelListing.sources;
    this._pickBaselines();
    if (!this.modelSources.length) { box.innerHTML = '<p class="muted">None added yet.</p>'; return; }
    const what = (m) => {
      if (!m.ok) return `<span class="bad">Cannot be read: ${esc(m.error)}</span>`;
      const c = m.scan;
      return `${c.models.toLocaleString()} models of ${c.experiments} experiment${c.experiments === 1 ? '' : 's'}, ${c.runs.toLocaleString()} runs`
        + (c.unmatched ? `<br><span class="muted small">${c.unmatched.toLocaleString()} spike count file${c.unmatched === 1 ? '' : 's'} of no model</span>` : '')
        + (m.skip ? `<br><span class="muted small">${c.skipped.toLocaleString()} not models: <code>${esc(m.skip.replaceAll(',', ', '))}</code></span>` : '');
    };
    const lists = (m) => [['not shown', m.hidden], ['first', m.first], ['last', m.last]]
      .map(([k, v]) => `<span class="muted">${k}:</span> ${v ? `<code>${esc(v.replaceAll(',', ', '))}</code>` : '—'}`).join('<br>');
    box.innerHTML = `<table class="odor-table"><thead><tr><th>Folder on tensor</th><th>Has</th><th>Parameters</th><th></th></tr></thead><tbody>
      ${this.modelSources.map((m) => `<tr><td><a href="#models"><code>${esc(m.path)}</code></a><br><span class="muted small">added ${esc(fmtWhen(m.created_at))}</span></td>
        <td>${what(m)}</td><td class="small">${lists(m)}</td>
        <td><button type="button" class="btn small" data-edit-model="${m.id}">Change…</button>
          <button type="button" class="btn small" data-delete-model="${m.id}">Delete…</button></td></tr>`).join('')}</tbody></table>`;
  }

  // the models chosen as baselines (shown first in the Models tab), each with whether it is found
  async loadBaselines() {
    const box = $('#admin-baselines-list');
    let b;
    try { b = await api('/api/models/baselines'); } catch (e) {
      box.replaceChildren(msgBox('error', `Could not load the baselines: ${esc(e.message)}`));
      return;
    }
    this.baselineList = b.baselines;
    if (!b.baselines.length) { box.innerHTML = '<p class="muted small">None chosen yet.</p>'; return; }
    const copy = (x) => {
      if (!x.imported_at) return '<span class="warn">not imported</span> <span class="muted small">(read on tensor, not backed up)</span>';
      const when = `<span class="muted small">imported ${esc(fmtWhen(x.imported_at))}</span>`;
      if (!x.drift) return when;
      return x.drift.length ? `<span class="warn">tensor's differs:</span> <span class="small">${esc(x.drift.join('; '))}</span><br>${when}`
        : `as on tensor<br>${when}`;
    };
    box.innerHTML = `<table class="odor-table"><thead><tr><th>Experiment</th><th>Model</th><th>Shown</th><th>Its copy in olfdb</th><th></th></tr></thead><tbody>
      ${b.baselines.map((x) => `<tr><td><code>${esc(x.experiment.split('/').pop())}</code><br><span class="muted small">in
          <code>${esc(x.experiment.split('/').slice(0, -1).join('/'))}</code></span></td>
        <td><code>${esc(x.name ?? `row ${x.row + 1}`)}</code>${x.base != null ? ` <span class="muted small">base ${esc(x.base)}</span>` : ''}</td>
        <td>${x.ok ? `yes <span class="muted small">(chosen ${esc(fmtWhen(x.created_at))})</span>` : `<span class="bad">no: ${esc(x.error)}</span>`}</td>
        <td>${copy(x)}</td>
        <td><button type="button" class="btn small" data-reimport="${x.id}">${x.imported_at ? 'Import again…' : 'Import'}</button>
          <button type="button" class="btn small" data-unbase="${x.id}">Remove</button></td></tr>`).join('')}</tbody></table>`;
  }

  // the models to choose a baseline from, by experiment: those with what is typed in their experiment's folder, name or base
  _pickBaselines() {
    const d = this.modelListing, sel = $('#admin-baseline-pick');
    if (!d) return;
    const q = $('#admin-baseline-find').value.trim().toLowerCase(), groups = new Map();
    d.models.forEach((m) => {
      const e = d.experiments[m.experiment], name = m.params.tag ?? m.params.variant;
      const label = `${name ?? `row ${m.row + 1}`}${m.params.base != null ? ` (base ${m.params.base})` : ''}${m.runs.length ? '' : ', no runs'}`;
      if (q && !`${e.folder} ${label}`.toLowerCase().includes(q)) return;
      if (!groups.has(m.experiment)) groups.set(m.experiment, []);
      groups.get(m.experiment).push(`<option value="${esc(`${m.experiment}|${m.row}`)}">${esc(label)} · row ${m.row + 1}</option>`);
    });
    sel.innerHTML = groups.size ? [...groups].map(([k, opts]) => `<optgroup label="${esc(d.experiments[k].folder || '(top)')}">${opts.join('')}</optgroup>`).join('')
      : `<option value="">${d.models.length ? 'No model has that' : 'No models yet'}</option>`;
    $('#admin-baseline-add').disabled = !groups.size;
  }

  async addBaseline() {
    const v = $('#admin-baseline-pick').value, out = $('#admin-baseline-result');
    if (!v) return;
    const i = v.lastIndexOf('|');
    try {
      const b = await api('/api/admin/models/baselines', { method: 'POST', json: { experiment: v.slice(0, i), row: +v.slice(i + 1) } });
      out.replaceChildren(msgBox('ok', `<code>${esc(b.name ?? `row ${b.row + 1}`)}</code> of <code>${esc(b.experiment)}</code> is a baseline, its
        files imported into olfdb: the <a href="#models">Models tab</a> shows it first.`));
    } catch (e) {
      out.replaceChildren(msgBox('error', `Not made a baseline: ${esc(e.message)}`));
    }
    modelsPage.invalidate();
    this.loadBaselines();
  }

  // a baseline's files (re)imported from tensor: when it has a copy, once asked, as that is replaced
  async importBaseline(id) {
    const x = this.baselineList?.find((b) => b.id === id), out = $('#admin-baseline-result');
    if (!x) return;
    const name = x.name ?? `row ${x.row + 1}`;
    if (x.imported_at) {
      $('#edit-confirm-q').textContent = `Import ${name} again from tensor?`;
      $('#edit-confirm-detail').textContent = `Its copy in olfdb, imported ${fmtWhen(x.imported_at)}, is replaced by its files on tensor now`
        + (x.drift?.length ? `, which differ from it: ${x.drift.join('; ')}.` : ' (the same, as last checked).') + ' Backups made before keep the copy they have.';
      if (await askDialog($('#edit-confirm')) !== 'yes') return;
    }
    try {
      const b = await api(`/api/admin/models/baselines/${id}/import`, { method: 'POST', json: {} });
      out.replaceChildren(msgBox('ok', `Imported <code>${esc(name)}</code>'s files from tensor (${esc(fmtWhen(b.imported_at))}).`));
    } catch (e) {
      out.replaceChildren(msgBox('error', `Not imported: ${esc(e.message)}`));
    }
    modelsPage.invalidate();
    this.loadBaselines();
  }

  // the collections of models (app/model_collections.json), each with its models found and its copy in olfdb
  async loadCollections() {
    const box = $('#admin-collections-list');
    let c;
    try { c = await api('/api/models/collections'); } catch (e) {
      box.replaceChildren(msgBox('error', `Could not load the collections of models: ${esc(e.message)}`));
      return;
    }
    this.collectionList = c.collections;
    const bad = c.error ? msgBox('error', `<code>app/model_collections.json</code>: ${esc(c.error)}`) : null;
    if (!c.collections.length) {
      box.replaceChildren(...(bad ? [bad] : []));
      if (!bad) box.innerHTML = '<p class="muted small">None in <code>app/model_collections.json</code>.</p>';
      return;
    }
    const copy = (x) => {
      if (!x.imported_at) return '<span class="warn">not imported</span> <span class="muted small">(read on tensor, not backed up)</span>';
      const when = `<span class="muted small">imported ${esc(fmtWhen(x.imported_at))}</span>`;
      const later = x.models.filter((m) => m.ok && !m.imported).length;
      return (x.drift.length ? `<span class="warn">tensor's differs:</span> <span class="small">${esc(x.drift.join('; '))}</span>` : 'as on tensor')
        + (later ? `<br><span class="warn">${later} added since, read on tensor</span>` : '') + `<br>${when}`;
    };
    const shown = (x) => {
      const ok = x.models.filter((m) => m.ok).length, bad = x.models.filter((m) => !m.ok);
      return `${ok} of ${x.models.length}${bad.length ? `<br><span class="bad small">not found: ${bad.map((m) => `${esc(m.name)}${m.base != null
        ? ` (base ${esc(m.base)})` : ''}: ${esc(m.error)}`).join('; ')}</span>` : ''}`;
    };
    box.innerHTML = `<table class="odor-table"><thead><tr><th>Collection</th><th>Models shown</th><th>Its copy in olfdb</th><th></th></tr></thead><tbody>
      ${c.collections.map((x) => `<tr><td>${esc(x.title)}<br><span class="muted small"><code>${esc(x.key)}</code></span></td>
        <td>${shown(x)}</td><td>${copy(x)}</td>
        <td><button type="button" class="btn small" data-import-coll="${esc(x.key)}">${x.imported_at ? 'Import again…' : 'Import'}</button></td></tr>`).join('')}</tbody></table>`;
    if (bad) box.prepend(bad);
  }

  // a collection's files (re)imported from tensor: when it has a copy, once asked, as that is replaced
  async importCollection(key) {
    const x = this.collectionList?.find((c) => c.key === key), out = $('#admin-collection-result');
    if (!x) return;
    if (x.imported_at) {
      $('#edit-confirm-q').textContent = `Import ${x.title} again from tensor?`;
      $('#edit-confirm-detail').textContent = `Its copy in olfdb, imported ${fmtWhen(x.imported_at)}, is replaced by its models' files on tensor now`
        + (x.drift?.length ? `, which differ from it: ${x.drift.join('; ')}.` : ' (the same, as last checked).') + ' Backups made before keep the copy they have.';
      if (await askDialog($('#edit-confirm')) !== 'yes') return;
    }
    out.replaceChildren(msgBox('info', `Importing ${esc(x.title)}…`));
    try {
      const r = await api(`/api/admin/models/collections/${encodeURIComponent(key)}/import`, { method: 'POST', json: {} });
      out.replaceChildren(msgBox('ok', `Imported ${esc(x.title)}: ${r.models} models, ${r.files} files from tensor (${esc(fmtWhen(r.imported_at))}).
        The <a href="#models">Models tab</a> shows it.`));
    } catch (e) {
      out.replaceChildren(msgBox('error', `Not imported: ${esc(e.message)}`));
    }
    modelsPage.invalidate();
    this.loadCollections();
  }

  async removeBaseline(id) {
    const out = $('#admin-baseline-result');
    try { await api(`/api/admin/models/baselines/${id}`, { method: 'DELETE' }); } catch (e) {
      out.replaceChildren(msgBox('error', `Not removed: ${esc(e.message)}`));
    }
    modelsPage.invalidate();
    this.loadBaselines();
  }

  _modelBody() { return { hidden: $('#model-hidden').value, first: $('#model-first').value, last: $('#model-last').value, skip: $('#model-skip').value }; }

  // the form as for adding a folder again (its lists as they are by default)
  _resetModelForm() {
    this.editingModel = null;
    $('#model-form-head').textContent = 'Add a folder';
    $('#model-path').disabled = false;
    $('#model-path').value = '';
    this._modelChecked = '';
    showPathCheck($('#model-path'), $('#model-path-msg'), null);
    for (const [k, v] of Object.entries({ hidden: 'n_kcs,n_glomeruli', first: 'base', last: 'tag,variant,rate_on,rate_off,source_table', skip: '' })) $(`#model-${k}`).value = v;
    $('#model-add').textContent = 'Add';
    $('#model-cancel').hidden = true;
  }

  // a folder's lists of parameters, changed in the form
  editModels(id) {
    const m = this.modelSources?.find((x) => x.id === id);
    if (!m) return;
    this.editingModel = id;
    $('#model-form-head').textContent = `Change ${m.path}`;
    $('#model-path').value = m.path;
    $('#model-path').disabled = true;
    showPathCheck($('#model-path'), $('#model-path-msg'), null);
    for (const k of ['hidden', 'first', 'last', 'skip']) $(`#model-${k}`).value = m[k];
    $('#model-add').textContent = 'Save';
    $('#model-cancel').hidden = false;
    $('#model-result').replaceChildren();
    $('#model-form-head').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  async saveModels() {
    const out = $('#model-result'), editing = this.editingModel, path = $('#model-path').value.trim();
    if (!editing && !path) { out.replaceChildren(msgBox('error', 'Choose a folder on tensor first.')); return; }
    $('#model-add').disabled = true;
    try {
      const res = editing
        ? await api(`/api/admin/models/${editing}`, { method: 'PATCH', json: this._modelBody() })
        : await api('/api/admin/models', { method: 'POST', json: { path, ...this._modelBody() } });
      const c = res.scan;
      out.replaceChildren(msgBox('ok', editing ? `Saved: the <a href="#models">Models tab</a> shows <code>${esc(res.path)}</code> as set now.`
        : `Added <code>${esc(res.path)}</code>: ${c.models.toLocaleString()} models of ${c.experiments} experiment${c.experiments === 1 ? '' : 's'},
          ${c.runs.toLocaleString()} runs of them, in the <a href="#models">Models tab</a>.${c.unmatched ? ` ${c.unmatched.toLocaleString()} spike count
          file${c.unmatched === 1 ? ' is' : 's are'} of no model of a params.csv (not shown).` : ''}${c.skipped ? ` ${c.skipped.toLocaleString()}
          more not models, as its patterns say.` : ''}`));
      this._resetModelForm();
      modelsPage.invalidate();
      this.loadModels();
    } catch (e) {
      out.replaceChildren(msgBox('error', `${editing ? 'Not saved' : 'Not added'}: ${esc(e.message)}`));
    } finally {
      $('#model-add').disabled = false;
    }
  }

  async deleteModels(id) {
    const m = this.modelSources?.find((x) => x.id === id), out = $('#model-result');
    if (!m) return;
    $('#delete-confirm-q').textContent = `Delete the model data of ${m.path}?`;
    $('#delete-confirm-detail').textContent = 'Its models are no longer shown in the Models tab (nor compared with). Nothing on tensor is deleted: it can be added again.';
    $('#delete-confirm-warn').replaceChildren();
    if (await askDialog($('#delete-confirm')) !== 'delete') return;
    try { await api(`/api/admin/models/${id}`, { method: 'DELETE' }); } catch (e) {
      out.replaceChildren(msgBox('error', `Not deleted: ${esc(e.message)}`));
      this.loadModels();
      return;
    }
    out.replaceChildren(msgBox('ok', `Deleted <code>${esc(m.path)}</code> from the Models tab; nothing on tensor was touched.`));
    if (this.editingModel === id) this._resetModelForm();
    modelsPage.invalidate();
    this.loadModels();
  }

  async loadDatasets() {
    this.loadPermalinks();
    try { this.datasets = (await api('/api/datasets')).datasets; } catch (e) {
      $('#admin-ds-list').replaceChildren(msgBox('error', `Could not load the datasets: ${esc(e.message)}`));
      return;
    }
    this._showDatasets();
  }

  // the permalinks whose datasets were deleted (permalinks.py), each with what it was of
  async loadPermalinks() {
    const box = $('#admin-permalinks');
    let all;
    try { all = (await api('/api/admin/permalinks')).permalinks; } catch (e) {
      box.replaceChildren(msgBox('error', `Could not load the permalinks: ${esc(e.message)}`));
      return;
    }
    this.orphaned = all.filter((p) => p.dataset_id == null);
    if (!this.orphaned.length) { box.innerHTML = '<p class="muted">None.</p>'; return; }
    box.innerHTML = `<table class="odor-table"><thead><tr><th>Permalink</th><th>Was of</th><th>Orphaned</th><th></th></tr></thead><tbody>
      ${this.orphaned.map((p) => `<tr><td><code>${esc(p.slug)}</code></td><td>${esc(p.summary)}</td><td>${esc(fmtDay(p.orphaned_at))}</td>
        <td><button type="button" class="btn small" data-delete-permalink="${esc(p.slug)}">Delete…</button></td></tr>`).join('')}</tbody></table>`;
  }

  async deletePermalink(slug) {
    const p = this.orphaned?.find((x) => x.slug === slug), out = $('#admin-pl-result');
    if (!p) return;
    $('#delete-confirm-q').textContent = `Delete the permalink “${slug}”?`;
    $('#delete-confirm-detail').innerHTML = `It was of dataset ${esc(p.summary)}, deleted ${esc(fmtDay(p.orphaned_at))}. Its links will lead nowhere,
      and an upload like that dataset will no longer take it over.`;
    $('#delete-confirm-warn').replaceChildren();
    if (await askDialog($('#delete-confirm')) !== 'delete') return;
    try { await api(`/api/admin/permalinks/${encodeURIComponent(slug)}`, { method: 'DELETE' }); } catch (e) {
      out.replaceChildren(msgBox('error', `The permalink ${esc(slug)} was not deleted: ${esc(e.message)}`));
      this.loadPermalinks();
      return;
    }
    out.replaceChildren(msgBox('ok', `Deleted the permalink <code>${esc(slug)}</code>.`));
    this.loadPermalinks();
  }

  // newest upload first, those with every word of the filter somewhere
  _showDatasets() {
    if (!this.datasets) return;
    const box = $('#admin-ds-list');
    if (!this.datasets.length) { box.innerHTML = '<p class="muted">No datasets have been uploaded.</p>'; return; }
    const words = $('#admin-ds-filter').value.toLowerCase().split(/\s+/).filter(Boolean);
    const text = (d) => `#${d.id} ${d.title} ${d.uploader_name} ${d.panel_names || ''} ${d.coding_unit}`.toLowerCase();
    const shown = this.datasets.filter((d) => words.every((w) => text(d).includes(w))).sort((a, b) => b.id - a.id);
    if (!shown.length) { box.innerHTML = '<p class="muted">No dataset matches.</p>'; return; }
    box.innerHTML = `<table class="odor-table"><thead><tr><th>#</th><th>Dataset</th><th>Permalink</th><th>Uploaded</th><th>Last fly</th><th>Flies</th><th>ROIs</th><th>Odors</th><th></th></tr></thead><tbody>
      ${shown.map((d) => `<tr><td class="num">${d.id}</td><td><a href="#browse/${d.id}">${esc(d.title)}</a></td><td>${d.permalink ? `<code>${esc(d.permalink)}</code>` : ''}</td>
        <td>${esc(d.uploader_name)}, ${esc(fmtDay(d.created_at))}</td><td>${esc(d.last_fly_date || '')}</td>
        <td class="num">${d.n_flies || '<span class="muted" title="Flies not given: its columns are ROIs alone">—</span>'}</td><td class="num">${d.n_units.toLocaleString()}</td><td class="num">${d.n_odors}</td>
        <td><button type="button" class="btn small" data-delete="${d.id}">Delete…</button></td></tr>`).join('')}</tbody></table>`;
  }

  async deleteDataset(id) {
    const d = this.datasets.find((x) => x.id === id), out = $('#admin-ds-result');
    if (!d) return;
    const where = `${this.state?.deleted_dir ?? 'data/deleted'}/${id}`;
    $('#delete-confirm-q').textContent = `Delete dataset #${id}, “${d.title}”?`;
    $('#delete-confirm-detail').innerHTML = `Uploaded by ${esc(d.uploader_name)} on ${esc(fmtDay(d.created_at))}: ${fliesText(d)}, `
      + `${d.n_units.toLocaleString()} ROIs, ${d.n_odors} odors. It is gone from the site at once; its files are moved to <code>${esc(where)}</code> on the server.`;
    $('#delete-confirm-warn').replaceChildren(...(d.permalink ? [msgBox('warn', `<b>Its permalink <code>${esc(d.permalink)}</code> will be orphaned</b>:
      it will point to no dataset (listed under <i>Orphaned permalinks</i>, below the datasets) until an upload like this one takes it over,
      or it is deleted there.`)] : []));
    if (await askDialog($('#delete-confirm')) !== 'delete') return;
    let res;
    try { res = await api(`/api/admin/datasets/${id}`, { method: 'DELETE' }); } catch (e) {
      out.replaceChildren(msgBox('error', `#${id} was not deleted: ${esc(e.message)}`));
      this.loadDatasets();
      return;
    }
    out.replaceChildren(msgBox('ok', `Deleted #${id}, ${esc(d.title)}. ${res.files ? `Its files are in <code>${esc(res.files)}</code> on the server.` : 'It had no files on the server.'}`
      + (res.orphaned ? ` Its permalink <code>${esc(res.orphaned)}</code> is orphaned (below).` : '')));
    this.datasets = this.datasets.filter((x) => x.id !== id);
    this._showDatasets();
    if (res.orphaned) this.loadPermalinks();
    browse.forget(id);
  }

  _showServer() {
    const s = this.state, k = s.kernel;
    const [kind, label, detail] = s.pending
      ? ['warn', 'Restart Needed', 'The folders saved above take effect when the server restarts.']
      : ['ok', 'In Effect', 'The server has been held to the folders above since it started.'];
    $('#admin-status').innerHTML = `<span class="indicator ${kind}">${label}</span> <span class="muted">${detail}</span>`;
    const folders = (dirs) => (dirs.length ? dirs.map((d) => `<code>${esc(d)}</code>`).join(' ') : 'none');
    const rows = [['Started', s.started_at ? esc(fmtWhen(s.started_at)) : '?']];
    if (s.pending && s.active) rows.push(['Reading now', folders(s.active.read_dirs)], ['Writing now', `${folders(s.active.write_dirs)} (and its data folder)`]);
    rows.push(
      ['Held to them by', k?.enforced ? `the kernel (Landlock, ABI ${k.abi}) and the app's own checks` : `the app's own checks only (Landlock: ${esc(k?.reason || 'not in use')})`],
      ['Last changed', s.saved.updated_at ? esc(fmtWhen(s.saved.updated_at)) : 'never (these are the defaults)'],
      ['Started again by', s.restart.possible ? esc(s.restart.by) : 'nothing: restart it by hand on the server (DEPLOY.md)'],
    );
    $('#admin-info').innerHTML = rows.map(([a, b]) => `<span>${a}</span><span>${b}</span>`).join('');
    const btn = $('#admin-restart');
    btn.disabled = !s.restart.possible;
    btn.title = s.restart.possible ? '' : 'The server is not run by Docker or systemd, which would start it again';
    btn.classList.toggle('primary', s.pending);
  }

  // Asks the server to restart (`full`: everything, rebuilt from the code on the server, as
  // restart-olfdb does there), first asking whether to stop the jobs under way that it would,
  // then waits until it answers again, started anew. `btn`, `status`: the button clicked and
  // where to say how it goes (that of a Restart button, or one by the folders just saved: `here`)
  async restart(btn = $('#admin-restart'), status = $('#admin-restart-status'), { here = false, full = false } = {}) {
    const buttons = [...new Set([$('#admin-restart'), $('#admin-restart-full'), btn])];
    const enable = () => buttons.forEach((b) => { b.disabled = b.id === 'admin-restart' && !this.state?.restart.possible; });
    buttons.forEach((b) => { b.disabled = true; });
    setStatus(status, full ? 'Asking the server to update and restart…' : 'Asking the server to restart…');
    const ask = (stop) => api('/api/admin/restart', { method: 'POST', json: { full, stop_jobs: stop } });
    let res;
    try {
      res = await ask(false).catch(async (e) => {
        if (!e.body?.jobs) throw e;
        if (!(await this._stopJobs(e.body, full))) return null;
        setStatus(status, 'Asking the server to restart…');
        return ask(true);
      });
    } catch (e) {
      setStatus(status, `Could not restart: ${e.message}`, 'error');
      enable();
      return;
    }
    if (!res) { setStatus(status, ''); enable(); return; }
    const log = $('#admin-restart-log');
    log.hidden = !full;
    log.textContent = '';
    const t0 = Date.now();
    let health;
    for (;;) {
      await new Promise((r) => { setTimeout(r, full ? 2000 : 1000); });
      health = await api('/api/health').catch(() => null);
      if (health && health.started !== res.started_at) break;
      const secs = Math.round((Date.now() - t0) / 1000);
      if (full && health) { // the server as it was, up while the site is built
        const out = await api('/api/admin/restart').catch(() => null);
        if (out?.lines.length) { log.textContent = out.lines.join('\n'); log.scrollTop = log.scrollHeight; }
        if (out?.failed) {
          setStatus(status, 'Not restarted: the site is as it was (why, below).', 'error');
          enable();
          return;
        }
      }
      if (secs > (full ? 30 * 60 : 90)) {
        setStatus(status, full
          ? `The site has not restarted after ${fmtDuration(secs)}: on the server, data/restart.log and journalctl -u olfdb-restart -u olfdb say why, and restart-olfdb tries again.`
          : `The server has not come back after ${secs} s: see its logs (DEPLOY.md, section 7).`, 'error');
        enable();
        return;
      }
      setStatus(status, `${full && health ? 'Building' : 'Restarting'}… ${fmtDuration(secs)}`);
    }
    const newer = full && health.version && pageVersion && !sameVersion(health.version, pageVersion);
    setStatus(status, newer ? 'Updated and restarted: reload the page to use the new version.' : full ? 'Rebuilt and restarted.' : 'Restarted.');
    if (full) showVersion(health.version);
    enable();
    $('#topbar-status').textContent = '';
    await this.load();
    if (here && this.state) {
      $('#admin-result').replaceChildren(this.state.pending
        ? msgBox('warn', 'Restarted, but the folders saved are still not those in effect: see Restart, below.')
        : msgBox('ok', 'Restarted: the folders saved are in effect now.'));
    }
  }

  // Asks whether to restart (`full`: everything) though it would stop the jobs under way the
  // server lists (`running`: its `jobs`, and `queued`, the fits and predictions waiting): true if so
  async _stopJobs(running, full) {
    const when = (iso) => `${esc(fmtWhen(iso))} (${fmtDuration(Math.abs(Date.parse(iso) - Date.now()) / 1000)} ${Date.parse(iso) < Date.now() ? 'ago' : 'from now'})`;
    const n = running.jobs.length;
    $('#restart-confirm-q').textContent = `${full ? 'Updating and restarting everything' : 'Restarting the server'} stops ${n === 1 ? 'this job' : `these ${n} jobs`}, under way:`;
    $('#restart-confirm-jobs').innerHTML = running.jobs.map((j) => `<li><b>${esc(j.what)}</b>: started ${j.started_at ? when(j.started_at) : 'at a time not known'};
      should end ${j.ends_at ? `about ${when(j.ends_at)}` : 'at a time not known'}. ${esc(j.then)}</li>`).join('');
    $('#restart-confirm-detail').textContent = running.queued
      ? `${running.queued === 1 ? 'One more (a fit or prediction) is' : `${running.queued} more (fits and predictions) are`} queued: ${running.queued === 1 ? 'it starts' : 'they start'} once the restart is over.` : '';
    return (await askDialog($('#restart-confirm'))) === 'restart';
  }
}

// =================================================================== COMPARE
// Datasets side by side, each its odors (rows) by its glomeruli or ROIs, every trial of an
// odor averaged (and every fly, for glomeruli: /api/compare/datasets/<id>); how alike
// their odors are within each, and in other spaces of chemicals (the ECFP fingerprints of
// their structures, reference datasets); and how alike those likenesses are between any two.
const COMPARE_KEY = 'olfdb.compare';

// coding units spelled as they are shown (by unitKey)
const UNIT_NAMES = { kc: 'KCs', kcs: 'KCs', orn: 'ORNs', orns: 'ORNs', pn: 'PNs', pns: 'PNs' };

// a dataset's name as a space: what was recorded (its coding unit; for glomeruli, ORNs if
// its driver is pebbled, PNs if GH146)
function neuralSpaceName(d) {
  const unit = (d.coding_unit || '').trim().replace(/\s+/g, ' ');
  if (unitKey(unit) !== 'glomeruli') return UNIT_NAMES[unitKey(unit)] || unit || `#${d.id}`;
  const driver = (d.driver || '').toLowerCase();
  return driver.includes('pebbled') ? 'ORNs' : driver.includes('gh146') ? 'PNs' : 'glomeruli';
}

// the KCs of a model run compared (ComparePage's o.models' filter, first as the Models tab kept them, then as chosen in
// its list): every one, or those that spike (or respond: at least its n_spikes_for_response spikes) to some odor compared
const MODEL_FILTERS = { all: 'every KC', spiking: 'KCs that spike to some odor compared', responding: 'KCs responding to some odor compared' };
function modelKcs(m) {
  return m.filter === 'all' ? 'every KC' : m.filter === 'spiking' ? 'its KCs that spike to some odor compared'
    : `its KCs with at least ${m.nSpikes} spikes to some odor compared`;
}

// A model run (from /api/models/run) as the Compare tab has a dataset: its odors (rows) by every KC, the odors of the
// odor table alone identified (its KCs kept by its filter over the odors compared: ComparePage's `_modelView`)
function modelDataset(m, run) {
  const nK = run.kcs.labels.length, nO = run.odors.length, v = decodeValues(run.values_b64);
  const values = new Float32Array(nO * nK);
  for (let o = 0; o < nO; o++) for (let k = 0; k < nK; k++) values[o * nK + k] = v[k * nO + o];
  const cols = run.kcs.labels.map((label) => ({ label }));
  return {
    id: `model:${m.id}`, model: m, title: m.title, coding_unit: 'KCs (model)', kind: 'rois', response_calc: 'spike count', nKcs: nK,
    rows: run.odors.map((o) => ({ panel: null, odor: o.odor, odor_id: o.odor_id, log10_conc: o.log10_conc, chem: o.chem })),
    cols, values, all: { cols, values }, nBad: 0,
  };
}

// the Holm–Bonferroni method, by which the p-values of correlations between similarities are adjusted
const HOLM_URL = 'https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method';

// what spaces are compared on (ComparePage's o.on), as the page says it: and its options panel's notes
const ON = {
  odors: {
    one: 'odor', many: 'odors', sim: 'odor–odor similarity',
    show: 'Datasets, reference data (over the odors shown that it has) and those side by side alike; chemical structure only ever as similarity.',
    simNote: "Of two odors: by their responses across a dataset's glomeruli or ROIs (those both have), or by their values across a "
      + "reference dataset's other axis. The correlations between similarities below are of these.",
    match: "Odors are matched by the odor table, mixtures left out. Each space's similarities are shown over the odors shown that it has.",
    none: 'No reference datasets with chemicals (Reference data tab).',
  },
  panel: {
    one: 'odor', many: 'odors', sim: 'odor–odor similarity',
    show: "Datasets with the panel chosen, over its odors as presented (concentrations and mixtures as they are), and those side by side alike.",
    simNote: "Of two of the panel's odors: by their responses across a dataset's glomeruli or ROIs. The correlations between similarities below are of these.",
    match: "Datasets are matched on the panel's odors: an odor of the odor table alone by it and its concentration, anything else (a mixture, an odor "
      + 'not in the odor table) by how the data names it, but for case. Each dataset is shown over the odors of the panel it has.',
    none: 'No datasets shown with a panel: tick datasets with a panel in common on the left.',
  },
  glomeruli: {
    one: 'glomerulus', many: 'glomeruli', sim: 'glomerulus–glomerulus similarity',
    show: 'Datasets of glomeruli (as glomeruli × odors, every fly averaged) and reference data of glomeruli (over the glomeruli shown that it has), '
      + 'and those side by side alike. No odor–odor similarity is shown, nor chemical structure.',
    simNote: "Of two glomeruli: by their responses across a dataset's odors (every one, mixtures and concentrations as they are), or "
      + "by their values across a reference dataset's other axis. The correlations between similarities below are of these.",
    match: "Glomeruli are matched by name (but for case), as datasets' ROIs are named. Each space's similarities are shown over the "
      + 'glomeruli shown that it has.',
    none: 'No reference datasets with glomeruli: rows or columns labelled by glomerulus names (Reference data tab).',
  },
  kcs: {
    one: 'KC', many: 'KCs', sim: 'KC–KC similarity',
    show: "Model runs (as KCs × odors, their spike counts) and reference data of KCs (e.g. a connectome's claws, summed per KC), "
      + 'over the KCs shown that it has, and those side by side alike. No odor–odor similarity is shown, nor chemical structure.',
    simNote: "Of two KCs: by their spike counts across a model run's odors, or by their values across a reference dataset's other "
      + "axis (a single column, as the model's APL weights, gives none). The correlations between similarities below are of these.",
    match: "KCs are matched by their body IDs: a model run's KC IDs (its spike counts' first index level), and a reference dataset's "
      + "kc_id field (the rows of several claws of a KC summed). Each space's similarities are shown over the KCs shown that it has.",
    none: "No reference datasets of KCs: rows or columns with a kc_id field (Reference data tab, e.g. the connectome's).",
  },
};

// a reference dataset's axis of what the Compare tab compares on (`on`): its chemicals, glomeruli or KCs (by their IDs)
const refAxis = (ref, on) => (on === 'odors' ? ref.chemicals?.axis : on === 'kcs' ? ref.kcs?.axis : ref.glomeruli?.axis) || null;

// how those p-values can be had (pvalue-worker.js), as their CSV says, of odors or glomeruli
const pBy = (unit, many) => ({ pairs: `bootstrap of the pairs of ${many}`, odors: `bootstrap of the ${many}`,
  permute: `permutation of the ${many} (Mantel test)` }[unit]);

// a p-value in a few characters
const fmtP = (p) => (p < 0.001 ? p.toExponential(1) : p < 0.01 ? p.toFixed(4) : p.toFixed(3));

// a 32-bit hash of a string (FNV-1a), as a seed
function hashString(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) h = Math.imul(h ^ str.charCodeAt(i), 0x01000193);
  return h >>> 0;
}

// so the viewer offers chemicals' names or abbreviations as row labels
const CHEM_ROWS = { matched: true, axis: 'rows' };

// a space (as in ComparePage's `all`) over some of its odors (or glomeruli: `noun`), in
// their order, as a viewer shows a matrix: its data (by its glomeruli, ROIs, odors or other
// axis) or its similarities. rowOf: an odor's (or glomerulus's) row (label, chemical);
// chems: its rows are chemicals of the odor table (to be labelled as chosen)
function spaceData(s, ids, rowOf, noun = 'odor', chems = noun === 'odor') {
  const at = new Map(s.space.ids.map((id, i) => [id, i])), { vectors, cols, meta } = s.space.data, nC = cols.length;
  const values = new Float32Array(ids.length * nC);
  ids.forEach((id, r) => values.set(vectors[at.get(id)], r * nC));
  return { meta: { ...meta, row_label: noun }, rows: ids.map(rowOf), cols, values, chemicals: chems ? CHEM_ROWS : null,
    kcAxis: s.space.data.kcs ? 'cols' : null };
}

function spaceSims(s, ids, rowOf, noun = 'odor', chems = noun === 'odor') {
  const at = new Map(s.space.ids.map((id, i) => [id, i])), n = s.space.ids.length, m = ids.length;
  const values = new Float32Array(m * m);
  ids.forEach((a, i) => ids.forEach((b, j) => { values[i * m + j] = s.space.sim[at.get(a) * n + at.get(b)]; }));
  const rows = ids.map(rowOf);
  return { meta: { kind: 'diverging', row_label: noun, col_label: noun, value_label: s.simLabel }, rows, cols: rows, values,
    chemicals: chems ? CHEM_ROWS : null, square: true };
}

// linked viewers ([{el, viewer}]) side by side made level, the same height above their
// cells (header and toolbar), then each fitted to what it shows
function levelViewers(views) {
  const vs = views.map((x) => x.viewer);
  if (vs.some((v) => !v.model)) return;
  const h = Math.max(...vs.map((v) => v.heatmap.naturalHeaderH));
  for (const v of vs) if (v.heatmap.options.minHeaderH !== h) v.heatmap.setOptions({ minHeaderH: h });
  for (const v of vs) v.toolbar.style.minHeight = '';
  const t = Math.ceil(Math.max(...vs.map((v) => v.toolbar.getBoundingClientRect().height)));
  for (const v of vs) v.toolbar.style.minHeight = `${t}px`;
  for (const x of views) fitViewer(x.el, x.viewer);
}

// a Compare dataset's ROIs used (its columns), and how many more were marked bad and left out
const roisLeft = (d) => `${d.cols.length.toLocaleString()} ROIs${d.nBad ? ` (${d.nBad.toLocaleString()} more marked bad, left out)` : ''}`;

// A dataset as from /api/compare/datasets/<id>, as Compare uses it: its values decoded; its
// ROIs as Browse shows them to start with, grouped by fly (and in its order), each labelled
// as it is in its fly; every column as its data is shown (`all`), and for everything else,
// those of ROIs marked bad left out (`cols`, `values`; `nBad` of them)
function compareDataset(d) {
  const given = decodeValues(d.values_b64), nR = d.rows.length, nC = d.cols.length;
  const order = d.kind === 'rois' ? neuralOrder({ units: d.cols, trials: [] }, ROI_ORDER).unitIdx : d.cols.map((_, j) => j);
  const cols = d.kind === 'rois' ? order.map((j) => ({ label: roiLabel(d.cols[j]), group: flyKey(d.cols[j]), bad: d.cols[j].bad })) : d.cols;
  const pick = (idx) => (idx.length === nC && idx.every((j, k) => j === k) ? given
    : Float32Array.from({ length: nR * idx.length }, (_, k) => given[Math.floor(k / idx.length) * nC + idx[k % idx.length]]));
  const good = order.filter((j) => !d.cols[j].bad);
  return { ...d, all: { cols, values: pick(order) }, nBad: nC - good.length, cols: cols.filter((c) => !c.bad), values: pick(good) };
}

// a dataset's title without its response calculation (as `metadata.dataset_title` ends it)
function titleWithoutCalc(d) {
  const c = calcText(d);
  return c && d.title.endsWith(`, ${c}`) ? d.title.slice(0, -c.length - 2) : d.title;
}

// what a Compare dataset's columns are, as a matrix's meta says it: glomeruli, or ROIs grouped by fly
const colsMeta = (d) => ({ kind: 'diverging', ...(d.kind === 'glomeruli' ? { col_label: 'glomerulus' } : { col_label: 'ROI', col_group_label: 'fly' }) });

// a viewer's height fitted to what it shows, up to most of the window's
function fitViewer(el, v) {
  if (!v.model) return;
  const want = v.toolbar.offsetHeight + v.heatmap.headerH + v.model.rows.length * v.opts.cellH + v.hint.offsetHeight + 22;
  el.style.height = `${Math.max(160, Math.min(want, Math.round(window.innerHeight * 0.8)))}px`;
}

class ComparePage {
  constructor() {
    // on: what spaces are compared on, 'odors', 'panel' (a panel's odors, as presented) or 'glomeruli' (a key of ON);
    // panel: the panel compared on then (casefolded; null: the one most datasets shown have);
    // metric, refMetric: similarity (of odors, or of glomeruli) within datasets, and within reference data;
    // show: each space as its 'data' or its similarities ('sim');
    // bootN, pBy: the resamplings (or permutations) for p-values, and how (a unit pBy names);
    // pair: the keys of the spaces shown side by side (two or more; null: not chosen);
    // calcs: the ids of every calculation of some recordings, shown side by side in place of
    // everything else (`_compareCalcs`), else null
    this.o = {
      group: 'panel', unit: '', picked: [], on: 'odors', metric: 'pearson', refMetric: 'pearson', show: 'data', spaces: [], ecfpD: 6, conc: 'max',
      rsa: false, rsaMethod: 'spearman', bootN: 5000, pBy: 'permute', pair: [null, null], panel: null, models: [], calcs: null, ...LS.get(COMPARE_KEY, {}),
    };
    // `place` once, for datasets alone: under their data ('below'), instead of it, or 'none'
    if (this.o.place) this.o.show = this.o.place === 'instead' ? 'sim' : 'data';
    delete this.o.place;
    if (this.o.show !== 'sim') this.o.show = 'data'; // 'both' once
    delete this.o.sim; // a checkbox once, besides `place`
    delete this.o.bootUnit; // pBy once, when bootstrapping pairs of odors was the default
    this.datasets = null;
    this.refs = []; // reference datasets with chemicals or glomeruli, as listed
    this.data = new Map(); // dataset id -> as from /api/compare/datasets/<id>, with its values (`compareDataset`)
    this.unitData = new Map(); // dataset id -> the same by unit, even of glomeruli (?units=1), as its calculations are compared
    this.refData = new Map(); // reference id -> as from /api/reference/<id>
    this.modelRuns = new Map(); // model run id -> as from /api/models/run (o.models: those to compare, from the Models tab)
    this.modelData = new Map(); // o.models' id -> the run as a dataset is here, every KC (`modelDataset`; as compared: `_modelView`)
    this.ecfp = new Map(); // diameter -> fingerprints
    this.memo = new Map(); // what is computed, by what it is of
    this.blocks = new Map(); // key -> {el, viewer}, kept while shown
    this.job = null; // the bootstrap of p-values running (_rsaP)
    this.all = []; // the spaces shown, as last rendered
    this.pairs = []; // linked viewers side by side, as last rendered: [[{el, viewer}, ...]]
    this.pairWidth = 0;
    this.pairRO = new ResizeObserver(([e]) => {
      // their toolbars wrap anew
      if (Math.round(e.contentRect.width) === this.pairWidth) return;
      this.pairWidth = Math.round(e.contentRect.width);
      this.pairs.forEach((views) => levelViewers(views));
    });
    this.chosenCalcs = new Set(); // calculations chosen in the list's menus: each listed while none of its recordings' is ticked
    this._seq = 0;
    const tab = $('#tab-compare');
    $$('.seg button', tab).forEach((b) => b.addEventListener('click', () => { this.o.group = b.dataset.group; this._save(); this.renderList(); }));
    $('#compare-unit').addEventListener('change', (e) => { this.o.unit = e.target.value; this._save(); this.renderList(); });
    $('#compare-list').addEventListener('click', (e) => {
      const act = e.target.closest('.cmp-calc [data-act]');
      if (act) {
        if (act.dataset.act === 'default') this._setDefaultCalc(act);
        else this._compareCalcs(act.dataset.ids.split(',').map(Number), +act.dataset.id);
        return;
      }
      const b = e.target.closest('[data-forget-model]');
      if (!b) return;
      e.preventDefault();
      this.o.models = this.o.models.filter((m) => m.key !== b.dataset.forgetModel);
      this._changed();
    });
    $('#compare-list').addEventListener('change', (e) => {
      if (e.target.matches('select[data-calcs]')) { this._chooseCalc(+e.target.value, e.target.dataset.calcs.split(',').map(Number)); return; }
      if (e.target.matches('select[data-model-filter]')) {
        const filter = e.target.value, key = e.target.dataset.modelFilter, m = this.o.models.find((x) => x.key === key);
        if (!m) return;
        const changed = { ...m, filter, key: `${m.id}|${filter}` };
        this.o.models = this.o.models.filter((x) => x.key !== changed.key || x === m).map((x) => (x === m ? changed : x));
        this.o.calcs = null;
        this._changed();
        return;
      }
      if (e.target.matches('.pick-model')) {
        this.o.models = this.o.models.map((m) => (m.key === e.target.dataset.key ? { ...m, shown: e.target.checked } : m));
        this.o.calcs = null;
        this._changed();
        return;
      }
      const ids = e.target.matches('.pick') ? [+e.target.dataset.id] : e.target.matches('.pick-group') ? e.target.dataset.ids.split(',').map(Number) : null;
      if (!ids) return;
      const picked = new Set(this.o.picked);
      for (const id of ids) { if (e.target.checked) picked.add(id); else picked.delete(id); }
      this._pick(picked);
      this.o.calcs = null; // (anything ticked or not, but by a calculation's menu, ends comparing calculations)
      this._changed();
    });
    // (Clear shown: of the left (datasets and model runs), of the right (what they are compared to), or of both)
    const clear = (left, right) => {
      if (left) { this.o.picked = []; this.o.calcs = null; this.o.models = this.o.models.map((m) => ({ ...m, shown: false })); }
      if (right) { const listed = this._listedSpaces(); this.o.spaces = this.o.spaces.filter((k) => !listed.has(k)); }
      this._changed();
    };
    $('#compare-clear').addEventListener('click', () => clear(true, false));
    $('#cmp-spaces-clear').addEventListener('click', () => clear(false, true));
    $('#compare-clear-all').addEventListener('click', () => clear(true, true));
    $('#cmp-metric').innerHTML = Object.entries(SIMILARITIES).map(([k, m]) => `<option value="${k}">${m.label}</option>`).join('');
    for (const [id, key, read] of [['#cmp-on', 'on'], ['#cmp-metric', 'metric'], ['#cmp-ref-metric', 'refMetric'], ['#cmp-show', 'show'], ['#cmp-conc', 'conc'],
      ['#cmp-rsa', 'rsa', (el) => el.checked], ['#cmp-rsa-method', 'rsaMethod'], ['#cmp-p-by', 'pBy'],
      ['#cmp-boot-n', 'bootN', (el) => { const n = Math.round(+el.value); return el.value && n > 0 ? Math.min(100000, Math.max(100, n)) : this.o.bootN; }]]) {
      $(id).addEventListener('change', (e) => { this.o[key] = read ? read(e.target) : e.target.value; this._changed(); });
    }
    $('#cmp-pair').addEventListener('change', (e) => {
      if (!e.target.dataset.side) return;
      this.o.pair = [...this.o.pair, null, null].slice(0, Math.max(2, this.o.pair.length));
      this.o.pair[+e.target.dataset.side] = e.target.value || null;
      this._changed();
    });
    $('#cmp-pair').addEventListener('click', (e) => {
      const add = e.target.closest('[data-role=add-side]'), remove = e.target.closest('[data-unside]');
      if (!add && !remove) return;
      const pair = [...this.o.pair, null, null].slice(0, Math.max(2, this.o.pair.length));
      if (add) pair.push(null);
      else pair.splice(+remove.dataset.unside, 1);
      this.o.pair = pair;
      this._changed();
    });
    $('#cmp-spaces').addEventListener('change', (e) => {
      if (e.target.matches('[data-space]')) {
        const key = e.target.dataset.space;
        this.o.spaces = e.target.checked ? [...new Set([...this.o.spaces, key])] : this.o.spaces.filter((k) => k !== key);
      } else if (e.target.matches('#cmp-panel')) {
        this.o.panel = e.target.value;
      } else if (e.target.matches('#cmp-ecfp-d')) {
        const d = Math.round(+e.target.value / 2) * 2;
        this.o.ecfpD = Math.min(12, Math.max(0, Number.isFinite(d) ? d : 6));
      } else return;
      this._changed();
    });
  }

  _save() { LS.set(COMPARE_KEY, this.o); }

  _changed() { this._save(); this.renderList(); this.render(); this._syncClear(); }

  // the keys of what Compare to lists now (of what is ticked there, only those count: Compare on glomeruli lists no chemical spaces)
  _listedSpaces() { return new Set([...(this.o.on === 'odors' ? ['ecfp'] : []), ...this._refsOn().map((r) => `ref:${r.id}`)]); }

  // the Clear shown buttons, each only while it has something to clear
  _syncClear() {
    const listed = this._listedSpaces();
    const left = this.o.picked.length > 0 || this.o.models.some((m) => m.shown), right = this.o.spaces.some((k) => listed.has(k));
    $('#compare-clear').hidden = !left;
    $('#cmp-spaces-clear').hidden = !right;
    $('#compare-clear-all').hidden = !left && !right;
  }

  // a model run to compare (the Models tab's Compare: {id, title, filter, nSpikes, run}), shown
  // at the top of the list on the left; on odors, as the Compare tab compares models
  addModel({ id, title, filter, nSpikes, run }) {
    if (run) this.modelRuns.set(id, run);
    const key = `${id}|${filter}`;
    this.o.models = [{ key, id, title, filter, nSpikes, shown: true }, ...this.o.models.filter((m) => m.key !== key)];
    if (this.o.on !== 'kcs') this.o.on = 'odors';
    this.o.calcs = null;
    this._save();
  }

  // ECFP6 ticked to compare with (from the Reference data tab's ECFP), each space shown as
  // its odor–odor similarity, on odors
  useEcfp() {
    Object.assign(this.o, { on: 'odors', show: 'sim', ecfpD: 6, spaces: [...new Set([...this.o.spaces, 'ecfp'])], calcs: null });
    this._changed();
  }

  // each time the tab is opened: datasets and reference datasets may have come or gone
  async load() {
    let ds, refs;
    try { [ds, refs] = await Promise.all([api('/api/datasets'), referenceList()]); } catch (e) {
      $('#compare-view').replaceChildren(msgBox('error', `Could not load the datasets: ${esc(e.message)}`));
      return;
    }
    this.datasets = ds.datasets;
    this.calcSets = ds.calculations || []; // (as Browse's)
    this.refs = refs.datasets.filter((r) => r.state === 'ok' && ((r.chemicals?.axis && r.chemicals.matched) || r.glomeruli?.axis || r.kcs?.axis));
    const ids = new Set(this.datasets.map((d) => d.id));
    this.o.picked = this.o.picked.filter((id) => ids.has(id));
    if (!this.o.calcs?.every((id) => ids.has(id)) || !this.o.picked.some((id) => this.o.calcs.includes(id))) this.o.calcs = null;
    this.o.spaces = this.o.spaces.filter((k) => k === 'ecfp' || this.refs.some((r) => `ref:${r.id}` === k));
    for (const [k, d] of this.modelData) if (d.error) { this.modelData.delete(k); this.modelRuns.delete(k); } // (tried again)
    this.renderList();
    await this.render();
  }

  invalidate() { this.data.clear(); this.unitData.clear(); this.memo.clear(); this.modelData.clear(); this.modelRuns.clear(); }

  // the model runs to compare, as the list on the left shows them
  _modelsHtml() {
    const ms = this.o.models;
    if (!ms.length) return '';
    const filters = (m) => Object.entries(MODEL_FILTERS).filter(([f]) => f !== 'responding' || m.nSpikes != null)
      .map(([f, label]) => `<option value="${f}"${m.filter === f ? ' selected' : ''}>${esc(f === 'responding' ? `KCs with ${m.nSpikes}+ spikes to some odor compared` : label)}</option>`).join('');
    const item = (m) => `<div class="ds-item cmp-item${m.shown ? ' active' : ''}"><label>
        <input type="checkbox" class="pick-model" data-key="${esc(m.key)}"${m.shown ? ' checked' : ''}>
        <span class="list-item"><span class="t">${esc(m.title)}</span>
          <span class="s"><a href="#models/${encodeURIComponent(m.id)}" title="Open it in the Models tab">Models tab</a> ·
            <button type="button" class="link" data-forget-model="${esc(m.key)}" title="Take it off this list">remove</button></span>
        </span></label>
        <div class="cmp-calc"><select data-model-filter="${esc(m.key)}" aria-label="Its KCs compared"
          title="Its KCs compared: a KC silent to every odor compared still changes a correlation (not cosine similarity)">${filters(m)}</select></div></div>`;
    return `<div class="list-section"><div class="list-group"><label>Models <span class="muted">(${ms.length})</span></label></div>${ms.map(item).join('')}</div>`;
  }

  renderList() {
    $$('#tab-compare .seg button').forEach((b) => b.classList.toggle('active', b.dataset.group === this.o.group));
    const list = $('#compare-list');
    if (!this.datasets) return;
    if (!this.datasets.length) { list.innerHTML = `${this._modelsHtml()}<div class="empty">Nothing uploaded yet. Use the Upload tab.</div>`; return; }
    const picked = new Set(this.o.picked);
    // (of the same recordings calculated otherwise, a menu of their calculations under it: `_calcControls`)
    const item = (d) => `<div class="ds-item cmp-item${picked.has(d.id) ? ' active' : ''}"><label>
        <input type="checkbox" class="pick" data-id="${d.id}"${picked.has(d.id) ? ' checked' : ''}>
        <span class="list-item">
          <span class="t">${datasetName(d)}</span>
          ${panelsLine(d, this.o.group)}
          <span class="s">${fliesText(d)}, ${d.n_units.toLocaleString()} ROIs, ${d.n_odors} odors${lastFlyText(d)}</span>
          <span class="s">#${d.id}, ${esc(d.uploader_name)}${uploadedText(d, this.o.group)}</span>
        </span></label>${d.calcs ? this._calcControls(d) : ''}</div>`;
    const head = (g) => {
      const all = g.datasets.every((d) => picked.has(d.id));
      return `<div class="list-group"><label><input type="checkbox" class="pick-group" data-ids="${g.datasets.map((d) => d.id).join(',')}"${all ? ' checked' : ''}>
        ${esc(g.label)} <span class="muted">(${g.datasets.length})</span></label></div>`;
    };
    // (one of the same recordings calculated otherwise, as in Browse: `listedDatasets`)
    const listed = filterByUnit(listedDatasets(this.datasets, this.calcSets), $('#compare-unit'), this.o.unit).map((d) => this._listedAs(d, picked));
    list.innerHTML = this._modelsHtml() + datasetGroups(listed, this.o.group)
      .map((g) => `<div class="list-section${g.diag ? ' diag' : ''}">${head(g)}${g.datasets.map(item).join('')}</div>`).join('');
    const n = this.o.picked.length, nm = this.o.models.filter((m) => m.shown).length;
    $('#compare-count').textContent = [n ? `${n} dataset${n === 1 ? '' : 's'}` : '', nm ? `${nm} model run${nm === 1 ? '' : 's'}` : '']
      .filter(Boolean).join(', ') + (n || nm ? ' shown' : '');
    this._syncClear();
  }

  // the datasets ticked (a set of their ids), in the order they are shown: oldest first
  _pick(picked) { this.o.picked = this.datasets.map((d) => d.id).filter((id) => picked.has(id)).reverse(); }

  // a listed entry of the same recordings calculated otherwise (`listedDatasets`) as the one of
  // them ticked (`listedAs`), else as the one chosen in its menu (`chosenCalcs`), else its default
  _listedAs(d, picked) {
    const c = d.calcs && !d.calcs.some((x) => picked.has(x.id)) && d.calcs.find((x) => x.id !== d.id && this.chosenCalcs.has(x.id));
    return c ? { ...c, created_at: d.created_at, calcs: d.calcs } : listedAs(d, (id) => picked.has(id));
  }

  // a listed entry's menu of its recordings' calculations, with Set Default Response Calc. as
  // in Browse (`calcControls`), and a button to compare them all side by side
  _calcControls(d) {
    const ids = d.calcs.map((c) => c.id).sort((a, b) => a - b).join(',');
    return `<div class="ds-calc cmp-calc">${calcControls(d, d.calcs, this.calcSets.find((s) => s.ids.includes(d.id))?.default,
      `<button type="button" class="btn" data-act="compare" data-ids="${ids}" data-id="${d.id}"
        title="Show every calculation of these recordings side by side, in place of everything else (this one ticked alone)"
        ><span>Compare All<br>Response Calcs.</span></button>`)}</div>`;
  }

  // a calculation chosen in an entry's menu (`ids`: its recordings'): ticked instead of the one
  // ticked, if one is (so shown instead), else listed instead
  _chooseCalc(id, ids) {
    for (const i of ids) this.chosenCalcs.delete(i);
    this.chosenCalcs.add(id);
    if (!ids.some((i) => this.o.picked.includes(i))) { this.renderList(); return; }
    const picked = new Set(this.o.picked.filter((i) => !ids.includes(i)));
    picked.add(id);
    this._pick(picked);
    this._changed();
  }

  // an entry's calculation made the default of its recordings (`saveDefaultCalc`), from its button
  async _setDefaultCalc(button) {
    const status = $('[data-role=status]', button.parentElement);
    button.disabled = true; // (until set, or not: one at a time)
    try { await saveDefaultCalc(+button.dataset.id, { datasets: this.datasets, calculations: this.calcSets }); } catch (e) {
      if (status.isConnected) setStatus(status, `Not set: ${e.message}`, 'error');
    } finally { if (button.isConnected) button.disabled = false; }
  }

  // the default calculations of sets of recordings saved (`saveDefaultCalc`, here or in Browse)
  calcsSaved(saved) {
    this.calcSets = withCalcSets(this.calcSets, saved);
    if (this.datasets) this.renderList();
  }

  // every calculation of some recordings (`ids`) side by side in place of everything else
  // (`_renderCalcs`), the one listed (`id`) ticked alone, until anything else is ticked or it is not
  async _compareCalcs(ids, id) {
    this.o.picked = [id];
    this.o.models = this.o.models.map((m) => ({ ...m, shown: false }));
    this.o.calcs = ids;
    this._save();
    this.renderList();
    await this.render();
    $('#cmp-pair-view')?.scrollIntoView({ block: 'start' });
  }

  // a dataset's data as Compare shows it: its odors (rows, by panel) by its glomeruli or ROIs
  // (by fly; those marked bad too), every trial averaged
  _datasetData(d) {
    return this._memo(`data:${d.id}:${display.lowerOdors}`, () => {
      const showOdor = odorShower(d.rows.map((r) => r.odor));
      return {
        meta: { ...colsMeta(d), row_label: 'odor', row_group_label: 'panel' },
        rows: d.rows.map((r) => ({ label: showOdor(r.odor), group: r.panel })), cols: d.all.cols.map((c) => ({ label: c.label, group: c.group, bad: c.bad })),
        values: d.all.values,
      };
    });
  }

  // Every calculation of some recordings (o.calcs) side by side, in place of everything else
  // (`_compareCalcs`): each unit by unit (a ROI of a fly, of glomeruli too: `?units=1`), as
  // Browse shows a dataset to start with (its ROIs as rows; the viewers' kind 'calcs', so
  // their transposing is kept apart), over the odors and ROIs all of them have, in the
  // first's order, and linked; each under its
  // number and calculation, the recordings' name over them all. seq: of the render
  async _renderCalcs(view, seq) {
    const ds = await Promise.all(this.o.calcs.map(async (id) => {
      if (!this.unitData.has(id)) {
        const d = this.data.get(id); // (of ROIs, already by unit)
        try { this.unitData.set(id, d?.kind === 'rois' ? d : compareDataset(await api(`/api/compare/datasets/${id}?units=1`))); } catch (e) {
          this.unitData.set(id, { id, error: e.message });
        }
      }
      return this.unitData.get(id);
    }));
    if (seq !== this._seq) return;
    this._stopP();
    this.pairs = [];
    this.pairRO.disconnect();
    const failed = ds.filter((d) => d.error);
    if (failed.length) {
      view.replaceChildren(...failed.map((d) => msgBox('error', `Dataset #${d.id} could not be shown: ${esc(d.error)}`)));
      return;
    }
    // the odors (by panel and name) and ROIs (by fly and name) all of them have, in the first's order
    const odorKey = (r) => `${r.panel ?? ''}\u0000${r.odor}`, unitKey = (c) => `${c.group}\u0000${c.label}`;
    const common = (keysOf) => { const others = ds.slice(1).map((d) => new Set(keysOf(d))); return keysOf(ds[0]).filter((k) => others.every((x) => x.has(k))); };
    const odors = common((d) => d.rows.map(odorKey)), units = common((d) => d.all.cols.map(unitKey));
    // (a ROI marked bad in any of them, in all, so that those hidden stay the same)
    const bad = new Set(ds.flatMap((d) => d.all.cols.filter((c) => c.bad).map(unitKey)));
    const section = document.createElement('section');
    section.className = 'cmp-block cmp-pair cmp-calcs';
    section.id = 'cmp-pair-view';
    const fewer = ds.some((d) => d.rows.length > odors.length || d.all.cols.length > units.length);
    section.innerHTML = `<h3 class="cmp-calcs-title">${esc(titleWithoutCalc(ds[0]))}</h3>
      <p class="muted small cmp-calcs-note">${odors.length && units.length ? `Every response calculation of these recordings, each its
        ${units.length.toLocaleString()} ROIs by its ${odors.length} odors${fewer ? ' (those all of them have)' : ''}, every trial averaged, as Browse
        shows them; rows and columns moved or removed, cell sizes, transposing and scrolling stay the same in all of them.`
        : `These calculations have no ${odors.length ? 'ROIs' : 'odors'} in common.`}</p>`;
    const used = new Set(), shows = [];
    if (odors.length && units.length) {
      const row = document.createElement('div');
      row.className = 'cmp-pair-row';
      const views = ds.map((d, k) => {
        // (its ROIs as rows, by fly, its odors as columns, by panel: as Browse shows them)
        const payload = this._memo(`calcsdata:${d.id}:${display.lowerOdors}:${this.o.calcs.join(',')}`, () => {
          const oi = new Map(d.rows.map((r, i) => [odorKey(r), i])), ui = new Map(d.all.cols.map((c, j) => [unitKey(c), j]));
          const os = odors.map((x) => oi.get(x)), us = units.map((x) => ui.get(x)), nC = d.all.cols.length, n = os.length, v = d.all.values;
          const values = new Float32Array(us.length * n);
          os.forEach((i, c) => { const at = i * nC; us.forEach((j, r) => { values[r * n + c] = v[at + j]; }); });
          const showOdor = odorShower(d.rows.map((r) => r.odor));
          return {
            meta: { kind: 'diverging', row_label: 'ROI', row_group_label: 'fly', col_label: 'odor', col_group_label: 'panel' },
            rows: us.map((j, r) => ({ label: d.all.cols[j].label, group: d.all.cols[j].group, bad: bad.has(units[r]) })),
            cols: os.map((i) => ({ label: showOdor(d.rows[i].odor), group: d.rows[i].panel })), values,
          };
        });
        const key = `calcs:${k}`;
        used.add(key);
        const v = this._viewer(key, payload, `#${d.id} ${d.title}`, `dataset_${d.id}_mean`,
          { kind: 'calcs', kc: isKcData(d.coding_unit), responseCalc: d.response_calc });
        const side = document.createElement('div');
        side.className = 'cmp-pair-side';
        side.innerHTML = `<div class="cmp-pair-cap" title="${esc(`#${d.id} ${d.title}`)}">#${d.id} ${esc(calcText(d) || 'response calculation not given')}</div>`;
        side.appendChild(v.el);
        row.appendChild(side);
        shows.push(v.show);
        return v;
      });
      for (const x of views) {
        x.viewer.linked = { others: views.filter((y) => y !== x).map((y) => y.viewer), cols: true };
        x.viewer.onShow = () => levelViewers(views);
      }
      this.pairs = [views];
      section.appendChild(row);
    }
    for (const key of [...this.blocks.keys()]) if (!used.has(key)) this.blocks.delete(key);
    view.replaceChildren(section);
    this.pairWidth = 0;
    this.pairRO.observe(section);
    shows.forEach((show) => show());
  }


  // ------------------------------------------------------------------- spaces
  _memo(key, make) {
    if (!this.memo.has(key)) this.memo.set(key, make());
    return this.memo.get(key);
  }

  // the chemicals (of the odor table) among a dataset's odors, each as the row (or rows)
  // of the concentration chosen: {ids, rows: [[row index]]}
  _chemicals(d) {
    const byId = new Map();
    d.rows.forEach((r, i) => { if (r.odor_id != null) byId.set(r.odor_id, [...(byId.get(r.odor_id) || []), i]); });
    const ids = [...byId.keys()];
    return {
      ids,
      rows: ids.map((id) => {
        const rows = byId.get(id);
        if (this.o.conc === 'mean') return rows;
        const concs = rows.map((i) => d.rows[i].log10_conc ?? -Infinity);
        const want = (this.o.conc === 'max' ? Math.max : Math.min)(...concs);
        return rows.filter((_, k) => concs[k] === want); // in more than one panel: all of them
      }),
    };
  }

  // A space of chemicals: {ids (of the odor table), sim (their similarities, ids × ids),
  // data: {vectors (each chemical's values), cols ({label} of each value), meta (as a
  // reference dataset's: kind, value_label, col_label)}, or null for none worth showing}.
  // A dataset's, by their responses (the mean of their rows, if more than one)
  _datasetSpace(d) {
    return this._memo(`ds:${d.id}:${this.o.metric}:${this.o.conc}`, () => {
      const { ids, rows } = this._chemicals(d), nC = d.cols.length;
      const vectors = rows.map((rs) => Float32Array.from({ length: nC }, (_, c) => {
        let sum = 0, n = 0;
        for (const i of rs) { const v = d.values[i * nC + c]; if (v === v) { sum += v; n++; } }
        return n ? sum / n : NaN;
      }));
      return {
        ids, sim: similarityMatrix(vectors, this.o.metric),
        data: { vectors, cols: d.cols.map((c) => ({ label: c.label, group: c.group })), meta: colsMeta(d) },
      };
    });
  }

  // a model run as compared (`modelDataset`'s, `m` of o.models): its KCs those of its filter, over the odors compared (the
  // rows of its chemicals, `_chemicals`, at the concentration chosen), as a dataset is (its id of its filter's key)
  _modelView(m) {
    const raw = this.modelData.get(m.id);
    if (!raw || raw.error) return raw && { ...raw, id: `model:${m.key}`, model: m, title: m.title };
    return this._memo(`modelview:${m.key}:${m.nSpikes}:${this.o.conc}`, () => {
      const nK = raw.cols.length, used = this._chemicals(raw).rows.flat(), keep = [];
      for (let k = 0; k < nK; k++) {
        let max = -Infinity;
        for (const o of used) if (raw.values[o * nK + k] > max) max = raw.values[o * nK + k];
        if (m.filter === 'all' || (m.filter === 'responding' && m.nSpikes != null ? max >= m.nSpikes : max > 0)) keep.push(k);
      }
      const nO = raw.rows.length, values = new Float32Array(nO * keep.length);
      for (let o = 0; o < nO; o++) keep.forEach((k, j) => { values[o * keep.length + j] = raw.values[o * nK + k]; });
      const cols = keep.map((k) => raw.cols[k]);
      return { ...raw, id: `model:${m.key}`, model: m, title: m.title, cols, values, all: { cols, values } };
    });
  }

  // a model run's (`_modelView`), as a dataset's, its data its spike counts
  _modelSpace(d) {
    return this._memo(`model:${d.id}:${this.o.metric}:${this.o.conc}`, () => {
      const sp = this._datasetSpace(d);
      return { ...sp, data: { ...sp.data, meta: { kind: 'sequential', scale: 'log', colormap: 'oklab-red', value_label: 'spike count', col_label: 'KC' }, kcs: true } };
    });
  }

  // a model run's (`_modelView`) of its KCs (by their IDs), by their spike counts to every odor of it, its data its KCs × its odors
  _modelKcSpace(d) {
    return this._memo(`modelkc:${d.id}:${this.o.metric}:${this.o.conc}`, () => {
      const nR = d.rows.length, nC = d.cols.length;
      const vectors = d.cols.map((_, c) => Float32Array.from({ length: nR }, (_, i) => d.values[i * nC + c]));
      return {
        ids: d.cols.map((c) => String(c.label)), sim: similarityMatrix(vectors, this.o.metric),
        data: { vectors, cols: d.rows.map((r) => ({ label: r.odor })),
          meta: { kind: 'sequential', scale: 'log', colormap: 'oklab-red', value_label: 'spike count', col_label: 'odor' } },
      };
    });
  }

  // a dataset's of glomeruli, by their responses (the mean of the flies with each) to every
  // odor of it, its data its glomeruli × its odors
  _datasetGlomSpace(d) {
    return this._memo(`dsglom:${d.id}:${this.o.metric}:${display.lowerOdors}`, () => {
      const nR = d.rows.length, nC = d.cols.length, showOdor = odorShower(d.rows.map((r) => r.odor));
      const vectors = d.cols.map((_, c) => Float32Array.from({ length: nR }, (_, i) => d.values[i * nC + c]));
      return {
        ids: d.cols.map((c) => c.label), sim: similarityMatrix(vectors, this.o.metric),
        data: { vectors, cols: d.rows.map((r) => ({ label: showOdor(r.odor) })), meta: { kind: 'diverging', col_label: 'odor' } },
      };
    });
  }

  // the panel of each of a dataset's odors: as in its file, else the one panel named in
  // its upload form (null if neither)
  _rowPanels(d) {
    const form = (this.datasets?.find((x) => x.id === d.id)?.panels || []).filter((p) => p.source === 'form');
    return d.rows.map((r) => r.panel ?? (form.length === 1 ? form[0].panel : null));
  }

  // the panels of datasets (loaded), by their names but for case: key -> {name (as first
  // written), ids (of the datasets with it)}, in the order they first come
  _panels(datasets) {
    const out = new Map();
    for (const d of datasets) {
      if (d.error) continue;
      for (const name of new Set(this._rowPanels(d).filter((p) => p != null))) {
        const key = name.trim().toLowerCase();
        if (!out.has(key)) out.set(key, { name, ids: [] });
        if (!out.get(key).ids.includes(d.id)) out.get(key).ids.push(d.id);
      }
    }
    return out;
  }

  // the panel compared on: the one chosen, if a dataset shown has it, else the one most of them have
  _panelKey(panels) {
    if (panels.has(this.o.panel)) return this.o.panel;
    let best = null;
    for (const [k, p] of panels) if (!best || p.ids.length > panels.get(best).ids.length) best = k;
    return best;
  }

  // a dataset's, of the odors of a panel (key), as presented: an odor of the odor table alone
  // by it and its concentration, anything else by how the data names it (but for case); by
  // their responses (the mean of their rows, if more than one), with `labels` (key -> as shown)
  _datasetPanelSpace(d, panel) {
    return this._memo(`dspanel:${d.id}:${panel}:${this.o.metric}:${display.lowerOdors}`, () => {
      const panels = this._rowPanels(d), showOdor = odorShower(d.rows.map((r) => r.odor)), byKey = new Map(), labels = new Map();
      d.rows.forEach((r, i) => {
        if (panels[i]?.trim().toLowerCase() !== panel) return;
        const key = r.odor_id != null ? `odor ${r.odor_id} @ ${r.log10_conc}` : `as named ${r.odor.trim().toLowerCase().replace(/\s+/g, ' ')}`;
        if (!byKey.has(key)) { byKey.set(key, []); labels.set(key, showOdor(r.odor)); }
        byKey.get(key).push(i);
      });
      const ids = [...byKey.keys()], nC = d.cols.length;
      const vectors = ids.map((k) => Float32Array.from({ length: nC }, (_, c) => {
        let sum = 0, n = 0;
        for (const i of byKey.get(k)) { const v = d.values[i * nC + c]; if (v === v) { sum += v; n++; } }
        return n ? sum / n : NaN;
      }));
      return {
        ids, labels, sim: similarityMatrix(vectors, this.o.metric),
        data: { vectors, cols: d.cols.map((c) => ({ label: c.label, group: c.group })), meta: colsMeta(d) },
      };
    });
  }

  // a reference dataset's, of its chemicals (on 'odors'), its glomeruli (on 'glomeruli') or its KCs (on 'kcs'),
  // by their values along its other axis (each once: of a glomerulus, the first of its rows
  // or columns; of a KC, the sum of its rows or columns, e.g. its claws; of an odor, those of its chemicals that are it merged as the dataset says,
  // `mergeVectors`); on odors, of a dataset with chemicals not in the Odors table too, only
  // along the items of that axis any of those in it are not 0 or missing in (`refSubset`). Of
  // distances between its chemicals (pairwise: its columns its rows), the negative of its own
  // values, whatever the similarity chosen for reference data
  _refSpace(given, on = 'odors') {
    if (given.pairwise && on === 'odors') return this._pairwiseSpace(given);
    return this._memo(`ref:${given.meta.id}:${on}:${this.o.refMetric}`, () => {
      const ref = on === 'odors' && canOnlyOdors(given) ? refSubset(given, { onlyOdors: true }) : given;
      const axis = refAxis(ref, on);
      const values = matrixValues(ref), nR = ref.rows.length, nC = ref.cols.length, onRows = axis === 'rows';
      const of = new Map();
      (onRows ? ref.rows : ref.cols).forEach((it, k) => {
        const id = on === 'odors' ? it.chem?.odor_id : on === 'kcs' ? it.kc : it.glomerulus;
        if (id == null) return;
        if (!of.has(id)) of.set(id, []);
        of.get(id).push(onRows ? values.subarray(k * nC, (k + 1) * nC) : Float32Array.from({ length: nR }, (_, r) => values[r * nC + k]));
      });
      const ids = [...of.keys()], how = on === 'odors' ? ref.chemicals.merge || 'mean' : on === 'kcs' ? 'sum' : 'first';
      const vectors = ids.map((id) => mergeVectors(of.get(id), how));
      const m = ref.meta;
      return {
        ids, sim: similarityMatrix(vectors, this.o.refMetric),
        data: { vectors, cols: (onRows ? ref.cols : ref.rows).map((it) => ({ label: it.label })),
          meta: { kind: m.kind, value_label: m.value_label, scale: m.scale, col_label: (onRows ? m.col_label : m.row_label) || (onRows ? 'column' : 'row') },
          kcs: on === 'glomeruli' && kcAxisOf(ref) != null }, // (its other axis then, the columns of its data)
      };
    });
  }

  _pairwiseSpace(ref) {
    return this._memo(`refpair:${ref.meta.id}`, () => {
      const values = matrixValues(ref), n = ref.rows.length;
      const keep = [], ids = [];
      ref.rows.forEach((it, k) => { const id = it.chem?.odor_id; if (id != null && !ids.includes(id)) { ids.push(id); keep.push(k); } });
      const m = ids.length, sim = new Float32Array(m * m);
      keep.forEach((a, i) => keep.forEach((b, j) => { const v = values[a * n + b]; sim[i * m + j] = v === v ? -v : NaN; }));
      const vectors = keep.map((a) => Float32Array.from(keep, (b) => values[a * n + b]));
      const m0 = ref.meta;
      return { ids, sim, data: { vectors, cols: keep.map((k) => ({ label: ref.rows[k].label })),
        meta: { kind: m0.kind, distance: true, value_label: m0.value_label, col_label: m0.col_label || 'chemical' } } };
    });
  }

  // chemical structure's: their fingerprints' bits, not worth showing as data
  _ecfpSpace(fp) {
    return this._memo(`ecfp:${fp.diameter}:${Object.keys(fp.fingerprints).length}`, () => {
      const ids = Object.keys(fp.fingerprints).map(Number);
      return { ids, sim: similarityMatrix(ids.map((id) => fp.fingerprints[id]), null, tanimoto), data: null };
    });
  }

  // an odor of the odor table as a row of a matrix, labelled by its name (the viewer can
  // show its abbreviation instead), from the datasets and reference datasets loaded
  _chemRows(datasets) {
    const chems = new Map();
    for (const d of datasets) for (const r of d.rows || []) if (r.odor_id != null && r.chem) chems.set(r.odor_id, r.chem);
    for (const ref of this.refData.values()) {
      for (const it of [...ref.rows, ...ref.cols]) if (it.chem?.name && !chems.has(it.chem.odor_id)) chems.set(it.chem.odor_id, it.chem);
    }
    return (id) => {
      const c = chems.get(id);
      return c?.name ? { label: c.name, chem: { name: c.name, abbrev: c.abbrev, cid: c.cid } } : { label: `odor ${id}` };
    };
  }

  _spaceTitle(key) {
    if (key === 'ecfp') return `ECFP${this.o.ecfpD} fingerprints`;
    return this.refs.find((r) => `ref:${r.id}` === key)?.title || key;
  }

  // the reference datasets that can be compared to on what the page compares on
  _refsOn() {
    const on = this.o.on;
    return on === 'panel' ? [] : this.refs.filter((r) => (on === 'odors' ? r.chemicals?.axis && r.chemicals.matched : refAxis(r, on)));
  }

  // the spaces compared to (of those chosen, those of what the page compares on), loaded:
  // [{key, title, space, note, simLabel}]
  async _spaces() {
    const out = [], on = this.o.on, refs = new Set(this._refsOn().map((r) => `ref:${r.id}`));
    for (const key of this.o.spaces.filter((k) => (k === 'ecfp' ? on === 'odors' : refs.has(k)))) {
      try {
        if (key === 'ecfp') {
          const fp = await this._fingerprints();
          out.push({ key, title: this._spaceTitle(key), space: this._ecfpSpace(fp), note: 'their Jaccard similarity (1 − Jaccard distance)',
            simLabel: 'Jaccard similarity' });
        } else {
          const id = key.slice(4);
          if (!this.refData.has(id)) this.refData.set(id, await api(`/api/reference/${encodeURIComponent(id)}`));
          const ref = this.refData.get(id);
          const axis = refAxis(ref, on);
          const along = axis === 'rows' ? ref.meta.col_label || 'columns' : ref.meta.row_label || 'rows';
          if (ref.pairwise && on === 'odors') {
            const what = ref.meta.value_label || 'distance';
            out.push({ key, title: ref.meta.title, space: this._refSpace(ref, on), note: `its own values between them, negated (${what}: the nearer, the more alike)`,
              simLabel: `−(${what})` });
            continue;
          }
          const simLabel = SIMILARITIES[this.o.refMetric].label;
          out.push({ key, title: ref.meta.title, space: this._refSpace(ref, on), note: `by their values across its ${along}, ${simLabel}`, simLabel });
        }
      } catch (e) {
        out.push({ key, title: this._spaceTitle(key), error: e.message });
      }
    }
    return out;
  }

  async _fingerprints() {
    const d = this.o.ecfpD;
    if (!this.ecfp.has(d)) this.ecfp.set(d, await api(`/api/compare/ecfp?diameter=${d}`));
    return this.ecfp.get(d);
  }

  // ------------------------------------------------------------------- render
  // the options: the spaces to compare to, each with how many of the odors (or glomeruli) shown it has;
  // on a panel, the panels of the datasets shown to choose from (`_panels`) instead, `panel` chosen
  _renderOptions(shown, panels = null, panel = null) {
    const on = this.o.on, N = ON[on];
    $('#cmp-rsa').checked = !!this.o.rsa;
    for (const [id, key] of [['#cmp-on', 'on'], ['#cmp-metric', 'metric'], ['#cmp-ref-metric', 'refMetric'], ['#cmp-show', 'show'], ['#cmp-conc', 'conc'],
      ['#cmp-rsa-method', 'rsaMethod'], ['#cmp-boot-n', 'bootN'], ['#cmp-p-by', 'pBy']]) $(id).value = this.o[key];
    $('#cmp-show option[value=sim]').textContent = `its ${N.sim}`;
    $('#cmp-sim-head').textContent = N.sim[0].toUpperCase() + N.sim.slice(1);
    for (const [id, note] of [['#cmp-show-note', N.show], ['#cmp-sim-note', N.simNote], ['#cmp-match-note', N.match],
      ['#cmp-pair-note', `Two or more of the spaces shown next to each other, over the ${N.many} all of them have, in one order, each row level `
        + "with the others' (and each column, where they have the same); or click a cell of the correlations between similarities, for its two."]]) $(id).textContent = note;
    $('#cmp-conc-opt').hidden = on !== 'odors';
    $('#cmp-ref-metric-opt').hidden = on === 'panel';
    if (on === 'odors') {
      $('#cmp-shown').textContent = shown.size
        ? `The datasets shown have ${shown.size} odor${shown.size === 1 ? '' : 's'} of the odor table (by themselves, not mixed).`
        : 'No odors of the odor table shown yet.';
    } else if (on === 'panel') {
      const p = panels.get(panel), n = p?.ids.length;
      $('#cmp-shown').textContent = p ? `${n} of the datasets shown ${n === 1 ? 'has' : 'have'} ${p.name}, with ${shown.size} odor${shown.size === 1 ? '' : 's'} of it in all.`
        : N.none;
      const option = ([k, q]) => `<option value="${esc(k)}"${k === panel ? ' selected' : ''}>${esc(q.name)} (${q.ids.length} dataset${q.ids.length === 1 ? '' : 's'})</option>`;
      $('#cmp-spaces').innerHTML = (panels.size ? `<label class="opt">Panel <select id="cmp-panel">${[...panels].map(option).join('')}</select></label>` : '')
        + '<p class="muted small">Only datasets are compared on a panel\'s odors: reference data and chemical structure, on odors (of the odor table).</p>';
      return;
    } else if (on === 'kcs') {
      $('#cmp-shown').textContent = shown.size ? `The model runs shown have ${shown.size.toLocaleString()} KC${shown.size === 1 ? '' : 's'}.`
        : "No KCs shown yet: tick model runs on the left (a model's Compare button in the Models tab lists it there).";
    } else {
      $('#cmp-shown').textContent = shown.size ? `The datasets of glomeruli shown have ${shown.size} glomerul${shown.size === 1 ? 'us' : 'i'}.`
        : 'No glomeruli shown yet: tick datasets of glomeruli on the left.';
    }
    // (each once: a reference dataset can have several rows or columns of one chemical)
    const overlap = (given) => {
      const ids = [...new Set(given)];
      if (!shown.size) return `<span class="overlap">it has ${ids.length.toLocaleString()} ${N.many}</span>`;
      const n = ids.filter((id) => shown.has(id)).length;
      return `<span class="overlap${n < 3 && (this.o.picked.length || this.o.models.some((m) => m.shown)) ? ' few' : ''}">${n.toLocaleString()} of the ${shown.size.toLocaleString()} ${N.many} shown${ids.length ? ` (it has ${ids.length.toLocaleString()})` : ''}</span>`;
    };
    const fp = this.ecfp.get(this.o.ecfpD);
    const checked = (key) => (this.o.spaces.includes(key) ? ' checked' : '');
    // (grouped as in the Reference data tab; a group's ticked ones counted by its name)
    const entry = (key, group, html) => ({ group, html, note: checked(key) ? 'ticked' : null });
    const entries = on !== 'odors' ? [] : [entry('ecfp', ECFP_GROUP, `<div class="space"><label class="check"><input type="checkbox" data-space="ecfp"${checked('ecfp')}> Chemical structure:
        ECFP fingerprints, by their Jaccard similarity (1 − Jaccard distance)</label>
        <label class="opt">Diameter <input type="number" id="cmp-ecfp-d" min="0" max="12" step="2" value="${this.o.ecfpD}"> (ECFP${this.o.ecfpD})</label>
        ${fp ? overlap(Object.keys(fp.fingerprints).map(Number)) : '<span class="overlap">…</span>'}</div>`)];
    const refs = this._refsOn();
    for (const r of refs) {
      entries.push(entry(`ref:${r.id}`, r.group, `<div class="space"><label class="check"><input type="checkbox" data-space="ref:${esc(r.id)}"${checked(`ref:${r.id}`)}> ${esc(r.title)}</label>
        ${overlap((on === 'odors' ? r.chemicals.odor_ids : on === 'kcs' ? r.kcs.ids : r.glomeruli.names) || [])}${on === 'odors' && r.stereo
          ? `<a class="overlap few" href="#reference/${esc(r.id)}" title="Which, in the Reference data tab">⚠ ${esc(r.stereo)}</a>` : ''}</div>`));
    }
    const active = document.activeElement?.id === 'cmp-ecfp-d', box = $('#cmp-spaces');
    box.innerHTML = refGroupsHtml(entries, 'compare', 'space-group') + (refs.length ? '' : `<p class="muted small">${esc(N.none)}</p>`);
    wireRefGroups(box, 'compare');
    if (active) $('#cmp-ecfp-d').focus();
  }

  // the menus of the spaces side by side, of those shown (two, and any more added), and a
  // button to add another
  _renderPairOptions(all) {
    const keys = [...this.o.pair, null, null].slice(0, Math.max(2, this.o.pair.length));
    const menu = (k) => `<select data-side="${k}" aria-label="Space ${k + 1}"><option value="">—</option>${all.map((s) =>
      `<option value="${esc(s.key)}"${keys[k] === s.key ? ' selected' : ''}>${esc(s.title)}</option>`).join('')}</select>`;
    $('#cmp-pair').innerHTML = keys.map((_, k) => `<div class="cmp-side-opt"><label class="opt">${k ? 'and ' : ''}${menu(k)}</label>${k > 1
      ? `<button type="button" class="link" data-unside="${k}" title="Show one fewer side by side">remove</button>` : ''}</div>`).join('')
      + '<button type="button" class="btn small" data-role="add-side" title="Show one more side by side">Add another</button>';
  }

  // a viewer of the page, kept while it is shown again (by key): on its own (fitted to what
  // it shows) until linked again. cells: its own cell size to start with, table: the CSV its
  // export menu offers (else the matrix as shown), onCellClick: as the heatmap's, responseCalc:
  // of a dataset's responses, how they were calculated (its colorbar's label), kind: of the
  // viewer ('calcs' for the calculations of some recordings side by side: transposed apart)
  _viewer(key, payload, title, fileStem, { cells = null, table = null, onCellClick = null, kc = false, responseCalc = null, kind = 'compare' } = {}) {
    let b = this.blocks.get(key);
    if (!b) {
      const el = document.createElement('div');
      el.className = 'cmp-viewer';
      $('#compare-view').appendChild(el); // attached, to be measured
      b = { el, viewer: new MatrixViewer(el, { kind, cells }) };
      $('[data-export=csv]', b.viewer.toolbar).hidden = false;
      this.blocks.set(key, b);
    }
    const v = b.viewer;
    v.tableExport = table;
    v.heatmap.options.onCellClick = onCellClick;
    v.linked = null;
    v.heatmap.mark = null;
    v.heatmap.options.minHeaderH = 0;
    v.toolbar.style.minHeight = '';
    v.onShow = () => fitViewer(b.el, v);
    return { el: b.el, viewer: v, show: () => v.setGenericData(payload, { title, fileStem, kind, kc, responseCalc }) };
  }

  // a block of the page: a viewer under its title
  _block(key, title, sub, payload, fileStem, opts = {}) {
    const b = this._viewer(key, payload, title, fileStem, opts);
    const section = document.createElement('section');
    section.className = 'cmp-block';
    section.innerHTML = `<div class="cmp-head"><h3>${esc(title)}</h3>${sub ? `<span class="muted">${sub}</span>` : ''}</div>`;
    section.appendChild(b.el);
    return { section, show: b.show };
  }

  async render() {
    const seq = ++this._seq, view = $('#compare-view'), models = this.o.models.filter((m) => m.shown);
    $('#compare-empty').hidden = !!this.o.picked.length || !!models.length;
    await Promise.all([...new Map(models.filter((m) => !this.modelData.has(m.id)).map((m) => [m.id, m])).values()].map(async (m) => {
      try {
        if (!this.modelRuns.has(m.id)) this.modelRuns.set(m.id, await api(`/api/models/run?id=${encodeURIComponent(m.id)}`));
        this.modelData.set(m.id, modelDataset(m, this.modelRuns.get(m.id)));
      } catch (e) { this.modelData.set(m.id, { id: `model:${m.id}`, model: m, title: m.title, error: e.message }); }
    }));
    await Promise.all(this.o.picked.filter((id) => !this.data.has(id)).map(async (id) => {
      try { this.data.set(id, compareDataset(await api(`/api/compare/datasets/${id}`))); } catch (e) { this.data.set(id, { id, error: e.message }); }
    }));
    const on = this.o.on, N = ON[on];
    if (on === 'odors') try { await this._fingerprints(); } catch { /* said so when compared to */ }
    const spaces = await this._spaces();
    if (seq !== this._seq) return;
    // the model runs shown (first, as listed), as datasets
    const datasets = [...models.map((m) => this._modelView(m)), ...this.o.picked.map((id) => this.data.get(id))];
    // on a panel: those of the datasets shown, and the one compared on
    const panels = on === 'panel' ? this._panels(datasets) : null, panel = panels && this._panelKey(panels), pname = panel && panels.get(panel).name;
    this.panel = panel;
    // what is compared on, of the datasets shown: their odors of the odor table, the odors of the panel, or their glomeruli
    const shown = new Set(on === 'odors' ? datasets.flatMap((d) => (d.rows || []).filter((r) => r.odor_id != null).map((r) => r.odor_id))
      : on === 'panel' ? datasets.flatMap((d) => (panel && panels.get(panel).ids.includes(d.id) ? this._datasetPanelSpace(d, panel).ids : []))
        : on === 'kcs' ? datasets.flatMap((d) => (d.model && !d.error ? d.cols.map((c) => String(c.label)) : []))
          : datasets.flatMap((d) => (d.kind === 'glomeruli' ? d.cols.map((c) => c.label) : [])));
    this._renderOptions(shown, panels, panel);
    // every space shown: the datasets by what was recorded (ORNs, PNs, KCs...), by their
    // full names those that would share one, then the spaces compared to
    const metric = SIMILARITIES[this.o.metric].label, show = this.o.show;
    const loaded = datasets.filter((d) => !d.error && (on === 'odors' || (on === 'panel' ? !!panel && panels.get(panel).ids.includes(d.id)
      : on === 'kcs' ? !!d.model : d.kind === 'glomeruli')));
    const short = loaded.map(neuralSpaceName);
    const all = [
      ...loaded.map((d, i) => {
        if (d.model) return { key: d.id, title: d.title, space: on === 'kcs' ? this._modelKcSpace(d) : this._modelSpace(d), simLabel: metric, responseCalc: d.response_calc };
        const full = `#${d.id} ${d.title}`;
        return { key: `ds:${d.id}`, title: short.filter((n) => n === short[i]).length > 1 ? full : short[i], fullTitle: full,
          space: on === 'odors' ? this._datasetSpace(d) : on === 'panel' ? this._datasetPanelSpace(d, panel) : this._datasetGlomSpace(d), simLabel: metric,
          responseCalc: d.response_calc };
      }),
      ...spaces.filter((s) => !s.error),
    ];
    this.all = all;
    this._renderPairOptions(all);
    const rowOf = on === 'odors' ? this._chemRows(datasets) : on === 'panel' ? this._panelRows(loaded, panel) : on === 'kcs' ? this._kcRows(loaded)
      : (g) => ({ label: g });
    const state = this._stateKey();
    if (this.o.calcs) { await this._renderCalcs(view, seq); return; }

    const parts = [], shows = [], used = new Set();
    const block = (key, ...args) => { used.add(key); const b = this._block(key, ...args); parts.push(b.section); shows.push(b.show); return b.section; };
    const info = (html) => parts.push(msgBox('info', html));
    // how alike the similarities of each two spaces are
    if (this.o.rsa && all.length < 2) {
      info(on === 'panel' ? `Show two datasets with ${pname ? esc(pname) : 'a panel in common'} to correlate their similarities.`
        : 'Show two datasets, or one and a space to compare it to (on the right), to correlate their similarities.');
    } else if (this.o.rsa) {
      const method = this.o.rsaMethod === 'spearman' ? 'Spearman' : 'Pearson', job = this._rsaP(all);
      const table = () => this._rsaCsv(all, method, job), onCellClick = (cell) => this._openPair(cell);
      // the correlations, and their p-values to the right
      const row = document.createElement('div');
      row.className = 'cmp-row';
      row.append(
        block('rsa', 'Between similarities', `${method} correlation of each two spaces' ${N.one}–${N.one} similarities (${esc(metric)}${on === 'panel'
          ? '' : ` within datasets, ${esc(SIMILARITIES[this.o.refMetric].label)} within reference data`}), over the pairs of ${N.many} both have. Click a
          cell to see its two spaces side by side.`, ...this._rsa(all, method), { cells: [84, 40], table, onCellClick }),
        block('rsa-p', 'Their p-values', `Two-sided ${job.unit === 'permute'
          ? `permutation p of each correlation against 0 (${job.resamplings.toLocaleString()} permutations of one space's ${N.many}:
            a <a href="https://en.wikipedia.org/wiki/Mantel_test" target="_blank" rel="noopener">Mantel test</a>)`
          : `bootstrap p of each correlation against 0 (${job.resamplings.toLocaleString()} resamplings of the
            ${job.unit === 'odors' ? `${N.many}, with replacement)` : `pairs of ${N.many}, with replacement: these can be far too small, see on the right)`}`},
          <a href="${HOLM_URL}" target="_blank" rel="noopener">Holm–Bonferroni</a> adjusted for the ${job.pairs.length} pair${job.pairs.length === 1 ? '' : 's'}
          of spaces (more on the right); * below 0.05. <span class="cmp-status"></span>`,
        job.payload, 'similarities_correlated_p', { cells: [84, 40], table, onCellClick }));
      parts.splice(-2, 2, row);
      job.status = $('.cmp-status', row);
      this._pStatus(job);
    }
    if (!this.o.rsa || all.length < 2) this._stopP();
    // some of them side by side
    this.pairs = [];
    this.pairRO.disconnect();
    const pair = this._pairSection(all, rowOf, used, shows);
    if (pair) parts.push(pair);
    for (const s of spaces.filter((x) => x.error)) parts.push(msgBox('error', `${esc(s.title)} could not be compared to: ${esc(s.error)}`));
    for (const d of datasets) {
      if (d.model) { this._modelBlocks(d, block, info, parts); continue; }
      if (d.error) { parts.push(msgBox('error', `Dataset #${d.id} could not be shown: ${esc(d.error)}`)); continue; }
      if (on === 'panel') {
        if (!loaded.includes(d)) {
          info(`#${d.id} ${esc(d.title)}: ${this._rowPanels(d).some((p) => p != null) ? `it does not have ${esc(pname)}`
            : 'no panel is named in its file or its upload form'}, so it is left out when comparing on a panel's odors.`);
          continue;
        }
        // the panel's odors it has (rows) by its glomeruli or ROIs, or their similarities
        const s = all.find((x) => x.key === `ds:${d.id}`), ids = s.space.ids, stem = pname.replace(/\W+/g, '_');
        const across = d.kind === 'glomeruli' ? `${d.cols.length} glomeruli, each the mean of the flies with it` : roisLeft(d);
        if (show !== 'sim') {
          block(`dsp:${d.id}`, `#${d.id} ${d.title}`, `${esc(d.coding_unit || '')}: the ${ids.length} odors of ${esc(pname)} it has × ${across}; every trial averaged`,
            this._memo(`panelvals:${d.id}:${state}`, () => spaceData(s, ids, rowOf, 'odor', false)), `dataset_${d.id}_${stem}_mean`,
            { responseCalc: d.response_calc });
        } else {
          block(`simp:${d.id}`, `#${d.id} ${d.title}: odor–odor similarity`, `${metric} of their responses across its ${d.kind === 'glomeruli' ? 'glomeruli' : 'ROIs'};
            the ${ids.length} odors of ${esc(pname)} it has`,
          this._memo(`panelsims:${d.id}:${state}`, () => spaceSims(s, ids, rowOf, 'odor', false)), `dataset_${d.id}_${stem}_similarity`);
        }
        continue;
      }
      if (on === 'kcs') {
        info(`#${d.id} ${esc(d.title)}: its ROIs are not KCs of a connectome (with body IDs), so it is left out when comparing on KCs.`);
        continue;
      }
      if (on === 'glomeruli') {
        if (d.kind !== 'glomeruli') { info(`#${d.id} ${esc(d.title)}: its ROIs are not glomeruli, so it is left out when comparing on glomeruli.`); continue; }
        // its glomeruli (rows) by its odors, or their similarities
        const s = { space: this._datasetGlomSpace(d), simLabel: metric }, ids = s.space.ids;
        if (show !== 'sim') {
          block(`dsg:${d.id}`, `#${d.id} ${d.title}`, `${esc(d.coding_unit || '')}: ${ids.length} glomeruli, each the mean of the flies with it, × ${d.rows.length} odors;
            every trial averaged`, this._memo(`glomdata:${d.id}:${display.lowerOdors}`, () => spaceData(s, ids, rowOf, 'glomerulus')),
          `dataset_${d.id}_mean_by_glomerulus`, { responseCalc: d.response_calc });
        } else {
          block(`simg:${d.id}`, `#${d.id} ${d.title}: glomerulus–glomerulus similarity`, `${metric} of their responses across its ${d.rows.length} odors`,
            this._memo(`glomsim:${d.id}:${this.o.metric}`, () => spaceSims(s, ids, rowOf, 'glomerulus')), `dataset_${d.id}_glomerulus_similarity`);
        }
        continue;
      }
      const what = d.kind === 'glomeruli' ? `${d.cols.length} glomeruli, each the mean of the flies with it` : roisLeft(d);
      const sub = `${esc(d.coding_unit || '')}: ${d.rows.length} odors × ${what}; every trial averaged`;
      const showOdor = odorShower(d.rows.map((r) => r.odor));
      if (show !== 'sim') {
        const shownSub = d.nBad ? `${esc(d.coding_unit || '')}: ${d.rows.length} odors × ${d.all.cols.length.toLocaleString()} ROIs, ${d.nBad.toLocaleString()}
          of them marked bad (left out of every comparison); every trial averaged` : sub;
        block(`ds:${d.id}`, `#${d.id} ${d.title}`, shownSub, this._datasetData(d), `dataset_${d.id}_mean`,
          { kc: d.kind === 'rois' && isKcData(d.coding_unit), responseCalc: d.response_calc });
      }
      if (show !== 'data') {
        block(`sim:${d.id}`, `#${d.id} ${d.title}: odor–odor similarity`, `${metric} of their responses across its ${d.kind === 'glomeruli' ? 'glomeruli' : 'ROIs'}`,
          this._memo(`simdata:${d.id}:${this.o.metric}:${display.lowerOdors}`, () => {
            const nC = d.cols.length, rows = d.rows.map((_, i) => d.values.subarray(i * nC, (i + 1) * nC));
            const labels = d.rows.map((r) => ({ label: showOdor(r.odor), group: r.panel }));
            return { meta: { kind: 'diverging', row_label: 'odor', col_label: 'odor', value_label: metric }, rows: labels, cols: labels.map((l) => ({ label: l.label })),
              values: similarityMatrix(rows, this.o.metric), square: true };
          }), `dataset_${d.id}_similarity`);
      }
    }
    // each space compared to, over the odors (or glomeruli) shown it has: its data (if it
    // has any worth showing), its similarities
    for (const s of spaces.filter((x) => !x.error)) {
      const has = new Set(s.space.ids), ids = [...shown].filter((id) => has.has(id)), stem = s.key.replace(/\W+/g, '_');
      if (ids.length < 2) { parts.push(msgBox('info', `${esc(s.title)}: ${ids.length ? 'only one' : 'none'} of the ${N.many} shown.`)); continue; }
      const data = s.space.data;
      if (show !== 'sim' && data) {
        const sub = `the ${ids.length} of the ${N.many} shown it has, by its ${data.meta.col_label}${data.meta.value_label ? ` (${data.meta.value_label})` : ''}`;
        block(`spacedata:${s.key}`, s.title, esc(sub), this._memo(`spacevals:${s.key}:${state}:${ids.join(',')}`, () => spaceData(s, ids, rowOf, N.one)),
          `${stem}_data`);
      }
      if (show !== 'data' || !data) {
        block(`space:${s.key}`, `${s.title}: ${N.sim}`, esc(`${s.note}; the ${ids.length} of the ${N.many} shown it has`),
          this._memo(`spacesims:${s.key}:${state}:${ids.join(',')}`, () => spaceSims(s, ids, rowOf, N.one)), `${stem}_similarity`);
      }
    }
    for (const key of [...this.blocks.keys()]) if (!used.has(key)) this.blocks.delete(key);
    view.replaceChildren(...parts);
    shows.forEach((show) => show());
  }

  // a model run's blocks (`render`'s): its spike counts (odors × KCs) or their odor–odor
  // similarity, as a dataset's are shown; on anything but odors, why it is left out
  _modelBlocks(d, block, info, parts) {
    if (d.error) { parts.push(msgBox('error', `${esc(d.title)} could not be shown: ${esc(d.error)}`)); return; }
    const on = this.o.on;
    if (on !== 'odors' && on !== 'kcs') {
      info(`${esc(d.title)}: a model's responses are compared on odors (of the odor table) or its KCs alone, so it is left out when comparing on
        ${on === 'panel' ? "a panel's odors" : 'glomeruli'}.`);
      return;
    }
    const metric = SIMILARITIES[this.o.metric].label, stem = `model_${d.title}`.replace(/[^\w.-]+/g, '_');
    if (on === 'kcs') {
      // its KCs (rows, by their IDs) by its odors, or their similarities
      const s = { space: this._modelKcSpace(d), simLabel: metric }, ids = s.space.ids, rowOf = this._kcRows([d]);
      if (this.o.show !== 'sim') {
        block(`kc${d.id}`, d.title, `KCs (model): ${ids.length.toLocaleString()} KCs, ${esc(modelKcs(d.model))} (of its ${d.nKcs.toLocaleString()}), × ${d.rows.length}
          odors; spike counts`, this._memo(`modelkcdata:${d.id}:${this.o.conc}`, () => spaceData(s, ids, rowOf, 'KC', false)), `${stem}_spike_counts_by_kc`);
      }
      if (this.o.show !== 'data') {
        block(`kcsim${d.id}`, `${d.title}: KC–KC similarity`, `${esc(metric)} of their spike counts across its ${d.rows.length} odors`,
          this._memo(`modelkcsim:${d.id}:${this.o.metric}:${this.o.conc}`, () => spaceSims(s, ids, rowOf, 'KC', false)), `${stem}_kc_similarity`);
      }
      return;
    }
    const rows = d.rows.map((r) => ({ label: r.odor })); // (as a dataset's: as named in its file)
    if (this.o.show !== 'sim') {
      block(d.id, d.title, `KCs (model): ${d.rows.length} odors × ${d.cols.length.toLocaleString()} KCs, ${esc(modelKcs(d.model))} (of its
        ${d.nKcs.toLocaleString()}); spike counts`, this._memo(`modeldata:${d.id}:${this.o.conc}`, () => ({
        meta: { kind: 'sequential', scale: 'log', colormap: 'oklab-red', value_label: 'spike count', row_label: 'odor', col_label: 'KC' },
        rows, cols: d.cols, values: d.values, kcAxis: 'cols',
      })), `${stem}_spike_counts`);
    }
    if (this.o.show !== 'data') {
      block(`sim${d.id}`, `${d.title}: odor–odor similarity`, `${esc(metric)} of their spike counts across its KCs (${esc(modelKcs(d.model))})`,
        this._memo(`modelsim:${d.id}:${this.o.metric}:${this.o.conc}`, () => {
          const nC = d.cols.length, vectors = d.rows.map((_, i) => d.values.subarray(i * nC, (i + 1) * nC));
          return { meta: { kind: 'diverging', row_label: 'odor', col_label: 'odor', value_label: metric }, rows, cols: rows,
            values: similarityMatrix(vectors, this.o.metric), square: true };
        }), `${stem}_similarity`);
    }
  }

  // what every space's similarities (and so the correlations between them) depend on, but which spaces
  _stateKey() {
    const o = this.o;
    return `${o.on}:${o.metric}:${o.refMetric}:${o.conc}:${o.ecfpD}` + (o.on === 'panel' ? `:${this.panel}:${display.lowerOdors}` : '');
  }

  // an odor of the panel (by its key in `_datasetPanelSpace`) as a row, labelled as the
  // first of the datasets with it shows it
  _panelRows(datasets, panel) {
    const labels = new Map();
    for (const d of datasets) for (const [k, l] of this._datasetPanelSpace(d, panel).labels) if (!labels.has(k)) labels.set(k, l);
    return (key) => ({ label: labels.get(key) ?? key });
  }

  // a KC (by its ID) as a row, labelled by its ID, grouped by its type, as the first of the model runs with it (`datasets`) has it
  _kcRows(datasets) {
    const types = new Map();
    for (const d of datasets) {
      const run = d.model && this.modelRuns.get(d.model.id), groups = run?.kcs?.groups;
      if (groups) run.kcs.labels.forEach((id, k) => { if (!types.has(String(id))) types.set(String(id), groups[k]); });
    }
    return (id) => ({ label: id, group: types.get(id) ?? null });
  }

  // Spaces side by side (o.pair: two or more): the odors (or glomeruli) all have, in one order
  // (that of the first dataset of them, else of the first), each as its data or its
  // similarities (o.show), their viewers linked, so their rows stay level. A section, or null
  // if none is chosen; its viewers' keys added to `used`, their shows to `shows`. rowOf: an
  // odor's (or glomerulus's) row
  _pairSection(all, rowOf, used, shows) {
    const N = ON[this.o.on];
    if (!this.o.pair.some(Boolean)) return null;
    const section = document.createElement('section');
    section.className = 'cmp-block cmp-pair';
    section.id = 'cmp-pair-view';
    section.innerHTML = `<div class="cmp-head"><h3>Side by side</h3><span class="muted"></span>
      <button type="button" class="btn small" data-role="close">Close</button></div>`;
    $('[data-role=close]', section).addEventListener('click', () => { this.o.pair = [null, null]; this._changed(); });
    const sub = $('.cmp-head .muted', section);
    const chosen = [...new Set(this.o.pair)].map((k) => all.find((s) => s.key === k)).filter(Boolean);
    if (chosen.length < 2) {
      sub.textContent = 'Choose two or more of the spaces shown (on the right), or click a cell of the correlations between similarities.';
      return section;
    }
    const first = chosen.find((s) => s.key.startsWith('ds:')) || chosen[0], others = chosen.filter((s) => s !== first).map((s) => new Set(s.space.ids));
    const ids = first.space.ids.filter((id) => others.every((has) => has.has(id)));
    const titles = `${chosen.slice(0, -1).map((s) => s.title).join(', ')} and ${chosen.at(-1).title}`, two = chosen.length === 2;
    if (ids.length < 2) {
      sub.textContent = `${titles} have ${ids.length ? `only one ${N.one}` : `no ${N.many}`} in common.`;
      return section;
    }
    sub.textContent = `${titles}: the ${ids.length} ${N.many} ${two ? 'both' : 'all'} have, in the order of ${first.title}. Rows moved or removed,
      cell sizes, transposing and scrolling stay the same in ${two ? 'both' : 'all of them'}.`;
    // chemical structure, with no data worth showing, as its similarities either way
    const state = this._stateKey(), row = document.createElement('div');
    row.className = 'cmp-pair-row';
    const views = chosen.map((s, k) => {
      const asData = this.o.show === 'data' && !!s.space.data, what = asData ? 'data' : 'similarity', key = `pair:${k}`;
      used.add(key);
      const payload = this._memo(`pair:${what}:${s.key}:${state}:${ids.join(',')}`,
        () => (asData ? spaceData(s, ids, rowOf, N.one, this.o.on === 'odors') : spaceSims(s, ids, rowOf, N.one, this.o.on === 'odors')));
      const v = this._viewer(key, payload, `${s.fullTitle || s.title}: ${what}`, `side_by_side_${(s.fullTitle || s.title).replace(/\W+/g, '_')}_${what}`,
        { responseCalc: asData ? s.responseCalc : null });
      const cap = asData ? `its data${payload.meta.value_label ? ` (${payload.meta.value_label})` : ''}` : `${N.one}–${N.one} ${s.simLabel}`;
      const side = document.createElement('div');
      side.className = 'cmp-pair-side';
      side.innerHTML = `<div class="cmp-pair-cap" title="${esc(`${s.fullTitle || s.title}: ${cap}`)}">${esc(s.title)}: <span class="muted">${esc(cap)}</span></div>`;
      side.appendChild(v.el);
      row.appendChild(side);
      shows.push(v.show);
      return { ...v, payload };
    });
    // (their columns too, if all have the same: similarities, whose columns are their rows,
    // or the data of the same ROIs)
    const same = (a, b) => a.length === b.length && a.every((x, i) => x.label === b[i].label && x.group === b[i].group && !x.bad === !b[i].bad);
    const cols = views.every((x) => same(x.payload.cols, views[0].payload.cols));
    for (const x of views) {
      x.viewer.linked = { others: views.filter((y) => y !== x).map((y) => y.viewer), cols };
      x.viewer.onShow = () => levelViewers(views);
    }
    this.pairs = [views];
    section.appendChild(row);
    this.pairWidth = 0;
    this.pairRO.observe(section);
    return section;
  }

  // a cell of the correlations between similarities (or their p-values) clicked: its two spaces side by side
  _openPair({ row, col }) {
    const a = this.all[row.key], b = this.all[col.key];
    if (!a || !b || a === b) return;
    this.o.pair = [a.key, b.key];
    this._save();
    this.render().then(() => $('#cmp-pair-view')?.scrollIntoView({ behavior: 'smooth', block: 'start' }));
  }

  // how alike the similarities of each two spaces are: [the matrix for its viewer (r, each
  // cell saying it and of how many odors), its file name]
  _rsa(all, method) {
    return [this._memo(`rsa:${this._rsaKey(all)}`, () => {
      const n = all.length, cells = this._rsaCells(all), many = ON[this.o.on].many;
      const values = new Float32Array(n * n);
      cells.forEach((row, i) => row.forEach((c, j) => { values[i * n + j] = c ? c.r : 1; }));
      const labels = all.map((s) => ({ label: s.title }));
      return {
        meta: { kind: 'diverging', row_label: 'space', col_label: 'space', value_label: `${method} r of their similarities` },
        rows: labels, cols: labels, values,
        cellText: (i, j) => { const c = cells[i][j]; return c ? `${c.r === c.r ? c.r.toFixed(2) : '–'}\n${c.nOdors} ${many}` : '1'; },
      };
    }), 'similarities_correlated'];
  }

  // what the correlations between the similarities of spaces `all` are of
  _rsaKey(all) {
    return `${this.o.rsaMethod}:${this._stateKey()}:${all.map((s) => s.key).join(',')}`;
  }

  _rsaCells(all) {
    return this._memo(`rsacells:${this._rsaKey(all)}`,
      () => all.map((a, i) => all.map((b, j) => (i === j ? null : correlateSimilarities(this.o.rsaMethod, a.space, b.space)))));
  }

  // p-values of the correlations of _rsaCells (by bootstrap or permutation, as `pBy`),
  // each two spaces once (row by row, above the diagonal), from a worker
  // (pvalue-worker.js): a job with its matrix
  // (`payload`: −log10 of the adjusted p, filled in and shown again once done), `ps`,
  // `adjusted` (by Holm's method) and `valid` then, and its `progress` until
  _rsaP(all) {
    const o = this.o, key = `rsap:${o.bootN}:${o.pBy}:${this._rsaKey(all)}`;
    if (this.memo.has(key)) return this.memo.get(key);
    this._stopP();
    const n = all.length, pairs = [];
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) pairs.push([i, j]);
    const at = new Map(pairs.map(([i, j], k) => [i * n + j, k]));
    const job = { key, pairs, resamplings: o.bootN, unit: o.pBy, many: ON[o.on].many, progress: 0, ps: null, adjusted: null, valid: null,
      error: null, status: null };
    const values = new Float32Array(n * n).fill(NaN), labels = all.map((s) => ({ label: s.title }));
    job.payload = {
      meta: { kind: 'sequential', row_label: 'space', col_label: 'space', value_label: '−log10 of the Holm-adjusted p',
        value_range: [0, -Math.log10((o.pBy === 'permute' ? 1 : 2) / (o.bootN + 1))] }, // to the smallest p there can be
      rows: labels, cols: labels, values,
      cellText: (i, j) => {
        if (i === j) return '';
        if (!job.ps) return job.error ? 'failed' : '…';
        const k = at.get(Math.min(i, j) * n + Math.max(i, j)), p = job.adjusted[k];
        return p === p ? `p ${fmtP(p)}${p < 0.05 ? ' *' : ''}\nraw ${fmtP(job.ps[k])}` : '–';
      },
    };
    // each test seeded by its spaces, so its p-value is the same whatever else is shown
    const tests = pairs.map(([i, j]) => {
      const t = sharedSimilarities(all[i].space, all[j].space), seed = hashString(`${all[i].key}|${all[j].key}`);
      return o.pBy === 'pairs' ? { seed, xs: t.xs, ys: t.ys } : { seed, n: t.n, subA: t.subA, subB: t.subB };
    });
    const worker = new Worker(new URL('./pvalue-worker.js', import.meta.url), { type: 'module' });
    job.stop = () => worker.terminate();
    worker.onmessage = ({ data }) => {
      if (!data.ps) { job.progress = data.progress; this._pStatus(job); return; }
      Object.assign(job, { ps: data.ps, valid: data.valid, adjusted: holm(data.ps) });
      pairs.forEach(([i, j], k) => { values[i * n + j] = values[j * n + i] = -Math.log10(job.adjusted[k]); });
      worker.terminate();
      this._pDone(job);
    };
    worker.onerror = (e) => { e.preventDefault(); job.error = e.message || 'the worker failed'; worker.terminate(); this._pDone(job); };
    worker.postMessage({ tests, method: o.rsaMethod, resamplings: o.bootN, unit: o.pBy },
      tests.flatMap((t) => (t.xs ? [t.xs.buffer, t.ys.buffer] : [t.subA.buffer, t.subB.buffer])));
    this.memo.set(key, job);
    this.job = job;
    return job;
  }

  // the p-values being computed stopped (as others are wanted, or none), and forgotten
  _stopP() {
    const job = this.job;
    this.job = null;
    if (job && !job.ps && !job.error) { job.stop(); this.memo.delete(job.key); }
  }

  _pDone(job) {
    if (this.job === job) this.job = null;
    const b = this.blocks.get('rsa-p');
    if (b?.viewer.source === job.payload) b.viewer._rebuild();
    this._pStatus(job);
  }

  _pStatus(job) {
    if (!job.status?.isConnected) return;
    job.status.textContent = job.error ? `Could not compute them: ${job.error}` : job.ps ? ''
      : `${job.unit === 'permute' ? 'Permuting' : 'Resampling'}… ${Math.floor(job.progress * 100)}%`;
    job.status.classList.toggle('err', !!job.error);
  }

  // each two spaces once, with the correlation of their similarities and its p-values
  // (once computed), as a CSV table
  _rsaCsv(all, method, job) {
    const cells = this._rsaCells(all), num = (v) => (v != null && v === v ? String(v) : '');
    const lines = [['space_a', 'space_b', 'correlation', 'similarity_a', 'similarity_b', 'r', `n_${job.many}`, 'n_pairs', 'p', 'p_holm', 'p_by', 'resamplings']];
    let k = 0;
    all.forEach((a, i) => all.forEach((b, j) => {
      if (j <= i) return;
      const c = cells[i][j], t = k++;
      lines.push([a.fullTitle || a.title, b.fullTitle || b.title, method, a.simLabel, b.simLabel, num(c.r), c.nOdors, c.nPairs,
        num(job.ps?.[t]), num(job.adjusted?.[t]), pBy(job.unit, job.many), job.valid ? job.valid[t] : '']);
    }));
    return { name: 'similarities_correlated.csv', text: `${lines.map((l) => l.map(csvCell).join(',')).join('\n')}\n` };
  }
}

// ====================================================== headspace calculator
const HS_KEY = 'olfdb.headspace';
const HS_T = 298.15, HS_R = 8.314462618, HS_KB = 1.380649e-23, HS_ATM = 101325;
const hsVal = (v) => sigHtml(v, 4); // (a step of a calculation, as shown)
const HS_RT = `(${HS_R.toPrecision(4)} J/(mol K) × ${HS_T} K)`;
// what the headspace can be shown in: [key, label, short label, of(partial pressure in Pa, molar mass in g/mol),
// the same as a formula of their values (HTML; null for Pa)]
const HS_UNITS = [
  ['ppm', 'ppm (by volume)', 'ppm', (pa) => (pa / HS_ATM) * 1e6, (pa) => `${hsVal(pa)} Pa ÷ ${HS_ATM} Pa × 10<sup>6</sup>`],
  ['ppb', 'ppb (by volume)', 'ppb', (pa) => (pa / HS_ATM) * 1e9, (pa) => `${hsVal(pa)} Pa ÷ ${HS_ATM} Pa × 10<sup>9</sup>`],
  ['log10', 'log₁₀ v/v of the air', 'log₁₀ v/v', (pa) => Math.log10(pa / HS_ATM), (pa) => `log<sub>10</sub>(${hsVal(pa)} Pa ÷ ${HS_ATM} Pa)`],
  ['pa', 'Pa (partial pressure)', 'Pa', (pa) => pa, null],
  ['mol_l', 'mol/L', 'mol/L', (pa) => pa / (HS_R * HS_T) / 1000, (pa) => `${hsVal(pa)} Pa ÷ ${HS_RT} ÷ 1000 L/m³`],
  ['molecules', 'molecules/cm³', 'molecules/cm³', (pa) => (pa / (HS_KB * HS_T)) * 1e-6,
    (pa) => `${hsVal(pa)} Pa ÷ (${hsVal(HS_KB)} J/K × ${HS_T} K) × 10<sup>−6</sup> m³/cm³`],
  ['ug_l', 'µg/L (= mg/m³)', 'µg/L', (pa, mw) => ((pa * mw) / (HS_R * HS_T)) * 1e3,
    (pa, mw) => `${hsVal(pa)} Pa × ${mw.toFixed(2)} g/mol ÷ ${HS_RT} × 1000 mg/g`],
];
const HS_PROPS = { molar_mass: 'molar mass', density: 'density', vapor_pressure: 'vapor pressure',
  est_vapor_pressure: 'estimated vapor pressure', k_henry: "Henry's law constant", k_henry_pfo: "Henry's law constant in oil" };
const HS_MODELS = ['henry', 'raoult']; // how the headspace over paraffin oil is computed (headspace.MODELS)
// paraffin oil's properties as typed: [selector, saved and asked for as, default where blank, least, most, what
// it is] (headspace.SOLVENTS, OIL_DENSITY_RANGE, OIL_MOLAR_MASS_RANGE)
const HS_OIL_FIELDS = [['#hs-oil-density', 'oil_density', 0.85, 0.5, 1.2, "paraffin oil's density (g/mL)"],
  ['#hs-oil-mass', 'oil_molar_mass', 450, 100, 2000, "paraffin oil's molar mass (g/mol)"]];
// whether a value is from measurements (true), an estimate (false) or not known (null), as a label
const measuredTag = (measured, title = '') => (measured == null ? ''
  : ` <span class="hs-tag ${measured ? 'measured' : 'estimate'}"${title ? ` title="${esc(title)}"` : ''}>${measured ? 'measured' : 'estimate'}</span>`);
const isWater = (solvent) => /water|h2o|milli-?q/i.test(solvent || '');
// a number to `digits` significant figures, as a power of ten if very small or large
function sigHtml(v, digits = 3) {
  if (v == null || !Number.isFinite(v)) return '';
  if (v === 0) return '0';
  if (Math.abs(v) >= 1e-3 && Math.abs(v) < 1e5) return String(+v.toPrecision(digits));
  const [m, e] = v.toExponential(digits - 1).split('e');
  return `${m} × 10<sup>${String(+e).replace('-', '−')}</sup>`;
}
// a log10 v/v concentration as typed: its value, if it is one (from -50 to 0)
const hsConc = (typed) => {
  const v = String(typed ?? '').trim() === '' ? NaN : +typed;
  return Number.isFinite(v) && v <= 0 && v >= -50 ? v : null;
};

class HeadspacePage {
  constructor() {
    const saved = LS.get(HS_KEY, {});
    this.components = Array.isArray(saved.components) ? saved.components : []; // {odor_id, log10_conc: as typed}
    this.solventChosen = !!saved.solventChosen; // else the solvent follows the odor table's
    this.odors = null; // the odor table, by id
    this.panels = []; // the panels of the datasets, as mixtures (/api/headspace/panels)
    this.cache = new Map(); // what was calculated since the page was opened, by what of (`_key`)
    this.shown = null; // the calculation last shown ({res, key})
    this.active = -1; // the suggestion highlighted
    if (['paraffin oil', 'water'].includes(saved.solvent)) $('#hs-solvent').value = saved.solvent;
    if (HS_MODELS.includes(saved.model)) $('#hs-model').value = saved.model;
    $('#hs-model').addEventListener('change', () => this.changed({ rerender: false }));
    const dilutionsDensity = LS.get(HS_DILUTE_KEY, {}).density; // (where its density was typed before)
    for (const [id, key, dflt] of HS_OIL_FIELDS) {
      const kept = saved[key] ?? (key === 'oil_density' ? dilutionsDensity : null);
      $(id).value = typeof kept === 'string' ? kept : dflt;
      $(id).addEventListener('input', () => this.changed({ rerender: false }));
    }
    $('#hs-panel').addEventListener('change', (e) => {
      const i = e.target.value;
      e.target.value = '';
      if (i !== '') this.fromPanel(+i);
    });
    const units = $('#hs-units');
    units.innerHTML = HS_UNITS.map(([k, label]) => `<option value="${k}">${esc(label)}</option>`).join('');
    units.value = HS_UNITS.some(([k]) => k === saved.units) ? saved.units : 'ppm';
    units.addEventListener('change', () => { this.save(); this.renderResults(); });
    $('#hs-solvent').addEventListener('change', () => { this.solventChosen = true; this.changed(); });
    $('#hs-calc').addEventListener('click', () => this.calculate());
    $('#hs-clear').addEventListener('click', () => {
      this.components = []; this.solventChosen = false; this.shown = null;
      $('#hs-panel-note').hidden = true;
      this.render(); this.save(); $('#hs-search').focus();
    });

    const search = $('#hs-search'), list = $('#hs-suggestions');
    search.addEventListener('input', () => { this.active = 0; this.suggest(); });
    search.addEventListener('focus', () => { if (search.value.trim()) this.suggest(); });
    search.addEventListener('blur', () => this.closeSuggestions());
    search.addEventListener('keydown', (e) => {
      const n = $$('[data-id]', list).length;
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        if (list.hidden) { this.suggest(); return; }
        e.preventDefault();
        this.active = n ? (this.active + (e.key === 'ArrowDown' ? 1 : -1) + n) % n : -1;
        this.markActive();
      } else if (e.key === 'Enter') {
        e.preventDefault();
        const li = $$('[data-id]', list)[Math.max(this.active, 0)];
        if (!list.hidden && li) this.add(+li.dataset.id);
      } else if (e.key === 'Escape') this.closeSuggestions();
    });
    list.addEventListener('mousedown', (e) => {
      e.preventDefault(); // (keeping the focus in the search box)
      const li = e.target.closest('[data-id]');
      if (li) this.add(+li.dataset.id);
    });

    const box = $('#hs-components');
    box.addEventListener('input', (e) => {
      const i = e.target.dataset.conc;
      if (i == null) return;
      this.components[+i].log10_conc = e.target.value;
      e.target.classList.toggle('invalid', e.target.value.trim() !== '' && hsConc(e.target.value) == null);
      this.changed({ rerender: false });
    });
    box.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && e.target.dataset.conc != null && hsConc(e.target.value) != null) { e.preventDefault(); search.focus(); }
    });
    box.addEventListener('click', (e) => {
      const b = e.target.closest('[data-remove]');
      if (!b) return;
      this.components.splice(+b.dataset.remove, 1);
      this.changed();
    });

    // how each headspace shown was calculated: while the pointer is on it or on the calculation
    // (or it has the focus), and kept open by clicking it, until it is clicked again, or
    // elsewhere, or Escape
    this.derivations = new Map(); // value shown (its data-derive) -> {title, how, steps: [[what, formula], ...]}
    this.anchor = null; // the value whose calculation is shown
    this.pinned = false; // whether it is kept open
    this.leaving = null; // (the timer hiding it, once the pointer has left both)
    const results = $('#hs-results'), pop = $('#hs-derivation');
    const valueOf = (e) => e.target.closest?.('[data-derive]');
    const hover = (e) => { const b = valueOf(e); if (b && !this.pinned) this.showDerivation(b); };
    const leave = (e) => {
      if (!this.pinned && valueOf(e) && !this.anchor?.contains(e.relatedTarget) && !pop.contains(e.relatedTarget)) this.hideSoon();
    };
    results.addEventListener('mouseover', hover);
    results.addEventListener('focusin', hover);
    results.addEventListener('mouseout', leave);
    results.addEventListener('focusout', leave);
    pop.addEventListener('mouseenter', () => clearTimeout(this.leaving));
    pop.addEventListener('mouseleave', (e) => { if (!this.pinned && !this.anchor?.contains(e.relatedTarget)) this.hideSoon(); });
    results.addEventListener('click', (e) => {
      const b = valueOf(e);
      if (b && this.pinned && this.anchor === b) this.hideDerivation();
      else if (b) this.showDerivation(b, true);
    });
    const close = () => { if (pop.contains(document.activeElement)) this.anchor?.focus(); this.hideDerivation(); };
    pop.addEventListener('click', (e) => { if (e.target.closest('.hs-deriv-close')) close(); });
    document.addEventListener('click', (e) => { if (this.pinned && !this.anchor.contains(e.target) && !pop.contains(e.target)) this.hideDerivation(); });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !pop.hidden) close(); });
    document.addEventListener('scroll', () => this.placeDerivation(), true);
    window.addEventListener('resize', () => this.placeDerivation());
  }

  invalidate() { this.odors = null; }

  async load() {
    if (!this.odors) {
      $('#hs-status').textContent = 'Reading the odor table…';
      try {
        const { odors } = await api('/api/odors');
        this.odors = new Map(odors.map((o) => [o.id, o]));
        $('#hs-status').textContent = '';
      } catch (e) { $('#hs-status').textContent = `Could not read the odor table: ${e.message}`; return; }
      this.components = this.components.filter((c) => this.odors.has(c.odor_id));
    }
    this.loadPanels();
    this.render();
    if (document.activeElement === $('#hs-search') && $('#hs-search').value.trim()) this.suggest(); // (typed while it was read)
  }

  // the panels of the datasets, to start a mixture from (read again each time the tab is opened)
  async loadPanels() {
    try { ({ panels: this.panels } = await api('/api/headspace/panels')); } catch { this.panels = []; }
    const sel = $('#hs-panel');
    sel.innerHTML = `<option value="">${this.panels.length ? 'Panels of the datasets…' : 'No panels in the datasets yet'}</option>`
      + this.panels.map((p, i) => `<option value="${i}"${p.components.length ? '' : ' disabled'}>${esc(p.panel)} (${p.components.length} odor${p.components.length === 1 ? '' : 's'})</option>`).join('');
    sel.disabled = !this.panels.length;
  }

  // the mixture as a panel's (its odors at their concentrations), saying what was left out
  fromPanel(i) {
    const p = this.panels[i];
    if (!p || !this.odors) return;
    const comps = p.components.filter((c) => this.odors.has(c.odor_id));
    this.components = comps.map((c) => ({ odor_id: c.odor_id, log10_conc: String(c.log10_conc) }));
    this.solventChosen = false;
    const showAbbrev = abbrevShower([...this.odors.values()].map((o) => o.abbrev));
    const label = (id) => { const o = this.odors.get(id); return showAbbrev(o.abbrev) || o.name; };
    const several = comps.filter((c) => c.concs.length > 1);
    const note = $('#hs-panel-note');
    note.hidden = false;
    note.textContent = `The ${p.panel} panel's odors (of ${p.datasets} dataset${p.datasets === 1 ? '' : 's'}): ${comps.length}.`
      + (p.skipped.length ? ` Left out: ${p.skipped.map((x) => `${x.odor} (${x.why})`).join(', ')}.` : '')
      + (several.length ? ` Presented at several concentrations, so at the highest: ${several.map((c) => `${label(c.odor_id)} (${c.concs.map(shortConc).join(', ')})`).join(', ')}.` : '');
    this.changed();
  }

  save() {
    LS.set(HS_KEY, { components: this.components, solvent: $('#hs-solvent').value, model: $('#hs-model').value,
      solventChosen: this.solventChosen, units: $('#hs-units').value,
      ...Object.fromEntries(HS_OIL_FIELDS.map(([id, key]) => [key, $(id).value])) });
  }

  // the model, for paraffin oil (null for water)
  _model() { return $('#hs-solvent').value === 'water' ? null : $('#hs-model').value; }

  // paraffin oil's properties as typed, as the server takes them (each its default where blank), else {error}
  _oil() {
    const oil = {}, bad = [];
    for (const [id, key, dflt, least, most, what] of HS_OIL_FIELDS) {
      const el = $(id), typed = el.value.trim();
      const v = typed === '' && !el.validity.badInput ? dflt : +typed;
      const ok = Number.isFinite(v) && v >= least && v <= most;
      el.classList.toggle('invalid', !ok);
      if (!ok) bad.push(`${what} as a number from ${least} to ${most}`);
      oil[key] = v;
    }
    return bad.length ? { error: `Give ${bad.join(', and ')}.` } : oil;
  }

  // what a calculation would be of, as it is now
  _key() {
    const oil = $('#hs-solvent').value === 'water' ? null : this._oil();
    return JSON.stringify([$('#hs-solvent').value, this._model(), this.components.map((c) => [c.odor_id, hsConc(c.log10_conc)]),
      oil && (oil.error ? 'invalid' : HS_OIL_FIELDS.map(([, key]) => oil[key]))]);
  }

  // the mixture changed: the solvent follows the odor table's (unless one was chosen), saved, shown
  changed({ rerender = true } = {}) {
    if (!this.solventChosen && this.components.length && this.odors) {
      const solvents = this.components.map((c) => this.odors.get(c.odor_id)?.solvent).filter(Boolean);
      $('#hs-solvent').value = solvents.length && solvents.every(isWater) ? 'water' : 'paraffin oil';
    }
    this.save();
    if (rerender) this.renderComponents();
    this.renderState();
    this.renderResults();
    this.onChange?.();
  }

  render() { this.renderComponents(); this.renderState(); this.renderResults(); this.onChange?.(); }

  add(id) {
    this.components.push({ odor_id: id, log10_conc: '' });
    $('#hs-search').value = '';
    this.closeSuggestions();
    this.changed();
    $(`#hs-components [data-conc="${this.components.length - 1}"]`)?.focus();
  }

  // odors of the table matching what is typed (in a name, abbreviation, alias, CID or CAS), but
  // those in the mixture: those named so first, then those whose names start so
  suggest() {
    const list = $('#hs-suggestions'), search = $('#hs-search');
    const q = search.value.trim().toLowerCase();
    if (!q || !this.odors) { this.closeSuggestions(); return; }
    const inMix = new Set(this.components.map((c) => c.odor_id));
    const scored = [];
    for (const o of this.odors.values()) {
      if (inMix.has(o.id)) continue;
      const names = [o.name, o.abbrev, ...(o.aliases || [])].filter(Boolean).map((v) => v.toLowerCase());
      const ids = [o.cid, o.cas].filter((v) => v != null).map((v) => String(v).toLowerCase());
      let rank = null;
      if (names.includes(q) || ids.includes(q)) rank = 0;
      else if (names.some((v) => v.startsWith(q))) rank = 1;
      else if ([...names, ...ids].some((v) => v.includes(q))) rank = 2;
      if (rank != null) scored.push([rank, o]);
    }
    scored.sort((a, b) => a[0] - b[0] || odorSortKey(a[1].name).localeCompare(odorSortKey(b[1].name)));
    const showAbbrev = abbrevShower([...this.odors.values()].map((o) => o.abbrev));
    const shown = scored.slice(0, 12).map(([, o]) => o);
    list.innerHTML = shown.length ? shown.map((o, i) => `<li role="option" id="hs-opt-${i}" data-id="${o.id}">
        <b>${esc(o.name)}</b>${o.abbrev ? ` <span class="muted">${esc(showAbbrev(o.abbrev))}</span>` : ''}
        <span class="muted small">${o.cid ? `CID ${o.cid}` : 'no CID'}${o.cas ? ` · CAS ${esc(o.cas)}` : ''}</span></li>`).join('')
      + (scored.length > shown.length ? `<li class="muted small">and ${scored.length - shown.length} more: type more of the name</li>` : '')
      : `<li class="muted">${inMix.size && scored.length === 0 && [...this.odors.values()].some((o) => [o.name, o.abbrev].some((v) => v?.toLowerCase().includes(q)))
        ? 'Only odors already in the mixture match' : 'No odor in the table matches'}</li>`;
    list.hidden = false;
    search.setAttribute('aria-expanded', 'true');
    this.active = Math.min(Math.max(this.active, 0), shown.length - 1);
    this.markActive();
  }

  markActive() {
    const items = $$('#hs-suggestions [data-id]');
    items.forEach((li, i) => li.classList.toggle('active', i === this.active));
    const a = items[this.active];
    if (a) { a.scrollIntoView({ block: 'nearest' }); $('#hs-search').setAttribute('aria-activedescendant', a.id); }
    else $('#hs-search').removeAttribute('aria-activedescendant');
  }

  closeSuggestions() {
    $('#hs-suggestions').hidden = true;
    $('#hs-search').setAttribute('aria-expanded', 'false');
    $('#hs-search').removeAttribute('aria-activedescendant');
  }

  renderComponents() {
    const box = $('#hs-components');
    if (!this.components.length) {
      box.innerHTML = '<p class="muted hs-empty">No odors yet: search for one above, then give its concentration.</p>';
      return;
    }
    const showAbbrev = abbrevShower([...(this.odors?.values() || [])].map((o) => o.abbrev));
    box.innerHTML = `<table class="odor-table hs-table"><thead><tr><th>Odor</th><th>Abbrev.</th><th>CID</th>
      <th title="As in the odor table">Its solvent</th><th>log<sub>10</sub> conc. (v/v)</th><th></th></tr></thead><tbody>
      ${this.components.map((c, i) => {
        const o = this.odors?.get(c.odor_id) || { name: `odor #${c.odor_id}` };
        const bad = String(c.log10_conc).trim() !== '' && hsConc(c.log10_conc) == null;
        return `<tr><td><a href="#odors/${c.odor_id}">${esc(o.name)}</a></td><td>${esc(showAbbrev(o.abbrev) || '')}</td>
          <td>${o.cid ?? '<span class="muted">none</span>'}</td><td>${esc(o.solvent || '')}</td>
          <td><input type="number" class="narrow${bad ? ' invalid' : ''}" step="any" max="0" min="-50" placeholder="e.g. -3"
            data-conc="${i}" value="${esc(c.log10_conc)}" aria-label="log10 concentration of ${esc(o.name)} (v/v)"></td>
          <td><button type="button" class="btn small" data-remove="${i}" aria-label="Remove ${esc(o.name)}">Remove</button></td></tr>`;
      }).join('')}</tbody></table>`;
  }

  // whether it can be calculated, and why not; what the odor table says of their solvents
  renderState() {
    const n = this.components.length;
    const concs = this.components.map((c) => hsConc(c.log10_conc));
    const missing = concs.filter((v) => v == null).length;
    const total = concs.reduce((t, v) => t + (v == null ? 0 : 10 ** v), 0);
    let why = '';
    if (n && missing) why = `Give ${missing === n && n === 1 ? 'its' : missing === 1 ? 'one more' : `${missing} more`} concentration${missing === 1 ? '' : 's'} (log₁₀ v/v, at most 0) to calculate.`;
    else if (total > 1 + 1e-9) why = `The odors are more than the whole solution (their v/v sum to ${+total.toPrecision(3)}).`;
    else if ($('#hs-solvent').value !== 'water' && this._oil().error) why = this._oil().error;
    $('#hs-calc').disabled = !n || !!why || this.busy;
    $('#hs-clear').disabled = !n;
    if (!this.busy) $('#hs-status').textContent = why;
    const water = $('#hs-solvent').value === 'water';
    $('#hs-model-field').hidden = water;
    for (const el of $$('.hs-oil-field')) el.hidden = water;
    const other = this.components.map((c) => this.odors?.get(c.odor_id)).filter((o) => o?.solvent && isWater(o.solvent) !== water);
    const note = $('#hs-solvent-note');
    note.hidden = !other.length;
    if (other.length) {
      const showAbbrev = abbrevShower([...this.odors.values()].map((o) => o.abbrev));
      note.textContent = `In the odor table, ${other.map((o) => `${showAbbrev(o.abbrev) || o.name} is in ${o.solvent}`).join(', ')}.`;
    }
  }

  async calculate() {
    const json = { solvent: $('#hs-solvent').value, model: this._model(), ...($('#hs-solvent').value === 'water' ? {} : this._oil()),
      components: this.components.map((c) => ({ odor_id: c.odor_id, log10_conc: hsConc(c.log10_conc) })) };
    const key = this._key();
    if (this.cache.has(key)) { this.shown = { res: this.cache.get(key), key }; this.renderResults(); return; }
    this.busy = true;
    this.renderState();
    $('#hs-status').textContent = 'Calculating (what is not known yet of an odor is looked up first: a few seconds for each)…';
    try {
      const res = await api('/api/headspace', { method: 'POST', json });
      this.cache.set(key, res);
      this.shown = { res, key };
      $('#hs-status').textContent = '';
      odorsPage.odors = null; // (with what was looked up, when the Odors tab is opened)
    } catch (e) {
      $('#hs-status').textContent = `Could not calculate: ${e.message}`;
    } finally {
      this.busy = false;
      const status = $('#hs-status').textContent;
      this.renderState();
      if (status.startsWith('Could not')) $('#hs-status').textContent = status;
    }
    this.renderResults();
  }

  // the calculation of the mixture as it is now, if there was one since the page was opened
  // (of another solvent, model or oil too), else the last one shown, as changed since
  renderResults() {
    const box = $('#hs-results');
    const now = this._key();
    if (this.cache.has(now)) this.shown = { res: this.cache.get(now), key: now };
    if (!this.shown) { box.hidden = true; box.innerHTML = ''; return; }
    const { res, key } = this.shown;
    const units = HS_UNITS.find(([k]) => k === $('#hs-units').value) || HS_UNITS[0];
    const [unit, unitLabel, unitShort, of] = units;
    const water = res.solvent === 'water', henry = water || res.model === 'henry';
    const showAbbrev = abbrevShower([...(this.odors?.values() || [])].map((o) => o.abbrev));
    const amount = (v) => (v == null ? '' : unit === 'log10' ? (v > 0 ? of(v).toFixed(2) : '−∞') : sigHtml(of(v)));
    const link = (c, p, html) => (c.links?.[p] ? `<a href="${esc(c.links[p])}" target="_blank" rel="noopener">${html}</a>` : html);
    // (a headspace shown, opening how it was calculated)
    const derived = (i, html) => `<button type="button" class="hs-why" data-derive="${i}" aria-controls="hs-derivation" aria-expanded="false">${html}</button>`;
    const at = `in ${esc(res.solvent)} at ${+res.temperature_c.toFixed(2)} °C`;
    this.hideDerivation();
    this.derivations.clear();
    const rows = res.components.map((c, i) => {
      const o = this.odors?.get(c.odor_id) || { name: `odor #${c.odor_id}` };
      const pr = c.properties || {};
      const mw = pr.molar_mass;
      // (the vapor pressure used: in oil by Henry's law, the one its constant was estimated with)
      const vpTitle = c.vapor_pressure_source ? `Used to estimate its Henry's law constant: ${c.vapor_pressure_source}` : '';
      const vpLink = c.vapor_pressure_source ? null : pr.vapor_pressure != null ? 'vapor_pressure' : 'est_vapor_pressure';
      const vp = c.vapor_pressure == null ? ''
        : `${vpLink ? link(c, vpLink, sigHtml(c.vapor_pressure)) : `<span title="${esc(vpTitle)}">${sigHtml(c.vapor_pressure)}</span>`}${measuredTag(c.vapor_pressure_measured, vpTitle)}`;
      const kTitle = water ? '' : `${c.sources?.k_henry_pfo || ''}${c.k_henry_measured === false ? ' (no measured solubility of it in oil or alkanes, e.g. squalane, is used)' : ''}`;
      const k = c.law === 'henry' ? `${water ? link(c, 'k_henry', sigHtml(c.k_henry)) : `<span title="${esc(kTitle)}">${sigHtml(c.k_henry)}</span>`}${measuredTag(c.k_henry_measured, kTitle)}`
        : '<span class="muted" title="Not by Henry\'s law: see its notes">—</span>';
      const dens = pr.density != null ? link(c, 'density', sigHtml(pr.density)) : '<span class="muted">1 (assumed)</span>';
      const hs = c.pa == null ? '' : unit === 'ug_l' ? sigHtml(of(c.pa, mw)) : amount(c.pa);
      if (c.pa != null) {
        this.derivations.set(String(i), { title: `${esc(o.name)}${o.abbrev ? ` (${esc(showAbbrev(o.abbrev))})` : ''}`,
          how: `${at}, by ${c.law === 'henry' ? "Henry's law" : "Raoult's law (as an ideal solution)"}`,
          steps: [...hsSteps(c, res), ...hsUnitSteps(units, c.pa, mw, hs)] });
      }
      const notes = [...c.notes.map(esc), ...Object.entries(c.failed || {}).map(([p, e]) => `${esc(HS_PROPS[p] || p)} could not be looked up:
        <span class="muted" title="${esc(e)}">${esc(e.length > 90 ? `${e.slice(0, 90)}…` : e)}</span>`)];
      return `<tr><td><a href="#odors/${c.odor_id}">${esc(o.name)}</a>${o.abbrev ? ` <span class="muted">${esc(showAbbrev(o.abbrev))}</span>` : ''}</td>
        <td class="num">${esc(shortConc(c.log10_conc))}</td><td class="num">${mw != null ? link(c, 'molar_mass', mw.toFixed(2)) : ''}</td><td class="num">${dens}</td>
        <td class="num">${vp}</td>${henry ? `<td class="num">${k}</td>` : ''}
        <td class="num">${sigHtml(c.mole_fraction)}</td><td class="num hs-amount">${c.pa == null ? '' : derived(i, hs)}</td>
        <td class="notes">${notes.length ? `<ul>${notes.map((t) => `<li>${t}</li>`).join('')}</ul>` : ''}</td></tr>`;
    }).join('');
    const computed = res.components.filter((c) => c.pa != null);
    const total = unit === 'ug_l' ? computed.reduce((t, c) => t + of(c.pa, c.properties.molar_mass), 0) : null;
    const totalHs = computed.length ? (total != null ? sigHtml(total) : amount(res.total_pa)) : '';
    if (computed.length && res.components.length > 1) {
      const terms = (vs, u) => `${vs.map(hsVal).join(' + ')} ${u}`;
      this.derivations.set('total', { title: 'All together', how: `of the ${computed.length < res.components.length ? 'odors that could be computed' : 'odors'}, ${at}`,
        steps: unit === 'ug_l' ? [["Each odor's, added together (as each has its own molar mass)",
          `${terms(computed.map((c) => of(c.pa, c.properties.molar_mass)), 'µg/L')} = <b>${totalHs}</b> µg/L`]]
          : [["The odors' partial pressures, added together", `${hsSym('p', 'total')} = Σ${hsSym('p')} = ${terms(computed.map((c) => c.pa), 'Pa')} = ${hsVal(res.total_pa)} Pa`,
            [[hsSym('p', 'total'), 'their partial pressure in the headspace, all together', `${hsVal(res.total_pa)} Pa`],
              [`Σ${hsSym('p')}`, "each odor's partial pressure in the headspace, as its own calculation gives it, added up", `${hsVal(res.total_pa)} Pa`]]],
            ...hsUnitSteps(units, res.total_pa, null, totalHs)] });
    }
    const totalRow = res.components.length > 1 ? `<tr class="hs-total"><td colspan="${henry ? 7 : 6}">All together${computed.length < res.components.length ? ' (of those that could be computed)' : ''}</td>
      <td class="num hs-amount">${totalHs && derived('total', totalHs)}</td><td></td></tr>` : '';
    box.hidden = false;
    const how = water ? "by Henry's law" : res.model === 'henry' ? "by Henry's law, with constants estimated as chemutils does" : "by Raoult's law only";
    const oilIs = water ? '' : ` (${+res.solvent_density.toPrecision(4)} g/mL, ${+res.solvent_molar_mass.toPrecision(5)} g/mol)`;
    const anyTag = res.components.some((c) => c.vapor_pressure_measured != null || (henry && c.k_henry_measured != null));
    box.innerHTML = `<div class="step-head"><h2>Headspace</h2><span class="muted">in ${esc(res.solvent)}${oilIs} ${how}, at ${+res.temperature_c.toFixed(2)} °C, in ${esc(unitLabel)}</span>
      <span class="hs-results-tools"><span class="dl-status" id="hs-dl-status"></span>
      <details class="menu menu-right" id="hs-download"><summary class="btn small">Download table</summary>
        <div class="menu-list">
          <button type="button" data-odor-format="csv">CSV</button>
          <button type="button" data-odor-format="tex">LaTeX (.tex)</button>
          <p class="menu-note">CSV: a row per odor, then one of them all together: what was used of each (and whether measured or an estimate, and where from), and its headspace in every unit.<br><br>LaTeX: a booktabs longtable to <code>\\input</code>, as here (in ${esc(unitShort)}), linked as here (hyperref), values marked as measured or estimates.</p>
        </div></details></span></div>
      ${key !== now ? '<p class="msg warn">The mixture or its solvent has changed since this was calculated: calculate it again to see it.</p>' : ''}
      ${anyTag ? `<p class="muted small hs-legend"><span class="hs-tag measured">measured</span> from measurements of the compound;
        <span class="hs-tag estimate">estimate</span> estimated, with nothing measured of the compound itself${water ? '' : ` (in oil, every Henry's law
        constant is: no measured solubilities in oil or alkanes are used; the vapor pressure it was estimated with is shown, as measured or not)`}.</p>` : ''}
      <table class="odor-table hs-table${key !== now ? ' stale' : ''}"><thead><tr><th>Odor</th><th>log<sub>10</sub> conc.</th>
        <th>Molar mass (g/mol)</th><th>Density (g/mL)</th><th title="As used: from PubChem, else estimated from its structure; in oil by Henry's law, the one its constant was estimated with">Vapor pressure (kPa)</th>
        ${henry ? `<th title="Henry's law solubility constant at 25 °C (concentration in the ${water ? 'water' : 'oil'} over partial pressure above it)${water ? ''
          : `: estimated as chemutils does for n-hexadecane, but of this oil: its moles in a volume, and the activity coefficient of the odor in the n-alkane of about its molar mass (C${res.alkane_carbons})`}">K<sub>H</sub> in ${water ? 'water' : 'oil'} (mol/m³/Pa)</th>` : ''}
        <th title="In the liquid">Mole fraction</th><th title="Point at or click one for how it was calculated">Headspace (${esc(unitShort)})</th><th>Notes</th></tr></thead>
      <tbody>${rows}${totalRow}</tbody></table>
      ${computed.length ? '<p class="muted small hs-why-note">Point at a headspace (or click it, to keep it open) for how it was calculated, from every value used.</p>' : ''}`;
    // (the table of what is shown: its mixture, solvent, model and oil, as calculated)
    const [solvent, model, comps, oil] = JSON.parse(key);
    const query = `solvent=${encodeURIComponent(solvent)}${model ? `&model=${model}` : ''}${oil ? `&oil_density=${oil[0]}&oil_molar_mass=${oil[1]}` : ''}`
      + `&odors=${comps.map(([id, c]) => `${id}:${c}`).join(',')}&units=${unit}${lowerQuery('&')}`;
    wireMenu($('#hs-download', box), ({ odorFormat }) => download(`/api/headspace.${odorFormat}?${query}`, $('#hs-dl-status', box)));
  }

  // how a headspace shown (`b`, its value) was calculated, by it; with `pin`, kept open
  showDerivation(b, pin = false) {
    const d = this.derivations.get(b.dataset.derive), pop = $('#hs-derivation');
    if (!d) return;
    clearTimeout(this.leaving);
    if (this.anchor !== b || pop.hidden) { // (else as it is, scrolled as it was)
      this.anchor?.setAttribute('aria-expanded', 'false');
      this.anchor = b;
      pop.innerHTML = `<div class="hs-deriv-head"><b>${d.title}</b><span class="muted">${d.how}</span>
          <button type="button" class="hs-deriv-close" aria-label="Close">×</button></div>
        <ol>${d.steps.map(([what, formula, symbols]) => `<li><span class="muted">${what}</span><span class="hs-eq">${formula}</span>${symbols?.length
          ? `<span class="hs-where">${symbols.map(([symbol, meaning, value]) => `<span class="hs-sym">${symbol}</span>: ${meaning} (${value})`).join('; ')}</span>` : ''}</li>`).join('')}</ol>`;
      pop.scrollTop = 0;
      pop.hidden = false;
    }
    this.pinned = pin;
    b.setAttribute('aria-expanded', String(pin));
    pop.classList.toggle('pinned', pin);
    this.placeDerivation();
  }

  hideDerivation() {
    clearTimeout(this.leaving);
    $('#hs-derivation').hidden = true;
    this.anchor?.setAttribute('aria-expanded', 'false');
    this.anchor = null;
    this.pinned = false;
  }

  // (the pointer has left the value and its calculation: hidden, unless it comes back to
  // either first, e.g. crossing the gap between them)
  hideSoon() {
    clearTimeout(this.leaving);
    this.leaving = setTimeout(() => { if (!this.pinned) this.hideDerivation(); }, 200);
  }

  // the calculation placed by its value, in the window, never over it (so that the pointer
  // stays on the value, and clicks reach it): under it, else over it, else beside it, else
  // where there is more room, scrolling in itself
  placeDerivation() {
    const pop = $('#hs-derivation'), b = this.anchor;
    if (!b || pop.hidden) return;
    const gap = 6, margin = 8, r = b.getBoundingClientRect();
    pop.style.maxHeight = '';
    const w = pop.offsetWidth, h = pop.offsetHeight;
    const below = innerHeight - margin - gap - r.bottom, above = r.top - gap - margin;
    let left = Math.max(margin, Math.min(r.right - w, innerWidth - margin - w)), top;
    if (h <= below) top = r.bottom + gap;
    else if (h <= above) top = r.top - gap - h;
    else if (w <= r.left - gap - margin || w <= innerWidth - margin - gap - r.right) {
      const fit = Math.min(h, innerHeight - 2 * margin);
      pop.style.maxHeight = `${fit}px`;
      left = w <= r.left - gap - margin ? r.left - gap - w : r.right + gap;
      top = Math.max(margin, Math.min(r.top + r.height / 2 - fit / 2, innerHeight - margin - fit));
    } else {
      const room = Math.max(below, above, 60);
      pop.style.maxHeight = `${room}px`;
      top = below >= above ? r.bottom + gap : r.top - gap - Math.min(h, room);
    }
    pop.style.left = `${left}px`;
    pop.style.top = `${top}px`;
  }
}

// a symbol of a calculation's formulas (HTML)
const hsSym = (name, sub) => `<i>${name}</i>${sub ? `<sub>${sub}</sub>` : ''}`;

// the steps of an odor's headspace (Pa) as `headspace.calculate` took them (`c`, of `res`'s
// components): each [what, its formula with the values used, [[symbol, what it is, its value], ...]
// of the symbols it is the first to use] (HTML)
function hsSteps(c, res) {
  const v = hsVal, oil = res.solvent !== 'water', solvent = oil ? 'oil' : 'water';
  const mw = c.properties.molar_mass;
  const phi = hsSym('φ'), rho = hsSym('ρ'), M = hsSym('M'), n = hsSym('n'), p = hsSym('p'), pSat = hsSym('p', 'sat');
  const rhoSolvent = hsSym('ρ', solvent), mSolvent = hsSym('M', solvent);
  const solventDensity = [rhoSolvent, oil ? "paraffin oil's density, as given" : "water's density", `${v(res.solvent_density)} g/mL`];
  const solventMass = [mSolvent, oil ? "paraffin oil's average molar mass, as given" : "water's molar mass", `${res.solvent_molar_mass} g/mol`];
  const assumed = c.properties.density == null;
  const steps = [
    ['Its volume fraction (v/v), from its log₁₀ concentration',
      `${phi} = 10<sup>${String(c.log10_conc).replace('-', '−')}</sup> = ${v(c.fraction)}`,
      [[phi, 'its volume fraction, the volume of it (pure) in each volume of the solution', v(c.fraction)]]],
    ['Its moles in each mL of the solution, from its density and molar mass',
      `${n} = ${phi} ${rho} ÷ ${M} = ${v(c.fraction)} × ${v(c.density)} g/mL${assumed ? ' (assumed)' : ''}
        ÷ ${mw.toFixed(2)} g/mol = ${v(c.moles)} mol/mL`,
      [[n, 'its moles in each mL of the solution', `${v(c.moles)} mol/mL`],
        [rho, `its density${assumed ? ', none found so assumed' : ''}`, `${v(c.density)} g/mL`],
        [M, 'its molar mass', `${mw.toFixed(2)} g/mol`]]],
  ];
  if (c.law === 'henry') {
    const conc = c.moles * 1e6, C = hsSym('c'), K = hsSym('K', 'H');
    const constant = [K, `its Henry's law solubility constant in the ${solvent}, its concentration there over its partial pressure above it`, `${v(c.k_henry)} mol/m³/Pa`];
    const estimated = c.gamma_inf != null; // (in oil: else as found)
    steps.push([`Its concentration in the ${solvent}`, `${C} = ${n} × 10<sup>6</sup> mL/m³ = ${v(conc)} mol/m³`,
      [[C, `its concentration in the ${solvent}`, `${v(conc)} mol/m³`]]]);
    if (estimated) {
      const cOil = hsSym('c', 'oil'), gamma = hsSym('γ', '∞'), oilConc = (res.solvent_density / res.solvent_molar_mass) * 1e6;
      const carbons = res.alkane_carbons;
      steps.push(
        ["The oil's moles in each m³ of it (pure), from its density and molar mass",
          `${cOil} = ${rhoSolvent} ÷ ${mSolvent} × 10<sup>6</sup> mL/m³ = ${v(res.solvent_density)} g/mL ÷ ${res.solvent_molar_mass} g/mol × 10<sup>6</sup> mL/m³ = ${v(oilConc)} mol/m³`,
          [[cOil, "the oil's moles in each m³ of it", `${v(oilConc)} mol/m³`], solventDensity, solventMass]],
        [`Its activity coefficient when dilute in the oil: by modified UNIFAC, from its functional groups, with the oil as the n-alkane of about its molar mass (chemutils' in n-hexadecane is ${v(c.gamma_inf_hexadecane)})`,
          `${gamma} = UNIFAC(${esc(c.unifac_groups)}, in C<sub>${carbons}</sub>H<sub>${2 * carbons + 2}</sub>) = ${v(c.gamma_inf)}`,
          [[gamma, 'its activity coefficient when dilute in the oil, how many times more of it is in the headspace than over an ideal solution', v(c.gamma_inf)]]],
        ['Its solubility constant in the oil, from those and the vapor pressure it was estimated with',
          `${K} = ${cOil} ÷ (${gamma} ${pSat}) = ${v(oilConc)} mol/m³ ÷ (${v(c.gamma_inf)} × ${v(c.vapor_pressure)} kPa × 1000 Pa/kPa) = ${v(c.k_henry)} mol/m³/Pa`,
          [constant, [pSat, 'its vapor pressure when pure', `${v(c.vapor_pressure)} kPa`]]]);
    }
    steps.push(
      [`Its partial pressure by Henry's law, from its solubility constant in the ${solvent}`,
        `${p} = ${C} ÷ ${K} = ${v(conc)} mol/m³ ÷ ${v(c.k_henry)} mol/m³/Pa = ${v(c.henry_pa)} Pa`,
        [[p, 'its partial pressure in the headspace', `${v(c.henry_pa)} Pa`], ...(estimated ? [] : [constant])]]);
    if (c.henry_pa !== c.pa) {
      steps.push([`More than its vapor pressure: more than the ${solvent} dissolves, so at its vapor pressure`,
        `${p} = ${pSat} = ${v(c.vapor_pressure)} kPa × 1000 Pa/kPa = ${v(c.pa)} Pa`,
        estimated ? [] : [[pSat, 'its vapor pressure when pure', `${v(c.vapor_pressure)} kPa`]]]);
    }
    return steps;
  }
  const fractions = res.components.reduce((t, d) => t + d.fraction, 0);
  const moles = res.components.reduce((t, d) => t + (d.moles ?? 0), 0);
  const several = res.components.length > 1;
  const odors = res.components.some((d) => d.moles == null) ? 'odors with a molar mass' : 'odors';
  const nSolvent = hsSym('n', solvent), N = hsSym('N'), x = hsSym('x');
  steps.push(
    [`The ${solvent}'s moles in each mL of the solution (the rest of it)`,
      `${nSolvent} = (1 − Σ${phi}) ${rhoSolvent} ÷ ${mSolvent}
        = (1 − ${v(fractions)}) × ${v(res.solvent_density)} g/mL ÷ ${res.solvent_molar_mass} g/mol = ${v(res.solvent_moles)} mol/mL`,
      [[nSolvent, `the ${solvent}'s moles in each mL of the solution`, `${v(res.solvent_moles)} mol/mL`],
        [`Σ${phi}`, several ? `${phi} of each odor of the mixture, added up` : `its ${phi}, as the mixture's only odor`, v(fractions)],
        solventDensity, solventMass]],
    [`All the moles in each mL: of the ${solvent}, and of ${several ? `the ${odors}` : 'it'}`,
      `${N} = ${nSolvent} + Σ${n} = ${v(res.solvent_moles)} + ${v(moles)} mol/mL = ${v(res.total_moles)} mol/mL`,
      [[N, 'all the moles in each mL of the solution', `${v(res.total_moles)} mol/mL`],
        [`Σ${n}`, several ? `${n} of each of the ${odors}, added up` : `its ${n}, as the mixture's only odor`, `${v(moles)} mol/mL`]]],
    ['Its mole fraction in the liquid', `${x} = ${n} ÷ ${N} = ${v(c.moles)} ÷ ${v(res.total_moles)} = ${v(c.mole_fraction)}`,
      [[x, 'its mole fraction in the liquid', v(c.mole_fraction)]]],
    ["Its partial pressure by Raoult's law, from its vapor pressure",
      `${p} = ${x} ${pSat} = ${v(c.mole_fraction)} × ${v(c.vapor_pressure)} kPa × 1000 Pa/kPa = ${v(c.pa)} Pa`,
      [[p, 'its partial pressure in the headspace', `${v(c.pa)} Pa`], [pSat, 'its vapor pressure when pure', `${v(c.vapor_pressure)} kPa`]]]);
  return steps;
}

// the step from a headspace's partial pressure (Pa; of molar mass `mw`, g/mol) to `shown`
// (HTML), in `units` (of HS_UNITS), if it is not in Pa
function hsUnitSteps(units, pa, mw, shown) {
  const [unit, label, short, , formula] = units;
  if (!formula) return [];
  const why = { mol_l: 'by the ideal gas law', molecules: 'by the ideal gas law', ug_l: 'by the ideal gas law, from its molar mass' }[unit] || 'at 1 atm';
  return [[`In ${esc(label)}, ${why}`, `${formula(pa, mw)} = <b>${shown}</b>${unit === 'log10' ? '' : ` ${esc(short)}`}`]];
}

// serial dilutions of the mixture's odors from their neat chemicals, in the Headspace
// calculator: each in vials of its own, of the same amount of solvent (/api/headspace/dilutions)
const HS_DILUTE_KEY = 'olfdb.headspace.dilute';
// its inputs: [selector, saved as, default where blank (null: the server's, dilution.DILUTION_UL for the dilutions'
// least, or their most if less; else no limit)] (dilution.SOLVENT_ML, NEAT_UL). Paraffin oil is weighed, as it is
// viscous, at the density given with the mixture (water is measured by volume)
const HS_DILUTE_FIELDS = [['#hs-dilute-ml', 'ml', 2], ['#hs-dilute-neat-min', 'neatMin', 2],
  ['#hs-dilute-neat-max', 'neatMax', 200], ['#hs-dilute-min', 'min', null], ['#hs-dilute-max', 'max', null]];
const hsVolume = (v) => String(+v.toPrecision(3)); // (µL, as pipetted)
const hsLog = (v) => v.toFixed(2).replace('-', '−');

class HeadspaceDilutions {
  constructor(page) {
    this.page = page; // the Headspace calculator, whose mixture it makes
    const saved = LS.get(HS_DILUTE_KEY, {});
    this.cache = new Map(); // the plans asked for since the page was opened, by what of
    this.seq = 0; // of those asked, so that only the last is shown
    this.timer = null;
    this.solvent = null; // the mixture's, as last shown
    for (const [id, key, dflt] of HS_DILUTE_FIELDS) $(id).value = typeof saved[key] === 'string' ? saved[key] : dflt ?? '';
    $('#hs-dilute').addEventListener('input', () => {
      this.save();
      this.update();
    });
    page.onChange = () => this.update();
  }

  save() {
    LS.set(HS_DILUTE_KEY, Object.fromEntries(HS_DILUTE_FIELDS.map(([id, key]) => [key, $(id).value])));
  }

  // the mixture or what is typed changed: its solvent shown at once, the plan in a moment
  update() {
    const solvent = $('#hs-solvent').value === 'water' ? 'water' : 'paraffin oil';
    if (solvent !== this.solvent) {
      this.solvent = solvent;
      $('#hs-dilute-solvent').textContent = solvent;
    }
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.ask(), 200);
  }

  // what is typed: each field's number (its default where blank), else why not
  _typed() {
    const oil = this.solvent === 'water' ? {} : this.page._oil();
    const t = { density: oil.oil_density ?? null }, bad = [];
    for (const [id, key, dflt] of HS_DILUTE_FIELDS) {
      const el = $(id), typed = el.value.trim();
      const v = typed === '' && !el.validity.badInput ? dflt : +typed;
      const ok = v == null || (Number.isFinite(v) && v > 0);
      el.classList.toggle('invalid', !ok);
      if (!ok) bad.push(el.closest('label').querySelector('span').textContent);
      t[key] = v;
    }
    if (oil.error) t.error = oil.error;
    else if (bad.length) t.error = `Give ${bad.join(', ')} as a number more than 0.`;
    else if (t.neatMin > t.neatMax) t.error = "The neat chemical's least is more than its most.";
    else if (t.min != null && t.max != null && t.min > t.max) t.error = "The dilutions' least is more than their most.";
    else if (t.ml > 1000) t.error = 'At most 1,000 mL of solvent in each vial.'; // (main.DILUTION_MAX_ML)
    return t;
  }

  async ask() {
    const out = $('#hs-dilute-out'), status = $('#hs-dilute-status');
    const comps = this.page.components;
    const given = comps.map((c) => ({ odor_id: c.odor_id, conc: hsConc(c.log10_conc) })).filter((c) => c.conc != null);
    const t = this._typed();
    if (!given.length || t.error) {
      this.seq++;
      out.innerHTML = '';
      status.textContent = t.error || (comps.length ? 'Give the odors of the mixture their concentrations to see how to make each.'
        : 'Add odors to the mixture above, with their concentrations, to see how to make each.');
      return;
    }
    const json = { targets: given.map((c) => c.conc), solvent_ml: t.ml, neat_ul: [t.neatMin, t.neatMax], dilution_ul: [t.min, t.max] };
    const key = JSON.stringify(json);
    const seq = ++this.seq;
    if (!this.cache.has(key)) {
      try {
        this.cache.set(key, await api('/api/headspace/dilutions', { method: 'POST', json }));
      } catch (e) {
        if (seq === this.seq) { status.textContent = `Could not plan them: ${e.message}`; out.innerHTML = ''; }
        return;
      }
    }
    if (seq !== this.seq) return;
    const odors = this.page.odors, showAbbrev = abbrevShower([...(odors?.values() || [])].map((o) => o.abbrev));
    const left = comps.filter((c) => hsConc(c.log10_conc) == null).map((c) => { const o = odors?.get(c.odor_id); return o ? showAbbrev(o.abbrev) || o.name : `odor #${c.odor_id}`; });
    status.textContent = left.length ? `Left out, with no concentration yet: ${left.join(', ')}.` : '';
    this.render(this.cache.get(key), given, t);
  }

  render(res, given, t) {
    const odors = this.page.odors;
    const showAbbrev = abbrevShower([...(odors?.values() || [])].map((o) => o.abbrev));
    const label = (id) => { const o = odors?.get(id); return o ? showAbbrev(o.abbrev) || o.name : `odor #${id}`; };
    const neat = `${hsVolume(t.neatMin)}–${hsVolume(t.neatMax)} µL`;
    const [lo, hi] = res.dilution_limits;
    const vols = res.volumes;
    const into = !vols.length ? ''
      : vols.length === 1 ? `, and into each next, <b>${hsVolume(vols[0].ul)} µL</b> of the vial before`
      : `, and into each next, of the vial before: ${vols.map((v) => `<b>${hsVolume(v.ul)} µL</b> for ${esc(v.odors.map((i) => label(given[i].odor_id)).join(', '))}`).join('; ')}
        (no one volume within the dilutions’ limits makes every odor with ${neat} of its neat chemical)`;
    const outside = vols.filter((v) => !v.within).map((v) => `<p class="msg warn">No volume of dilutions from ${hsVolume(lo)} to ${hsVolume(hi)} µL makes
      ${esc(v.odors.map((i) => label(given[i].odor_id)).join(', '))} with ${neat} of ${v.odors.length === 1 ? 'its' : 'their'} neat chemical${v.odors.length === 1 ? '' : 's'}, so ${hsVolume(v.ul)} µL.</p>`).join('');
    const rows = res.odors.map((o, i) => {
      const id = given[i].odor_id, od = odors?.get(id);
      const n = Math.max(o.vials.length - 1, 0);
      const vials = o.vials.map((v, j) => (j === n ? `<b>${hsLog(v)}</b>` : hsLog(v))).join(' → ');
      return `<tr><td><a href="#odors/${id}">${esc(od?.name || `odor #${id}`)}</a>${od?.abbrev ? ` <span class="muted">${esc(showAbbrev(od.abbrev))}</span>` : ''}</td>
        <td class="num">${esc(shortConc(given[i].conc))}</td>
        <td class="num${o.ok ? '' : ' hs-off'}">${o.neat_ul == null ? '<span class="muted">itself</span>' : hsVolume(o.neat_ul)}</td>
        <td class="num">${n ? `${n} × ${hsVolume(o.dilution_ul)} µL` : '<span class="muted">none</span>'}</td>
        <td class="hs-vials">${vials}</td><td class="notes">${hsNotes(o.notes.map(esc))}</td></tr>`;
    }).join('');
    const total = res.odors.reduce((sum, o) => sum + o.vials.length, 0);
    const ml = +t.ml.toPrecision(4), weighed = t.density != null; // (paraffin oil, at the density given with the mixture)
    const amount = (vials) => (weighed ? `${(vials * t.ml * t.density).toPrecision(4)} g` : `${+(vials * t.ml).toPrecision(4)} mL`);
    $('#hs-dilute-out').innerHTML = `${outside}
      <p>Into each vial, <b>${amount(1)}</b> of ${esc(this.solvent)}${weighed ? ` (${ml} mL at ${+t.density.toPrecision(4)} g/mL, weighed)` : ''};
        then into the first, the neat chemical${into}. The last vial has the concentration.</p>
      <div class="hs-wide"><table class="odor-table hs-table"><thead><tr><th>Odor</th><th>log<sub>10</sub> conc. (v/v)</th>
        <th title="Into the first vial">Neat chemical (µL)</th><th title="How many, of how much of the vial before">Dilutions</th>
        <th title="As pipetted (volumes taken as additive), the first with the neat chemical">Vials (log<sub>10</sub> v/v)</th><th>Notes</th></tr></thead>
      <tbody>${rows}</tbody></table></div>
      <p class="hs-dilute-total">In all, <b>${hsPlural(total, 'vial')}</b>, each with an aliquot of ${ml} mL of solvent:
        ${amount(total)} of ${esc(this.solvent)}.</p>`;
  }
}

// foods' volatiles from VCF, in the Headspace calculator: a search of its products, one
// quantity of each chemical, the headspace over the samples and the paraffin oil to match
const HS_VCF_KEY = 'olfdb.headspace.vcf';
const HS_VCF_STATS = [['median', 'median'], ['mean', 'mean'], ['geomean', 'geometric mean'], ['max', 'maximum'], ['min', 'minimum']]; // (vcf.STATS)
const HS_VCF_MAX_LINES = 2000; // matching lines shown (all of them in the CSV)
const HS_VCF_MAX_COLUMNS = 8; // products, at most, each shown in a column of its own
const HS_VCF_POLL_MS = 3000; // how often it asks again, while what oil needs is looked up
const HS_MAX_ODORS = 50; // in a mixture (main.HEADSPACE_MAX_ODORS)
const HS_VCF_LAW = { henry: "Henry's law", raoult: "vapor pressure (Raoult's law)" }; // (over the samples)
const hsPlural = (n, word) => `${n.toLocaleString()} ${word}${n === 1 ? '' : 's'}`;
const hsNotes = (notes) => (notes.length ? `<ul>${notes.map((t) => `<li>${t}</li>`).join('')}</ul>` : ''); // (each HTML)
const HS_VCF_MERGED = { sum: 'summed', mean: 'averaged', max: 'the highest taken' }; // (reference.MERGES)

// what may make a VCF search's chemicals (as /api/headspace/vcf gives them, `vcf.search`'s
// ambiguity) miscounted, as the Reference data tab warns of it: {html: warnings of it all
// (first what is not resolved, then the odors of the odor table only as the same but for
// stereochemistry), of: chemical -> what of it, as text}
function hsVcfAmbiguity(chems, merge, odorName = () => null) {
  const of = new Map(), unresolved = [], stereo = [];
  const add = (c, text) => of.set(c, [of.get(c), text].filter(Boolean).join('; '));
  const named = (xs) => xs.map((x) => x.name).join(' or ');
  const odorRow = new Map(chems.filter((c) => c.odor_id != null).map((c) => [c.odor_id, c]));
  for (const c of chems) {
    const a = c.ambiguity;
    if (a.overlap) {
      const t = `in ${hsPlural(a.overlap.samples, 'sample')} of the ${a.overlap.of} quantifying it, VCF gives ${a.overlap.parts.join(' and ')},
        which may be one another's total or the same chemical, not distinct isomers (${HS_VCF_MERGED[merge] || merge}${merge === 'sum' ? ', so then counted twice' : ''})`;
      add(c, t);
      unresolved.push([c.name, t]);
    }
    for (const [odors, t, also] of [[a.maybe, `of no structure given in VCF, may be ${named(a.maybe)}, but is not counted as ${a.maybe.length > 1 ? 'any of them' : 'it'}`,
      'may be it too (no structure given in VCF), but is not counted as it'],
    [a.candidates, `could be ${named(a.candidates)}, so is counted as none of them`, 'could be it too, but is not counted as it']]) {
      if (!odors.length) continue;
      add(c, t);
      unresolved.push([c.name, t]);
      for (const o of odors) if (odorRow.has(o.id)) add(odorRow.get(o.id), `${c.name} ${also}`);
    }
    if (a.stereo.length) {
      const odor = odorName(c.odor_id) || 'the odor';
      const t = `${c.parts.length > 1 ? `${a.stereo.join(', ')} ${a.stereo.length > 1 ? 'are' : 'is'}` : 'it is'} ${odor} of the odor table only as the same
        but for stereochemistry that one of the two leaves unspecified`;
      add(c, t);
      stereo.push([c.name, t]);
    }
  }
  const list = (xs) => `<ul class="small">${xs.slice(0, 20).map(([n, t]) => `<li><b>${esc(n)}</b>: ${esc(t)}</li>`).join('')}${
    xs.length > 20 ? `<li>and ${xs.length - 20} more (⚠ below, and in the CSV)</li>` : ''}</ul>`;
  const html = (unresolved.length ? `<div class="msg warn"><b>${unresolved.length === 1 ? 'This may be' : 'These may be'} miscounted, unresolved
      (⚠ by ${unresolved.length === 1 ? 'it' : 'each'} below):</b>${list(unresolved)}</div>` : '')
    + (stereo.length ? `<div class="msg warn"><b>${stereo.length === 1 ? 'An odor' : 'Odors'} of the odor table here only as the same but for
      stereochemistry (as matched in the Reference data and Compare tabs):</b>${list(stereo)}</div>` : '');
  return { html, of };
}

// a value linked to the first URL in where it is from (as VCF's file gives them), titled by all of that
function sourceLink(html, source) {
  const url = String(source || '').match(/https?:\/\/[^\s()]+/)?.[0];
  if (url) return `<a href="${esc(url)}" target="_blank" rel="noopener" title="${esc(source)}">${html}</a>`;
  return source ? `<span title="${esc(source)}">${html}</span>` : html;
}

class HeadspaceVcf {
  constructor(page) {
    this.page = page; // the Headspace calculator, whose mixture it can set
    const saved = LS.get(HS_VCF_KEY, {});
    this.sources = null; // the VCF reference datasets (/api/headspace/vcf)
    this.savedSource = saved.source;
    this.res = null; // the search shown
    this.asked = null; // what it was of, as asked
    this.seq = 0; // of the searches asked, so that only the last is shown
    this.timer = null;
    for (const [id, key] of [['#hs-vcf-refs', 'refs'], ['#hs-vcf-products', 'products']]) {
      const sel = $(id);
      sel.innerHTML = HS_VCF_STATS.map(([k, label]) => `<option value="${k}">${esc(label)}</option>`).join('');
      sel.value = HS_VCF_STATS.some(([k]) => k === saved[key]) ? saved[key] : 'median';
    }
    const units = $('#hs-vcf-units');
    units.innerHTML = HS_UNITS.map(([k, label]) => `<option value="${k}">${esc(label)}</option>`).join('');
    units.value = HS_UNITS.some(([k]) => k === saved.units) ? saved.units : 'ppb';
    units.addEventListener('change', () => { this.save(); this.render(); });
    $('#hs-vcf-model').value = HS_MODELS.includes(saved.model) ? saved.model : '';
    const sort = $('#hs-vcf-sort');
    sort.value = ['quantity', 'headspace', 'name'].includes(saved.sort) ? saved.sort : 'quantity';
    sort.addEventListener('change', () => { this.save(); this.render(); });
    for (const id of ['#hs-vcf-refs', '#hs-vcf-products', '#hs-vcf-model', '#hs-vcf-source']) {
      $(id).addEventListener('change', () => {
        if (id === '#hs-vcf-source') this.fillNames();
        this.save();
        if (this.res) this.search();
      });
    }
    const q = $('#hs-vcf-query');
    q.value = saved.query || '';
    q.addEventListener('input', () => this.renderState());
    q.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); this.search(); } });
    $('#hs-vcf-go').addEventListener('click', () => this.search());
    for (const [id] of HS_OIL_FIELDS) $(id).addEventListener('change', () => { if (this.res?.oil && !page._oil().error) this.search(); });
  }

  save() {
    LS.set(HS_VCF_KEY, { query: $('#hs-vcf-query').value, source: $('#hs-vcf-source').value || this.savedSource,
      refs: $('#hs-vcf-refs').value, products: $('#hs-vcf-products').value, model: $('#hs-vcf-model').value, units: $('#hs-vcf-units').value,
      sort: $('#hs-vcf-sort').value });
  }

  // whether what the search shown needs is still being looked up
  pending() { return !!(this.res?.lookups?.pending || this.res?.oil?.pending); }

  // the VCF reference datasets, read once; a search with something being looked up asked again
  async load() {
    if (this.sources) {
      this.render();
      if (this.pending()) this.search({ poll: true });
      return;
    }
    const status = $('#hs-vcf-status');
    status.textContent = "Reading VCF's foods…";
    try {
      ({ sources: this.sources } = await api('/api/headspace/vcf'));
    } catch (e) { status.textContent = `Could not read VCF's foods: ${e.message}`; return; }
    const ok = this.sources.filter((s) => !s.error);
    const sel = $('#hs-vcf-source');
    sel.innerHTML = this.sources.map((s) => `<option value="${esc(s.id)}"${s.error ? ' disabled' : ''}>${esc(s.title)}${s.error ? ` (${esc(s.error)})` : ''}</option>`).join('');
    sel.value = (ok.find((s) => s.id === this.savedSource) || ok[0] || {}).id || '';
    $('#hs-vcf-source-field').hidden = this.sources.length < 2;
    this.fillNames();
    status.textContent = !this.sources.length
      ? "No VCF data yet: add VCF's CSV in the Admin tab (Reference data), as one value per line, with its k_henry and vapor_pressure columns."
      : !ok.length ? `It cannot be read: ${this.sources[0].error}` : '';
    this.renderState();
  }

  source() { return this.sources?.find((s) => s.id === $('#hs-vcf-source').value && !s.error) || null; }

  // what can be searched for, suggested as it is typed: groups, categories and products
  fillNames() {
    const s = this.source();
    const names = s ? [...new Set([...s.groups, ...s.categories, ...s.products])] : [];
    $('#hs-vcf-names').innerHTML = names.map((n) => `<option value="${esc(n)}"></option>`).join('');
  }

  renderState() { $('#hs-vcf-go').disabled = !this.source() || !$('#hs-vcf-query').value.trim() || !!this.busy; }

  // with `poll`, the search shown asked again (for what was looked up since), saying nothing while it is
  async search({ poll = false } = {}) {
    clearTimeout(this.timer);
    const s = this.source(), query = $('#hs-vcf-query').value.trim();
    if (!s || (!query && !poll)) return;
    const status = $('#hs-vcf-status');
    const model = $('#hs-vcf-model').value || null, oil = model ? this.page._oil() : {};
    if (!poll && oil.error) { status.textContent = oil.error; return; }
    const json = poll ? this.asked : { source: s.id, query, across_references: $('#hs-vcf-refs').value,
      across_products: $('#hs-vcf-products').value, model, ...oil };
    const seq = ++this.seq;
    this.save();
    if (!poll) {
      this.busy = true;
      this.renderState();
      status.textContent = 'Searching…';
    }
    let res;
    try {
      res = await api('/api/headspace/vcf', { method: 'POST', json });
    } catch (e) {
      if (seq === this.seq) status.textContent = `Could not search: ${e.message}`;
    } finally {
      if (seq === this.seq) { this.busy = false; this.renderState(); }
    }
    if (seq !== this.seq || !res) return;
    if (!poll) status.textContent = '';
    this.res = res;
    this.asked = json;
    this.render();
    if (this.pending()) this.timer = setTimeout(() => { if (currentTab === 'headspace') this.search({ poll: true }); }, HS_VCF_POLL_MS);
  }

  // the search shown, its chemicals' headspace in the units chosen
  render() {
    const box = $('#hs-vcf-results');
    const res = this.res;
    if (!res) { box.hidden = true; box.innerHTML = ''; return; }
    box.hidden = false;
    const [unit, unitLabel, unitShort, of] = HS_UNITS.find(([k]) => k === $('#hs-vcf-units').value) || HS_UNITS[0];
    const amount = (pa, mw) => (pa == null ? '' : unit === 'log10' ? (pa > 0 ? of(pa).toFixed(2) : '−∞') : sigHtml(of(pa, mw)));
    const statLabel = (k) => HS_VCF_STATS.find(([s]) => s === k)?.[1] || k;
    const { products, chemicals: chems, lines, references, oil } = res;
    const several = products.length > 1, columns = several && products.length <= HS_VCF_MAX_COLUMNS;
    const odors = this.page.odors;
    const showAbbrev = abbrevShower([...(odors?.values() || [])].map((o) => o.abbrev));
    const plural = hsPlural;
    const vcfLink = (p) => (p.url ? `<a href="${esc(p.url)}" target="_blank" rel="noopener" title="Its page in VCF">${esc(p.name)}</a>` : esc(p.name));
    const ambiguity = hsVcfAmbiguity(chems, res.merge, (id) => odors?.get(id)?.name);
    const warned = (c) => (ambiguity.of.has(c) ? ` <span class="warn" title="${esc(ambiguity.of.get(c))}">⚠</span>` : '');
    // (of several chemicals of the file that are one odor: the odor's name, and theirs under it)
    const name = (c) => (c.parts.length > 1 ? `${esc(c.name)}${warned(c)}<div class="muted small">${c.parts.map(vcfLink).join(', ')}:
      ${HS_VCF_MERGED[res.merge] || res.merge} in each sample</div>` : `${vcfLink(c)}${warned(c)}`);
    const cid = (c) => (c.cid ? `<a href="https://pubchem.ncbi.nlm.nih.gov/compound/${c.cid}" target="_blank" rel="noopener">${c.cid}</a>` : '<span class="muted">none</span>');
    const odor = (c) => {
      const o = c.odor_id != null ? odors?.get(c.odor_id) : null;
      return o ? `<a href="#odors/${o.id}" title="${esc(o.name)}">${esc(showAbbrev(o.abbrev) || o.name)}</a>` : '';
    };
    const productHeads = () => (columns ? products.map((p) => `<th class="num" title="${esc(p.name)}">${esc(p.name.length > 18 ? `${p.name.slice(0, 17)}…` : p.name)}</th>`).join('') : '');
    const head = `<div class="step-head"><h2>VCF: ${esc(res.query)}</h2><span class="muted">${plural(lines.length, 'line')} of ${plural(products.length, 'product')}
      (${plural(references.length, 'reference')}), ${plural(chems.length, 'chemical')}, in ${esc(res.source.title)}</span>
      ${lines.length ? `<span class="hs-results-tools"><details class="menu menu-right" id="hs-vcf-download"><summary class="btn small">Download tables</summary>
        <div class="menu-list">
          <button type="button" data-vcf-file="chemicals">Per chemical (CSV)</button>
          <button type="button" data-vcf-file="lines">Matching lines (CSV)</button>
          <p class="menu-note">Per chemical: its quantity in the samples (and in each product's), the headspace over them in every unit${oil && !oil.error ? ', the v/v in paraffin oil' : ''}, and what was used.<br><br>Matching lines: as in VCF's file, all of them.</p>
        </div></details></span>` : ''}</div>`;
    if (!lines.length) {
      box.innerHTML = `${head}<p class="muted">No product, category or group has “${esc(res.query)}” in it.</p>`;
      return;
    }

    // the chemicals in the order chosen (those with none of it last), and by the most headspace first
    const desc = (f) => (a, b) => (f(chems[b]) ?? -Infinity) - (f(chems[a]) ?? -Infinity) || a - b;
    const sorted = (how) => chems.map((_, i) => i).sort(how === 'name' ? (a, b) => chems[a].name.localeCompare(chems[b].name) || a - b
      : desc(how === 'headspace' ? (c) => c.pa : (c) => c.ppm));
    const order = sorted($('#hs-vcf-sort').value), byHeadspace = sorted('headspace');
    const rank = new Map(order.map((i, k) => [i, k]));

    const productRows = products.map((p) => `<tr><td>${esc(p.name)}</td><td>${esc(p.category || '')}</td><td>${esc(p.group || '')}</td>
      <td class="num">${p.references}</td><td class="num">${p.chemicals}</td><td class="num">${p.lines}</td></tr>`).join('');
    const lineOrder = lines.map((_, k) => k).sort((a, b) => rank.get(lines[a][0]) - rank.get(lines[b][0]) || (lines[b][4] ?? -1) - (lines[a][4] ?? -1));
    const lineRows = lineOrder.slice(0, HS_VCF_MAX_LINES).map((k) => lines[k]).map(([ci, pi, ri, qty, v, named]) => `<tr><td>${esc(named)}${
      chems[ci].parts.length > 1 ? ` <span class="muted small">(${esc(chems[ci].name)})</span>` : ''}</td>
      <td>${esc(products[pi].name)}</td><td class="hs-ref">${esc(references[ri])}</td><td class="num">${esc(qty ?? '')}</td><td class="num">${sigHtml(v)}</td></tr>`).join('');
    const per = (c) => new Map(c.per_product.map(([i, v, n], j) => [i, { ppm: v, refs: n, pa: c.per_product_pa[j] }]));

    const liquidRows = order.map((i) => {
      const c = chems[i], p = per(c);
      return `<tr><td>${name(c)}</td><td class="num">${cid(c)}</td><td>${odor(c)}</td>
        ${columns ? products.map((_, i) => `<td class="num">${p.has(i) ? `<span title="${plural(p.get(i).refs, 'reference')}">${sigHtml(p.get(i).ppm)}</span>` : ''}</td>`).join('') : ''}
        <td class="num hs-amount">${c.ppm == null ? '<span class="muted">not quantified</span>' : sigHtml(c.ppm)}</td>
        <td class="num">${c.references}${several ? ` <span class="muted">(${plural(c.products, 'product')})</span>` : ''}</td>
        <td class="num">${c.min == null ? '' : c.min === c.max ? sigHtml(c.min) : `${sigHtml(c.min)} – ${sigHtml(c.max)}`}</td></tr>`;
    }).join('');

    const total = (pas) => {
      const known = pas.filter(([pa]) => pa != null);
      if (!known.length) return '';
      return unit === 'ug_l' ? sigHtml(known.reduce((t, [pa, mw]) => t + (mw ? of(pa, mw) : 0), 0)) : amount(known.reduce((t, [pa]) => t + pa, 0));
    };
    // a Henry's law constant or vapor pressure as used: where it is from, whether the file's differs, whether being looked up
    const used = (c, p) => {
      const looking = c.pending.includes(p) || c.pending.includes(`est_${p}`);
      if (c[p] == null) return looking ? '<span class="muted">looking up…</span>' : '';
      const from = c[`${p}_from`], mismatch = c.mismatches.find((m) => m.prop === p);
      return sourceLink(sigHtml(c[p]), c[`${p}_source`])
        + (from === 'file' ? ` <span class="hs-tag file" title="As in VCF's file${looking ? '' : ': chemutils found none'}">file</span>`
          : measuredTag(c[`${p}_measured`], from === 'estimate' ? c[`${p}_source`] : ''))
        + (mismatch ? `<br><span class="hs-mismatch" title="VCF's file has ${esc(String(mismatch.file))}: what chemutils finds is used">⚠ file: ${sigHtml(mismatch.file)}</span>` : '')
        + (looking && from !== 'chemutils' ? ' <span class="muted" title="Being looked up through chemutils">…</span>' : '');
    };
    const hsRows = order.map((i) => {
      const c = chems[i], p = per(c);
      const by = c.law === 'henry' && c.k_henry_from === 'estimate' ? "Henry's law (estimated K_H)" : HS_VCF_LAW[c.law];
      return `<tr><td>${name(c)}</td><td class="hs-by">${c.law ? esc(by) : '<span class="muted">—</span>'}</td>
        <td class="num${c.law === 'henry' ? ' hs-used' : ''}">${used(c, 'k_henry')}</td><td class="num${c.law === 'raoult' ? ' hs-used' : ''}">${used(c, 'vapor_pressure')}</td>
        <td class="num">${c.molar_mass != null ? c.molar_mass.toFixed(2) : ''}</td>
        ${columns ? products.map((_, j) => `<td class="num">${p.has(j) ? amount(p.get(j).pa, c.molar_mass) : ''}</td>`).join('') : ''}
        <td class="num hs-amount">${amount(c.pa, c.molar_mass)}</td><td class="notes">${hsNotes([...c.notes, ...c.headspace_notes].map(esc))}</td></tr>`;
    }).join('');
    const computed = chems.filter((c) => c.pa != null);
    const hsTotal = `<tr class="hs-total"><td colspan="5">All together${computed.length < chems.length ? ' (of those that could be computed)' : ''}</td>
      ${columns ? products.map((_, j) => `<td class="num">${total(chems.map((c) => [per(c).get(j)?.pa ?? null, c.molar_mass]))}</td>`).join('') : ''}
      <td class="num hs-amount">${total(chems.map((c) => [c.pa, c.molar_mass]))}</td><td></td></tr>`;

    const lk = res.lookups || { pending: 0, mismatches: 0 };
    const mismatched = order.map((i) => chems[i]).filter((c) => c.mismatches.length);
    const what = (c) => c.mismatches.map((m) => (m.prop === 'k_henry' ? 'K_H' : 'vapor pressure')).join(' and ');
    const notices = ambiguity.html + (lk.pending ? `<p class="msg info">Looking up K<sub>H</sub> and vapor pressures of ${plural(lk.pending, 'chemical')} through chemutils,
        in the background: those VCF's file lacks first, then checking those it has (a few seconds each, the first time: kept). This updates as they come.</p>` : '')
      + (mismatched.length ? `<p class="msg warn">For ${plural(mismatched.length, 'chemical')} of these, chemutils finds a K<sub>H</sub> or vapor pressure
        that differs from VCF's file's by more than ${Math.round(lk.tolerance * 100)}%: what it finds is used (⚠ by the file's, below).
        <span class="small">${mismatched.slice(0, 12).map((c) => `${esc(c.name)} (${what(c)})`).join(', ')}${mismatched.length > 12 ? `, and ${mismatched.length - 12} more` : ''}.</span></p>` : '');
    const across = `each reference's lines on a product averaged${chems.some((c) => c.parts.length > 1) ? ` (and of those that are one odor of the odor table, ${HS_VCF_MERGED[res.merge] || res.merge}, as in the Compare tab)` : ''}, the ${statLabel(this.asked.across_references)} of each product's references${several ? `, then the ${statLabel(this.asked.across_products)} of the products` : ''}, of those that quantify it`;
    box.innerHTML = `${head}${notices}
      <h3>Products</h3>
      <div class="hs-wide"><table class="odor-table hs-table"><thead><tr><th>Product</th><th>Category</th><th>Group</th><th class="num">References</th>
        <th class="num">Chemicals</th><th class="num">Lines</th></tr></thead><tbody>${productRows}</tbody></table></div>
      <details class="hs-vcf-lines"><summary>Every matching line (${lines.length.toLocaleString()})</summary>
        ${lines.length > HS_VCF_MAX_LINES ? `<p class="muted small">The first ${HS_VCF_MAX_LINES.toLocaleString()} of them: every one is in the CSV (Download tables).</p>` : ''}
        <div class="hs-scroll"><table class="odor-table hs-table"><thead><tr><th>Chemical</th><th>Product</th><th>Reference</th>
          <th class="num" title="As written in VCF">Quantity</th><th class="num" title="The reference dataset's value of the line">mg/kg</th></tr></thead><tbody>${lineRows}</tbody></table></div></details>
      <h3>In the samples (mg/kg)</h3>
      <p class="muted small">Of each chemical: ${across}${several && !columns ? `. Each product's are in the CSV (${products.length} products)` : ''}.</p>
      <div class="hs-wide"><table class="odor-table hs-table"><thead><tr><th>Chemical</th><th class="num">CID</th><th title="The odor of the odor table it is">Odor</th>
        ${productHeads()}<th class="num">${several ? 'All' : 'Quantity'} (mg/kg)</th><th class="num" title="Quantifying it: each a reference on a product">References</th>
        <th class="num" title="Of its lines">Range</th></tr></thead><tbody>${liquidRows}</tbody></table></div>
      <h3>Headspace over the samples, as water</h3>
      <p class="muted small">At equilibrium at ${+res.temperature_c.toFixed(2)} °C, in ${esc(unitLabel)}: by Henry's law, else by Raoult's law with its vapor pressure; what is used is in bold.
        Each as chemutils finds it, else as in VCF's file (<span class="hs-tag file">file</span>), else estimated (<span class="hs-tag estimate">estimate</span>).</p>
      <div class="hs-wide"><table class="odor-table hs-table"><thead><tr><th>Chemical</th><th>By</th>
        <th class="num" title="Henry's law solubility constant in water at 25 °C: from henrys-law.org, else NIST; else VCF's file's; else estimated from its solubility in water over its vapor pressure">K<sub>H</sub> in water (mol/m³/Pa)</th>
        <th class="num" title="From PubChem; else VCF's file's; else estimated from its structure (SIMPOL.1)">Vapor pressure (kPa)</th><th class="num" title="From its InChI">Molar mass (g/mol)</th>
        ${productHeads()}<th class="num">Headspace (${esc(unitShort)})</th><th>Notes</th></tr></thead><tbody>${hsRows}${hsTotal}</tbody></table></div>
      ${oil ? this.oilHtml(order, amount, unitShort, byHeadspace) : ''}`;
    wireMenu($('#hs-vcf-download', box), ({ vcfFile }) => this.downloadCsv(vcfFile));
    $('#hs-vcf-mix', box)?.addEventListener('click', () => this.toMixture(byHeadspace));
  }

  // the table of the v/v in paraffin oil that gives each chemical's headspace, in `order` (the
  // chemicals' indices), those that can be made the mixture by the most headspace first (`byHeadspace`)
  oilHtml(order, amount, unitShort, byHeadspace) {
    const { chemicals: chems, oil } = this.res;
    if (oil.error) return `<h3>In paraffin oil, for the same headspace</h3><p class="msg warn">${esc(oil.error)}</p>`;
    const link = (r, p, html) => (r.links?.[p] ? `<a href="${esc(r.links[p])}" target="_blank" rel="noopener">${html}</a>` : html);
    const shown = order.filter((i) => oil.chemicals[i]);
    const rows = shown.map((i) => {
      const c = chems[i], r = oil.chemicals[i], pr = r.properties || {};
      const vpTitle = r.vapor_pressure_source ? `Used to estimate its Henry's law constant: ${r.vapor_pressure_source}` : '';
      const vpLink = r.vapor_pressure_source ? null : pr.vapor_pressure != null ? 'vapor_pressure' : 'est_vapor_pressure';
      const vp = r.vapor_pressure == null ? ''
        : `${vpLink ? link(r, vpLink, sigHtml(r.vapor_pressure)) : `<span title="${esc(vpTitle)}">${sigHtml(r.vapor_pressure)}</span>`}${measuredTag(r.vapor_pressure_measured, vpTitle)}`;
      const kTitle = r.sources?.k_henry_pfo || '';
      const k = r.law === 'henry' ? `<span title="${esc(kTitle)}">${sigHtml(r.k_henry)}</span>${measuredTag(r.k_henry_measured, kTitle)}`
        : r.law ? '<span class="muted" title="Not by Henry\'s law: see its notes">—</span>' : '';
      const dens = r.pending || !r.law ? '' : pr.density != null ? link(r, 'density', sigHtml(pr.density)) : '<span class="muted">1 (assumed)</span>';
      const notes = [...r.notes.map(esc), ...Object.entries(r.failed || {}).map(([p, e]) => `${esc(HS_PROPS[p] || p)} could not be looked up:
        <span class="muted" title="${esc(e)}">${esc(e.length > 90 ? `${e.slice(0, 90)}…` : e)}</span>`)];
      return `<tr${r.pending ? ' class="hs-pending"' : ''}><td>${esc(c.name)}</td><td class="hs-by">${r.law ? esc({ henry: "Henry's law", raoult: "Raoult's law" }[r.law]) : ''}</td>
        <td class="num">${k}</td><td class="num">${vp}</td><td class="num">${dens}</td><td class="num">${amount(c.pa, c.molar_mass)}</td>
        <td class="num hs-amount">${r.log10_conc == null ? '' : esc(shortConc(r.log10_conc))}</td><td class="notes">${hsNotes(notes)}</td></tr>`;
    }).join('');
    const done = order.filter((i) => oil.chemicals[i]?.log10_conc != null);
    const totalRow = done.length > 1 ? `<tr class="hs-total"><td colspan="6">All together${done.length < shown.length ? ' (of those that could be computed)' : ''}</td>
      <td class="num hs-amount">${esc(shortConc(Math.log10(oil.total)))}</td><td class="notes">${oil.total > 1 ? 'more than the whole solution: they cannot all be in it' : `${sigHtml(oil.total * 100)}% of the solution`}</td></tr>` : '';
    const mix = this.mixable(byHeadspace);
    const how = oil.model === 'henry' ? "by Henry's law, with constants estimated as chemutils does" : "by Raoult's law only";
    return `<h3>In paraffin oil, for the same headspace</h3>
      <p class="muted small">Every chemical with a headspace, together in paraffin oil of ${+oil.solvent_density.toPrecision(4)} g/mL and ${+oil.solvent_molar_mass.toPrecision(5)} g/mol (as given with the mixture above, in paraffin oil) ${how} (as the mixture above computes it, backwards).
        The odors of the odor table among them can be made the mixture above, to see or change.</p>
      ${oil.pending ? `<p class="msg info">Looking up what is needed in oil of ${oil.pending} of them through chemutils, in the background:
        a few seconds each, the first time (kept). This updates as they come.</p>` : ''}
      <div class="hs-wide"><table class="odor-table hs-table"><thead><tr><th>Chemical</th><th>By</th>
        <th class="num" title="Henry's law solubility constant in paraffin oil at 25 °C: estimated as chemutils does for n-hexadecane, but of this oil: its moles in a volume, and the activity coefficient of the chemical in the n-alkane of about its molar mass">K<sub>H</sub> in oil (mol/m³/Pa)</th>
        <th class="num" title="As used: from PubChem, else estimated from its structure; by Henry's law, the one its constant was estimated with">Vapor pressure (kPa)</th>
        <th class="num">Density (g/mL)</th><th class="num" title="Over the samples">Headspace (${esc(unitShort)})</th><th>log<sub>10</sub> conc. (v/v)</th><th>Notes</th></tr></thead>
        <tbody>${rows}${totalRow}</tbody></table></div>
      <div class="actions"><button type="button" class="btn" id="hs-vcf-mix"${mix.picked.length ? '' : ' disabled'}>Make them the mixture</button>
        <span class="muted small">${mix.picked.length ? `the ${hsPlural(mix.picked.length, 'odor')} of the odor table among them${mix.over ? ` with the most headspace (at most ${HS_MAX_ODORS})` : ''}` : 'none of them is an odor of the odor table'}</span></div>`;
  }

  // the chemicals whose v/v in oil was computed that are odors of the odor table (once each, at
  // most `HS_MAX_ODORS`, those with the most headspace first): their indices, and whether more are
  mixable(order) {
    const { chemicals: chems, oil } = this.res;
    const seen = new Set(), picked = [];
    for (const i of order) {
      const id = chems[i].odor_id;
      if (oil.chemicals[i]?.log10_conc == null || id == null || !this.page.odors?.has(id) || seen.has(id)) continue;
      seen.add(id);
      picked.push(i);
    }
    return { picked: picked.slice(0, HS_MAX_ODORS), over: picked.length > HS_MAX_ODORS };
  }

  // the mixture above made of them, in paraffin oil, by the model used
  toMixture(order) {
    const { chemicals: chems, oil, query } = this.res;
    const { picked, over } = this.mixable(order);
    const page = this.page;
    page.components = picked.map((i) => ({ odor_id: chems[i].odor_id, log10_conc: String(+oil.chemicals[i].log10_conc.toFixed(3)) }));
    page.solventChosen = true;
    $('#hs-solvent').value = 'paraffin oil';
    $('#hs-model').value = oil.model;
    const n = oil.chemicals.filter((r) => r?.log10_conc != null).length;
    const note = $('#hs-panel-note');
    note.hidden = false;
    note.textContent = `From VCF, “${query}”: ${picked.length} of the ${n} chemicals computed in paraffin oil (those that are odors of the odor table${over ? `, the ${HS_MAX_ODORS} with the most headspace` : ''}), at the v/v that gives each its headspace over the samples.`;
    page.changed();
    $('#hs-mixture').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  downloadCsv(which) {
    const { products, chemicals: chems, lines, references, oil, query } = this.res;
    const stem = `vcf_${query.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'search'}`;
    const odor = (c) => (c.odor_id != null ? this.page.odors?.get(c.odor_id)?.name ?? '' : '');
    let rows;
    if (which === 'lines') {
      rows = [['chemical', 'inchi', 'cid', 'odor', 'product', 'category', 'group', 'reference', 'quantity', 'mg_kg'],
        ...lines.map(([ci, pi, ri, qty, v, named]) => {
          const c = chems[ci], p = products[pi], part = c.parts.find((x) => x.name === named) || c;
          return [named, part.inchi ?? '', part.cid ?? '', odor(c), p.name, p.category ?? '', p.group ?? '', references[ri], qty ?? '', v ?? ''];
        })];
    } else {
      const withOil = oil && !oil.error;
      const ambiguity = hsVcfAmbiguity(chems, this.res.merge, (id) => this.page.odors?.get(id)?.name).of;
      rows = [['chemical', 'inchi', 'cid', 'odor', 'vcf_chemicals', 'ambiguity', 'molar_mass_g_mol', 'lines', 'references', 'products', 'min_mg_kg', 'max_mg_kg', 'mg_kg',
        ...products.map((p) => `mg_kg ${p.name}`), 'law', 'k_henry_mol_m3_pa', 'k_henry_from', 'k_henry_source', 'file_k_henry_mol_m3_pa',
        'vapor_pressure_kpa', 'vapor_pressure_from', 'vapor_pressure_source', 'file_vapor_pressure_kpa',
        ...HS_UNITS.map(([k]) => `headspace_${k}`), ...products.map((p) => `headspace_pa ${p.name}`), 'notes',
        ...(withOil ? ['oil_law', 'oil_k_henry_mol_m3_pa', 'oil_gamma_inf', 'oil_vapor_pressure_kpa', 'oil_density_g_ml', 'oil_log10_conc', 'oil_notes',
          'paraffin_oil_density_g_ml', 'paraffin_oil_molar_mass_g_mol'] : [])]];
      chems.forEach((c, i) => {
        const per = new Map(c.per_product.map(([j, v], n) => [j, [v, c.per_product_pa[n]]]));
        const r = withOil ? oil.chemicals[i] : null;
        rows.push([c.name, c.inchi ?? '', c.cid ?? '', odor(c), c.parts.map((p) => p.name).join('; '), ambiguity.get(c) ?? '',
          c.molar_mass ?? '', c.lines, c.references, c.products, c.min ?? '', c.max ?? '', c.ppm ?? '',
          ...products.map((_, j) => per.get(j)?.[0] ?? ''), c.law ?? '', c.k_henry ?? '', c.k_henry_from ?? '', c.k_henry_source ?? '',
          c.file.k_henry ?? '', c.vapor_pressure ?? '', c.vapor_pressure_from ?? '', c.vapor_pressure_source ?? '', c.file.vapor_pressure ?? '', ...HS_UNITS.map(([, , , f]) => (c.pa == null ? '' : f(c.pa, c.molar_mass) ?? '')),
          ...products.map((_, j) => per.get(j)?.[1] ?? ''), [...c.notes, ...c.headspace_notes].join('; '),
          ...(withOil ? [...(r ? [r.law ?? '', r.k_henry ?? '', r.gamma_inf ?? '', r.vapor_pressure ?? '', r.properties?.density ?? '', r.log10_conc ?? '', r.notes.join('; ')]
            : ['', '', '', '', '', '', '']), oil.solvent_density, oil.solvent_molar_mass] : [])]);
      });
    }
    saveBlob(new Blob([`${rows.map((l) => l.map(csvCell).join(',')).join('\n')}\n`], { type: 'text/csv' }), `${stem}_${which}.csv`);
  }
}

// ============================================================== ROI TRAINING
// Every fly of a glomeruli dataset with a diagnostic panel whose files to train a model to draw
// glomerulus ROIs with (al-diag-seg) are on tensor, those left out, and a download of them
// (roi_training.py): a link the browser saves as it comes, as it may be several GB.
const fmtSize = (n) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : fmtBytes(n));
const natural = (a, b) => a.localeCompare(b, undefined, { numeric: true });
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
// the bar of a column chart: rounded at its data end, square at the baseline
const barPath = (x, y, w, h) => {
  const r = Math.min(4, w / 2, h);
  return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
};
// clean steps for an axis of counts (1, 2, 5, 10, 20, ...), about `n` of them up to `max`
const countTicks = (max, n = 4) => {
  const raw = Math.max(1, max / n), mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((k) => k * mag).find((x) => x >= raw);
  return Array.from({ length: Math.floor(max / step) + 1 }, (_, i) => i * step);
};

class RoiTrainingPage {
  constructor() {
    this.data = null;
    this.st = null;
    this._seq = 0;
    $('#rt-stacks').addEventListener('change', () => this._renderDownload());
    $('#rt-refresh').addEventListener('click', () => this.load(true));
    $('#rt-by-uploader').addEventListener('change', () => this._renderHistogram());
    for (const id of ['#rt-cut-op', '#rt-count']) $(id).addEventListener('change', () => this._render());
    $('#rt-cut-n').addEventListener('input', () => this._render());
    $('#rt-cut-unit').addEventListener('change', () => this._convertCutoff());
    $('#rt-cut-reset').addEventListener('click', () => {
      $('#rt-cut-op').value = 'le';
      $('#rt-cut-n').value = '50';
      $('#rt-cut-unit').value = 'pct';
      $('#rt-count').value = 'all';
      this._render();
    });
    this.fits = new FitsPanel({ $, esc, api, msgBox, askDialog, fmtWhen, fmtSize, getName: () => settings.current().name,
      flies: () => this.data?.flies || null });
    this.predict = new PredictPanel({ $, esc, api, msgBox, askDialog, fmtWhen, getName: () => settings.current().name,
      player: () => player, naming: () => naming, flies: () => this.data?.flies || null,
      onData: () => { this.extract?.predictionsChanged(); this.extract?.renderBatches(); this.byGlomerulus?.predictionsChanged(this.predict.data?.predictions); },
      onMine: () => { if (this.extract?.data) this.extract.renderFlies(); } });
    this.extract = new ExtractPanel({ $, esc, api, msgBox, askDialog, fmtWhen, getName: () => settings.current().name,
      flies: () => this.data?.flies || null, mine: () => this.predict.mine, predictions: () => this.predict.data?.predictions || null,
      batches: () => this.predict.data?.batches || null, refreshBatches: () => this.predict.refresh() });
    this.byGlomerulus = new ByGlomerulusPanel({ $, esc, api, msgBox, naming: () => naming });
  }

  async load(again = false) {
    this.fits.load();
    this.predict.load();
    this.extract.load();
    this.byGlomerulus.load();
    if (this.data && !again) return;
    const seq = ++this._seq;
    $('#rt-download').hidden = true;
    $('#rt-status').replaceChildren(msgBox('info', 'Looking on tensor for each fly (half a minute, the first time)…'));
    // (first what the server found the last time, which it has at once, if it kept it: then what is there now)
    let shown = '';
    for (const kept of again ? [false] : [true, false]) {
      let r;
      try { r = await api(`/api/roi_training${kept ? '?kept=1' : ''}`); } catch (e) {
        if (seq === this._seq && !this.data) $('#rt-status').replaceChildren(msgBox('error', `Could not look on tensor: ${esc(e.message)}`));
        return;
      }
      if (seq !== this._seq) return;
      const { kept: when, ...found } = r, text = JSON.stringify(found);
      if (text !== shown) {
        shown = text;
        this.data = found;
        this._render();
        this.fits.renderOdors();
        this.predict.renderFlies();
        if (this.extract.data) this.extract.renderFlies();
      }
      if (!when) return;
    }
  }

  // whose a fly's ROIs are: its datasets' uploaders
  _uploader(f) { return [...new Set(f.datasets.map((d) => d.uploader || '?'))].sort(natural).join(' + '); }

  // The flies whose ROIs could be read, how many of them each glomerulus is in, and those
  // infrequently identified: in no more of them than the cutoff allows (`most`).
  _stats() {
    const flies = this.data.flies.filter((f) => f.glomeruli);
    const n = flies.length, count = new Map();
    for (const f of flies) for (const g of f.glomeruli) count.set(g, (count.get(g) || 0) + 1);
    const le = $('#rt-cut-op').value === 'le', v = Number($('#rt-cut-n').value);
    const limit = !Number.isFinite(v) ? 0 : $('#rt-cut-unit').value === 'pct' ? (v / 100) * n : v;
    const most = le ? Math.floor(limit + 1e-9) : Math.ceil(limit - 1e-9) - 1;
    const rare = new Set([...count].filter(([, c]) => c <= most).map(([g]) => g));
    return { flies, n, count, most, rare, mode: $('#rt-count').value };
  }

  // the glomeruli of a fly counted (at the top, in the table and in the histogram)
  _counted(f, st = this.st) {
    return st.mode === 'all' ? f.glomeruli : f.glomeruli.filter((g) => st.rare.has(g) === (st.mode === 'rare'));
  }

  // the cutoff in the other unit, meaning the same flies
  _convertCutoff() {
    const n = this.st?.n, v = Number($('#rt-cut-n').value), le = $('#rt-cut-op').value === 'le';
    if (n && Number.isFinite(v)) {
      const toFlies = $('#rt-cut-unit').value === 'flies';
      const x = toFlies ? (v / 100) * n : (v / n) * 1000;  // flies, or tenths of a percent
      $('#rt-cut-n').value = String(toFlies ? (le ? Math.floor(x + 1e-9) : Math.ceil(x - 1e-9)) : (le ? Math.ceil(x - 1e-9) : Math.floor(x + 1e-9)) / 10);
    }
    this._render();
  }

  _render() {
    const r = this.data;
    if (!r) return;
    const st = this.st = this._stats();
    const datasets = new Set(r.flies.flatMap((f) => f.datasets.map((d) => d.id)));
    const ds = (d) => `<a href="#browse/${d.id}">#${d.id}</a> <span class="muted">${esc(d.uploader)}</span>`;
    const fly = (f) => `<span title="${esc(f.dir)}">${esc(f.date)} fly ${f.fly_num}</span>`;
    let glom = '';
    if (st.n) {
      const k = st.flies.map((f) => this._counted(f).length);
      const what = { all: '', frequent: 'frequently identified ', rare: 'infrequently identified ' }[st.mode];
      const unread = r.flies.length - st.n;
      glom = `, ${Math.min(...k)}–${Math.max(...k)} (mean: ${(k.reduce((a, b) => a + b, 0) / k.length).toFixed(1)}) ${what}glomeruli`
        + (unread ? ` (the ROIs of ${plural(unread, 'fly', 'flies')} could not be read)` : '');
    }
    $('#rt-status').replaceChildren(msgBox(r.flies.length ? 'ok' : 'warn', r.flies.length
      ? `${plural(r.flies.length, 'fly', 'flies')} of ${plural(datasets.size, 'dataset', 'datasets')}${glom}.`
      : 'No fly has what is needed on tensor (see below).'));
    const stacked = r.flies.filter((f) => f.stacks.length).length;
    $('#rt-stacks-size').textContent = stacked ? `(${stacked} of the flies have one: ${fmtSize(r.stack_bytes)} more)` : '(none of the flies has one)';
    $('#rt-stacks').disabled = !stacked;
    if (!stacked) $('#rt-stacks').checked = false;
    this._renderDownload();
    const glomCell = (f) => {
      if (!f.glomeruli) return `<span class="muted" title="${esc(f.roi_error || '')}">could not be read</span>`;
      const c = [...this._counted(f)].sort(natural), t = f.tentative.filter((g) => c.includes(g)).length;
      return `<span title="${esc(c.join(', '))}">${c.length}</span>${t ? ` <span class="muted">(${t} tentative)</span>` : ''}`;
    };
    $('#rt-flies').innerHTML = r.flies.length ? `<table class="odor-table"><thead><tr><th>Fly</th><th>Datasets</th>
      <th>Diagnostic recordings <span class="muted">(odors)</span></th><th>Glomeruli</th><th>Planes <span class="muted">(Z × Y × X)</span></th>
      <th>Average image</th><th>Anatomical stack</th><th>Size</th></tr></thead><tbody>${r.flies.map((f) => `<tr><td>${fly(f)}</td>
      <td>${f.datasets.map(ds).join(', ')}</td>
      <td>${f.recordings.map((x) => `${esc(x.name)} <span class="muted">(${x.n_odors})</span>`).join('<br>')}</td><td>${glomCell(f)}</td>
      <td>${f.shape.join(' × ')}</td>
      <td>${f.average === 'computed' ? '<span title="mocorr_concat_avg.tif is not there: computed from mocorr_concat.tif, once">averaged on the server</span>' : 'al_analysis\'s'}</td>
      <td>${f.stacks.map((x) => `${esc(x.name)} <span class="muted">(${fmtSize(x.bytes)})</span>`).join('<br>') || '—'}</td>
      <td>${fmtSize(f.bytes)}</td></tr>`).join('')}</tbody></table>` : '';
    $('#rt-skipped-step').hidden = !r.skipped.length;
    $('#rt-skipped').innerHTML = r.skipped.length ? `<table class="odor-table"><thead><tr><th>Dataset</th><th>Fly</th><th>Why</th></tr></thead>
      <tbody>${r.skipped.map((x) => `<tr><td>${ds(x.dataset)}</td><td>${x.date ? `${esc(x.date)} fly ${x.fly_num}` : 'all its flies'}</td>
      <td>${esc(x.why)}</td></tr>`).join('')}</tbody></table>` : '';
    $('#rt-glom-step').hidden = $('#rt-cutoff-step').hidden = !st.n;
    $('#rt-cut-means').textContent = st.n ? `(in at most ${st.most < 0 ? 'none' : st.most} of the ${st.n} flies)` : '';
    this._renderHistogram();
    this._renderRare();
  }

  // How many glomeruli each fly has (as counted: `_counted`): one histogram, or one per
  // uploader, side by side in each bin. Each bar's flies in its tooltip; the Flies table has
  // every fly's count.
  _renderHistogram() {
    const st = this.st, el = $('#rt-hist');
    if (!st?.n) { el.replaceChildren(); return; }
    const all = [...new Set(st.flies.map((f) => this._uploader(f)))].sort(natural);  // colors follow the uploader
    const keys = $('#rt-by-uploader').checked && all.length > 1 ? all : [null];
    const vals = st.flies.map((f) => ({ f, k: this._counted(f).length, who: this._uploader(f) }));
    const lo = Math.min(...vals.map((v) => v.k)), hi = Math.max(...vals.map((v) => v.k));
    const bw = Math.max(1, Math.ceil((hi - lo + 1) / 40));
    const bins = Array.from({ length: Math.floor((hi - lo) / bw) + 1 }, (_, i) => lo + i * bw);
    const series = keys.map((key) => ({
      key, color: `var(--series-${key === null ? 1 : (all.indexOf(key) % 8) + 1})`,
      bins: bins.map((b) => vals.filter((v) => (key === null || v.who === key) && v.k >= b && v.k < b + bw).map((v) => v.f)),
    }));
    const ymax = Math.max(1, ...series.flatMap((s) => s.bins.map((fs) => fs.length)));
    const W = 720, H = 250, m = { l: 44, r: 10, t: 10, b: 42 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
    const band = pw / bins.length, per = series.length;
    const barW = Math.max(1, Math.min(24, (band - 2 - 2 * (per - 1)) / per));
    const y = (c) => m.t + ph - (c / ymax) * ph;
    const what = { all: '', frequent: 'Frequently identified g', rare: 'Infrequently identified g' }[st.mode] || 'G';
    const ticks = countTicks(ymax);
    const every = Math.max(1, Math.ceil(30 / band));
    const binName = (b) => (bw === 1 ? `${b}` : `${b}–${b + bw - 1}`);
    let svg = ticks.map((t) => `<line class="${t ? 'grid' : 'axis'}" x1="${m.l}" x2="${W - m.r}" y1="${y(t)}" y2="${y(t)}"/>
      <text x="${m.l - 6}" y="${y(t) + 4}" text-anchor="end">${t}</text>`).join('');
    svg += bins.map((b, i) => (i % every ? '' : `<text x="${m.l + (i + 0.5) * band}" y="${H - m.b + 15}" text-anchor="middle">${b}</text>`)).join('');
    svg += `<text x="${m.l + pw / 2}" y="${H - 6}" text-anchor="middle">${what}lomeruli per fly</text>
      <text transform="translate(12 ${m.t + ph / 2}) rotate(-90)" text-anchor="middle">Flies</text>`;
    const group = per * barW + (per - 1) * 2;
    series.forEach((s, j) => s.bins.forEach((fs, i) => {
      if (!fs.length) return;
      const x = m.l + i * band + (band - group) / 2 + j * (barW + 2), h = (fs.length / ymax) * ph;
      svg += `<g class="rt-bin" tabindex="0" data-s="${j}" data-b="${i}"><rect class="hit" x="${m.l + i * band + (j * band) / per}" y="${m.t}"
        width="${band / per}" height="${ph}" fill="transparent"/><path class="bar" d="${barPath(x, y(fs.length), barW, h)}" fill="${s.color}"/></g>`;
    }));
    const legend = keys[0] === null ? '' : `<div class="rt-legend">${series.map((s) => `<span><span class="sw" style="background:${s.color}"></span>${esc(s.key)}
      <span class="muted">(${plural(s.bins.reduce((a, fs) => a + fs.length, 0), 'fly', 'flies')})</span></span>`).join('')}</div>`;
    el.innerHTML = `${legend}<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${what}lomeruli per fly: a histogram of the ${st.n} flies">${svg}</svg>
      <div class="hm-tooltip" hidden></div>`;
    const tip = $('.hm-tooltip', el);
    const show = (g, at) => {
      const s = series[+g.dataset.s], fs = s.bins[+g.dataset.b], b = bins[+g.dataset.b];
      const names = fs.map((f) => `${esc(f.date)} fly ${f.fly_num}`);
      tip.innerHTML = `<span class="val">${plural(fs.length, 'fly', 'flies')}</span>${s.key === null ? '' : `
        <div><span class="rt-key" style="background:${s.color}"></span>${esc(s.key)}</div>`}
        <div class="muted">with ${binName(b)} ${what.toLowerCase()}lomeruli</div>
        <div>${names.slice(0, 12).join('<br>')}${names.length > 12 ? `<br><span class="muted">and ${names.length - 12} more</span>` : ''}</div>`;
      tip.hidden = false;
      // beside the pointer (or the bar, from the keyboard), so as not to hide the bar
      const box = el.getBoundingClientRect(), mark = g.getBoundingClientRect();
      const px = (at ? at.clientX : mark.left + mark.width / 2) - box.left, py = (at ? at.clientY : mark.top + mark.height / 2) - box.top;
      const left = px + 14 + tip.offsetWidth > box.width ? px - 14 - tip.offsetWidth : px + 14;
      tip.style.left = `${Math.max(0, left)}px`;
      tip.style.top = `${Math.max(0, Math.min(py - tip.offsetHeight / 2, box.height - tip.offsetHeight))}px`;
    };
    for (const g of el.querySelectorAll('.rt-bin')) {
      g.addEventListener('pointermove', (e) => show(g, e));
      g.addEventListener('focus', () => show(g));
      for (const ev of ['pointerleave', 'blur']) g.addEventListener(ev, () => { tip.hidden = true; });
    }
  }

  // The infrequently identified glomeruli: those labelled by one uploader only, then the
  // others, each with the flies, datasets and panels (but diagnostics) it is in; then those
  // only in flies with a panel that not every fly has.
  _renderRare() {
    const st = this.st, el = $('#rt-rare');
    if (!st?.n) { el.replaceChildren(); return; }
    const who = new Map(st.flies.map((f) => [f, this._uploader(f)]));
    const uploaders = [...new Set(who.values())].sort(natural);
    const ofUploader = new Map(uploaders.map((u) => [u, st.flies.filter((f) => who.get(f) === u).length]));
    const datasets = new Map(), panelFlies = new Map();
    for (const f of st.flies) {
      for (const d of f.datasets) (datasets.get(d.id) || datasets.set(d.id, { d, flies: [] }).get(d.id)).flies.push(f);
      for (const p of f.panels) (panelFlies.get(p) || panelFlies.set(p, []).get(p)).push(f);
    }
    const info = (g) => {
      const fs = st.flies.filter((f) => f.glomeruli.includes(g));
      const panels = new Map();
      for (const f of fs) for (const p of f.panels) panels.set(p, (panels.get(p) || 0) + 1);
      return {
        g, fs, tentative: fs.filter((f) => f.tentative.includes(g)).length,
        by: uploaders.map((u) => ({ u, c: fs.filter((f) => who.get(f) === u).length, n: ofUploader.get(u) })).filter((x) => x.c),
        ds: [...datasets.values()].map(({ d, flies }) => ({ d, c: flies.filter((f) => fs.includes(f)).length, n: flies.length })),
        panels: [...panels].sort((a, b) => b[1] - a[1] || natural(a[0], b[0])),
        // panels every fly with it has, though not every fly does
        only: [...panelFlies].filter(([, pf]) => pf.length < st.n && fs.every((f) => pf.includes(f)))
          .map(([p, pf]) => ({ p, n: pf.length, ds: [...new Set(pf.flatMap((f) => f.datasets.map((d) => d.id)))] })),
      };
    };
    const dsLink = (d) => `<a href="#browse/${d.id}" title="${esc(d.title || '')}">#${d.id}</a>`;
    const name = (i) => `${esc(i.g)}${i.tentative ? ` <span class="muted">(${i.tentative} tentative)</span>` : ''}`;
    const withIt = (i) => i.ds.filter((x) => x.c).map((x) => `${dsLink(x.d)} ${x.c} <span class="muted">of ${x.n}</span>`).join('<br>');
    const without = (i) => i.ds.filter((x) => !x.c).map((x) => dsLink(x.d)).join(', ') || '—';
    const panels = (i) => i.panels.map(([p, c]) => `<span class="nowrap">${esc(p)} <span class="muted">${c}</span></span>`).join(', ')
      || '<span class="muted">none</span>';
    const table = (head, rows) => `<table class="odor-table"><thead><tr>${head.map((h) => `<th>${h}</th>`).join('')}</tr></thead>
      <tbody>${rows.map((cells) => `<tr>${cells.map((c) => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
    const order = (a, b) => a.fs.length - b.fs.length || natural(a.g, b.g);
    const rare = [...st.rare].map(info).sort(order);
    const cut = `${$('#rt-cut-op').value === 'le' ? '≤' : '<'} ${$('#rt-cut-n').value}${$('#rt-cut-unit').value === 'pct' ? '% of the flies' : ' flies'}`;
    let html = `<p>${rare.length ? `${rare.length} of the ${st.count.size} glomeruli are` : `None of the ${st.count.size} glomeruli is`}
      each in at most ${st.most < 0 ? 'none' : st.most} of the ${st.n} flies (${esc(cut)}: the cutoff is set in the box below).
      Flies are counted of those whose ROIs could be read; panels are those but diagnostic ones, each with how many of the flies have it.</p>`;
    const panelHead = 'Their panels <span class="muted">(flies)</span>';
    const one = uploaders.length > 1 ? rare.filter((i) => i.by.length === 1) : [];
    const several = rare.filter((i) => !one.includes(i));
    if (one.length) {
      html += `<h4>Labelled by one uploader only</h4>${table(
        ['Glomerulus', 'Only by', 'Flies with it <span class="muted">(of the uploader\'s)</span>', 'Datasets with it', 'Datasets without', panelHead],
        one.map((i) => [name(i), esc(i.by[0].u), `${i.fs.length} <span class="muted">of ${i.by[0].n}</span>`, withIt(i), without(i), panels(i)]))}`;
    }
    const alsoOne = uploaders.length > 1 ? [...st.count.keys()].filter((g) => !st.rare.has(g)).map(info).filter((i) => i.by.length === 1) : [];
    if (alsoOne.length) {
      html += `<p>Also labelled by one uploader only, though identified more often: ${alsoOne.sort(order).reverse()
        .map((i) => `${esc(i.g)} <span class="muted">(${esc(i.by[0].u)}: ${i.fs.length} of ${i.by[0].n})</span>`).join(', ')}.</p>`;
    }
    if (several.length) {
      html += `<h4>${one.length || uploaders.length > 1 ? 'Labelled by several uploaders' : 'All of them'}</h4>${table(
        ['Glomerulus', `Flies with it <span class="muted">(of ${st.n})</span>`, 'By uploader <span class="muted">(of theirs)</span>',
          'Datasets with it', 'Datasets without', panelHead],
        several.map((i) => [name(i), `${i.fs.length}`, i.by.map((x) => `${esc(x.u)} ${x.c} <span class="muted">of ${x.n}</span>`).join('<br>'),
          withIt(i), without(i), panels(i)]))}`;
    }
    const onlyIn = rare.filter((i) => i.only.length);
    if (onlyIn.length) {
      html += `<h4>Only in flies with certain panels</h4>
        <p class="muted small">Those every fly of which has a panel (but diagnostics) that not every fly has, with how many of that panel's flies have it.
        Where all of a panel's flies are of one dataset, telling the panel from the dataset (and its uploader) is not possible here.</p>${table(
        ['Glomerulus', 'Flies with it', 'Every one of them has', 'Of that panel\'s flies, with it'],
        onlyIn.map((i) => [name(i), `${i.fs.length}`,
          i.only.map((o) => `${esc(o.p)}${o.ds.length === 1 ? ` <span class="muted">(only ${dsLink(datasets.get(o.ds[0]).d)} has it)</span>` : ''}`).join('<br>'),
          i.only.map((o) => `${i.fs.length} <span class="muted">of ${o.n}</span>`).join('<br>')]))}`;
    }
    el.innerHTML = html;
  }

  _renderDownload() {
    const r = this.data, a = $('#rt-download'), stacks = $('#rt-stacks').checked;
    a.hidden = !r?.flies.length;
    if (!r) return;
    a.href = `/api/roi_training/download${stacks ? '' : '?stacks=0'}`;
    a.textContent = `Download (${fmtSize(r.bytes + (stacks ? r.stack_bytes : 0))})`;
  }
}

// ==================================================================== router
fieldsFrom($('#ds-edit'), 'edit');
fieldsFrom($('#settings-defaults'), 'defaults', { optional: true });
const upload = new UploadFlow();
const browse = new Browse();
const odorsPage = new OdorsPage();
const reference = new Reference();
const mergePage = new MergePage();
const comparePage = new ComparePage();
const modelsPage = new ModelsPage({
  $, esc, api, msgBox, fmtWhen, LS, decodeValues, fitViewer, MatrixViewer, download, wireMenu,
  onCompare: (m) => { comparePage.addModel(m); location.hash = '#compare'; },
});
const settings = new SettingsPage();
const modelRuns = new ModelRuns({
  $, esc, api, msgBox, askDialog, fmtWhen, fmtSize, LS, getName: () => settings.current().name,
  setJobs: (view) => modelsPage.setJobs(view), onChange: () => modelsPage.forget('olfdb:runs/'),
});
const roiTraining = new RoiTrainingPage();
const atlasPage = new AtlasPage({ $, esc });
const headspacePage = new HeadspacePage();
const headspaceVcf = new HeadspaceVcf(headspacePage);
const headspaceDilutions = new HeadspaceDilutions(headspacePage);
const admin = new AdminPage();
const player = new MoviePlayer($('#player'), { api, esc, fmtBytes, clickDraws: () => display.clickDraws });
const naming = new NamingExplorer($('#naming'), { api, esc });

let currentTab = null;
let lastPlace = 'browse'; // the hash of the last place shown other than the Admin tab

const BROWSE_EMPTY = $('#browse-empty').innerHTML;

function route() {
  const [tab, id] = location.hash.replace(/^#/, '').split('/');
  const name = ['upload', 'browse', 'merge', 'compare', 'odors', 'reference', 'models', 'settings', 'headspace', 'al-segmentation', 'al-atlas', 'admin'].includes(tab) ? tab : 'browse';
  $$('.tab').forEach((s) => { s.hidden = s.id !== `tab-${name}`; });
  $$('.tabs a').forEach((a) => a.classList.toggle('active', a.dataset.tab === name));
  if (name === 'admin' && currentTab !== 'admin') admin.enter(lastPlace);
  if (name !== 'admin') { admin.leave(); lastPlace = location.hash.replace(/^#/, '') || 'browse'; }
  const was = currentTab;
  currentTab = name;
  if (name === 'browse') { browse.load().then(() => { if (id) { if (/^\d+$/.test(id)) browse.show(+id); else browse.openPermalink(decodeURIComponent(id)); } }); }
  if (name === 'odors') { odorsPage.highlightId = id ? +id : null; odorsPage.load().then(() => { if (id) odorsPage.highlight(+id); }); }
  if (name === 'reference') { reference.load().then(() => { if (id) reference.show(id); }); }
  if (name === 'models') modelsPage.route(id ? decodeURIComponent(id) : null, was !== 'models', modelRuns);
  if (name === 'settings') settings.load().then(() => { if (id === 'name') settings.focusName(); });
  if (name === 'al-segmentation') roiTraining.load();
  if (name === 'al-atlas') atlasPage.load();
  if (name === 'headspace') headspacePage.load().then(() => headspaceVcf.load());
  if (name === 'merge') mergePage.load();
  if (name === 'compare') {
    comparePage.load().then(() => {
      if (id !== 'ecfp') return;
      comparePage.useEcfp();
      history.replaceState(null, '', '#compare'); // (done once: not again on a reload)
    });
  }
  if (name === 'browse' && !id) { $('#browse-empty').innerHTML = BROWSE_EMPTY; $('#browse-empty').hidden = false; $('#dataset-view').hidden = true; browse.selected = null; }
  if (name === 'reference' && !id) { $('#reference-empty').hidden = false; $('#reference-view').hidden = true; reference.selected = null; }
}

window.addEventListener('hashchange', route);
upload.init().then(route);
api('/api/health').then((h) => { $('#topbar-status').textContent = ''; showVersion(h.version); })
  .catch(() => { $('#topbar-status').textContent = 'server unreachable'; });

// The version of the code this page runs (app/version.py: as the server said when the page
// was loaded), in the footer; and once the page is looked at again or asks the server for
// something, if the server has been deployed again since, which it now runs (to reload for),
// said in the movie player too, which covers the footer.
let pageVersion = null, versionCheckedAt = 0;
const sameVersion = (a, b) => a?.commit === b?.commit && a?.dirty === b?.dirty && (!a?.dirty || a?.built === b?.built);
function versionHtml(v) {
  const commit = v.url ? `<a href="${esc(v.url)}" target="_blank" rel="noopener">${esc(v.short)}</a>` : esc(v.short);
  return `${commit} (${esc(fmtWhen(v.date))})${v.dirty ? `, with changes not committed${v.built ? ` (built ${esc(fmtWhen(v.built))})` : ''}` : ''}`;
}
function showVersion(v, now = v) {
  const el = $('#site-footer');
  if (pageVersion === null) pageVersion = v || false;
  if (!pageVersion) return;
  $('.version-stale').hidden = !now || sameVersion(now, pageVersion);
  el.hidden = false;
  el.title = `${pageVersion.commit}: ${pageVersion.subject}`;
  el.innerHTML = `Version ${versionHtml(pageVersion)}${now && !sameVersion(now, pageVersion)
    ? ` · <span class="stale">the server now runs ${versionHtml(now)}: <a href="#" data-reload>reload</a> to use it</span>` : ''}`;
}
document.addEventListener('click', (e) => { if (e.target.closest?.('[data-reload]')) { e.preventDefault(); location.reload(); } });
function checkVersion() {
  if (document.hidden || !pageVersion || Date.now() - versionCheckedAt < 30e3) return;
  versionCheckedAt = Date.now();
  api('/api/health').then((h) => { if (h.version) showVersion(pageVersion, h.version); }).catch(() => {});
}
document.addEventListener('visibilitychange', checkVersion);
window.addEventListener('focus', checkVersion);
api('/api/odors/status').then((s) => setOdorBadge(s.changed)).catch(() => {});
referenceList().then((r) => setAdminBadge(r.datasets)).catch(() => {});
