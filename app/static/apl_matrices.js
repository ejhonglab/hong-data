// The Matrices of a collection's model (models.js, its Matrices button): its odor–odor distances with APL on, acute APL
// off and their difference, under Yang's APL16 KC data's (the control flies, APL output blocked (TNT), their difference),
// as the KC-remapping queue's Summary draws them (its kcq/apl_effect.py `draw`), from /api/models/matrices
// (app/apl_matrices.py), in a box kept open until closed (its ×, Escape, or a click outside it). Distances on viridis
// from 0 to 1, the differences on the Oklab diverging map, one scale for both rows (the largest difference of either).
import { COLORMAPS, makeNorm, drawColorbar, fmtNum } from './colormaps.js';

const CELL = 15; // a matrix cell's side (CSS px)
const NAN_COLOR = [230, 230, 230]; // a pair of an odor no KC responds to
const STAND_IN = '†'; // after the name of an odor whose model input is at another concentration than the flies'

// a model's APL-on run with an acute APL-off run beside it (in the same folder), whose matrices are shown; else null
export function matrixRun(runs) {
  const dir = (l) => l.slice(0, l.lastIndexOf('/') + 1);
  for (const r of runs) {
    const l = r.label || '';
    if (l.slice(dir(l).length) === 'on' && runs.some((x) => (x.label || '') === `${dir(l)}acute_off`)) return r;
  }
  return null;
}

// of a model read on the megamat panel (its name with megamat in it, as E171's), the name of the same model read on the
// APL16 panel, if `names` (its collection's) has it; else null
export function apl16Twin(name, names) {
  if (!/megamat/.test(name)) return null;
  const twin = name.replace(/megamat/g, 'apl16');
  return names.includes(twin) ? twin : null;
}

// a matrix (rows of numbers, null where none) minus another
export function minus(a, b) {
  return a.map((row, i) => row.map((v, j) => (v == null || b[i][j] == null ? null : v - b[i][j])));
}

// the largest |value| of these matrices: the scale of the differences, shared by both rows (1 where there is none)
export function effectLimit(...mats) {
  let lim = 0;
  for (const m of mats) for (const row of m) for (const v of row) if (v != null && Math.abs(v) > lim) lim = Math.abs(v);
  return lim || 1;
}

const sign = (v) => (v == null ? '—' : `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(3)}`);
const num = (v, d = 3) => (v == null ? '—' : v.toFixed(d));

// the six matrices' titles, as the Summary's: the KC data's row, then the model's (`stats` as the server gives them)
export function titles(stats) {
  return [
    ['KCs, control flies (APL on)', 'KCs, APL output blocked (TNT) (APL off)', `KCs: APL on minus APL off (mean ${sign(stats.data_mean)})`],
    ['model, APL on', 'model, APL off (acute)',
      `model: APL on minus APL off (loss ${num(stats.loss)}, mean ${sign(stats.mean)}, ρ ${num(stats.rho, 2)} with the KCs')`],
  ];
}

// the notes under the matrices (HTML): what is shown, the response rates, odors standing in or left out
export function notes(d, esc, twin = null) {
  const out = [];
  const [on, off] = [d.data.on, d.data.acute_off];
  out.push(`Each matrix is 1 − the cosine similarity of two odors' responses across KCs. In the KC data, of each KC's trial-mean
    response across the KCs of one recording (a fly's side of the brain), the mean over the ${on.n_recordings} recordings of the
    control flies and the ${off.n_recordings} of APL output blocked (TNT) (olfdb datasets ${on.id} and ${off.id}). In the model, of
    its spike counts across all its KCs: the Summary's readout (raw spike counts, not the calibrated readout), of this
    model's runs <code>${esc(d.file)}</code> and <code>${esc(d.off_file)}</code> (one wiring each, where the Summary's
    buttons of the stage-target experiments show the mean over their wirings).`);
  const n = d.model.n_spikes?.value;
  const rate = (v) => (v == null ? '—' : v.toFixed(3));
  const kcs = on.rate != null && off.rate != null ? `; the KCs', control flies / APL output blocked (TNT), ${rate(on.rate)} / ${rate(off.rate)}
    (trial mean above 1.97 baseline-noise SDs, the queue's criterion; the mean over recordings)` : '';
  out.push(`Response rate with APL on / off, over the odors shown: the model's ${rate(d.model.on.rate)} / ${rate(d.model.acute_off.rate)}
    (${n != null ? `KC-odor pairs with at least ${fmtNum(n)} spikes` : 'its response criterion is not recorded'})${kcs}.`);
  const stand = d.odors.filter((o) => o.stand_in);
  if (stand.length) {
    out.push(`${STAND_IN} The model's input of ${stand.map((o) => esc(o.label)).join(', ')} is ORN data at another concentration than the
      flies', within 1 log10 unit of it (${stand.map((o) => `${esc(o.model_odor)} for ${esc(o.data_odor)}`).join('; ')}): read with
      that in mind.`);
  }
  if (d.left_out.length || d.data_left_out.length) {
    const parts = [];
    const why = new Map();
    for (const o of d.left_out) why.set(o.why, [...(why.get(o.why) ?? []), o.label]);
    if (d.left_out.length) parts.push(`of this model's odors, ${[...why].map(([w, ls]) => `${ls.map(esc).join(', ')} (${esc(w)})`).join(', ')}`);
    if (d.data_left_out.length) parts.push(`of the KC data's, ${d.data_left_out.map(esc).join(', ')} (not in this model's runs)`);
    out.push(`Shown: the ${d.odors.length} odors both have. Left out: ${parts.join('; and ')}. The KC data's matrices are the same
      as on the APL16 panel's rows, over these odors alone.${twin ? ` The same model read on the APL16 panel is
      <code>${esc(twin)}</code>, in this collection.` : ''}`);
  }
  return out;
}

// draws a matrix (`mat`: rows of numbers, null where none) on `canvas`, its odors (`labels`) along both sides
function drawMatrix(canvas, mat, labels, lut, norm) {
  const dpr = window.devicePixelRatio || 1, n = labels.length;
  const font = `11px ${getComputedStyle(canvas).fontFamily || 'sans-serif'}`;
  const ctx0 = canvas.getContext('2d');
  ctx0.font = font;
  const lw = Math.ceil(Math.max(0, ...labels.map((l) => ctx0.measureText(l).width))) + 6;
  const w = lw + n * CELL + 2, hgt = n * CELL + lw + 2;
  canvas.style.width = `${w}px`;
  canvas.style.height = `${hgt}px`;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(hgt * dpr);
  canvas._layout = { x0: lw, y0: 0, n };
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const v = mat[i][j], t = v == null ? NaN : norm.toUnit(v);
      const c = Number.isFinite(t) ? lut.slice(Math.round(t * 255) * 3, Math.round(t * 255) * 3 + 3) : NAN_COLOR;
      ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`;
      ctx.fillRect(lw + j * CELL, i * CELL, CELL, CELL);
    }
  }
  ctx.fillStyle = getComputedStyle(canvas).color || '#333';
  ctx.font = font;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  labels.forEach((l, i) => ctx.fillText(l, lw - 4, i * CELL + CELL / 2));
  labels.forEach((l, j) => {
    ctx.save();
    ctx.translate(lw + j * CELL + CELL / 2, n * CELL + 4);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(l, 0, 0);
    ctx.restore();
  });
}

// the odor pair under a pointer at (x, y) on a matrix drawn by drawMatrix, as [i, j]; else null
function cellAt(canvas, x, y) {
  const L = canvas._layout;
  if (!L) return null;
  const j = Math.floor((x - L.x0) / CELL), i = Math.floor((y - L.y0) / CELL);
  return i >= 0 && j >= 0 && i < L.n && j < L.n && i !== j ? [i, j] : null;
}

function wire(dialog) {
  if (dialog.dataset.wired) return;
  dialog.dataset.wired = '1';
  dialog.querySelector('.model-matrices-close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', (e) => { if (e.target === dialog) dialog.close(); });
}

// Opens the box with the matrices of the model whose APL-on run is `runId`, under `title` (plain text) and `sub` (HTML):
// `h` the app's helpers ({ api, esc, msgBox }); `twin` the name of the same model on the APL16 panel (`apl16Twin`), if any.
export async function showMatrices(dialog, h, runId, title, sub = '', twin = null) {
  const { api, esc, msgBox } = h;
  wire(dialog);
  dialog.querySelector('.model-matrices-title').textContent = title;
  dialog.querySelector('.model-matrices-sub').innerHTML = sub;
  const body = dialog.querySelector('.model-matrices-body');
  body.innerHTML = '<p class="muted">Reading its runs and the KC data…</p>';
  dialog.dataset.run = runId;
  if (!dialog.open) dialog.showModal();
  let d;
  try {
    d = await api(`/api/models/matrices?id=${encodeURIComponent(runId)}`);
  } catch (e) {
    if (dialog.dataset.run === runId) body.replaceChildren(msgBox('error', `Its matrices cannot be shown: ${esc(e.message)}.`));
    return;
  }
  if (dialog.dataset.run !== runId) return; // (another model's asked for since)
  const labels = d.odors.map((o) => `${o.label}${o.stand_in ? STAND_IN : ''}`);
  const rows = [[d.data.on.dist, d.data.acute_off.dist], [d.model.on.dist, d.model.acute_off.dist]].map(([a, b]) => [a, b, minus(a, b)]);
  const lim = effectLimit(rows[0][2], rows[1][2]);
  const seq = { lut: COLORMAPS.viridis.lut, norm: makeNorm('linear', 0, 1) };
  const div = { lut: COLORMAPS['oklab-div'].lut, norm: makeNorm('symmetric', -lim, lim) };
  const bars = [['cosine distance across KC responses', 'cosine distance across KC responses', 'APL on minus APL off: cosine distance'],
    ['cosine distance across model KC spike counts', 'cosine distance across model KC spike counts', 'APL on minus APL off: cosine distance']];
  const T = titles(d.stats);
  body.innerHTML = `<div class="model-matrices-grid">${rows.map((r, i) => r.map((_, j) => `<figure class="model-matrices-fig" data-i="${i}" data-j="${j}">
      <figcaption>${esc(T[i][j])}</figcaption><canvas class="model-matrices-mat" aria-label="${esc(T[i][j])}"></canvas>
      <canvas class="model-matrices-bar" aria-hidden="true"></canvas><div class="model-matrices-bar-label">${esc(bars[i][j])}</div></figure>`).join('')).join('')}</div>
    <p class="model-matrices-readout small muted" aria-live="off">Hover over a cell for its odors and value.</p>
    ${notes(d, esc, twin).map((t) => `<p class="small">${t}</p>`).join('')}`;
  for (const fig of body.querySelectorAll('.model-matrices-fig')) {
    const i = +fig.dataset.i, j = +fig.dataset.j, cm = j < 2 ? seq : div, mat = rows[i][j];
    const canvas = fig.querySelector('.model-matrices-mat');
    drawMatrix(canvas, mat, labels, cm.lut, cm.norm);
    const bar = fig.querySelector('.model-matrices-bar'), L = canvas._layout;
    bar.style.width = `${L.n * CELL + 4}px`;
    bar.style.marginLeft = fig.querySelector('.model-matrices-bar-label').style.marginLeft = `${L.x0 - 2}px`;
    drawColorbar(bar, cm.lut, cm.norm);
    canvas.addEventListener('mousemove', (e) => {
      const r = canvas.getBoundingClientRect(), at = cellAt(canvas, e.clientX - r.left, e.clientY - r.top);
      body.querySelector('.model-matrices-readout').textContent = at
        ? `${T[i][j].split(' (')[0]}: ${d.odors[at[0]].label} and ${d.odors[at[1]].label}, ${mat[at[0]][at[1]] == null ? 'none (an odor no KC responds to)' : fmtNum(mat[at[0]][at[1]])}`
        : 'Hover over a cell for its odors and value.';
    });
  }
}
