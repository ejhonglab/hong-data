// Tests of a collection's model's Matrices in the Models tab (app/static/apl_matrices.js): which of its runs they are of,
// the megamat model's twin on the APL16 panel, the differences and their shared scale, the titles (as the queue's Summary's)
// and the notes. Run with: node tests/apl_matrices.test.mjs (tests/test_apl_matrices.py does, where there is a node).
import assert from 'node:assert/strict';
import { apl16Twin, effectLimit, matrixRun, minus, notes, titles } from '../app/static/apl_matrices.js';

const runs = (...labels) => labels.map((label) => ({ label, id: `x/${label}` }));
// the APL-on run with an acute APL-off run in its folder
assert.equal(matrixRun(runs('on', 'acute_off')).label, 'on');
assert.equal(matrixRun(runs('read/acute_off', 'read/on')).label, 'read/on');
assert.equal(matrixRun(runs('a/on', 'b/acute_off', 'b/on')).label, 'b/on');
assert.equal(matrixRun(runs('on', 'late_on')), null);
assert.equal(matrixRun(runs('read/on', 'acute_off')), null);
assert.equal(matrixRun([]), null);

// E171's megamat rows' twins on the APL16 panel, where the collection has them
const names = ['F-N_x4_megamat_real', 'F-N_x4_apl16_real', 'F-X_x2_megamat_real'];
assert.equal(apl16Twin('F-N_x4_megamat_real', names), 'F-N_x4_apl16_real');
assert.equal(apl16Twin('F-X_x2_megamat_real', names), null);
assert.equal(apl16Twin('F-N_x4_apl16_real', names), null);

// differences, none where either is none; one scale for both rows
const a = [[null, 0.9], [0.9, null]], b = [[null, 0.4], [0.4, null]];
assert.deepEqual(minus(a, b), [[null, 0.5], [0.5, null]]);
assert.deepEqual(minus([[null, null]], [[null, 1]]), [[null, null]]);
assert.equal(effectLimit([[null, 0.5]], [[-0.7, null]]), 0.7);
assert.equal(effectLimit([[null]]), 1);

// titles: the genotypes as the queue labels them for the KC data, APL on / off for the model
const t = titles({ data_mean: 0.1784, loss: 0.0896, mean: 0.143, rho: 0.4337 });
assert.deepEqual(t[0], ['KCs, control flies (APL on)', 'KCs, APL output blocked (TNT) (APL off)', 'KCs: APL on minus APL off (mean +0.178)']);
assert.deepEqual(t[1], ['model, APL on', 'model, APL off (acute)', "model: APL on minus APL off (loss 0.090, mean +0.143, ρ 0.43 with the KCs')"]);
assert.equal(titles({ data_mean: -0.01, loss: null, mean: null, rho: null })[1][2], "model: APL on minus APL off (loss —, mean —, ρ — with the KCs')");

// notes: the stand-ins, and odors left out with the twin named
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const d = {
  file: 'read/F-N_x4_megamat_real_on_spike_counts.parquet', off_file: 'read/F-N_x4_megamat_real_acute_off_spike_counts.parquet',
  odors: [{ label: '2h', model_odor: '2h @ -3', data_odor: '2h @ -3', stand_in: false }],
  left_out: [{ label: 'aa', odor: 'aa @ -3', why: "not in the KC data's panel" }, { label: 'va', odor: 'va @ -3', why: "not in the KC data's panel" }],
  data_left_out: ['paa', 'euc'],
  data: { on: { id: 20, n_recordings: 11, rate: 0.0683 }, acute_off: { id: 19, n_recordings: 8, rate: 0.1557 } },
  model: { on: { rate: 0.1 }, acute_off: { rate: 0.21 }, n_spikes: { value: 2 } },
};
let n = notes(d, esc, 'F-N_x4_apl16_real');
assert.equal(n.length, 3);
assert.match(n[0], /11 recordings of the\s+control flies and the 8 of APL output blocked \(TNT\) \(olfdb datasets 20 and 19/);
assert.match(n[1], /^Response rate with APL on \/ off, over the odors shown: the model's 0\.100 \/ 0\.210\s+\(KC-odor pairs with at least 2 spikes\); the KCs', control flies \/\s+APL output blocked \(TNT\), 0\.068 \/ 0\.156\s+\(trial mean above 1\.97 baseline-noise SDs, the queue's criterion/);
assert.match(n[2], /Shown: the 1 odors both have\. Left out: of this model's odors, aa, va \(not in the KC data's panel\); and of the KC data's, paa, euc/);
assert.match(n[2], /<code>F-N_x4_apl16_real<\/code>/);
n = notes({ ...d, left_out: [], data_left_out: [], odors: [...d.odors, { label: 'paa', model_odor: 'paa @ -4', data_odor: 'paa @ -3', stand_in: true }],
  model: { ...d.model, n_spikes: null }, data: { on: { ...d.data.on, rate: null }, acute_off: { ...d.data.acute_off, rate: null } } }, esc);
assert.equal(n.length, 3);
assert.match(n[1], /its response criterion is not recorded\)\.$/);  // (no KC data's response rates: not given by another criterion)
assert.match(n[2], /^† The model's input of paa is ORN data at another concentration than the\s+flies', within 1 log10 unit of it \(paa @ -4 for paa @ -3\)/);
console.log('ok');
