// Tests of what a model's runs' buttons say in the Models tab (app/static/models.js `runLabels`): the condition alone when
// all of a model's runs are in one folder under its experiment's (as E171's in read/), else the label as listed.
// Run with: node tests/models_runs.test.mjs (tests/test_model_data.py does, where there is a node).
import assert from 'node:assert/strict';
import { runLabels } from '../app/static/models.js';

const runs = (...labels) => labels.map((label) => ({ label, file: `x/${label}_spike_counts.parquet` }));
// in the experiment's folder: as they are
assert.deepEqual(runLabels(runs('on', 'acute_off')), ['on', 'acute_off']);
// all in one folder under it: the condition alone
assert.deepEqual(runLabels(runs('read/on', 'read/acute_off')), ['on', 'acute_off']);
assert.deepEqual(runLabels(runs('measure_strength/fit_A1/on', 'measure_strength/fit_A1/acute_off')), ['on', 'acute_off']);
// in two folders, or one and the experiment's: the folders kept, to tell them apart
assert.deepEqual(runLabels(runs('on', 'acute_off', 'sub/on')), ['on', 'acute_off', 'sub/on']);
assert.deepEqual(runLabels(runs('B/on', 'B5/on')), ['B/on', 'B5/on']);
// of no condition (a file named <tag>_spike_counts.parquet): 'spike counts'
assert.deepEqual(runLabels(runs('')), ['spike counts']);
assert.deepEqual(runLabels(runs('read/')), ['spike counts']);
assert.deepEqual(runLabels([]), []);
console.log('ok');
