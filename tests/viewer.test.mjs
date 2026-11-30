// Run with: node --test tests/
// The viewer's matching must agree with evaluate.py.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { iou, match } from '../web/viewer.js';

test('iou', () => {
  assert.equal(iou([0, 0, 10, 10], [0, 0, 10, 10]), 1);
  assert.equal(iou([0, 0, 10, 10], [10, 10, 20, 20]), 0);
  assert.ok(Math.abs(iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-12);
});

test('greedy match counts false positives like evaluate.py', () => {
  const preds = [{ box: [0, 0, 10, 10], score: 0.9 }, { box: [1, 1, 10, 10], score: 0.8 }, { box: [50, 50, 60, 60], score: 0.7 }];
  const r = match(preds, [[0, 0, 10, 10]]);
  assert.deepEqual([r.tp, r.fp, r.fn], [1, 2, 0]);
  assert.deepEqual(r.matched, [1, null, null]);
});

test('a low-overlap box is a false positive and the table is missed', () => {
  const r = match([{ box: [0, 0, 4, 10], score: 0.9 }], [[0, 0, 10, 10]]);
  assert.deepEqual([r.tp, r.fp, r.fn], [0, 1, 1]);
});
