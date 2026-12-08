import test from 'node:test';
import assert from 'node:assert/strict';
import {
  matmul, addBias, applyTanh, applySigmoid,
  createModel, forwardBatch, forwardSingle, train, mse, accuracy,
  makeRings, makeSine, makeXor, buildGraphSpec,
  modelToJSON, modelFromJSON, paramCount,
} from '../ml.js';

test('matmul computes a known product', () => {
  // A = [[1,2,3],[4,5,6]] (2x3), B = [[7,8],[9,10],[11,12]] (3x2)
  const a = new Float32Array([1, 2, 3, 4, 5, 6]);
  const b = new Float32Array([7, 8, 9, 10, 11, 12]);
  const out = matmul(a, 2, 3, b, 3, 2);
  assert.deepEqual([...out], [58, 64, 139, 154]);
});

test('matmul supports transposed operands', () => {
  // A^T (2x3) * B (3x2): A=[[1,2],[3,4],[5,6]], B=[[1,0],[0,1],[1,1]]
  const a = new Float32Array([1, 2, 3, 4, 5, 6]);
  const b = new Float32Array([1, 0, 0, 1, 1, 1]);
  const out = matmul(a, 3, 2, b, 3, 2, true, false);
  assert.deepEqual([...out], [6, 8, 8, 10]);
  // A (2x2) * B^T (2x3): B=[[1,2,3],[4,5,6]] -> B^T is 3x2... use A*B^T where B is 2x2
  const c = matmul(new Float32Array([1, 2, 3, 4]), 2, 2, new Float32Array([5, 6, 7, 8]), 2, 2, false, true);
  assert.deepEqual([...c], [17, 23, 39, 53]);
});

test('matmul throws on shape mismatch', () => {
  assert.throws(
    () => matmul(new Float32Array(6), 2, 3, new Float32Array(4), 2, 2),
    /shape mismatch/,
  );
});

test('addBias adds per-column bias', () => {
  const out = addBias(new Float32Array([1, 2, 3, 4]), 2, 2, new Float32Array([10, 20]));
  assert.deepEqual([...out], [11, 22, 13, 24]);
});

test('activations have known values', () => {
  assert.ok(Math.abs(applyTanh(new Float32Array([0]))[0]) < 1e-9);
  assert.ok(Math.abs(applySigmoid(new Float32Array([0]))[0] - 0.5) < 1e-9);
  assert.ok(applySigmoid(new Float32Array([100]))[0] > 0.999);
});

test('forwardBatch returns values in range and correct length', () => {
  const model = createModel(8, 'classification', 42);
  const out = forwardBatch(model, new Float32Array([0, 0, 1, -1, -0.5, 0.5]));
  assert.equal(out.length, 3);
  for (const v of out) assert.ok(v >= 0 && v <= 1, `sigmoid output ${v} out of range`);
  const reg = createModel(8, 'regression', 42);
  const rout = forwardBatch(reg, new Float32Array([0, 0]));
  assert.ok(rout[0] >= -1 && rout[0] <= 1, 'tanh output out of range');
});

test('forwardSingle matches forwardBatch for the same point', () => {
  const model = createModel(8, 'classification', 1);
  const single = forwardSingle(model, 0.3, -0.7);
  const batch = forwardBatch(model, new Float32Array([0.3, -0.7]))[0];
  assert.ok(Math.abs(single - batch) < 1e-9);
});

test('training solves XOR', () => {
  const { xs, ys } = makeXor();
  const model = createModel(8, 'classification', 42);
  const before = mse(model, xs, ys);
  const history = train(model, xs, ys, { epochs: 1500, lr: 0.5, logEvery: 500 });
  const after = mse(model, xs, ys);
  assert.ok(after < before, `loss did not decrease: ${before} -> ${after}`);
  assert.ok(after < 0.01, `XOR final MSE ${after} too high`);
  assert.equal(accuracy(model, xs, ys), 1);
  assert.ok(history.length >= 2 && history[history.length - 1].epoch === 1500);
});

test('training learns the rings dataset', () => {
  const { xs, ys } = makeRings(256, 7);
  const model = createModel(8, 'classification', 42);
  train(model, xs, ys, { epochs: 1500, lr: 0.5, logEvery: 500 });
  const acc = accuracy(model, xs, ys);
  assert.ok(acc > 0.85, `rings accuracy ${acc} too low`);
});

test('training fits the sine surface', () => {
  const { xs, ys } = makeSine(256, 7);
  const model = createModel(8, 'regression', 42);
  train(model, xs, ys, { epochs: 1500, lr: 0.5, logEvery: 500 });
  const err = mse(model, xs, ys);
  assert.ok(err < 0.02, `sine MSE ${err} too high`);
});

test('dataset labels are correct at known points', () => {
  const rings = makeRings(4, 7);
  // Recompute labels from the generated points directly.
  for (let i = 0; i < 4; i++) {
    const r = Math.hypot(rings.xs[i * 2], rings.xs[i * 2 + 1]);
    const expected = r > 0.35 && r < 0.7 ? 1 : 0;
    assert.equal(rings.ys[i], expected);
  }
  const sine = makeSine(4, 7);
  for (let i = 0; i < 4; i++) {
    const expected = Math.sin(2 * sine.xs[i * 2]) * Math.cos(2 * sine.xs[i * 2 + 1]);
    assert.ok(Math.abs(sine.ys[i] - expected) < 1e-6);
  }
});

test('buildGraphSpec describes the forward pass', () => {
  const model = createModel(8, 'classification', 42);
  const spec = buildGraphSpec(model, 4);
  assert.deepEqual(spec.inputs, [{ name: 'x', shape: [4, 2], dataType: 'float32' }]);
  assert.deepEqual(spec.outputs, [{ name: 'y', shape: [4, 1], dataType: 'float32' }]);
  const kinds = spec.ops.map((o) => o.op);
  assert.deepEqual(kinds, [
    'constant', 'constant', 'matmul', 'add', 'tanh',
    'constant', 'constant', 'matmul', 'add', 'tanh',
    'constant', 'constant', 'matmul', 'add', 'sigmoid',
  ]);
  const w1 = spec.ops.find((o) => o.name === 'w1');
  assert.deepEqual(w1.shape, [2, 8]);
  assert.equal(w1.data.length, 16);
  const w3 = spec.ops.find((o) => o.name === 'w3');
  assert.deepEqual(w3.shape, [8, 1]);
  const reg = buildGraphSpec(createModel(4, 'regression', 1), 1);
  assert.equal(reg.ops[reg.ops.length - 1].op, 'tanh');
});

test('model JSON round-trip preserves predictions', () => {
  const model = createModel(8, 'classification', 42);
  const { xs } = makeRings(16, 3);
  const before = forwardBatch(model, xs);
  const restored = modelFromJSON(modelToJSON(model));
  const after = forwardBatch(restored, xs);
  for (let i = 0; i < before.length; i++) {
    assert.ok(Math.abs(before[i] - after[i]) < 1e-9);
  }
  assert.equal(paramCount(model), 2 * 8 + 8 + 8 * 8 + 8 + 8 + 1);
});

test('modelFromJSON rejects bad input', () => {
  assert.throws(() => modelFromJSON('{"format":"other/1"}'), /Unknown model format/);
  assert.throws(() => modelFromJSON('not json'), /Unexpected token/);
  const bad = JSON.parse(modelToJSON(createModel(8, 'classification', 1)));
  bad.W1 = bad.W1.slice(0, 5);
  assert.throws(() => modelFromJSON(JSON.stringify(bad)), /Weight shapes/);
});
