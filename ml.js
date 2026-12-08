// webnn-ml-lab — ml.js
// Zero-dependency tiny MLP: training, inference, datasets and a WebNN graph spec.
// Pure JavaScript with no browser APIs, so it runs in Node for tests and in the
// browser for the demo. The WebNN executor lives in webnn.js (browser-only).
//
// Model: 2 -> H -> H -> 1 feed-forward network, tanh hidden units.
//   classification: sigmoid output, target in {0, 1}
//   regression:     tanh output,    target in [-1, 1]
// Weights are Float32Array, row-major.

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function xavier(rng, fanIn, fanOut) {
  const limit = Math.sqrt(6 / (fanIn + fanOut));
  return (rng() * 2 - 1) * limit;
}

export function createModel(hidden = 8, task = 'classification', seed = 42) {
  const rng = mulberry32(seed);
  const H = hidden;
  const W1 = new Float32Array(2 * H);
  const b1 = new Float32Array(H);
  const W2 = new Float32Array(H * H);
  const b2 = new Float32Array(H);
  const W3 = new Float32Array(H * 1);
  const b3 = new Float32Array(1);
  for (let i = 0; i < W1.length; i++) W1[i] = xavier(rng, 2, H);
  for (let i = 0; i < W2.length; i++) W2[i] = xavier(rng, H, H);
  for (let i = 0; i < W3.length; i++) W3[i] = xavier(rng, H, 1);
  return { input: 2, hidden: H, output: 1, task, W1, b1, W2, b2, W3, b3 };
}

// ---------------------------------------------------------------- matrices
// All matrices are Float32Array, row-major. matmul supports transposes so the
// backward pass can reuse it (A^T B and A B^T).

export function matmul(a, aRows, aCols, b, bRows, bCols, transposeA = false, transposeB = false) {
  const aR = transposeA ? aCols : aRows;
  const aC = transposeA ? aRows : aCols;
  const bR = transposeB ? bCols : bRows;
  const bC = transposeB ? bRows : bCols;
  if (aC !== bR) throw new Error(`matmul shape mismatch: ${aR}x${aC} * ${bR}x${bC}`);
  const out = new Float32Array(aR * bC);
  for (let i = 0; i < aR; i++) {
    for (let k = 0; k < aC; k++) {
      const av = transposeA ? a[k * aCols + i] : a[i * aCols + k];
      if (av === 0) continue;
      for (let j = 0; j < bC; j++) {
        out[i * bC + j] += av * (transposeB ? b[j * bCols + k] : b[k * bCols + j]);
      }
    }
  }
  return out;
}

export function addBias(m, rows, cols, bias) {
  const out = new Float32Array(m.length);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) out[i * cols + j] = m[i * cols + j] + bias[j];
  }
  return out;
}

export function applyTanh(m) {
  const out = new Float32Array(m.length);
  for (let i = 0; i < m.length; i++) out[i] = Math.tanh(m[i]);
  return out;
}

export function applySigmoid(m) {
  const out = new Float32Array(m.length);
  for (let i = 0; i < m.length; i++) out[i] = 1 / (1 + Math.exp(-m[i]));
  return out;
}

// ------------------------------------------------------------------ forward
export function forwardBatch(model, xs) {
  const n = xs.length / 2;
  const H = model.hidden;
  const z1 = addBias(matmul(xs, n, 2, model.W1, 2, H), n, H, model.b1);
  const a1 = applyTanh(z1);
  const z2 = addBias(matmul(a1, n, H, model.W2, H, H), n, H, model.b2);
  const a2 = applyTanh(z2);
  const z3 = addBias(matmul(a2, n, H, model.W3, H, 1), n, 1, model.b3);
  return model.task === 'classification' ? applySigmoid(z3) : applyTanh(z3);
}

export function forwardSingle(model, x, y) {
  return forwardBatch(model, new Float32Array([x, y]))[0];
}

// ------------------------------------------------------------------ training
// Full-batch gradient descent on mean squared error. Returns the loss history
// (one entry per logEvery epochs, plus the final loss).

export function train(model, xs, ys, { epochs = 1500, lr = 0.5, logEvery = 100 } = {}) {
  const n = xs.length / 2;
  const H = model.hidden;
  const isClass = model.task === 'classification';
  const history = [];
  for (let epoch = 1; epoch <= epochs; epoch++) {
    // forward (keep intermediates)
    const z1 = addBias(matmul(xs, n, 2, model.W1, 2, H), n, H, model.b1);
    const a1 = applyTanh(z1);
    const z2 = addBias(matmul(a1, n, H, model.W2, H, H), n, H, model.b2);
    const a2 = applyTanh(z2);
    const z3 = addBias(matmul(a2, n, H, model.W3, H, 1), n, 1, model.b3);
    const out = isClass ? applySigmoid(z3) : applyTanh(z3);

    let loss = 0;
    for (let i = 0; i < n; i++) {
      const d = out[i] - ys[i];
      loss += d * d;
    }
    loss /= n;
    if (epoch % logEvery === 0 || epoch === epochs) history.push({ epoch, loss });

    // backward: dL/dout = 2/n * (out - y); chain through the output activation
    const dz3 = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const deriv = isClass ? out[i] * (1 - out[i]) : 1 - out[i] * out[i];
      dz3[i] = (2 / n) * (out[i] - ys[i]) * deriv;
    }
    const dW3 = matmul(a2, n, H, dz3, n, 1, true, false);
    const db3 = new Float32Array([sum(dz3)]);
    const da2 = matmul(dz3, n, 1, model.W3, H, 1, false, true);
    const dz2 = new Float32Array(n * H);
    for (let i = 0; i < n * H; i++) dz2[i] = da2[i] * (1 - a2[i] * a2[i]);
    const dW2 = matmul(a1, n, H, dz2, n, H, true, false);
    const db2 = colSum(dz2, n, H);
    const da1 = matmul(dz2, n, H, model.W2, H, H, false, true);
    const dz1 = new Float32Array(n * H);
    for (let i = 0; i < n * H; i++) dz1[i] = da1[i] * (1 - a1[i] * a1[i]);
    const dW1 = matmul(xs, n, 2, dz1, n, H, true, false);
    const db1 = colSum(dz1, n, H);

    sgd(model.W1, dW1, lr);
    sgd(model.b1, db1, lr);
    sgd(model.W2, dW2, lr);
    sgd(model.b2, db2, lr);
    sgd(model.W3, dW3, lr);
    sgd(model.b3, db3, lr);
  }
  return history;
}

function sum(arr) {
  let s = 0;
  for (const v of arr) s += v;
  return s;
}

function colSum(m, rows, cols) {
  const out = new Float32Array(cols);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) out[j] += m[i * cols + j];
  }
  return out;
}

function sgd(w, dw, lr) {
  for (let i = 0; i < w.length; i++) w[i] -= lr * dw[i];
}

export function mse(model, xs, ys) {
  const out = forwardBatch(model, xs);
  let s = 0;
  for (let i = 0; i < ys.length; i++) s += (out[i] - ys[i]) ** 2;
  return s / ys.length;
}

export function accuracy(model, xs, ys) {
  const out = forwardBatch(model, xs);
  let ok = 0;
  for (let i = 0; i < ys.length; i++) ok += (out[i] >= 0.5) === (ys[i] >= 0.5) ? 1 : 0;
  return ok / ys.length;
}

// ----------------------------------------------------------------- datasets
// Points live in [-1, 1] x [-1, 1]. Returns { xs: Float32Array[n*2], ys: Float32Array[n] }.

export function makeRings(n = 256, seed = 7) {
  const rng = mulberry32(seed);
  const xs = new Float32Array(n * 2);
  const ys = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = rng() * 2 - 1;
    const y = rng() * 2 - 1;
    const r = Math.hypot(x, y);
    xs[i * 2] = x;
    xs[i * 2 + 1] = y;
    ys[i] = r > 0.35 && r < 0.7 ? 1 : 0;
  }
  return { xs, ys };
}

export function makeSine(n = 256, seed = 7) {
  const rng = mulberry32(seed);
  const xs = new Float32Array(n * 2);
  const ys = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = rng() * 2 - 1;
    const y = rng() * 2 - 1;
    xs[i * 2] = x;
    xs[i * 2 + 1] = y;
    ys[i] = Math.sin(2 * x) * Math.cos(2 * y);
  }
  return { xs, ys };
}

export function makeXor() {
  return {
    xs: new Float32Array([-1, -1, -1, 1, 1, -1, 1, 1]),
    ys: new Float32Array([0, 1, 1, 0]),
  };
}

// ------------------------------------------------------- WebNN graph spec
// A framework-neutral description of the forward pass, so the browser-only
// executor (webnn.js) is a thin translation layer and the graph structure
// itself is unit-testable here. Shapes are [rows, cols]; constants carry
// their Float32Array data.

export function buildGraphSpec(model, batch = 1) {
  const H = model.hidden;
  const outAct = model.task === 'classification' ? 'sigmoid' : 'tanh';
  return {
    batch,
    inputs: [{ name: 'x', shape: [batch, 2], dataType: 'float32' }],
    outputs: [{ name: 'y', shape: [batch, 1], dataType: 'float32' }],
    ops: [
      { op: 'constant', name: 'w1', shape: [2, H], data: model.W1 },
      { op: 'constant', name: 'b1', shape: [1, H], data: model.b1 },
      { op: 'matmul', a: 'x', b: 'w1', out: 'h1pre' },
      { op: 'add', a: 'h1pre', b: 'b1', out: 'h1' },
      { op: 'tanh', in: 'h1', out: 'a1' },
      { op: 'constant', name: 'w2', shape: [H, H], data: model.W2 },
      { op: 'constant', name: 'b2', shape: [1, H], data: model.b2 },
      { op: 'matmul', a: 'a1', b: 'w2', out: 'h2pre' },
      { op: 'add', a: 'h2pre', b: 'b2', out: 'h2' },
      { op: 'tanh', in: 'h2', out: 'a2' },
      { op: 'constant', name: 'w3', shape: [H, 1], data: model.W3 },
      { op: 'constant', name: 'b3', shape: [1, 1], data: model.b3 },
      { op: 'matmul', a: 'a2', b: 'w3', out: 'outpre' },
      { op: 'add', a: 'outpre', b: 'b3', out: 'outraw' },
      { op: outAct, in: 'outraw', out: 'y' },
    ],
  };
}

// ------------------------------------------------------------- serialization
export function modelToJSON(model) {
  return JSON.stringify({
    format: 'webnn-ml-lab/1',
    task: model.task,
    hidden: model.hidden,
    W1: [...model.W1],
    b1: [...model.b1],
    W2: [...model.W2],
    b2: [...model.b2],
    W3: [...model.W3],
    b3: [...model.b3],
  });
}

export function modelFromJSON(text) {
  const d = JSON.parse(text);
  if (d.format !== 'webnn-ml-lab/1') throw new Error('Unknown model format');
  if (!['classification', 'regression'].includes(d.task)) throw new Error('Unknown task');
  const H = d.hidden;
  if (![d.W1, d.b1, d.W2, d.b2, d.W3, d.b3].every(Boolean)) throw new Error('Missing weights');
  if (d.W1.length !== 2 * H || d.b1.length !== H || d.W2.length !== H * H ||
      d.b2.length !== H || d.W3.length !== H || d.b3.length !== 1) {
    throw new Error('Weight shapes do not match hidden size');
  }
  return {
    input: 2, hidden: H, output: 1, task: d.task,
    W1: new Float32Array(d.W1), b1: new Float32Array(d.b1),
    W2: new Float32Array(d.W2), b2: new Float32Array(d.b2),
    W3: new Float32Array(d.W3), b3: new Float32Array(d.b3),
  };
}

export function paramCount(model) {
  return model.W1.length + model.b1.length + model.W2.length +
    model.b2.length + model.W3.length + model.b3.length;
}
