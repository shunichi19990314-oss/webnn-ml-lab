// webnn-ml-lab — app.js
// UI glue: dataset selection, chunked training, heatmap + loss chart,
// click-to-predict, JS-vs-WebNN benchmark, model export/import, EN/JA toggle.

import {
  createModel, train, forwardBatch, forwardSingle,
  makeRings, makeSine, makeXor, mse, accuracy,
  modelToJSON, modelFromJSON, paramCount,
} from './ml.js';
import { webNNAvailable, runWebNN } from './webnn.js';

const $ = (id) => document.getElementById(id);

const I18N = {
  en: {
    subtitle: 'Train a tiny neural network in your browser, then run it on the brand-new WebNN API — or on a pure-JS engine when WebNN is missing.',
    dataset: 'Dataset', hidden: 'Hidden units', epochs: 'Epochs', lr: 'Learning rate',
    train: 'Train model', training: 'Training…', compare: 'Compare engines (JS vs WebNN)',
    untrained: 'Train a model first.',
    heatmapHint: 'Click the heatmap to predict a point.',
    lossTitle: 'Training loss', heatmapTitle: 'Learned surface',
    jsEngine: 'JS engine', webnnEngine: 'WebNN engine',
    notAvailable: 'WebNN not available in this browser — JS engine is used. Try Chrome 138+ on desktop.',
    available: 'WebNN available',
    benchmarkTitle: 'Benchmark (512 points × 20 runs)',
    metric: 'Engine', msPer: 'ms / inference', speedup: 'Speedup', maxDiff: 'Max |JS − WebNN|',
    inspectorTitle: 'Model inspector', params: 'Parameters', task: 'Task',
    exportBtn: 'Export model JSON', importBtn: 'Import model JSON',
    predAt: 'Prediction at', jsOut: 'JS', webnnOut: 'WebNN',
    trained: 'Trained', untrainedBadge: 'Not trained yet',
    howTitle: 'How it works',
    howBody: 'The network (2 → H → H → 1, tanh hidden units) is trained here in the browser with plain JavaScript gradient descent — no server, no download. The same trained weights are then compiled into a real WebNN graph (MatMul → Add → Tanh → Sigmoid) and executed by the browser\'s neural-network runtime, which can use the GPU or an NPU. The JS engine runs the identical math in JavaScript, so the two engines must agree — the benchmark checks that.',
    fallbackNote: 'If WebNN is missing, everything still works on the JS engine: the demo is never blank.',
  },
  ja: {
    subtitle: 'ブラウザ内で小さなニューラルネットを学習し、新しい WebNN API で実行します。WebNN が無い環境では純JSエンジンで動きます。',
    dataset: 'データセット', hidden: '隠れ層ユニット数', epochs: 'エポック数', lr: '学習率',
    train: 'モデルを学習', training: '学習中…', compare: 'エンジン比較（JS vs WebNN）',
    untrained: 'まずモデルを学習してください。',
    heatmapHint: 'ヒートマップをクリックするとその点を予測します。',
    lossTitle: '学習ロス', heatmapTitle: '学習済みの曲面',
    jsEngine: 'JSエンジン', webnnEngine: 'WebNNエンジン',
    notAvailable: 'このブラウザではWebNNが使えません — JSエンジンで動作します。Chrome 138以上のデスクトップでお試しください。',
    available: 'WebNN が利用可能',
    benchmarkTitle: 'ベンチマーク（512点 × 20回）',
    metric: 'エンジン', msPer: 'ms / 推論', speedup: '高速化率', maxDiff: '最大 |JS − WebNN|',
    inspectorTitle: 'モデル情報', params: 'パラメータ数', task: 'タスク',
    exportBtn: 'モデルJSONを書き出し', importBtn: 'モデルJSONを読み込み',
    predAt: '予測', jsOut: 'JS', webnnOut: 'WebNN',
    trained: '学習済み', untrainedBadge: '未学習',
    howTitle: '仕組み',
    howBody: 'ネットワーク（2 → H → H → 1、tanh隠れ層）はサーバ不要・ダウンロード不要で、ブラウザ内の純粋なJavaScript勾配降下法で学習します。学習済みの重みはそのまま本物のWebNNグラフ（MatMul → Add → Tanh → Sigmoid）に変換され、ブラウザのニューラルネットワーク・ランタイム（GPUやNPUを使える）が実行します。JSエンジンは同じ計算をJavaScriptで行うため、両者の結果は一致するはずです。ベンチマークでそれを検証します。',
    fallbackNote: 'WebNNが無くてもJSエンジンで全機能が動くため、デモが真っ白になることはありません。',
  },
};

let lang = 'en';
let model = null;
let data = null;
let lossHistory = [];
let trained = false;

const DATASETS = {
  rings: { task: 'classification', make: () => makeRings(256, 7), label: 'Concentric rings (classification)' },
  sine: { task: 'regression', make: () => makeSine(256, 7), label: 'Sine surface (regression)' },
  xor: { task: 'classification', make: makeXor, label: 'XOR (classification)' },
};

function t(key) {
  return I18N[lang][key] || key;
}

function applyI18n() {
  document.querySelectorAll('[data-i18n]').forEach((el) => {
    el.textContent = t(el.dataset.i18n);
  });
  document.documentElement.lang = lang === 'ja' ? 'ja' : 'en';
  $('langToggle').textContent = lang === 'ja' ? 'English' : '日本語';
  updateBadges();
}

function updateBadges() {
  $('webnnBadge').textContent = webNNAvailable() ? `WebNN: ${t('available')}` : 'WebNN: n/a';
  $('webnnBadge').className = 'badge ' + (webNNAvailable() ? 'ok' : 'warn');
  $('trainedBadge').textContent = trained ? t('trained') : t('untrainedBadge');
  $('trainedBadge').className = 'badge ' + (trained ? 'ok' : 'muted');
  $('webnnNote').textContent = webNNAvailable() ? '' : t('notAvailable');
}

function loadDataset() {
  const key = $('dataset').value;
  const def = DATASETS[key];
  data = def.make();
  model = createModel(Number($('hidden').value), def.task, 42);
  trained = false;
  lossHistory = [];
  $('benchBody').innerHTML = '';
  $('benchResult').textContent = '';
  $('predOut').textContent = t('heatmapHint');
  updateBadges();
  drawLoss();
  drawHeatmap();
  updateInspector();
}

// Chunked training so the UI stays responsive.
function trainModel() {
  if (!model || !data) return;
  const epochs = Number($('epochs').value);
  const lr = Number($('lr').value);
  const btn = $('trainBtn');
  btn.disabled = true;
  btn.textContent = t('training');
  lossHistory = [];
  const chunk = 100;
  let done = 0;
  const step = () => {
    const n = Math.min(chunk, epochs - done);
    const h = train(model, data.xs, data.ys, { epochs: n, lr, logEvery: 25 });
    lossHistory.push(...h.map((p) => ({ epoch: done + p.epoch, loss: p.loss })));
    done += n;
    drawLoss();
    if (done < epochs) {
      setTimeout(step, 0);
    } else {
      trained = true;
      btn.disabled = false;
      btn.textContent = t('train');
      updateBadges();
      drawHeatmap();
      updateInspector();
      const metric = model.task === 'classification'
        ? `Accuracy: ${(accuracy(model, data.xs, data.ys) * 100).toFixed(1)}%`
        : `MSE: ${mse(model, data.xs, data.ys).toFixed(4)}`;
      $('trainStatus').textContent = `${t('trained')} — ${metric}`;
    }
  };
  step();
}

function drawLoss() {
  const c = $('lossChart');
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  ctx.fillStyle = '#111827';
  ctx.fillRect(0, 0, c.width, c.height);
  if (lossHistory.length < 2) {
    ctx.fillStyle = '#9ca3af';
    ctx.font = '13px sans-serif';
    ctx.fillText(t('untrained'), 12, 24);
    return;
  }
  const maxLoss = Math.max(...lossHistory.map((p) => p.loss)) * 1.05 || 1;
  const maxEpoch = lossHistory[lossHistory.length - 1].epoch;
  ctx.strokeStyle = '#22d3ee';
  ctx.lineWidth = 2;
  ctx.beginPath();
  lossHistory.forEach((p, i) => {
    const x = 36 + (p.epoch / maxEpoch) * (c.width - 48);
    const y = c.height - 24 - (p.loss / maxLoss) * (c.height - 40);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = '#9ca3af';
  ctx.font = '11px sans-serif';
  ctx.fillText(maxLoss.toFixed(3), 4, 14);
  ctx.fillText('0', 4, c.height - 12);
  ctx.fillText(`epoch ${maxEpoch}`, c.width - 70, c.height - 12);
}

function heatColor(v, task) {
  // classification: v in [0,1] blue(0) -> red(1); regression: v in [-1,1] blue -> white -> red
  if (task === 'classification') {
    const r = Math.round(30 + v * 200);
    const g = Math.round(60 + v * 40);
    const b = Math.round(220 - v * 160);
    return `rgb(${r},${g},${b})`;
  }
  const a = Math.max(-1, Math.min(1, v));
  if (a >= 0) return `rgb(${Math.round(255 * a)},${Math.round(200 * (1 - a) + 60 * a)},${Math.round(220 * (1 - a))})`;
  return `rgb(${Math.round(60 * (1 + a))},${Math.round(120 * (1 + a))},${Math.round(200 + 55 * a)})`;
}

function drawHeatmap() {
  const c = $('heatmap');
  const ctx = c.getContext('2d');
  const W = c.width;
  const Hh = c.height;
  const grid = 120;
  const cellW = W / grid;
  const cellH = Hh / grid;
  if (!trained) {
    ctx.fillStyle = '#1f2937';
    ctx.fillRect(0, 0, W, Hh);
    ctx.fillStyle = '#9ca3af';
    ctx.font = '13px sans-serif';
    ctx.fillText(t('untrained'), 12, 24);
    return;
  }
  // Evaluate row by row in batches.
  const xs = new Float32Array(grid * grid * 2);
  for (let gy = 0; gy < grid; gy++) {
    for (let gx = 0; gx < grid; gx++) {
      const i = gy * grid + gx;
      xs[i * 2] = (gx / (grid - 1)) * 2 - 1;
      xs[i * 2 + 1] = (1 - gy / (grid - 1)) * 2 - 1;
    }
  }
  const out = forwardBatch(model, xs);
  for (let gy = 0; gy < grid; gy++) {
    for (let gx = 0; gx < grid; gx++) {
      ctx.fillStyle = heatColor(out[gy * grid + gx], model.task);
      ctx.fillRect(gx * cellW, gy * cellH, cellW + 0.5, cellH + 0.5);
    }
  }
  // Training points on top.
  for (let i = 0; i < data.ys.length; i++) {
    const px = ((data.xs[i * 2] + 1) / 2) * W;
    const py = ((1 - data.xs[i * 2 + 1]) / 2) * Hh;
    ctx.beginPath();
    ctx.arc(px, py, 3, 0, Math.PI * 2);
    ctx.fillStyle = data.ys[i] >= 0.5 ? '#fbbf24' : '#e5e7eb';
    ctx.fill();
    ctx.strokeStyle = '#111827';
    ctx.lineWidth = 1;
    ctx.stroke();
  }
}

function onHeatmapClick(ev) {
  if (!trained) {
    $('predOut').textContent = t('untrained');
    return;
  }
  const rect = $('heatmap').getBoundingClientRect();
  const x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  const y = (1 - (ev.clientY - rect.top) / rect.height) * 2 - 1;
  const js = forwardSingle(model, x, y);
  let line = `${t('predAt')} (${x.toFixed(2)}, ${y.toFixed(2)}): ${t('jsOut')} = ${js.toFixed(4)}`;
  $('predOut').textContent = line;
  if (webNNAvailable()) {
    runWebNN(model, new Float32Array([x, y]), 1)
      .then((out) => {
        $('predOut').textContent = `${line} · ${t('webnnOut')} = ${out[0].toFixed(4)}`;
      })
      .catch((err) => {
        $('predOut').textContent = `${line} · WebNN error: ${err.message}`;
      });
  }
}

async function compareEngines() {
  if (!trained) {
    $('benchResult').textContent = t('untrained');
    return;
  }
  const btn = $('compareBtn');
  btn.disabled = true;
  const N = 512;
  const reps = 20;
  const xs = new Float32Array(N * 2);
  const rng = (() => {
    let s = 1234567;
    return () => {
      s = (s * 1103515245 + 12345) & 0x7fffffff;
      return (s / 0x7fffffff) * 2 - 1;
    };
  })();
  for (let i = 0; i < N * 2; i++) xs[i] = rng();

  // JS engine
  forwardBatch(model, xs); // warmup
  const t0 = performance.now();
  let jsOut;
  for (let r = 0; r < reps; r++) jsOut = forwardBatch(model, xs);
  const jsMs = (performance.now() - t0) / reps;

  let row = `<tr><td>${t('jsEngine')}</td><td>${(jsMs / N * 1000).toFixed(3)} µs</td><td>1.00×</td><td>—</td></tr>`;
  let note = '';
  if (webNNAvailable()) {
    try {
      await runWebNN(model, xs, N); // warmup (graph build included once)
      const w0 = performance.now();
      let wnOut;
      for (let r = 0; r < reps; r++) wnOut = await runWebNN(model, xs, N);
      const wnMs = (performance.now() - w0) / reps;
      let maxDiff = 0;
      for (let i = 0; i < N; i++) maxDiff = Math.max(maxDiff, Math.abs(jsOut[i] - wnOut[i]));
      row += `<tr><td>${t('webnnEngine')}</td><td>${(wnMs / N * 1000).toFixed(3)} µs</td><td>${(jsMs / wnMs).toFixed(2)}×</td><td>${maxDiff.toExponential(2)}</td></tr>`;
      note = maxDiff < 1e-4
        ? 'Engines agree ✓ (max diff < 1e-4)'
        : 'Engines differ — check the graph translation.';
    } catch (err) {
      note = `WebNN run failed: ${err.message}`;
    }
  } else {
    note = t('notAvailable');
  }
  $('benchBody').innerHTML = row;
  $('benchResult').textContent = note;
  btn.disabled = false;
}

function updateInspector() {
  if (!model) return;
  $('inspector').innerHTML =
    `<div>${t('task')}: ${model.task}</div>` +
    `<div>Architecture: 2 → ${model.hidden} → ${model.hidden} → 1</div>` +
    `<div>${t('params')}: ${paramCount(model)}</div>` +
    `<div>Output: ${model.task === 'classification' ? 'sigmoid' : 'tanh'}</div>`;
}

function exportModel() {
  if (!model) return;
  const blob = new Blob([modelToJSON(model)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'webnn-ml-model.json';
  a.click();
  URL.revokeObjectURL(a.href);
}

function importModel(ev) {
  const file = ev.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const m = modelFromJSON(reader.result);
      model = m;
      trained = true;
      lossHistory = [];
      data = DATASETS[$('dataset').value].make();
      drawLoss();
      drawHeatmap();
      updateInspector();
      updateBadges();
      $('trainStatus').textContent = `${t('trained')} — imported model`;
    } catch (err) {
      $('trainStatus').textContent = `Import failed: ${err.message}`;
    }
  };
  reader.readAsText(file);
  ev.target.value = '';
}

$('dataset').addEventListener('change', loadDataset);
$('hidden').addEventListener('change', loadDataset);
$('trainBtn').addEventListener('click', trainModel);
$('compareBtn').addEventListener('click', compareEngines);
$('heatmap').addEventListener('click', onHeatmapClick);
$('exportBtn').addEventListener('click', exportModel);
$('importFile').addEventListener('change', importModel);
$('langToggle').addEventListener('click', () => {
  lang = lang === 'en' ? 'ja' : 'en';
  applyI18n();
  drawLoss();
  drawHeatmap();
});

applyI18n();
loadDataset();
