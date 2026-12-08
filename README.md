# WebNN ML Lab

Train a tiny neural network in your browser, then run it on the **WebNN API** — or on a pure-JavaScript engine when WebNN is missing. No server, no uploads, no downloads. Works offline.

**Live demo:** https://shunichi19990314-oss.github.io/webnn-ml-lab/

## What's new

WebNN is the newest browser ML API — it reached stable Chrome in **Chrome 138 (2025)** and gives web pages access to the operating system's neural-network runtime (GPU / NPU acceleration) through a single, hardware-agnostic API. Most WebNN demos so far just run a pre-trained model and print a label. This lab is different:

- **You train the network yourself, in the browser.** A 2 → H → H → 1 MLP is trained with plain-JavaScript gradient descent (full backprop, written from scratch, zero dependencies) on synthetic 2-D datasets: concentric rings (classification), a sine surface (regression), and XOR.
- **The same trained weights become a real WebNN graph.** The lab builds `MatMul → Add → Tanh → (Sigmoid|Tanh)` with `MLGraphBuilder` and executes it through `MLContext.compute()` — the weights you just trained, not a downloaded model.
- **Two engines, one truth.** A pure-JS engine runs the identical math, so the benchmark compares WebNN vs JS latency side by side and verifies that both engines agree (max |JS − WebNN|). If they ever disagree, the graph translation is wrong — the check is built into the demo.
- **The learned surface is visible.** A live heatmap shows the decision boundary / regression surface, with training points overlaid. Click anywhere to predict that point with both engines.
- **It never goes blank.** When WebNN is unavailable (Firefox, Safari, older Chrome), the whole lab still runs on the JS engine, with a clear notice instead of an empty page.

## Features

- 3 datasets: concentric rings, sine surface, XOR
- Configurable hidden size (4 / 8 / 16), epochs, learning rate
- Training-loss chart, learned-surface heatmap, click-to-predict
- JS vs WebNN benchmark (512 points × 20 runs): µs per inference, speedup, max difference
- Model inspector (architecture, parameter count) + export/import as JSON
- English UI with a 日本語 toggle
- Zero dependencies — a single static page

## Usage

1. Open the demo (or `index.html` from any static server / `npx serve`).
2. Pick a dataset and press **Train model**. Training runs in chunks so the page stays responsive.
3. Watch the loss fall and the heatmap form. Click the heatmap to predict a point.
4. Press **Compare engines (JS vs WebNN)** to benchmark both engines. On a WebNN-capable browser you will see the WebNN row; otherwise the JS row runs alone and the page explains why.

## How it works

```
train (pure JS, in-browser)        run (WebNN, in-browser)
───────────────────────────        ─────────────────────────
2 → H → H → 1 MLP                  MLGraphBuilder:
  tanh hidden units                  input [N,2]
  sigmoid / tanh output              constant W1 [2,H], b1 [1,H]
  MSE loss, full-batch SGD           matmul → add → tanh
  backprop written by hand           matmul → add → tanh
                                     matmul → add → sigmoid|tanh
                                     context.compute(graph, {x}, {y})
```

The graph spec is a framework-neutral op list (`buildGraphSpec` in `ml.js`), unit-tested in Node; `webnn.js` is a thin translation layer into real WebNN calls. The same op list drives the JS engine, which is why the two engines must agree.

## Tests

```sh
npm test   # node:test — 14 tests: matmul, activations, training convergence, graph spec, JSON round-trip
```

## Browser support

| Engine | Requirement |
| ------ | ----------- |
| WebNN  | Chrome 138+ (desktop), secure context (https / localhost) |
| JS engine | Any modern browser — always available as a fallback |

## License

MIT — see [LICENSE](LICENSE).

---

## 日本語での説明

**WebNN ML Lab** は、ブラウザ内で小さなニューラルネットワークを学習し、新しい **WebNN API** で実行する実験場です。サーバ・アップロード・ダウンロードは一切不要で、オフラインでも動きます。

### 何が新しいのか

WebNN はブラウザ向けの最も新しい機械学習 API で、**Chrome 138（2025年）で安定化**しました。OS のニューラルネットワーク・ランタイム（GPU / NPU）へ、ハードウェアに依存しない単一の API でアクセスできます。既存の WebNN デモの多くは学習済みモデルを動かしてラベルを出すだけですが、このラボは違います。

- **自分で学習する**：2 → H → H → 1 の MLP を、依存ゼロの純粋な JavaScript 勾配降下法（手書きの誤差逆伝播）でブラウザ内で学習します。データセットは同心円（分類）、正弦波曲面（回帰）、XOR の3種類です。
- **学習済みの重みがそのまま本物の WebNN グラフになる**：`MLGraphBuilder` で `MatMul → Add → Tanh → (Sigmoid|Tanh)` を構築し、`MLContext.compute()` で実行します。ダウンロードしたモデルではなく、今学習した重みです。
- **2つのエンジンで同じ答え**：純JSエンジンが同じ計算を行うため、ベンチマークで WebNN と JS のレイテンシを比較し、両者の結果が一致すること（最大 |JS − WebNN|）を検証します。一致しなければグラフ変換が間違っている、という検証がデモに組み込まれています。
- **学習結果が見える**：ヒートマップで決定境界・回帰曲面を描画し、学習点を重ねて表示。クリックするとその点を両エンジンで予測します。
- **真っ白にならない**：WebNN が使えないブラウザ（Firefox、Safari、古い Chrome）でも JS エンジンで全機能が動き、理由を明記します。

### 使い方

1. デモを開く（または `index.html` を静的サーバで開く）。
2. データセットを選び **Train model** を押す。学習は分割して実行されるため画面は固まりません。
3. ロスが下がり、ヒートマップが形成されるのを確認。ヒートマップをクリックするとその点を予測できます。
4. **Compare engines (JS vs WebNN)** で両エンジンをベンチマーク。WebNN 対応ブラウザでは WebNN の行が表示され、非対応の場合は JS の行だけが動き、理由が表示されます。
