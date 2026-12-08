// webnn-ml-lab — webnn.js
// Thin browser-only translation layer: turns the framework-neutral graph spec
// from ml.js into real WebNN calls (MLGraphBuilder). Kept separate so ml.js
// stays runnable in Node for tests.
//
// WebNN API used (Chrome 138+, secure context):
//   navigator.ml.createContext() -> MLContext
//   new MLGraphBuilder(context)
//   builder.input(name, { dataType, dimensions })
//   builder.constant({ dataType, dimensions }, Float32Array)
//   builder.matmul / .add / .tanh / .sigmoid
//   builder.build({ y }) -> MLGraph
//   context.compute(graph, { x: Float32Array }, { y: Float32Array })

import { buildGraphSpec } from './ml.js';

export function webNNAvailable() {
  return typeof navigator !== 'undefined' && 'ml' in navigator;
}

export async function runWebNN(model, xs, batch) {
  if (!webNNAvailable()) throw new Error('WebNN is not available in this browser');
  const spec = buildGraphSpec(model, batch);
  const context = await navigator.ml.createContext();
  const builder = new MLGraphBuilder(context);
  const ops = {};

  // The input operand must exist before any op references it.
  ops.x = builder.input('x', { dataType: 'float32', dimensions: [batch, 2] });

  for (const step of spec.ops) {
    switch (step.op) {
      case 'constant':
        ops[step.name] = builder.constant(
          { dataType: 'float32', dimensions: step.shape },
          step.data,
        );
        break;
      case 'matmul':
        ops[step.out] = builder.matmul(ops[step.a], ops[step.b]);
        break;
      case 'add':
        ops[step.out] = builder.add(ops[step.a], ops[step.b]);
        break;
      case 'tanh':
        ops[step.out] = builder.tanh(ops[step.in]);
        break;
      case 'sigmoid':
        ops[step.out] = builder.sigmoid(ops[step.in]);
        break;
      default:
        throw new Error(`Unsupported op in graph spec: ${step.op}`);
    }
  }

  const graph = await builder.build({ y: ops.y });
  const out = new Float32Array(batch);
  await context.compute(graph, { x: xs }, { y: out });
  return out;
}
