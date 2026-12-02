# @specs-feup/onnx-flow-explorer

Interactive web visualizer, compiler workbench, and graph editor for **[`@specs-feup/onnx-flow`](https://github.com/specs-feup/onnx-flow)**.

## Features

- **Hardware-Aware Compiler Controls**: Choose target profiles (`vector-dsp`, `matrix-npu`, `scalar-cgra`, or manual), configure `preferredLayout` (`NCHW`/`NHWC`), `matrixTile` (`[M, N, K]`), `vectorWidth`, `specializeShapes`, loop fusion (`fuse`, `fuseMultiOutput`, `useScanOutputs`), `indexingMode` (`pointer` / `radix`), `schedulePreset`, and `tileSize`.
- **Pipeline & Single-Pass Execution**: Run the full compiler pipeline with live per-pass telemetry, execute individual passes (`LayoutLegalization`, `MatrixTileLowering`, `VectorLoopLowering`, `LoopLowering`, `Canonicalization`, `CommonSubexpressionElimination`, `DeadCodeElimination`, etc.), or step through single recipe opportunities.
- **Rich Graph Inspection & Provenance**: Interactive Cytoscape.js visualization with compound subgraph expansion (`Loop`, `If`, `Scan`), `LoopSemanticMeta` cards (granularity, axes, carries, AGU pointers), `NHWC` layout badges, on-demand node lineage lookup, and selective step-level undo/redo.
- **Interactive Graph Editor**: Create, edit, and delete `TensorNode`, `ConstantNode`, and `OperationNode` elements with backend schema catalog validation (`GET /api/schemas`), then recompile back into a validated ONNX-Flow IR graph.
- **Built-in Samples, Upload & Exports**: Launch built-in sample workloads, upload local `.onnx` / `.json` models, browse a `--models` directory, or export to binary `.onnx`, ONNX `.json`, Unified Cytoscape `.json`, or Graphviz `.dot`.

---

## Quick Start

### 1. Install dependencies

```bash
npm install
npm run install:web
```

### 2. Local Co-Development with `../onnx-flow` (optional)

```bash
npm run use:local   # Link against sibling ../onnx-flow checkout
npm run use:npm     # Restore published @specs-feup/onnx-flow from npm
```

### 3. Build & Run

```bash
# Build backend + React frontend bundle
npm run build:all

# Start standalone server serving both API and built UI (http://localhost:3000)
npm start -- --port 3000 --models ./models
```

Or run backend + Vite dev server concurrently with hot reload:

```bash
npm run dev
```

---

## Verification

```bash
npm run typecheck
npm run lint:check
npm run build:all
npm run test:unit
```

---

## License

Licensed under the **Apache 2.0 License**.
