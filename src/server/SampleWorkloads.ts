import {
    DataType,
    GraphBuilder,
    OnnxGraph,
    TensorNode,
    makeTensorProto,
} from "@specs-feup/onnx-flow";

export interface SampleWorkloadDescriptor {
    readonly id: string;
    readonly name: string;
    readonly description: string;
    readonly tags: readonly string[];
    readonly build: () => OnnxGraph.Class;
}

export const SAMPLE_WORKLOADS: readonly SampleWorkloadDescriptor[] = [
    {
        id: "sample:pointwise-residual",
        name: "Pointwise Residual (Dynamic NCHW)",
        description:
            "1×1 Conv → Relu → 1×1 Conv + Skip with symbolic/dynamic input ['batch', 8, -1, -1]. Ideal for testing SpecializeShapes, NHWC LayoutLegalization, MatrixTile [4,4,4], and VectorLoop [V=4].",
        tags: ["hw-lowering", "nhwc", "matrix-tile", "dynamic"],
        build: (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "mb");
            const x = b.createTensor("X", DataType.FLOAT, ["batch", 8, -1, -1], "input");
            const w1 = b.createConstant(
                "W1",
                makeTensorProto(
                    DataType.FLOAT,
                    [8, 8, 1, 1],
                    Array.from({ length: 64 }, (_, i) => ((i % 7) - 3) * 0.12),
                ),
            );
            const b1 = b.createConstant(
                "B1",
                makeTensorProto(
                    DataType.FLOAT,
                    [8],
                    Array.from({ length: 8 }, (_, i) => (i - 3) * 0.05),
                ),
            );
            const w2 = b.createConstant(
                "W2",
                makeTensorProto(
                    DataType.FLOAT,
                    [8, 8, 1, 1],
                    Array.from({ length: 64 }, (_, i) => ((i % 5) - 2) * 0.14),
                ),
            );
            const [c1] = b.createOp("Conv", [x, w1, b1], { kernel_shape: [1, 1] }, [
                { type: DataType.FLOAT, shape: ["batch", 8, -1, -1] },
            ]);
            const [r1] = b.createOp("Relu", [c1], {}, [
                { type: DataType.FLOAT, shape: ["batch", 8, -1, -1] },
            ]);
            const [c2] = b.createOp("Conv", [r1, w2], { kernel_shape: [1, 1] }, [
                { type: DataType.FLOAT, shape: ["batch", 8, -1, -1] },
            ]);
            const [res] = b.createOp("Add", [c2, x], {}, [
                { type: DataType.FLOAT, shape: ["batch", 8, -1, -1] },
            ]);
            if (res.is(TensorNode)) res.as(TensorNode).setType("output");
            return g;
        },
    },
    {
        id: "sample:fusion-pipeline",
        name: "Deep Elementwise Fusion Pipeline",
        description:
            "6-op activation/skip chain (Add → Mul → Relu → Add → Neg → Sigmoid) on [2, 8]. Showcases scalar and [V=4] diamond vector loop fusion.",
        tags: ["fusion", "vector-loop", "simd"],
        build: (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "fus");
            const x = b.createTensor("X", DataType.FLOAT, [2, 8], "input");
            const skip = b.createTensor("Skip", DataType.FLOAT, [2, 8], "input");
            const bias = b.createConstant(
                "Bias",
                makeTensorProto(
                    DataType.FLOAT,
                    [8],
                    [0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.15, -0.05],
                ),
            );
            const scale = b.createConstant(
                "Scale",
                makeTensorProto(DataType.FLOAT, [8], [1.2, 0.8, 1.1, 0.9, 1.3, 0.7, 1.0, 1.15]),
            );
            const [a1] = b.createOp("Add", [x, bias], {}, [
                { type: DataType.FLOAT, shape: [2, 8] },
            ]);
            const [m1] = b.createOp("Mul", [a1, scale], {}, [
                { type: DataType.FLOAT, shape: [2, 8] },
            ]);
            const [r1] = b.createOp("Relu", [m1], {}, [{ type: DataType.FLOAT, shape: [2, 8] }]);
            const [a2] = b.createOp("Add", [r1, skip], {}, [
                { type: DataType.FLOAT, shape: [2, 8] },
            ]);
            const [n1] = b.createOp("Neg", [a2], {}, [{ type: DataType.FLOAT, shape: [2, 8] }]);
            const [y] = b.createOp("Sigmoid", [n1], {}, [{ type: DataType.FLOAT, shape: [2, 8] }]);
            if (y.is(TensorNode)) y.as(TensorNode).setType("output");
            return g;
        },
    },
    {
        id: "sample:cnn-conv-bn-relu",
        name: "CNN Block (Conv → BN → Relu)",
        description:
            "Static 3×3 Conv + BatchNormalization + Relu on [1, 2, 4, 4]. Showcases Conv+BN folding, AGU pointer loops, and tiling.",
        tags: ["vision", "conv-bn", "tiling"],
        build: (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "cnn");
            const x = b.createTensor("X", DataType.FLOAT, [1, 2, 4, 4], "input");
            const w = b.createConstant(
                "W",
                makeTensorProto(
                    DataType.FLOAT,
                    [2, 2, 3, 3],
                    Array.from({ length: 36 }, (_, i) => ((i % 7) - 3) * 0.1),
                ),
            );
            const bias = b.createConstant("B", makeTensorProto(DataType.FLOAT, [2], [0.1, -0.2]));
            const scale = b.createConstant(
                "BN_scale",
                makeTensorProto(DataType.FLOAT, [2], [1.2, 0.8]),
            );
            const bnB = b.createConstant(
                "BN_bias",
                makeTensorProto(DataType.FLOAT, [2], [0.05, -0.05]),
            );
            const mean = b.createConstant(
                "BN_mean",
                makeTensorProto(DataType.FLOAT, [2], [0.2, -0.1]),
            );
            const variance = b.createConstant(
                "BN_var",
                makeTensorProto(DataType.FLOAT, [2], [0.9, 1.1]),
            );
            const [convOut] = b.createOp(
                "Conv",
                [x, w, bias],
                { kernel_shape: [3, 3], strides: [1, 1], pads: [1, 1, 1, 1] },
                [{ type: DataType.FLOAT, shape: [1, 2, 4, 4] }],
            );
            const [bnOut] = b.createOp(
                "BatchNormalization",
                [convOut, scale, bnB, mean, variance],
                { epsilon: 1e-5 },
                [{ type: DataType.FLOAT, shape: [1, 2, 4, 4] }],
            );
            const [reluOut] = b.createOp("Relu", [bnOut], {}, [
                { type: DataType.FLOAT, shape: [1, 2, 4, 4] },
            ]);
            if (reluOut.is(TensorNode)) reluOut.as(TensorNode).setType("output");
            return g;
        },
    },
    {
        id: "sample:residual-fork",
        name: "Residual 2-Output Fork (CSE + Multi-Output Fusion)",
        description:
            "Relu → Sigmoid (Y1) || Neg (Y2) on [1, 4, 4]. Showcases CSE deduplicating Neg, per-node lineage, and multi-output loop fusion.",
        tags: ["cse", "multi-output", "lineage"],
        build: (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "res");
            const x = b.createTensor("X", DataType.FLOAT, [1, 4, 4], "input");
            const [r1] = b.createOp("Relu", [x], {}, [{ type: DataType.FLOAT, shape: [1, 4, 4] }]);
            const [s1] = b.createOp("Sigmoid", [r1], {}, [
                { type: DataType.FLOAT, shape: [1, 4, 4] },
            ]);
            const [n1] = b.createOp("Neg", [r1], {}, [{ type: DataType.FLOAT, shape: [1, 4, 4] }]);
            if (s1.is(TensorNode)) s1.as(TensorNode).setType("output");
            if (n1.is(TensorNode)) n1.as(TensorNode).setType("output");
            return g;
        },
    },
    {
        id: "sample:softmax",
        name: "Softmax [2, 8]",
        description:
            "Classic Softmax([2, 8], axis=-1). Showcases target profiles (scalar-cgra vs vector-dsp), exactOnly, and SFU loop presets.",
        tags: ["reduction", "profiles", "sfu"],
        build: (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "sm");
            const x = b.createTensor("X", DataType.FLOAT, [2, 8], "input");
            const [y] = b.createOp("Softmax", [x], { axis: -1 }, [
                { type: DataType.FLOAT, shape: [2, 8] },
            ]);
            if (y.is(TensorNode)) y.as(TensorNode).setType("output");
            return g;
        },
    },
    {
        id: "sample:mlp-block",
        name: "2-Layer MLP Block (Gemm → Relu → Gemm)",
        description:
            "Two dense Gemm layers with bias and Relu activation on [4, 8] → [4, 8] → [4, 4]. Showcases Gemm lowering, [4,4,4] matrix tiling, and SIMD activation fusion.",
        tags: ["mlp", "gemm", "matrix-tile", "vector-loop"],
        build: (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "mlp");
            const x = b.createTensor("X", DataType.FLOAT, [4, 8], "input");
            const w1 = b.createConstant(
                "W1",
                makeTensorProto(
                    DataType.FLOAT,
                    [8, 8],
                    Array.from({ length: 64 }, (_, i) => ((i % 9) - 4) * 0.08),
                ),
            );
            const b1 = b.createConstant(
                "B1",
                makeTensorProto(
                    DataType.FLOAT,
                    [8],
                    Array.from({ length: 8 }, (_, i) => (i - 3.5) * 0.05),
                ),
            );
            const w2 = b.createConstant(
                "W2",
                makeTensorProto(
                    DataType.FLOAT,
                    [8, 4],
                    Array.from({ length: 32 }, (_, i) => ((i % 7) - 3) * 0.1),
                ),
            );
            const b2 = b.createConstant(
                "B2",
                makeTensorProto(DataType.FLOAT, [4], [0.05, -0.05, 0.1, -0.02]),
            );
            const [fc1] = b.createOp("Gemm", [x, w1, b1], { alpha: 1.0, beta: 1.0 }, [
                { type: DataType.FLOAT, shape: [4, 8] },
            ]);
            const [act] = b.createOp("Relu", [fc1], {}, [{ type: DataType.FLOAT, shape: [4, 8] }]);
            const [fc2] = b.createOp("Gemm", [act, w2, b2], { alpha: 1.0, beta: 1.0 }, [
                { type: DataType.FLOAT, shape: [4, 4] },
            ]);
            if (fc2.is(TensorNode)) fc2.as(TensorNode).setType("output");
            return g;
        },
    },
];

export function findSampleWorkload(id: string): SampleWorkloadDescriptor | undefined {
    return SAMPLE_WORKLOADS.find((w) => w.id === id);
}
