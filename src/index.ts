import {
    OnnxGraph,
    GraphBuilder,
    TensorNode,
    DataType,
    OnnxGraphTransformer,
    collectGraphMetrics,
    type GraphMetrics,
    type BuiltinTargetProfileName,
} from "@specs-feup/onnx-flow";

/**
 * Starter example demonstrating `@specs-feup/onnx-flow` compilation and metrics collection.
 * Replace this module with your package implementation.
 */
export function runSampleReluLowering(
    targetProfile: BuiltinTargetProfileName = "vector-dsp",
): GraphMetrics {
    const graph = OnnxGraph.create();
    const builder = new GraphBuilder(graph, "sample");
    const x = builder.createTensor("X", DataType.FLOAT, [1, 4], "input");
    const [y] = builder.createOp("Relu", [x], {}, [{ type: DataType.FLOAT, shape: [1, 4] }]);
    if (y.is(TensorNode)) {
        y.as(TensorNode).setType("output");
    }

    new OnnxGraphTransformer({ targetProfile }).apply(graph, false);
    return collectGraphMetrics(graph);
}
