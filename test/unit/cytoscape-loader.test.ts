import { describe, expect, it } from "vitest";
import { DataType, OnnxGraph } from "@specs-feup/onnx-flow";
import {
    collectLoopGranularitySummary,
    createGraphFromCytoscape,
    generateUnifiedExplorerJson,
    validateCytoscapeGraph,
    type UnifiedExplorerJson,
} from "../../src/index.js";

describe("CytoscapeLoader & ExplorerSerializer", () => {
    it("reconstructs nested regions via editor data.parent/regionIndex fallback and auto-synthesizes RegionArgumentNode", () => {
        const cyJson: UnifiedExplorerJson = {
            elements: {
                nodes: [
                    {
                        data: {
                            id: "cond",
                            onnxData: {
                                kind: "TensorNode",
                                id: "cond",
                                tensorType: "input",
                                literalType: DataType.BOOL,
                                shape: [],
                                metadata: {},
                            },
                        },
                    },
                    {
                        data: {
                            id: "outer_x",
                            onnxData: {
                                kind: "TensorNode",
                                id: "outer_x",
                                tensorType: "input",
                                literalType: DataType.FLOAT,
                                shape: [4],
                                metadata: {},
                            },
                        },
                    },
                    {
                        data: {
                            id: "if_op",
                            onnxData: {
                                kind: "OperationNode",
                                id: "if_op",
                                opType: "If",
                                attributes: {},
                                inputs: ["cond"],
                                regions: [],
                                metadata: {},
                            },
                        },
                    },
                    {
                        data: {
                            id: "out_y",
                            onnxData: {
                                kind: "TensorNode",
                                id: "out_y",
                                tensorType: "output",
                                literalType: DataType.FLOAT,
                                shape: [4],
                                metadata: {},
                            },
                        },
                    },
                    // Region 0 (then_branch): captures `outer_x` -> auto-synthesizes RegionArgumentNode
                    {
                        data: {
                            id: "then_relu",
                            parent: "if_op",
                            regionIndex: 0,
                            onnxData: {
                                kind: "OperationNode",
                                id: "then_relu",
                                opType: "Relu",
                                attributes: {},
                                inputs: ["outer_x"],
                                regions: [],
                                metadata: {},
                            },
                        },
                    },
                    {
                        data: {
                            id: "then_out",
                            parent: "if_op",
                            regionIndex: 0,
                            onnxData: {
                                kind: "TensorNode",
                                id: "then_out",
                                tensorType: "output",
                                literalType: DataType.FLOAT,
                                shape: [4],
                                metadata: {},
                            },
                        },
                    },
                    // Region 1 (else_branch): uses a ConstantNode with fallback proto
                    {
                        data: {
                            id: "else_neg",
                            parent: "if_op",
                            regionIndex: 1,
                            onnxData: {
                                kind: "OperationNode",
                                id: "else_neg",
                                opType: "Neg",
                                attributes: {},
                                inputs: ["outer_x"],
                                regions: [],
                                metadata: {},
                            },
                        },
                    },
                    {
                        data: {
                            id: "else_out",
                            parent: "if_op",
                            regionIndex: 1,
                            onnxData: {
                                kind: "TensorNode",
                                id: "else_out",
                                tensorType: "output",
                                literalType: DataType.FLOAT,
                                shape: [4],
                                metadata: {},
                            },
                        },
                    },
                ],
                edges: [
                    // Deliberately omit cond -> if_op edge to verify auto-wiring from op.inputs
                    {
                        data: {
                            id: "e_out",
                            source: "if_op",
                            target: "out_y",
                            isCrossGraph: false,
                        },
                    },
                    // Duplicate edge should be ignored cleanly
                    {
                        data: {
                            id: "e_out_dup",
                            source: "if_op",
                            target: "out_y",
                            isCrossGraph: false,
                        },
                    },
                    // Synthetic cross-graph visualization edge should be skipped
                    {
                        data: {
                            id: "cross_e",
                            source: "outer_x",
                            target: "if_op",
                            isCrossGraph: true,
                            innerTarget: "then_relu",
                        },
                    },
                    {
                        data: {
                            id: "e_then",
                            source: "then_relu",
                            target: "then_out",
                            isCrossGraph: false,
                        },
                    },
                    {
                        data: {
                            id: "e_else",
                            source: "else_neg",
                            target: "else_out",
                            isCrossGraph: false,
                        },
                    },
                ],
            },
        };

        const graph = createGraphFromCytoscape(cyJson);
        const ifOp = graph.getOperationNodes().toArray()[0];
        expect(ifOp.type).toBe("If");
        expect(ifOp.regions.length).toBe(2);
        // Both branches auto-synthesized RegionArgumentNode for captured `outer_x`
        expect(ifOp.regions[0].getNodeById("outer_x")).toBeDefined();
        expect(ifOp.regions[1].getNodeById("outer_x")).toBeDefined();

        // Serialize back and ensure cross-graph capture edges are emitted on parent without corrupting regions
        const reserialized = generateUnifiedExplorerJson(graph, true);
        const crossEdges = reserialized.elements.edges.filter((e) => e.data.isCrossGraph);
        expect(crossEdges.length).toBeGreaterThan(0);

        const ifNode = reserialized.elements.nodes.find((n) => n.data.id === "if_op");
        expect(ifNode?.data.onnxData?.kind).toBe("OperationNode");
        if (ifNode?.data.onnxData?.kind === "OperationNode") {
            expect(ifNode.data.onnxData.regions.length).toBe(2);
            for (const region of ifNode.data.onnxData.regions) {
                const regionIds = new Set(region.elements.nodes.map((n) => n.data.id));
                for (const e of region.elements.edges) {
                    expect(regionIds.has(e.data.source)).toBe(true);
                    expect(regionIds.has(e.data.target)).toBe(true);
                }
            }
        }
    });

    it("rejects malformed Cytoscape graphs with clear error messages", () => {
        // Missing node ID
        expect(() =>
            createGraphFromCytoscape({
                elements: {
                    nodes: [{ data: { id: "" } }],
                    edges: [],
                },
            }),
        ).toThrow(/missing a required string 'id'/);

        // Empty opType
        expect(() =>
            createGraphFromCytoscape({
                elements: {
                    nodes: [
                        {
                            data: {
                                id: "bad_op",
                                onnxData: {
                                    kind: "OperationNode",
                                    id: "bad_op",
                                    opType: "",
                                    attributes: {},
                                    inputs: [],
                                    regions: [],
                                },
                            },
                        },
                    ],
                    edges: [],
                },
            }),
        ).toThrow(/missing required 'opType'/);

        // Missing input node reference
        expect(() =>
            createGraphFromCytoscape({
                elements: {
                    nodes: [
                        {
                            data: {
                                id: "relu1",
                                onnxData: {
                                    kind: "OperationNode",
                                    id: "relu1",
                                    opType: "Relu",
                                    attributes: {},
                                    inputs: ["does_not_exist"],
                                    regions: [],
                                },
                            },
                        },
                    ],
                    edges: [],
                },
            }),
        ).toThrow(/references missing or non-value input 'does_not_exist'/);
    });

    it("serializes blank graphs and summarizes zero loops cleanly", () => {
        const empty = OnnxGraph.create();
        const json = generateUnifiedExplorerJson(empty);
        expect(json.elements.nodes).toEqual([]);
        expect(json.elements.edges).toEqual([]);

        const summary = collectLoopGranularitySummary(empty);
        expect(summary).toEqual({
            tile: 0,
            vector: 0,
            scalar: 0,
            aguPointers: 0,
            nhwcOps: 0,
            nhwcTensors: 0,
            tileKernels: 0,
        });
    });

    it("returns structured per-node diagnostics from validateCytoscapeGraph()", () => {
        const badGraph: UnifiedExplorerJson = {
            elements: {
                nodes: [
                    {
                        data: {
                            id: "dup",
                            onnxData: {
                                kind: "TensorNode",
                                id: "dup",
                                tensorType: "input",
                                literalType: DataType.FLOAT,
                                shape: [4],
                                metadata: {},
                            },
                        },
                    },
                    {
                        data: {
                            id: "dup",
                            onnxData: {
                                kind: "TensorNode",
                                id: "dup",
                                tensorType: "input",
                                literalType: DataType.FLOAT,
                                shape: [4],
                                metadata: {},
                            },
                        },
                    },
                    {
                        data: {
                            id: "bad_op",
                            onnxData: {
                                kind: "OperationNode",
                                id: "bad_op",
                                opType: "Relu",
                                attributes: {},
                                inputs: ["missing_tensor"],
                                regions: [],
                                metadata: {},
                            },
                        },
                    },
                ],
                edges: [
                    {
                        data: {
                            id: "dangling_e",
                            source: "bad_op",
                            target: "ghost_node",
                            isCrossGraph: false,
                        },
                    },
                ],
            },
        };

        const report = validateCytoscapeGraph(badGraph);
        expect(report.valid).toBe(false);
        expect(report.issues.some((i) => i.nodeId === "dup" && i.severity === "error")).toBe(true);
        expect(report.issues.some((i) => i.nodeId === "bad_op" && i.severity === "error")).toBe(
            true,
        );
        expect(report.issues.some((i) => i.severity === "warning")).toBe(true);
    });

    it("auto-promotes dangling sink intermediate tensors to graph outputs when no explicit output exists", () => {
        const cyJson: UnifiedExplorerJson = {
            elements: {
                nodes: [
                    {
                        data: {
                            id: "x_in",
                            onnxData: {
                                kind: "TensorNode",
                                id: "x_in",
                                tensorType: "input",
                                literalType: DataType.FLOAT,
                                shape: [1, 4],
                                metadata: {},
                            },
                        },
                    },
                    {
                        data: {
                            id: "relu_1",
                            onnxData: {
                                kind: "OperationNode",
                                id: "relu_1",
                                opType: "Relu",
                                attributes: {},
                                inputs: ["x_in"],
                                regions: [],
                                metadata: {},
                            },
                        },
                    },
                    {
                        data: {
                            id: "output_relu_1_Y",
                            onnxData: {
                                kind: "TensorNode",
                                id: "output_relu_1_Y",
                                tensorType: "intermediate",
                                literalType: DataType.UNDEFINED,
                                shape: [],
                                metadata: {},
                            },
                        },
                    },
                ],
                edges: [
                    {
                        data: {
                            id: "e1",
                            source: "x_in",
                            target: "relu_1",
                            isCrossGraph: false,
                        },
                    },
                    {
                        data: {
                            id: "e2",
                            source: "relu_1",
                            target: "output_relu_1_Y",
                            isCrossGraph: false,
                        },
                    },
                ],
            },
        };

        const graph = createGraphFromCytoscape(cyJson);
        const reserialized = generateUnifiedExplorerJson(graph);
        const outNode = reserialized.elements.nodes.find((n) => n.data.id === "output_relu_1_Y");
        expect(outNode?.data.onnxData?.kind).toBe("TensorNode");
        if (outNode?.data.onnxData?.kind === "TensorNode") {
            expect(outNode.data.onnxData.tensorType).toBe("output");
            expect(outNode.data.onnxData.literalType).toBe(DataType.FLOAT);
            expect(outNode.data.onnxData.shape).toEqual([1, 4]);
        }
    });
});
