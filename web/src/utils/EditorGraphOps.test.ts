import { describe, expect, it } from "vitest";
import type { CytoscapeData } from "@/types/Cytoscape.ts";
import { DataType, type OpSchema } from "@/types/Onnx.ts";
import { regionsToCompoundNodes } from "@/api/api.ts";
import {
    computeNextNodePosition,
    deleteEdgeFromGraph,
    deleteNodeCascading,
    getDescendantNodeIds,
    mergePreservedPositions,
    needsAutoLayout,
    upsertNodeInGraph,
} from "./EditorGraphOps.ts";

const MOCK_SCHEMAS: OpSchema[] = [
    {
        opType: "Relu",
        sinceVersion: 14,
        inputs: [{ name: "X", typeConstraint: "T" }],
        outputs: [{ name: "Y", typeConstraint: "T" }],
        attributes: {},
    },
];

function makeEmptyGraph(): CytoscapeData {
    return { elements: { nodes: [], edges: [] } };
}

describe("EditorGraphOps & Frontend Graph Helpers", () => {
    it("creates Tensor and Operation nodes with non-overlapping positions and auto-generated output tensors", () => {
        let g = makeEmptyGraph();

        // 1. Add input TensorNode without explicit position
        g = upsertNodeInGraph(
            g,
            {
                label: "x_in",
                onnxData: {
                    id: "x_in",
                    kind: "TensorNode",
                    tensorType: "input",
                    literalType: DataType.FLOAT,
                    shape: [4],
                    metadata: {},
                },
            },
            null,
            null,
            MOCK_SCHEMAS,
        );
        expect(g.elements.nodes.length).toBe(1);
        expect((g.elements.nodes[0] as any).position).toEqual({ x: 120, y: 120 });

        // 2. Add Relu OperationNode consuming x_in
        g = upsertNodeInGraph(
            g,
            {
                label: "relu_1",
                onnxData: {
                    id: "relu_1",
                    kind: "OperationNode",
                    opType: "Relu",
                    inputs: ["x_in"],
                    attributes: {},
                    regions: [],
                    metadata: {},
                },
                schemaOutputs: [{ name: "Y" }],
            },
            null,
            null,
            MOCK_SCHEMAS,
        );

        // Expect x_in + relu_1 + auto-generated output tensor = 3 nodes, 2 edges
        expect(g.elements.nodes.length).toBe(3);
        expect(g.elements.edges.length).toBe(2);
        expect(needsAutoLayout(g)).toBe(false);
    });

    it("renames an edited node and updates downstream OperationNode inputs and edge endpoints", () => {
        let g = makeEmptyGraph();
        g = upsertNodeInGraph(
            g,
            {
                label: "x_old",
                onnxData: {
                    id: "x_old",
                    kind: "TensorNode",
                    tensorType: "input",
                    literalType: DataType.FLOAT,
                    shape: [4],
                    metadata: {},
                },
            },
            { x: 100, y: 100 },
            null,
            MOCK_SCHEMAS,
        );
        g = upsertNodeInGraph(
            g,
            {
                label: "relu_1",
                onnxData: {
                    id: "relu_1",
                    kind: "OperationNode",
                    opType: "Relu",
                    inputs: ["x_old"],
                    attributes: {},
                    regions: [],
                    metadata: {},
                },
                schemaOutputs: [{ name: "Y" }],
            },
            { x: 280, y: 100 },
            null,
            MOCK_SCHEMAS,
        );

        // Edit x_old -> x_new
        const edited = upsertNodeInGraph(
            g,
            {
                label: "x_new",
                onnxData: {
                    id: "x_new",
                    kind: "TensorNode",
                    tensorType: "input",
                    literalType: DataType.FLOAT,
                    shape: [8],
                    metadata: {},
                },
            },
            null,
            { id: "x_old", position: { x: 100, y: 100 } },
            MOCK_SCHEMAS,
        );

        const reluNode = edited.elements.nodes.find((n: any) => n.data.id === "relu_1") as any;
        expect(reluNode.data.onnxData.inputs).toEqual(["x_new"]);
        const inEdge = edited.elements.edges.find((e: any) => e.data.target === "relu_1") as any;
        expect(inEdge.data.source).toBe("x_new");
    });

    it("deletes edges cleanly (syncing OperationNode inputs) and cascades compound node deletes", () => {
        const g: CytoscapeData = {
            elements: {
                nodes: [
                    { data: { id: "x", onnxData: { kind: "TensorNode", id: "x" } } },
                    {
                        data: {
                            id: "loop1",
                            onnxData: { kind: "OperationNode", id: "loop1", opType: "Loop", inputs: ["x"] },
                        },
                    },
                    { data: { id: "inner1", parent: "loop1", onnxData: { kind: "OperationNode", id: "inner1" } } },
                    { data: { id: "nested1", parent: "inner1", onnxData: { kind: "TensorNode", id: "nested1" } } },
                ],
                edges: [
                    { data: { id: "e1", source: "x", target: "loop1" } },
                    { data: { id: "e2", source: "inner1", target: "nested1" } },
                ],
            },
        };

        // Deleting e1 removes x from loop1.inputs
        const afterEdgeDel = deleteEdgeFromGraph(g, "e1");
        expect(afterEdgeDel.elements.edges.length).toBe(1);
        const loopNode = afterEdgeDel.elements.nodes.find((n: any) => n.data.id === "loop1") as any;
        expect(loopNode.data.onnxData.inputs).toEqual([]);

        // Cascading delete of loop1 removes loop1, inner1, nested1 and all incident edges
        expect(getDescendantNodeIds(new Set(["loop1"]), g.elements.nodes)).toEqual(
            new Set(["loop1", "inner1", "nested1"]),
        );
        const { graph: afterNodeDel, deletedIds } = deleteNodeCascading(g, "loop1");
        expect(deletedIds.size).toBe(3);
        expect(afterNodeDel.elements.nodes.map((n: any) => n.data.id)).toEqual(["x"]);
        expect(afterNodeDel.elements.edges).toEqual([]);
    });

    it("preserves live canvas positions across compile and detects coincident (0,0) pileups", () => {
        const freshlyCompiledFromBackend: CytoscapeData = {
            elements: {
                nodes: [
                    { data: { id: "a" }, position: { x: 0, y: 0 } },
                    { data: { id: "b" }, position: { x: 0, y: 0 } },
                    { data: { id: "c" }, position: { x: 0, y: 0 } },
                ],
                edges: [],
            },
        };

        expect(needsAutoLayout(freshlyCompiledFromBackend)).toBe(true);

        const merged = mergePreservedPositions(freshlyCompiledFromBackend, {
            a: { x: 100, y: 120 },
            b: { x: 300, y: 120 },
            c: { x: 500, y: 120 },
        });
        expect(needsAutoLayout(merged)).toBe(false);
        expect((merged.elements.nodes[1] as any).position).toEqual({ x: 300, y: 120 });

        expect(computeNextNodePosition(merged.elements.nodes, null)).toEqual({ x: 680, y: 120 });
    });

    it("regionsToCompoundNodes deep-clones edges so top-level Cytoscape mutations never corrupt nested regions", () => {
        const raw = {
            elements: {
                nodes: [
                    {
                        data: {
                            id: "loop1",
                            onnxData: {
                                kind: "OperationNode",
                                id: "loop1",
                                opType: "Loop",
                                regions: [
                                    {
                                        elements: {
                                            nodes: [{ data: { id: "n1" } }, { data: { id: "n2" } }],
                                            edges: [{ data: { id: "e_inner", source: "n1", target: "n2" } }],
                                        },
                                    },
                                ],
                            },
                        },
                    },
                ],
                edges: [],
            },
        };

        const flattened = regionsToCompoundNodes(raw);
        // Simulate cytoscape-expand-collapse mutating the flattened edge target in-place
        (flattened.elements.edges[0] as any).data.target = "loop1";

        const loopNode = flattened.elements.nodes.find((n: any) => n.data.id === "loop1") as any;
        expect(loopNode.data.onnxData.regions[0].elements.edges[0].data.target).toBe("n2");
    });
});
