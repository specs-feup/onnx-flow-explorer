import {
    OperationNode,
    TensorNode,
    asOnnxNode,
    getLoopSemanticMeta,
    isOnnxNode,
    type EdgeSnapshot,
    type LoopSemanticMeta,
    type NodeSnapshot,
    type OnnxGraph,
} from "@specs-feup/onnx-flow";

export type UnifiedNodeData =
    | Exclude<NodeSnapshot, { kind: "OperationNode" }>
    | {
          readonly kind: "OperationNode";
          readonly id: string;
          readonly opType: string;
          readonly attributes: Record<string, unknown>;
          readonly inputs: string[];
          readonly regions: UnifiedExplorerJson[];
          readonly metadata?: Record<string, unknown>;
          readonly loopSemanticMeta?: LoopSemanticMeta;
      };

export interface UnifiedNode {
    data: {
        id: string;
        onnxData?: UnifiedNodeData;
        [key: string]: unknown;
    };
    position?: { x: number; y: number };
    classes?: string;
}

export interface UnifiedEdge {
    data: {
        id: string;
        source: string;
        target: string;
        isCrossGraph: boolean;
        innerTarget?: string;
        onnxData?: EdgeSnapshot;
        [key: string]: unknown;
    };
    classes?: string;
}

export interface UnifiedExplorerJson {
    elements: {
        nodes: UnifiedNode[];
        edges: UnifiedEdge[];
    };
    [key: string]: unknown;
}

export interface LoopGranularitySummary {
    readonly tile: number;
    readonly vector: number;
    readonly scalar: number;
    readonly aguPointers: number;
    readonly nhwcOps: number;
    readonly nhwcTensors: number;
    readonly tileKernels: number;
}

interface RawCytoscapeExport {
    elements?: {
        nodes?: UnifiedNode[];
        edges?: UnifiedEdge[];
    };
    [key: string]: unknown;
}

/**
 * Walks an `OnnxGraph` (and all nested control-flow regions) to summarize
 * `LoopSemanticMeta` granularities, AGU pointers, NHWC layout tags, and matrix micro-kernels.
 */
export function collectLoopGranularitySummary(graph: OnnxGraph.Class): LoopGranularitySummary {
    let tile = 0;
    let vector = 0;
    let scalar = 0;
    let aguPointers = 0;
    let nhwcOps = 0;
    let nhwcTensors = 0;
    let tileKernels = 0;

    const visit = (g: OnnxGraph.Class): void => {
        for (const t of g.getTensorNodes().toArray()) {
            if (t.getMetadata("layout") === "NHWC") nhwcTensors++;
        }
        for (const op of g.getOperationNodes().toArray()) {
            if (op.type === "Loop") {
                const meta = getLoopSemanticMeta(op);
                if (meta !== undefined) {
                    if (meta.granularity === "tile") tile++;
                    else if (meta.granularity === "vector") vector++;
                    else scalar++;
                    aguPointers += meta.aguPointers.length;
                }
            }
            if (op.getMetadata("dataLayout") === "NHWC") nhwcOps++;
            if (op.type === "MatMul" && op.getMetadata("tiledMatrixKernel") === true) tileKernels++;
            for (const r of op.regions) visit(r);
        }
    };
    visit(graph);
    return { tile, vector, scalar, aguPointers, nhwcOps, nhwcTensors, tileKernels };
}

/**
 * Serializes an `OnnxGraph` into a Cytoscape-compatible unified JSON payload containing
 * full ONNX snapshots, recursive region subgraphs, `LoopSemanticMeta`, and cross-graph capture edges.
 */
export function generateUnifiedExplorerJson(
    graph: OnnxGraph.Class,
    includeCrossGraphEdges: boolean = true,
    parentScopeNodeIds: ReadonlySet<string> = new Set(),
    parentOperationId?: string,
    parentJson?: UnifiedExplorerJson,
): UnifiedExplorerJson {
    const rawCy = graph.toCy().json() as unknown as RawCytoscapeExport;

    if (rawCy.elements === undefined) {
        rawCy.elements = { nodes: [], edges: [] };
    } else {
        if (rawCy.elements.nodes === undefined) {
            rawCy.elements.nodes = [];
        }
        if (rawCy.elements.edges === undefined) {
            rawCy.elements.edges = [];
        }
    }

    const cyJson = rawCy as UnifiedExplorerJson;

    const currentScopeNodeIds = new Set(parentScopeNodeIds);
    graph.getNodes().forEach((n) => currentScopeNodeIds.add(n.id));

    for (const cyNode of cyJson.elements.nodes) {
        const actualNode = graph.getNodeById(cyNode.data.id);
        if (actualNode !== undefined && isOnnxNode(actualNode)) {
            const typed = asOnnxNode(actualNode);
            const snap = typed.toSnapshot();
            if (snap.kind === "OperationNode") {
                const opTyped = actualNode.is(OperationNode)
                    ? actualNode.as(OperationNode)
                    : undefined;
                const loopMeta =
                    opTyped !== undefined && opTyped.type === "Loop"
                        ? getLoopSemanticMeta(opTyped)
                        : undefined;
                cyNode.data.onnxData = {
                    ...snap,
                    ...(loopMeta !== undefined ? { loopSemanticMeta: loopMeta } : {}),
                    regions: snap.regions.map((regionGraph) =>
                        generateUnifiedExplorerJson(
                            regionGraph,
                            includeCrossGraphEdges,
                            currentScopeNodeIds,
                            cyNode.data.id,
                            cyJson,
                        ),
                    ),
                };
            } else {
                cyNode.data.onnxData = snap;
            }
        }

        for (const key of Object.keys(cyNode.data)) {
            if (key.startsWith("__specs-onnx__")) {
                delete cyNode.data[key];
            }
        }
    }

    for (const cyEdge of cyJson.elements.edges) {
        if (cyEdge.data.isCrossGraph === true) continue;
        cyEdge.data.isCrossGraph = false;
        const actualEdge = graph.getOnnxEdgeById(cyEdge.data.id);
        if (actualEdge !== undefined) {
            cyEdge.data.onnxData = actualEdge.toSnapshot();
        }

        for (const key of Object.keys(cyEdge.data)) {
            if (key.startsWith("__specs-onnx__")) {
                delete cyEdge.data[key];
            }
        }
    }

    if (includeCrossGraphEdges && parentOperationId !== undefined && parentJson !== undefined) {
        graph.getOperationNodes().forEach((opNode) => {
            const inputs = opNode.getInputs() ?? [];
            for (const input of inputs) {
                const isFormalLocalInput =
                    input.is(TensorNode) && input.as(TensorNode).type === "input";

                if (
                    parentScopeNodeIds.has(input.id) &&
                    input.incomers.length === 0 &&
                    !isFormalLocalInput
                ) {
                    const edgeId = `cross_edge_${input.id}_to_${parentOperationId}_${opNode.id}`;
                    const alreadyExists = parentJson.elements.edges.some(
                        (e) => e.data.id === edgeId,
                    );
                    if (!alreadyExists) {
                        parentJson.elements.edges.push({
                            data: {
                                id: edgeId,
                                source: input.id,
                                target: parentOperationId,
                                isCrossGraph: true,
                                innerTarget: opNode.id,
                            },
                            classes: "cross-graph-capture",
                        });
                    }
                }
            }
        });
    }

    return cyJson;
}
