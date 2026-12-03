import {
    ConstantNode,
    DataType,
    OnnxEdge,
    OnnxGraph,
    OperationNode,
    RegionArgumentNode,
    TensorNode,
    inferShapes,
    initializeSchemaRegistry,
    tryAsValueNode,
    validateGraph,
    type AttributeMap,
    type KnownShape,
    type TensorProto,
    type ValueNode,
} from "@specs-feup/onnx-flow";
import type { UnifiedEdge, UnifiedExplorerJson, UnifiedNode } from "./ExplorerSerializer.js";

function isRecord(v: unknown): v is Record<string, unknown> {
    return typeof v === "object" && v !== null;
}

function buildGraphFromScope(
    nodes: readonly UnifiedNode[],
    edges: readonly UnifiedEdge[],
    parentScopeIds: ReadonlySet<string>,
): OnnxGraph.Class {
    const graph = OnnxGraph.create();
    const localNodeIds = new Set(nodes.map((n) => n.data.id));
    const scopeIds = new Set<string>([...parentScopeIds, ...localNodeIds]);

    // Filter out compound child nodes that belong to a parent OperationNode in the same array
    // (those are reconstructed recursively from `onnxData.regions` or child grouping).
    const topLevelNodes = nodes.filter((n) => {
        const parentId = typeof n.data["parent"] === "string" ? n.data["parent"] : undefined;
        return parentId === undefined || !localNodeIds.has(parentId);
    });

    const childrenByParent = new Map<string, UnifiedNode[]>();
    for (const n of nodes) {
        const parentId = typeof n.data["parent"] === "string" ? n.data["parent"] : undefined;
        if (parentId !== undefined && localNodeIds.has(parentId)) {
            const arr = childrenByParent.get(parentId) ?? [];
            arr.push(n);
            childrenByParent.set(parentId, arr);
        }
    }

    // On the root graph, if the user created operations without explicitly marking any TensorNode
    // as `tensorType: "output"`, automatically promote dangling sink intermediate tensors (tensors
    // produced by an OperationNode with no outgoing consumers) to graph outputs so ORT execution
    // and binary ONNX export succeed immediately on freshly authored graphs.
    const autoPromotedOutputs = new Set<string>();
    if (parentScopeIds.size === 0) {
        const hasExplicitOutput = topLevelNodes.some(
            (n) =>
                n.data.onnxData?.kind === "TensorNode" && n.data.onnxData.tensorType === "output",
        );
        if (!hasExplicitOutput) {
            const opIds = new Set<string>();
            const consumedIds = new Set<string>();
            for (const n of topLevelNodes) {
                if (n.data.onnxData?.kind === "OperationNode") {
                    opIds.add(n.data.id);
                    for (const inp of n.data.onnxData.inputs) {
                        if (inp.length > 0) consumedIds.add(inp);
                    }
                }
            }
            const producedByOpIds = new Set<string>();
            for (const e of edges) {
                if (e.data.isCrossGraph) continue;
                consumedIds.add(e.data.source);
                if (opIds.has(e.data.source)) {
                    producedByOpIds.add(e.data.target);
                }
            }
            for (const n of topLevelNodes) {
                if (
                    n.data.onnxData?.kind === "TensorNode" &&
                    n.data.onnxData.tensorType === "intermediate" &&
                    producedByOpIds.has(n.data.id) &&
                    !consumedIds.has(n.data.id)
                ) {
                    autoPromotedOutputs.add(n.data.id);
                }
            }
        }
    }

    // Pass 1: Create all local nodes (TensorNode, ConstantNode, RegionArgumentNode, OperationNode)
    for (const node of topLevelNodes) {
        const id = node.data.id;
        if (typeof id !== "string" || id.length === 0) {
            throw new Error("Graph element is missing a required string 'id'.");
        }
        const onnxData = node.data.onnxData;
        if (onnxData === undefined) continue;

        if (onnxData.kind === "TensorNode") {
            const effectiveTensorType = autoPromotedOutputs.has(id)
                ? "output"
                : onnxData.tensorType;
            graph
                .addNode(id)
                .init(
                    new TensorNode.Builder(
                        onnxData.literalType,
                        onnxData.shape as KnownShape,
                        effectiveTensorType,
                        undefined,
                        (onnxData.metadata ?? {}) as AttributeMap,
                    ),
                )
                .as(TensorNode);
        } else if (onnxData.kind === "ConstantNode") {
            const proto: TensorProto = isRecord(onnxData.proto)
                ? (onnxData.proto as unknown as TensorProto)
                : { dataType: DataType.FLOAT, dims: [] };
            graph
                .addNode(id)
                .init(
                    new ConstantNode.Builder(
                        proto,
                        onnxData.isInput,
                        (onnxData.metadata ?? {}) as AttributeMap,
                    ),
                )
                .as(ConstantNode);
        } else if (onnxData.kind === "RegionArgumentNode") {
            graph
                .addNode(id)
                .init(
                    new RegionArgumentNode.Builder(
                        onnxData.index,
                        onnxData.originalName,
                        onnxData.literalType,
                        onnxData.shape as KnownShape,
                    ),
                )
                .as(RegionArgumentNode);
        } else {
            if (onnxData.opType.length === 0) {
                throw new Error(`OperationNode '${id}' is missing required 'opType'.`);
            }
            const regionGraphs: OnnxGraph.Class[] = [];
            if (Array.isArray(onnxData.regions) && onnxData.regions.length > 0) {
                for (const regionJson of onnxData.regions) {
                    regionGraphs.push(
                        buildGraphFromScope(
                            regionJson.elements.nodes,
                            regionJson.elements.edges,
                            scopeIds,
                        ),
                    );
                }
            } else if (childrenByParent.has(id)) {
                // Fallback when editor placed child nodes with `data.parent = opId`
                const childNodes = childrenByParent.get(id)!;
                const childIdSet = new Set(childNodes.map((c) => c.data.id));
                const regionGroups = new Map<number, UnifiedNode[]>();
                for (const c of childNodes) {
                    const rIdx =
                        typeof c.data["regionIndex"] === "number" ? c.data["regionIndex"] : 0;
                    const list = regionGroups.get(rIdx) ?? [];
                    list.push({
                        ...c,
                        data: { ...c.data, parent: undefined },
                    });
                    regionGroups.set(rIdx, list);
                }
                const sortedIndices = Array.from(regionGroups.keys()).sort((a, b) => a - b);
                for (const rIdx of sortedIndices) {
                    const rNodes = regionGroups.get(rIdx)!;
                    const rNodeIds = new Set(rNodes.map((rn) => rn.data.id));
                    const rEdges = edges.filter(
                        (e) =>
                            !e.data.isCrossGraph &&
                            rNodeIds.has(e.data.source) &&
                            rNodeIds.has(e.data.target) &&
                            childIdSet.has(e.data.source),
                    );
                    regionGraphs.push(buildGraphFromScope(rNodes, rEdges, scopeIds));
                }
            }

            graph
                .addNode(id)
                .init(
                    new OperationNode.Builder(
                        onnxData.opType,
                        [],
                        onnxData.attributes as AttributeMap,
                        regionGraphs,
                        (onnxData.metadata ?? {}) as AttributeMap,
                    ),
                )
                .as(OperationNode);
        }
    }

    // Pass 2: Wire OperationNode ordered inputs (auto-synthesizing RegionArgumentNode for captured outer IDs)
    let nextRegArgIdx = graph.nodes.filterIs(RegionArgumentNode).length;
    for (const node of topLevelNodes) {
        const onnxData = node.data.onnxData;
        if (onnxData?.kind !== "OperationNode") continue;
        const rawOp = graph.getNodeById(node.data.id);
        if (rawOp === undefined || !rawOp.is(OperationNode)) continue;
        const opNode = rawOp.as(OperationNode);

        const resolvedInputs: ValueNode[] = [];
        for (const inputId of onnxData.inputs) {
            if (inputId === "") continue;
            let local = graph.getNodeById(inputId);
            if (local === undefined && parentScopeIds.has(inputId)) {
                local = graph
                    .addNode(inputId)
                    .init(
                        new RegionArgumentNode.Builder(
                            nextRegArgIdx++,
                            inputId,
                            DataType.UNDEFINED,
                            [],
                        ),
                    )
                    .as(RegionArgumentNode);
            }
            const valNode = tryAsValueNode(local);
            if (valNode === undefined) {
                throw new Error(
                    `Compilation Error: OperationNode '${node.data.id}' references missing or non-value input '${inputId}'.`,
                );
            }
            resolvedInputs.push(valNode);
        }
        opNode.setInputs(resolvedInputs);
    }

    // Pass 3: Wire directed OnnxEdges (skipping synthetic cross-graph visualization edges)
    const connectedPairs = new Set<string>();
    for (const edge of edges) {
        if (edge.data.isCrossGraph) continue;
        const src = graph.getNodeById(edge.data.source);
        const dst = graph.getNodeById(edge.data.target);
        if (src === undefined || dst === undefined) continue;

        const pairKey = `${src.id}->${dst.id}`;
        if (connectedPairs.has(pairKey)) continue;
        connectedPairs.add(pairKey);

        const eSnap = edge.data.onnxData;
        const dt = eSnap !== undefined ? eSnap.literalType : DataType.UNDEFINED;
        const sh = eSnap !== undefined ? (eSnap.shape as KnownShape) : [];
        graph.addEdge(src, dst).init(new OnnxEdge.Builder(dt, sh)).as(OnnxEdge);
    }

    // Ensure every OperationNode input also has a backing edge
    for (const op of graph.getOperationNodes().toArray()) {
        for (const inp of op.getInputs() ?? []) {
            const pairKey = `${inp.id}->${op.id}`;
            if (!connectedPairs.has(pairKey) && graph.hasNode(inp.id)) {
                connectedPairs.add(pairKey);
                graph
                    .addEdge(inp, op)
                    .init(new OnnxEdge.Builder(inp.literalType, inp.shape as KnownShape))
                    .as(OnnxEdge);
            }
        }
    }

    return graph;
}

export interface ValidationIssue {
    readonly severity: "error" | "warning";
    readonly nodeId?: string;
    readonly message: string;
}

export interface ValidationReport {
    readonly valid: boolean;
    readonly issues: readonly ValidationIssue[];
}

/**
 * Runs non-throwing pre-flight and compiler validation over an edited Unified Cytoscape JSON
 * graph, returning structured per-node issues for Editor Mode highlighting.
 */
export function validateCytoscapeGraph(cyJson: UnifiedExplorerJson): ValidationReport {
    const issues: ValidationIssue[] = [];
    const nodes = cyJson.elements.nodes;
    const edges = cyJson.elements.edges;

    const seenIds = new Set<string>();
    const valueNodeIds = new Set<string>();
    const allNodeIds = new Set<string>();

    const collectScope = (scopeNodes: readonly UnifiedNode[]): void => {
        for (const n of scopeNodes) {
            const id = n.data.id;
            if (typeof id !== "string" || id.length === 0) {
                issues.push({
                    severity: "error",
                    message: "A graph node is missing a required non-empty 'id'.",
                });
                continue;
            }
            if (seenIds.has(id)) {
                issues.push({
                    severity: "error",
                    nodeId: id,
                    message: `Duplicate node ID '${id}'.`,
                });
            }
            seenIds.add(id);
            allNodeIds.add(id);

            const onnx = n.data.onnxData;
            if (onnx === undefined) continue;
            if (onnx.kind === "OperationNode") {
                if (onnx.opType.length === 0) {
                    issues.push({
                        severity: "error",
                        nodeId: id,
                        message: `OperationNode '${id}' is missing required 'opType'.`,
                    });
                }
                for (const reg of onnx.regions) {
                    collectScope(reg.elements.nodes);
                }
            } else {
                valueNodeIds.add(id);
            }
        }
    };
    collectScope(nodes);

    // Check operation input references
    for (const n of nodes) {
        const onnx = n.data.onnxData;
        if (onnx?.kind !== "OperationNode") continue;
        for (const inp of onnx.inputs) {
            if (inp === "") continue;
            if (!valueNodeIds.has(inp)) {
                issues.push({
                    severity: "error",
                    nodeId: n.data.id,
                    message: `OperationNode '${n.data.id}' (${onnx.opType}) references missing or non-value input '${inp}'.`,
                });
            }
        }
    }

    // Check dangling non-cross-graph edges
    for (const e of edges) {
        if (e.data.isCrossGraph) continue;
        if (!allNodeIds.has(e.data.source) || !allNodeIds.has(e.data.target)) {
            issues.push({
                severity: "warning",
                ...(allNodeIds.has(e.data.source)
                    ? { nodeId: e.data.source }
                    : allNodeIds.has(e.data.target)
                      ? { nodeId: e.data.target }
                      : {}),
                message: `Edge '${e.data.id}' references missing endpoint (${e.data.source} -> ${e.data.target}).`,
            });
        }
    }

    if (issues.some((i) => i.severity === "error")) {
        return { valid: false, issues };
    }

    // Full IR build + shape inference + graph validation
    try {
        createGraphFromCytoscape(cyJson);
    } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        // Best-effort match of a node ID mentioned inside single quotes in the error message
        let matchedNodeId: string | undefined;
        const quoteMatches = message.match(/'([^']+)'/g);
        if (quoteMatches !== null) {
            for (const q of quoteMatches) {
                const candidate = q.slice(1, -1);
                if (allNodeIds.has(candidate)) {
                    matchedNodeId = candidate;
                    break;
                }
            }
        }
        issues.push({
            severity: "error",
            ...(matchedNodeId !== undefined ? { nodeId: matchedNodeId } : {}),
            message,
        });
    }

    return {
        valid: !issues.some((i) => i.severity === "error"),
        issues,
    };
}

/**
 * Reconstructs a validated `OnnxGraph` from an edited Unified Cytoscape JSON payload,
 * including `RegionArgumentNode` captures and nested `Loop`/`If`/`Scan` subgraphs,
 * then runs shape inference and structural validation.
 */
export function createGraphFromCytoscape(cyJson: UnifiedExplorerJson): OnnxGraph.Class {
    initializeSchemaRegistry();
    const nodes = cyJson.elements.nodes;
    const edges = cyJson.elements.edges;
    const graph = buildGraphFromScope(nodes, edges, new Set());
    inferShapes(graph);
    validateGraph(graph, { checkDanglingEdges: true, checkScope: true });
    return graph;
}
