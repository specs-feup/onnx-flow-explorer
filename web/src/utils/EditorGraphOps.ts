/**
 * @file EditorGraphOps.ts
 * @description Pure, unit-testable graph mutation and layout-preservation helpers for
 * ONNX-Flow Explorer's interactive Editor Mode.
 */

import type { CytoscapeData } from "@/types/Cytoscape.ts";
import { AttributeType, type OpSchema } from "@/types/Onnx.ts";

export interface NodePosition {
    x: number;
    y: number;
}

export interface EditorNodePayload {
    onnxData: Record<string, any>;
    label?: string;
    schemaOutputs?: Array<{ name?: string }>;
}

let idCounter = 1;
function nextTempId(prefix: string): string {
    idCounter += 1;
    return `${prefix}_${Date.now().toString(36)}_${idCounter.toString(36)}`;
}

/**
 * Recursively discovers all descendant node IDs belonging to any compound parent in `parentIds`.
 */
export function getDescendantNodeIds(
    parentIds: ReadonlySet<string>,
    allNodes: readonly Record<string, any>[],
): Set<string> {
    const toDelete = new Set<string>(parentIds);
    let added = true;
    while (added) {
        added = false;
        for (const n of allNodes) {
            const parent = n?.data?.parent;
            const id = n?.data?.id;
            if (typeof parent === "string" && toDelete.has(parent) && id && !toDelete.has(id)) {
                toDelete.add(id);
                added = true;
            }
        }
    }
    return toDelete;
}

/**
 * Returns a new graph with `nodeId`, all its compound descendants, and all incident edges removed.
 */
export function deleteNodeCascading(
    graph: CytoscapeData,
    nodeId: string,
): { graph: CytoscapeData; deletedIds: Set<string> } {
    const deletedIds = getDescendantNodeIds(new Set([nodeId]), graph.elements.nodes);
    const updatedNodes = graph.elements.nodes.filter(
        (node: any) => !deletedIds.has(node?.data?.id),
    );
    const updatedEdges = graph.elements.edges.filter(
        (edge: any) =>
            !deletedIds.has(edge?.data?.source) && !deletedIds.has(edge?.data?.target),
    );
    return {
        graph: {
            ...graph,
            elements: { nodes: updatedNodes, edges: updatedEdges },
        },
        deletedIds,
    };
}

/**
 * Returns a new graph with `edgeId` removed and its source removed from the target OperationNode's `inputs`.
 */
export function deleteEdgeFromGraph(graph: CytoscapeData, edgeId: string): CytoscapeData {
    const deletedEdge = graph.elements.edges.find((e: any) => e?.data?.id === edgeId) as any;
    const updatedEdges = graph.elements.edges.filter((e: any) => e?.data?.id !== edgeId);

    let updatedNodes = graph.elements.nodes;
    if (deletedEdge?.data?.target && deletedEdge?.data?.source) {
        const targetId = deletedEdge.data.target;
        const sourceId = deletedEdge.data.source;
        updatedNodes = updatedNodes.map((node: any) => {
            if (node?.data?.id === targetId && node?.data?.onnxData?.kind === "OperationNode") {
                const inputs: string[] = node.data.onnxData.inputs || [];
                return {
                    ...node,
                    data: {
                        ...node.data,
                        onnxData: {
                            ...node.data.onnxData,
                            inputs: inputs.filter((inp) => inp !== sourceId),
                        },
                    },
                };
            }
            return node;
        });
    }

    return {
        ...graph,
        elements: { nodes: updatedNodes, edges: updatedEdges },
    };
}

function buildRegionsAndParentMap(
    opType: string,
    attributes: Record<string, any> | undefined,
    targetParentId: string,
    existingNodes: readonly Record<string, any>[],
    existingEdges: readonly Record<string, any>[],
    opSchemas: readonly OpSchema[],
): { regions: any[]; selectedNodesMap: Map<string, number> } {
    const regions: any[] = [];
    const selectedNodesMap = new Map<string, number>();

    if (!attributes) return { regions, selectedNodesMap };

    const opDef = opSchemas.find((op) => op.opType === opType);
    let regionIdx = 0;

    const processGraphAttr = (val: any) => {
        const nodeIds: string[] = Array.isArray(val)
            ? val.map((v: any) =>
                  typeof v === "string" ? v : v?.value || v?.id || v?.data?.id || String(v),
              )
            : typeof val === "string" && val.length > 0
              ? val.split(",").map((s: string) => s.trim()).filter(Boolean)
              : val && typeof val === "object" && Array.isArray(val.elements?.nodes)
                ? val.elements.nodes.map((n: any) => n.data?.id || n.id).filter(Boolean)
                : [];

        const selectedIdSet = new Set(nodeIds);
        nodeIds.forEach((id) => selectedNodesMap.set(id, regionIdx));

        const regionNodes =
            selectedIdSet.size > 0
                ? nodeIds
                      .map((id) => existingNodes.find((n: any) => (n.data?.id || n.id) === id))
                      .filter(Boolean)
                      .map((node: any) => {
                          const cloned = structuredClone(node);
                          cloned.data = {
                              ...(cloned.data || {}),
                              parent: targetParentId,
                              regionIndex: regionIdx,
                          };
                          return cloned;
                      })
                : [];

        const regionEdges = existingEdges
            .filter(
                (e: any) =>
                    selectedIdSet.has(e?.data?.source) && selectedIdSet.has(e?.data?.target),
            )
            .map((e: any) => structuredClone(e));

        regions.push({ elements: { nodes: regionNodes, edges: regionEdges } });
        regionIdx++;
    };

    if (opDef?.attributes) {
        Object.values(opDef.attributes).forEach((attr) => {
            if (attr.type === AttributeType.GRAPH || attr.type === AttributeType.GRAPHS) {
                processGraphAttr(attributes[attr.name]);
            }
        });
    } else {
        Object.entries(attributes).forEach(([key, val]) => {
            if (key === "body" || key === "then_branch" || key === "else_branch") {
                processGraphAttr(val);
            }
        });
    }

    return { regions, selectedNodesMap };
}

function createOperationOutputs(
    opId: string,
    schemaOutputs: ReadonlyArray<{ name?: string }>,
    existingCount: number,
    basePos: NodePosition,
): { nodes: Record<string, any>[]; edges: Record<string, any>[] } {
    const nodes: Record<string, any>[] = [];
    const edges: Record<string, any>[] = [];
    const outputs = schemaOutputs.length > 0 ? schemaOutputs : [{ name: "output" }];

    for (let i = existingCount; i < outputs.length; i++) {
        const outputDef = outputs[i];
        const outputId = nextTempId(`output_${opId}_${outputDef.name || "val"}`);
        nodes.push({
            data: {
                id: outputId,
                onnxData: {
                    id: outputId,
                    kind: "TensorNode",
                    tensorType: "intermediate",
                    literalType: 0,
                    shape: [],
                    metadata: {},
                },
            },
            position: { x: basePos.x + 180, y: basePos.y + i * 64 },
            group: "nodes",
        });
        edges.push({
            data: { id: nextTempId("edge"), source: opId, target: outputId, isCrossGraph: false },
            group: "edges",
        });
    }
    return { nodes, edges };
}

/**
 * Picks a sensible non-overlapping canvas position for a newly created node when no explicit
 * drop position was provided (e.g. clicking Create Node from the sidebar).
 */
export function computeNextNodePosition(
    existingNodes: readonly Record<string, any>[],
    explicitPos?: NodePosition | null,
): NodePosition {
    if (explicitPos) return { x: explicitPos.x, y: explicitPos.y };
    if (existingNodes.length === 0) return { x: 120, y: 120 };

    let maxX = 0;
    let avgY = 0;
    let count = 0;
    for (const n of existingNodes) {
        const p = (n as any)?.position;
        if (p && typeof p.x === "number" && typeof p.y === "number") {
            if (p.x > maxX) maxX = p.x;
            avgY += p.y;
            count++;
        }
    }
    if (count === 0) {
        return { x: 120 + existingNodes.length * 160, y: 120 };
    }
    return { x: maxX + 180, y: Math.round(avgY / count) };
}

/**
 * Inserts a newly created node or updates an existing node (preserving/updating edges,
 * compound regions, renames, and auto-generated operation output tensors).
 */
export function upsertNodeInGraph(
    graph: CytoscapeData,
    nodePayload: EditorNodePayload,
    pos: NodePosition | null,
    nodeToEdit: any | null,
    opSchemas: readonly OpSchema[],
): CytoscapeData {
    const onnxData = structuredClone(nodePayload.onnxData);
    const schemaOutputs = nodePayload.schemaOutputs ?? [{ name: "output" }];

    if (nodeToEdit) {
        const originalId: string = nodeToEdit.id;
        const newId: string = onnxData.id || originalId;
        onnxData.id = newId;

        let updatedRegions: any[] = onnxData.regions || [];
        const selectedNodesMap = new Map<string, number>();

        if (onnxData.kind === "OperationNode") {
            const { regions, selectedNodesMap: sMap } = buildRegionsAndParentMap(
                onnxData.opType,
                onnxData.attributes,
                newId,
                graph.elements.nodes,
                graph.elements.edges,
                opSchemas,
            );
            if (regions.length > 0) updatedRegions = regions;
            onnxData.regions = updatedRegions;
            sMap.forEach((rIdx, nId) => selectedNodesMap.set(nId, rIdx));
        }

        const updatedNodes = graph.elements.nodes.map((node: any) => {
            if (node.data.id === originalId) {
                return {
                    ...node,
                    data: { ...node.data, id: newId, onnxData },
                };
            }
            if (selectedNodesMap.has(node.data.id)) {
                return {
                    ...node,
                    data: {
                        ...node.data,
                        parent: newId,
                        regionIndex: selectedNodesMap.get(node.data.id),
                    },
                };
            }
            if (node.data.parent === originalId) {
                const nextData = { ...node.data };
                delete nextData.parent;
                delete nextData.regionIndex;
                return { ...node, data: nextData };
            }
            if (
                originalId !== newId &&
                node.data.onnxData?.kind === "OperationNode" &&
                Array.isArray(node.data.onnxData.inputs) &&
                node.data.onnxData.inputs.includes(originalId)
            ) {
                return {
                    ...node,
                    data: {
                        ...node.data,
                        onnxData: {
                            ...node.data.onnxData,
                            inputs: node.data.onnxData.inputs.map((inp: string) =>
                                inp === originalId ? newId : inp,
                            ),
                        },
                    },
                };
            }
            return node;
        });

        let updatedEdges = graph.elements.edges.map((edge: any) => {
            const newEdge: any = { ...edge, data: { ...edge.data } };
            if (newEdge.data.source === originalId) newEdge.data.source = newId;
            if (newEdge.data.target === originalId) newEdge.data.target = newId;
            return newEdge;
        });

        if (onnxData.kind === "OperationNode") {
            updatedEdges = updatedEdges.filter((edge: any) => edge.data.target !== newId);
        }

        const newInputEdges: Record<string, any>[] = [];
        let newOutputNodes: Record<string, any>[] = [];
        let newOutputEdges: Record<string, any>[] = [];

        if (onnxData.kind === "OperationNode") {
            for (const input of onnxData.inputs || []) {
                newInputEdges.push({
                    data: {
                        id: nextTempId("edge"),
                        source: input,
                        target: newId,
                        isCrossGraph: false,
                    },
                    group: "edges",
                });
            }
            const existingOutgoing = updatedEdges.filter((e: any) => e.data.source === newId);
            const basePos: NodePosition = nodeToEdit.position || { x: 120, y: 120 };
            const created = createOperationOutputs(
                newId,
                schemaOutputs,
                existingOutgoing.length,
                basePos,
            );
            newOutputNodes = created.nodes;
            newOutputEdges = created.edges;
        }

        return {
            ...graph,
            elements: {
                nodes: [...updatedNodes, ...newOutputNodes],
                edges: [...updatedEdges, ...newInputEdges, ...newOutputEdges],
            },
        };
    }

    // Create new node
    const positionToUse = computeNextNodePosition(graph.elements.nodes, pos);
    const newId = nodePayload.label || onnxData.id || nextTempId("node");
    onnxData.id = newId;

    let constructedRegions: any[] = onnxData.regions || [];
    const selectedNodesMap = new Map<string, number>();

    if (onnxData.kind === "OperationNode") {
        const { regions, selectedNodesMap: sMap } = buildRegionsAndParentMap(
            onnxData.opType,
            onnxData.attributes,
            newId,
            graph.elements.nodes,
            graph.elements.edges,
            opSchemas,
        );
        if (regions.length > 0) constructedRegions = regions;
        onnxData.regions = constructedRegions;
        sMap.forEach((rIdx, nId) => selectedNodesMap.set(nId, rIdx));
    }

    const newNode = {
        data: { id: newId, onnxData },
        position: positionToUse,
        group: "nodes",
    };

    const updatedExistingNodes = graph.elements.nodes.map((node: any) => {
        if (selectedNodesMap.has(node.data.id)) {
            return {
                ...node,
                data: {
                    ...node.data,
                    parent: newId,
                    regionIndex: selectedNodesMap.get(node.data.id),
                },
            };
        }
        return node;
    });

    const newInputEdges: Record<string, any>[] = [];
    let newOutputNodes: Record<string, any>[] = [];
    let newOutputEdges: Record<string, any>[] = [];

    if (onnxData.kind === "OperationNode") {
        for (const input of onnxData.inputs || []) {
            newInputEdges.push({
                data: {
                    id: nextTempId("edge"),
                    source: input,
                    target: newId,
                    isCrossGraph: false,
                },
                group: "edges",
            });
        }
        const created = createOperationOutputs(newId, schemaOutputs, 0, positionToUse);
        newOutputNodes = created.nodes;
        newOutputEdges = created.edges;
    }

    return {
        ...graph,
        elements: {
            nodes: [...updatedExistingNodes, newNode, ...newOutputNodes],
            edges: [...graph.elements.edges, ...newInputEdges, ...newOutputEdges],
        },
    };
}

/**
 * Re-applies previously captured canvas positions to nodes in a freshly compiled/fetched
 * graph payload so Editor Mode nodes stay where the user arranged them instead of piling at (0, 0).
 */
export function mergePreservedPositions(
    graph: CytoscapeData,
    savedPositions: Readonly<Record<string, NodePosition>>,
): CytoscapeData {
    if (!savedPositions || Object.keys(savedPositions).length === 0) {
        return graph;
    }
    const updatedNodes = graph.elements.nodes.map((node: any) => {
        const id = node?.data?.id;
        if (typeof id === "string" && id in savedPositions) {
            return {
                ...node,
                position: { x: savedPositions[id].x, y: savedPositions[id].y },
            };
        }
        return node;
    });
    return {
        ...graph,
        elements: {
            ...graph.elements,
            nodes: updatedNodes,
        },
    };
}

/**
 * Returns true if the graph has multiple leaf nodes whose positions are missing or
 * coincident (e.g., all at `{ x: 0, y: 0 }` right after backend compilation), indicating
 * that an automatic layout pass is needed to prevent overlapping nodes.
 */
export function needsAutoLayout(graph: CytoscapeData | null): boolean {
    const nodes = graph?.elements?.nodes ?? [];
    if (nodes.length <= 1) return false;

    const parentIds = new Set<string>();
    for (const n of nodes) {
        const p = (n as any)?.data?.parent;
        if (typeof p === "string") parentIds.add(p);
    }

    const leafNodes = nodes.filter((n: any) => !parentIds.has(n?.data?.id));
    if (leafNodes.length <= 1) return false;

    const distinctCoords = new Set<string>();
    let missingCount = 0;
    for (const n of leafNodes) {
        const pos = (n as any)?.position;
        if (!pos || typeof pos.x !== "number" || typeof pos.y !== "number") {
            missingCount++;
            continue;
        }
        distinctCoords.add(`${Math.round(pos.x)},${Math.round(pos.y)}`);
    }

    if (missingCount > 0) return true;
    // If all leaf nodes collapsed onto 1 coordinate (e.g., 0,0) or >50% share exact same spot
    return distinctCoords.size <= Math.max(1, Math.floor(leafNodes.length / 2));
}
