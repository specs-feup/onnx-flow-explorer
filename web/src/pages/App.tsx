/**
 * @file App.tsx
 * @description Main application workspace for ONNX-Flow Explorer: interactive Cytoscape
 * visualization, compiler pipeline / pass execution, step-by-step opportunities, history/lineage,
 * and interactive node/edge editing with backend validation & compilation.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";

import MenuBar from "@/components/MenuBar.tsx";
import SidePanel from "@/components/SidePanel.tsx";
import CytoscapeGraph, { type CanvasActionsHandle } from "@/components/Cytoscape.tsx";
import CanvasOverlay from "@/components/visualizer/CanvasOverlay.tsx";
import NodePopup from "@/components/visualizer/NodeWindow.tsx";
import EdgePopup from "@/components/visualizer/EdgeWindow.tsx";
import RestoreModal from "@/components/editor/RestoreModal.tsx";
import CompileModal from "@/components/editor/CompileModal.tsx";
import type { CytoscapeData } from "@/types/Cytoscape.ts";
import {
    compileOnnxModel,
    fetchInitialSnapshot,
    fetchSchemas,
    fetchSessionState,
    fetchTransformationOpportunities,
    getCachedSchemas,
    regionsToCompoundNodes,
    validateEditedGraph,
    type TransformationOpportunity,
} from "@/api/api.ts";
import {
    AttributeType,
    type ExplorerGraphState,
    type ExplorerSnapshot,
    type ValidationReport,
} from "@/types/Onnx.ts";
import "@/styles/App.css";
import defaultStylesheet from "@/styles/cytoscape/default.ts";
import { valueNodeExtractor } from "@/utils/ValueNodeExtractor.ts";

function App() {
    const { sessionId } = useParams();

    const SAVED_GRAPH_KEY = `saved_cytoscape_data_${sessionId || "default"}`;
    const PENDING_RESTORE_KEY = `pending_restore_${sessionId || "default"}`;

    const saveGraphToSession = (data: CytoscapeData) => {
        try {
            sessionStorage.setItem(SAVED_GRAPH_KEY, JSON.stringify(data));
            sessionStorage.setItem(PENDING_RESTORE_KEY, "true");
        } catch (err) {
            console.error("Error saving graph to sessionStorage:", err);
        }
    };

    const [cytoscapeStylesheet, setCytoscapeStylesheet] =
        useState<any>(defaultStylesheet);
    const [isSidePanelVisible, setSidePanelVisibility] = useState(true);
    const [sessionState, setSessionState] = useState<ExplorerGraphState | null>(null);
    const [cytoscapeData, setCytoscapeData] = useState<CytoscapeData | null>(null);
    const [originalGraph, setOriginalGraph] = useState<CytoscapeData | null>(null);
    const [loadError, setLoadError] = useState<string | null>(null);

    const [cytoscapeLayout, setCytoscapeLayout] = useState<any>({
        name: "dagre",
        rankDir: "LR",
        nodeSep: 36,
        rankSep: 64,
    });
    const [nodeColor, setNodeColor] = useState<string | undefined>(undefined);
    const [selectedNode, setSelectedNode] = useState<any | null>(null);
    const [popupPos, setPopupPos] = useState<{ x: number; y: number } | null>(null);
    const [selectedEdge, setSelectedEdge] = useState<any | null>(null);
    const [edgePopupPos, setEdgePopupPos] = useState<{ x: number; y: number } | null>(null);
    const [transformationOps, setTransformationOps] = useState<TransformationOpportunity[]>([]);
    const [editorMode, setEditorMode] = useState(false);
    const [newNodePos, setNewNodePos] = useState<{ x: number; y: number } | null>(null);
    const [nodeToEdit, setNodeToEdit] = useState<any | null>(null);
    const [isRestoreModalOpen, setRestoreModalOpen] = useState(false);
    const [compileResult, setCompileResult] = useState<{ success: boolean; message: string } | null>(null);
    const [isCompileModalOpen, setCompileModalOpen] = useState(false);
    const [highlightedNodeIds, setHighlightedNodeIds] = useState<string[]>([]);
    const [focusRequest, setFocusRequest] = useState<{ nodeId: string; seq: number } | null>(null);
    const [compareMode, setCompareMode] = useState(false);
    const [initialSnapshot, setInitialSnapshot] = useState<ExplorerSnapshot | null>(null);
    const [validationReport, setValidationReport] = useState<ValidationReport | null>(null);
    const canvasActionsRef = useRef<CanvasActionsHandle | null>(null);

    const errorNodeIds = useMemo(
        () =>
            (validationReport?.issues ?? [])
                .filter((i) => i.severity === "error" && Boolean(i.nodeId))
                .map((i) => i.nodeId as string),
        [validationReport],
    );

    const valueNodes = useMemo(() => valueNodeExtractor(cytoscapeData), [cytoscapeData]);

    const handleHighlightNodes = useCallback((nodeIds: string[]) => {
        setHighlightedNodeIds(nodeIds);
        if (nodeIds.length > 0) {
            setFocusRequest((prev) => ({ nodeId: nodeIds[0], seq: (prev?.seq ?? 0) + 1 }));
        }
    }, []);

    const handleFocusNode = useCallback((nodeId: string) => {
        setHighlightedNodeIds([nodeId]);
        setFocusRequest((prev) => ({ nodeId, seq: (prev?.seq ?? 0) + 1 }));
    }, []);

    const applySessionState = useCallback((state: ExplorerGraphState) => {
        setSessionState((prev) => ({
            ...state,
            name: state.name ?? prev?.name,
        }));
        const formatted = regionsToCompoundNodes(state.graph);
        setOriginalGraph(formatted);
        setCytoscapeData(formatted);
        setHighlightedNodeIds([]);
    }, []);

    const refreshOpportunities = useCallback(async () => {
        if (!sessionId) return;
        try {
            const opps = await fetchTransformationOpportunities(sessionId);
            setTransformationOps(opps);
        } catch (err) {
            console.error("Failed to refresh opportunities:", err);
        }
    }, [sessionId]);

    /** Preload operator schemas and initial session state on mount / session change. */
    useEffect(() => {
        let cancelled = false;
        setLoadError(null);
        void fetchSchemas().catch((err) => console.error("Failed to fetch schemas:", err));

        if (!sessionId) {
            setLoadError("No session ID provided in URL.");
            return;
        }

        fetchSessionState(sessionId)
            .then((state) => {
                if (cancelled) return;
                applySessionState(state);
                return fetchTransformationOpportunities(sessionId).then((opps) => {
                    if (!cancelled) setTransformationOps(opps);
                });
            })
            .catch((err) => {
                if (!cancelled) {
                    setLoadError(err instanceof Error ? err.message : String(err));
                }
            });

        return () => {
            cancelled = true;
        };
    }, [sessionId, applySessionState]);

    /** Schedule graceful backend cleanup when tab closes. */
    useEffect(() => {
        if (!sessionId) return;
        const endCurrentSession = () => {
            navigator.sendBeacon(`/api/sessions/${encodeURIComponent(sessionId)}/end`);
        };
        window.addEventListener("beforeunload", endCurrentSession);
        return () => {
            window.removeEventListener("beforeunload", endCurrentSession);
        };
    }, [sessionId]);

    const handleToggleCompareMode = async (activate: boolean) => {
        setCompareMode(activate);
        if (activate && sessionId && !initialSnapshot) {
            try {
                const snap = await fetchInitialSnapshot(sessionId);
                setInitialSnapshot({
                    ...snap,
                    graph: regionsToCompoundNodes(snap.graph),
                });
            } catch (err) {
                console.error("Failed to fetch initial snapshot:", err);
            }
        }
    };

    const handleValidateGraph = async () => {
        if (!cytoscapeData || !sessionId) return;
        try {
            const report = await validateEditedGraph(sessionId, cytoscapeData);
            setValidationReport(report);
        } catch (err) {
            setValidationReport({
                valid: false,
                issues: [
                    {
                        severity: "error",
                        message: err instanceof Error ? err.message : String(err),
                    },
                ],
            });
        }
    };

    const handleCompileModel = async () => {
        if (!cytoscapeData || !sessionId) return;
        try {
            const res = await compileOnnxModel(sessionId, cytoscapeData);
            if (res.success && res.state) {
                sessionStorage.removeItem(SAVED_GRAPH_KEY);
                sessionStorage.removeItem(PENDING_RESTORE_KEY);
                setValidationReport(null);
                setInitialSnapshot(null);
                applySessionState(res.state);
                await refreshOpportunities();
                setCompileResult({
                    success: true,
                    message: res.message || "ONNX Model compiled successfully!",
                });
            } else {
                setCompileResult({
                    success: false,
                    message: res.error || "Failed to compile ONNX Model",
                });
            }
        } catch (err) {
            setCompileResult({
                success: false,
                message: err instanceof Error ? err.message : String(err),
            });
        }
        setCompileModalOpen(true);
    };

    const handleToggleEditorMode = (activate: boolean) => {
        setValidationReport(null);
        if (activate) {
            setCompareMode(false);
            const hasPending = sessionStorage.getItem(PENDING_RESTORE_KEY) === "true";
            const savedData = sessionStorage.getItem(SAVED_GRAPH_KEY);
            if (hasPending && savedData) {
                setRestoreModalOpen(true);
                return;
            }
        } else if (originalGraph) {
            setCytoscapeData(originalGraph);
        }
        setEditorMode(activate);
    };

    const handleRestoreChanges = () => {
        const savedDataStr = sessionStorage.getItem(SAVED_GRAPH_KEY);
        if (savedDataStr) {
            try {
                setCytoscapeData(JSON.parse(savedDataStr));
                sessionStorage.setItem(PENDING_RESTORE_KEY, "true");
            } catch (e) {
                console.error("Error parsing saved graph data:", e);
            }
        }
        setRestoreModalOpen(false);
        setEditorMode(true);
    };

    const handleDiscardChanges = () => {
        sessionStorage.removeItem(SAVED_GRAPH_KEY);
        sessionStorage.removeItem(PENDING_RESTORE_KEY);
        setRestoreModalOpen(false);
        setEditorMode(true);
    };

    const getDescendantNodeIds = (parentIds: Set<string>, allNodes: any[]): Set<string> => {
        const toDelete = new Set<string>(parentIds);
        let added = true;
        while (added) {
            added = false;
            for (const n of allNodes) {
                if (n.data?.parent && toDelete.has(n.data.parent) && !toDelete.has(n.data.id)) {
                    toDelete.add(n.data.id);
                    added = true;
                }
            }
        }
        return toDelete;
    };

    const handleNodeDelete = (nodeId: string) => {
        if (!cytoscapeData) return;
        const deletedNodeIds = getDescendantNodeIds(new Set([nodeId]), cytoscapeData.elements.nodes);
        const updatedNodes = cytoscapeData.elements.nodes.filter(
            (node: any) => !deletedNodeIds.has(node.data.id),
        );
        const updatedEdges = cytoscapeData.elements.edges.filter(
            (edge: any) =>
                !deletedNodeIds.has(edge.data.source) && !deletedNodeIds.has(edge.data.target),
        );
        const newData: CytoscapeData = {
            ...cytoscapeData,
            elements: { nodes: updatedNodes, edges: updatedEdges },
        };
        if (nodeToEdit && deletedNodeIds.has(nodeToEdit.id)) setNodeToEdit(null);
        setCytoscapeData(newData);
        saveGraphToSession(newData);
    };

    const handleEdgeDelete = (edgeId: string) => {
        if (!cytoscapeData) return;
        const deletedEdge = cytoscapeData.elements.edges.find((e: any) => e.data.id === edgeId);
        const updatedEdges = cytoscapeData.elements.edges.filter((e: any) => e.data.id !== edgeId);

        let updatedNodes = cytoscapeData.elements.nodes;
        if (deletedEdge) {
            const targetId = (deletedEdge as any)?.data?.target;
            const sourceId = (deletedEdge as any)?.data?.source;
            if (targetId && sourceId) {
                updatedNodes = updatedNodes.map((node: any) => {
                    if (node.data.id === targetId && node.data.onnxData?.kind === "OperationNode") {
                        const inputs = node.data.onnxData.inputs || [];
                        return {
                            ...node,
                            data: {
                                ...node.data,
                                onnxData: {
                                    ...node.data.onnxData,
                                    inputs: inputs.filter((inp: string) => inp !== sourceId),
                                },
                            },
                        };
                    }
                    return node;
                });
            }
        }

        const newData: CytoscapeData = {
            ...cytoscapeData,
            elements: { nodes: updatedNodes, edges: updatedEdges },
        };
        if (selectedEdge && (selectedEdge.id === edgeId || selectedEdge.data?.id === edgeId)) {
            setSelectedEdge(null);
            setEdgePopupPos(null);
        }
        setCytoscapeData(newData);
        saveGraphToSession(newData);
    };

    const handleNodeSubmit = (nodePayload: any, pos: { x: number; y: number } | null) => {
        if (!cytoscapeData) return;

        let newData: CytoscapeData;

        const buildRegionsAndParentMap = (
            opType: string,
            attributes: Record<string, any> | undefined,
            targetLoopId: string,
            existingNodes: any[],
            existingEdges: any[],
        ) => {
            const regions: any[] = [];
            const selectedNodesMap = new Map<string, number>();

            if (!attributes) return { regions, selectedNodesMap };

            const opDef = getCachedSchemas().ops.find((op) => op.opType === opType);
            let regionIdx = 0;

            const processGraphAttr = (val: any) => {
                const nodeIds: string[] = Array.isArray(val)
                    ? val.map((v: any) =>
                          typeof v === "string"
                              ? v
                              : v?.value || v?.id || v?.data?.id || String(v),
                      )
                    : typeof val === "string" && val.length > 0
                      ? val.split(",").map((s: string) => s.trim()).filter(Boolean)
                      : val && typeof val === "object" && Array.isArray((val as any).elements?.nodes)
                        ? (val as any).elements.nodes
                              .map((n: any) => n.data?.id || n.id)
                              .filter(Boolean)
                        : [];

                const selectedIdSet = new Set(nodeIds);
                nodeIds.forEach((id) => selectedNodesMap.set(id, regionIdx));

                const regionNodes =
                    selectedIdSet.size > 0
                        ? nodeIds
                              .map((id) => existingNodes.find((n: any) => (n.data?.id || n.id) === id))
                              .filter(Boolean)
                              .map((node: any) => ({
                                  ...JSON.parse(JSON.stringify(node)),
                                  data: {
                                      ...(node.data || {}),
                                      parent: targetLoopId,
                                      regionIndex: regionIdx,
                                  },
                              }))
                        : [];

                const regionEdges = existingEdges
                    .filter(
                        (e: any) =>
                            selectedIdSet.has(e.data?.source) && selectedIdSet.has(e.data?.target),
                    )
                    .map((e: any) => ({
                        ...JSON.parse(JSON.stringify(e)),
                        data: { ...(e.data || {}) },
                    }));

                regions.push({ elements: { nodes: regionNodes, edges: regionEdges } });
                regionIdx++;
            };

            if (opDef && opDef.attributes) {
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
        };

        if (nodeToEdit) {
            const originalId = nodeToEdit.id;
            const newId = nodePayload.onnxData.id || originalId;
            nodePayload.onnxData.id = newId;

            let updatedRegions: any[] = nodePayload.onnxData.regions || [];
            const selectedNodesMap = new Map<string, number>();

            if (nodePayload.onnxData.kind === "OperationNode") {
                const { regions, selectedNodesMap: sMap } = buildRegionsAndParentMap(
                    nodePayload.onnxData.opType,
                    nodePayload.onnxData.attributes,
                    newId,
                    cytoscapeData.elements.nodes,
                    cytoscapeData.elements.edges,
                );
                if (regions.length > 0) updatedRegions = regions;
                nodePayload.onnxData.regions = updatedRegions;
                sMap.forEach((rIdx, nId) => selectedNodesMap.set(nId, rIdx));
            }

            const updatedNodes = cytoscapeData.elements.nodes.map((node: any) => {
                if (node.data.id === originalId) {
                    return {
                        ...node,
                        data: { ...node.data, id: newId, onnxData: nodePayload.onnxData },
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

            let updatedEdges = cytoscapeData.elements.edges.map((edge: any) => {
                const newEdge: any = { ...edge, data: { ...edge.data } };
                if (newEdge.data.source === originalId) newEdge.data.source = newId;
                if (newEdge.data.target === originalId) newEdge.data.target = newId;
                return newEdge;
            });

            if (nodePayload.onnxData.kind === "OperationNode") {
                updatedEdges = updatedEdges.filter((edge: any) => edge.data.target !== newId);
            }

            const newEdges: any[] = [];
            const newOutputNodes: any[] = [];
            const newOutputEdges: any[] = [];

            if (nodePayload.onnxData.kind === "OperationNode") {
                for (const input of nodePayload.onnxData.inputs) {
                    newEdges.push({
                        data: { id: `${Math.random().toString(36)}`, source: input, target: newId },
                        group: "edges",
                    });
                }

                const schemaOutputs =
                    nodePayload.schemaOutputs && nodePayload.schemaOutputs.length > 0
                        ? nodePayload.schemaOutputs
                        : [{ name: "output" }];
                const existingOutgoingEdges = updatedEdges.filter(
                    (e: any) => e.data.source === newId,
                );
                const basePos = nodeToEdit.position || { x: 0, y: 0 };

                for (let i = existingOutgoingEdges.length; i < schemaOutputs.length; i++) {
                    const outputDef = schemaOutputs[i];
                    const randomOutputId = `output_${newId}_${outputDef.name || "val"}_${Math.random().toString(36).slice(2, 8)}`;
                    newOutputNodes.push({
                        data: {
                            id: randomOutputId,
                            onnxData: {
                                id: randomOutputId,
                                kind: "TensorNode",
                                tensorType: "intermediate",
                                literalType: 0,
                                shape: [],
                                metadata: {},
                            },
                        },
                        position: { x: basePos.x + 180, y: basePos.y + i * 60 },
                        group: "nodes",
                    });
                    newOutputEdges.push({
                        data: {
                            id: `${Math.random().toString(36)}`,
                            source: newId,
                            target: randomOutputId,
                        },
                        group: "edges",
                    });
                }
            }

            newData = {
                ...cytoscapeData,
                elements: {
                    nodes: [...updatedNodes, ...newOutputNodes],
                    edges: [...updatedEdges, ...newEdges, ...newOutputEdges],
                },
            };
            setNodeToEdit(null);
        } else {
            const positionToUse = pos || { x: 0, y: 0 };
            const newId =
                !nodePayload.label
                    ? nodePayload.onnxData.id || `node_${Math.random().toString(36).slice(2, 10)}`
                    : nodePayload.label;
            nodePayload.onnxData.id = newId;

            let constructedRegions: any[] = nodePayload.onnxData.regions || [];
            const selectedNodesMap = new Map<string, number>();

            if (nodePayload.onnxData.kind === "OperationNode") {
                const { regions, selectedNodesMap: sMap } = buildRegionsAndParentMap(
                    nodePayload.onnxData.opType,
                    nodePayload.onnxData.attributes,
                    newId,
                    cytoscapeData.elements.nodes,
                    cytoscapeData.elements.edges,
                );
                if (regions.length > 0) constructedRegions = regions;
                nodePayload.onnxData.regions = constructedRegions;
                sMap.forEach((rIdx, nId) => selectedNodesMap.set(nId, rIdx));
            }

            const newNode = {
                data: { id: newId, onnxData: nodePayload.onnxData },
                position: positionToUse,
                group: "nodes",
            };

            const updatedExistingNodes = cytoscapeData.elements.nodes.map((node: any) => {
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

            const newEdges: any[] = [];
            const newOutputNodes: any[] = [];
            const newOutputEdges: any[] = [];

            if (nodePayload.onnxData.kind === "OperationNode") {
                for (const input of nodePayload.onnxData.inputs) {
                    newEdges.push({
                        data: { id: `${Math.random().toString(36)}`, source: input, target: newId },
                        group: "edges",
                    });
                }

                const schemaOutputs =
                    nodePayload.schemaOutputs && nodePayload.schemaOutputs.length > 0
                        ? nodePayload.schemaOutputs
                        : [{ name: "output" }];

                schemaOutputs.forEach((outputDef: any, idx: number) => {
                    const randomOutputId = `output_${newId}_${outputDef.name || "val"}_${Math.random().toString(36).slice(2, 8)}`;
                    newOutputNodes.push({
                        data: {
                            id: randomOutputId,
                            onnxData: {
                                id: randomOutputId,
                                kind: "TensorNode",
                                tensorType: "intermediate",
                                literalType: 0,
                                shape: [],
                                metadata: {},
                            },
                        },
                        position: { x: positionToUse.x + 180, y: positionToUse.y + idx * 60 },
                        group: "nodes",
                    });
                    newOutputEdges.push({
                        data: {
                            id: `${Math.random().toString(36)}`,
                            source: newId,
                            target: randomOutputId,
                        },
                        group: "edges",
                    });
                });
            }

            newData = {
                ...cytoscapeData,
                elements: {
                    edges: [...cytoscapeData.elements.edges, ...newEdges, ...newOutputEdges],
                    nodes: [...updatedExistingNodes, newNode, ...newOutputNodes],
                },
            };
            setNewNodePos(null);
        }

        setCytoscapeData(newData);
        saveGraphToSession(newData);
    };

    const isDotCanvas =
        !cytoscapeStylesheet || cytoscapeStylesheet === defaultStylesheet;
    const canvasSurfaceStyle = isDotCanvas
        ? {
              backgroundColor: "#F8FAFC",
              backgroundImage: "radial-gradient(#cbd5e1 1px, transparent 1px)",
              backgroundSize: "18px 18px",
          }
        : {
              backgroundColor: "#1d1b20",
          };

    // Escape closes active NodePopup / EdgePopup
    useEffect(() => {
        const onKeyDown = (e: KeyboardEvent) => {
            if (e.key === "Escape") {
                setSelectedNode(null);
                setPopupPos(null);
                setSelectedEdge(null);
                setEdgePopupPos(null);
            }
        };
        window.addEventListener("keydown", onKeyDown);
        return () => window.removeEventListener("keydown", onKeyDown);
    }, []);

    if (loadError) {
        return (
            <div
                style={{
                    minHeight: "100vh",
                    background: "#16171d",
                    color: "#e5e5e7",
                    display: "flex",
                    flexDirection: "column",
                    alignItems: "center",
                    justifyContent: "center",
                    gap: "12px",
                    padding: "24px",
                }}
            >
                <h2>Could not open session</h2>
                <p style={{ color: "#ff9c9e" }}>{loadError}</p>
                <Link
                    to="/"
                    style={{
                        color: "#d3adf7",
                        border: "1px solid #533b6e",
                        padding: "8px 14px",
                        borderRadius: "6px",
                        textDecoration: "none",
                    }}
                >
                    ← Back to Explorer Home
                </Link>
            </div>
        );
    }

    return (
        <main
            id="spacer"
            style={{
                display: "grid",
                gridTemplateColumns: isSidePanelVisible ? "minmax(0, 1fr) 340px" : "1fr",
                gridTemplateRows: "auto minmax(0, 1fr)",
                height: "100vh",
                gridTemplateAreas: isSidePanelVisible
                    ? `"menubar sidepanel" "cytoscape sidepanel"`
                    : `"menubar" "cytoscape"`,
            }}
        >
            <RestoreModal
                isOpen={isRestoreModalOpen}
                onRestore={handleRestoreChanges}
                onDiscard={handleDiscardChanges}
            />

            <CompileModal
                isOpen={isCompileModalOpen}
                result={compileResult}
                onClose={() => setCompileModalOpen(false)}
            />

            <MenuBar
                style={{
                    gridArea: "menubar",
                    color: "white",
                    padding: "14px 20px",
                    background: "#1b1a21",
                    borderBottom: "1px solid #3a3745",
                }}
                sessionName={sessionState?.name}
                metrics={sessionState?.metrics}
                loopSummary={sessionState?.loopSummary}
                canUndo={Boolean(sessionState?.canUndo)}
                canRedo={Boolean(sessionState?.canRedo)}
                historyCount={sessionState?.historyCount ?? 0}
                onStateUpdated={(nextState) => {
                    applySessionState(nextState);
                    void refreshOpportunities();
                }}
                onRefreshOpportunities={refreshOpportunities}
                panelVisibility={{
                    isVisible: isSidePanelVisible,
                    setVisibility: setSidePanelVisibility,
                }}
                setLayout={(l: any) => setCytoscapeLayout(typeof l === "string" ? { name: l } : l)}
                setStylesheet={(sheet: any) => setCytoscapeStylesheet(sheet)}
                nodeColor={nodeColor}
                setNodeColor={setNodeColor}
                editorMode={{
                    isActive: editorMode,
                    setMode: handleToggleEditorMode,
                }}
                compareMode={{
                    isActive: compareMode,
                    setMode: (active) => void handleToggleCompareMode(active),
                }}
                onValidateGraph={() => void handleValidateGraph()}
                onCompileOnnxModel={handleCompileModel}
            />

            {isSidePanelVisible && (
                <SidePanel
                    style={{
                        gridArea: "sidepanel",
                        backgroundColor: "#2c2a30",
                        padding: "12px",
                        display: "flex",
                        flexDirection: "column",
                        overflowY: "auto",
                        gap: "12px",
                        borderLeft: "1px solid #444050",
                    }}
                    config={sessionState?.config ?? null}
                    inputSpecs={sessionState?.inputSpecs ?? []}
                    historyCount={sessionState?.historyCount ?? 0}
                    transformationOps={{
                        ops: transformationOps,
                        setOps: setTransformationOps,
                    }}
                    onStateUpdated={(nextState) => {
                        applySessionState(nextState);
                        void refreshOpportunities();
                    }}
                    onHighlightNodes={handleHighlightNodes}
                    editorMode={{
                        isActive: editorMode,
                        setMode: handleToggleEditorMode,
                    }}
                    newNodePosition={newNodePos}
                    onCreateNode={handleNodeSubmit}
                    valueNodes={valueNodes}
                    graphNodes={cytoscapeData?.elements?.nodes || []}
                    nodeToEdit={nodeToEdit}
                />
            )}

            <NodePopup
                sessionId={sessionId}
                selectedNode={selectedNode}
                popupPos={popupPos}
                onClose={() => {
                    setSelectedNode(null);
                    setPopupPos(null);
                }}
                cytoscapeStylesheet={cytoscapeStylesheet}
                cytoscapeLayout={cytoscapeLayout}
                nodeColor={nodeColor}
                onHighlightNodes={handleHighlightNodes}
                onFocusNode={handleFocusNode}
            />

            <EdgePopup
                selectedEdge={selectedEdge}
                popupPos={edgePopupPos}
                onClose={() => {
                    setSelectedEdge(null);
                    setEdgePopupPos(null);
                }}
            />

            <div
                style={{
                    gridArea: "cytoscape",
                    position: "relative",
                    minWidth: 0,
                    minHeight: 0,
                    display: "flex",
                    gap: compareMode && !editorMode ? "8px" : 0,
                }}
            >
                {compareMode && !editorMode && (
                    <div
                        style={{
                            flex: "1 1 0%",
                            minWidth: 0,
                            minHeight: 0,
                            display: "flex",
                            flexDirection: "column",
                            margin: "12px 0 12px 12px",
                            border: "2px solid #534c66",
                            borderRadius: "6px",
                            backgroundColor: "#1d1b20",
                            overflow: "hidden",
                        }}
                    >
                        <div
                            style={{
                                display: "flex",
                                justifyContent: "space-between",
                                alignItems: "center",
                                padding: "6px 10px",
                                background: "#23212c",
                                borderBottom: "1px solid #3f3b4d",
                                fontSize: "12px",
                                color: "#d3adf7",
                            }}
                        >
                            <strong>Original Graph</strong>
                            {initialSnapshot && (
                                <span style={{ color: "#b5b3bd" }}>
                                    Ops: {initialSnapshot.metrics.totalOps} | Loops:{" "}
                                    {initialSnapshot.metrics.loopCount}
                                </span>
                            )}
                        </div>
                        <CytoscapeGraph
                            style={{
                                flex: "1 1 0%",
                                minWidth: 0,
                                minHeight: 0,
                                position: "relative",
                                isolation: "isolate",
                                ...canvasSurfaceStyle,
                            }}
                            cytoscapeData={initialSnapshot?.graph ?? null}
                            layout={cytoscapeLayout}
                            stylesheet={cytoscapeStylesheet}
                            nodeColor={nodeColor}
                            editorMode={false}
                            onNodeSelected={(node: any, pos: { x: number; y: number }) => {
                                setSelectedEdge(null);
                                setEdgePopupPos(null);
                                setSelectedNode(node);
                                setPopupPos(pos);
                            }}
                        />
                    </div>
                )}

                <div
                    style={{
                        flex: "1 1 0%",
                        minWidth: 0,
                        minHeight: 0,
                        position: "relative",
                        display: "flex",
                        flexDirection: "column",
                        margin: compareMode && !editorMode ? "12px 12px 12px 0" : "12px",
                        border: "2px solid rgb(74, 70, 82)",
                        borderRadius: "6px",
                        backgroundColor: "#1d1b20",
                        overflow: "hidden",
                    }}
                >
                    {compareMode && !editorMode && sessionState && (
                        <div
                            style={{
                                display: "flex",
                                justifyContent: "space-between",
                                alignItems: "center",
                                padding: "6px 10px",
                                background: "#1d2a2e",
                                borderBottom: "1px solid #345058",
                                fontSize: "12px",
                                color: "#87e8de",
                            }}
                        >
                            <strong>Current Graph</strong>
                            <span style={{ color: "#e5e5e7" }}>
                                Ops: {sessionState.metrics.totalOps}
                                {initialSnapshot &&
                                    ` (${sessionState.metrics.totalOps - initialSnapshot.metrics.totalOps >= 0 ? "+" : ""}${sessionState.metrics.totalOps - initialSnapshot.metrics.totalOps})`}{" "}
                                | Loops: {sessionState.metrics.loopCount}
                                {initialSnapshot &&
                                    ` (${sessionState.metrics.loopCount - initialSnapshot.metrics.loopCount >= 0 ? "+" : ""}${sessionState.metrics.loopCount - initialSnapshot.metrics.loopCount})`}
                            </span>
                        </div>
                    )}

                    <div
                        style={{
                            flex: "1 1 0%",
                            minWidth: 0,
                            minHeight: 0,
                            position: "relative",
                            display: "flex",
                        }}
                    >
                        <CytoscapeGraph
                            style={{
                                flex: "1 1 0%",
                                minWidth: 0,
                                minHeight: 0,
                                position: "relative",
                                isolation: "isolate",
                                ...canvasSurfaceStyle,
                            }}
                            cytoscapeData={cytoscapeData}
                            layout={cytoscapeLayout}
                            stylesheet={cytoscapeStylesheet}
                            nodeColor={nodeColor}
                            selectedNodeId={selectedNode?.id ?? null}
                            highlightedNodeIds={highlightedNodeIds}
                            errorNodeIds={editorMode ? errorNodeIds : []}
                            focusRequest={focusRequest}
                            canvasActionsRef={canvasActionsRef}
                            editorMode={editorMode}
                            onNodeSelected={(node: any, pos: { x: number; y: number }) => {
                                setSelectedEdge(null);
                                setEdgePopupPos(null);
                                setSelectedNode(node);
                                setPopupPos(pos);
                            }}
                            onEdgeSelected={(edge: any, pos: { x: number; y: number }) => {
                                setSelectedEdge(edge);
                                setEdgePopupPos(pos);
                                setSelectedNode(null);
                                setPopupPos(null);
                            }}
                            onAddNodeRequested={(pos) => {
                                setNewNodePos(pos);
                                setNodeToEdit(null);
                                setSidePanelVisibility(true);
                                setEditorMode(true);
                            }}
                            onEditNodeRequested={(node: any) => {
                                setSelectedEdge(null);
                                setEdgePopupPos(null);
                                setSelectedNode(null);
                                setPopupPos(null);
                                setNodeToEdit(node);
                                setSidePanelVisibility(true);
                                setEditorMode(true);
                            }}
                            onDeleteNodeRequested={handleNodeDelete}
                            onDeleteEdgeRequested={handleEdgeDelete}
                        />

                        {!editorMode && (
                            <CanvasOverlay
                                cytoscapeData={cytoscapeData}
                                metrics={sessionState?.metrics}
                                highlightedNodeIds={highlightedNodeIds}
                                onClearHighlight={() => setHighlightedNodeIds([])}
                                onFocusNode={handleFocusNode}
                                onHighlightNodes={handleHighlightNodes}
                                onFit={() => canvasActionsRef.current?.fit()}
                                onZoomIn={() => canvasActionsRef.current?.zoomIn()}
                                onZoomOut={() => canvasActionsRef.current?.zoomOut()}
                                onExpandAll={() => canvasActionsRef.current?.expandAll()}
                                onCollapseAll={() => canvasActionsRef.current?.collapseAll()}
                            />
                        )}

                        {editorMode && validationReport && (
                            <div
                                style={{
                                    position: "absolute",
                                    top: "14px",
                                    left: "14px",
                                    zIndex: 1200,
                                    maxWidth: "420px",
                                    maxHeight: "240px",
                                    overflowY: "auto",
                                    background: validationReport.valid
                                        ? "rgba(22, 43, 23, 0.96)"
                                        : "rgba(48, 22, 26, 0.96)",
                                    border: `1px solid ${validationReport.valid ? "#52c41a" : "#ff4d4f"}`,
                                    borderRadius: "8px",
                                    padding: "10px 12px",
                                    fontSize: "12px",
                                    color: validationReport.valid ? "#b7eb8f" : "#ffccc7",
                                    boxShadow: "0 6px 20px rgba(0,0,0,0.45)",
                                }}
                            >
                                <div
                                    style={{
                                        display: "flex",
                                        justifyContent: "space-between",
                                        alignItems: "center",
                                        gap: "12px",
                                        marginBottom: validationReport.issues.length > 0 ? "6px" : 0,
                                    }}
                                >
                                    <strong>
                                        {validationReport.valid
                                            ? "✓ Graph Validation Passed"
                                            : `✕ Validation Failed (${validationReport.issues.length} issue${validationReport.issues.length === 1 ? "" : "s"})`}
                                    </strong>
                                    <button
                                        onClick={() => setValidationReport(null)}
                                        style={{
                                            background: "transparent",
                                            border: "none",
                                            color: "#fff",
                                            padding: "0 4px",
                                            fontSize: "14px",
                                        }}
                                        title="Dismiss validation banner"
                                    >
                                        ×
                                    </button>
                                </div>
                                {validationReport.issues.length > 0 && (
                                    <ul
                                        style={{
                                            margin: 0,
                                            paddingLeft: "16px",
                                            display: "flex",
                                            flexDirection: "column",
                                            gap: "4px",
                                        }}
                                    >
                                        {validationReport.issues.map((issue, idx) => (
                                            <li key={idx} style={{ fontSize: "11px" }}>
                                                <span>{issue.message}</span>
                                                {issue.nodeId && (
                                                    <button
                                                        onClick={() => handleFocusNode(issue.nodeId!)}
                                                        style={{
                                                            marginLeft: "6px",
                                                            fontSize: "10px",
                                                            padding: "1px 6px",
                                                            background: "#4a1c22",
                                                            color: "#ffccc7",
                                                            border: "1px solid #ff7875",
                                                            borderRadius: "4px",
                                                        }}
                                                    >
                                                        Focus
                                                    </button>
                                                )}
                                            </li>
                                        ))}
                                    </ul>
                                )}
                            </div>
                        )}
                    </div>
                </div>
            </div>
        </main>
    );
}

export default App;
