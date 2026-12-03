/**
 * @file NodeWindow.tsx
 * @description Floating node inspector popup. Displays Tensor/Operation/Constant/RegionArgument
 * metadata, LoopSemanticMeta hardware-lowering details (granularity, trip count, axes, carries,
 * AGU pointers), NHWC layout badges, nested subgraph viewer for Loop/If/Scan regions, and
 * on-demand provenance/lineage lookup from `/api/sessions/:id/lineage/:nodeId`.
 */

import { useEffect, useMemo, useState } from "react";
import CytoscapeGraph from "@/components/Cytoscape.tsx";
import type { CytoscapeData } from "@/types/Cytoscape.ts";
import { fetchNodeLineage, regionsToCompoundNodes } from "@/api/api.ts";
import defaultStylesheet from "@/styles/cytoscape/default.ts";
import {
    formatDataType,
    type LoopSemanticMeta,
    type NodeLineageResponse,
} from "@/types/Onnx.ts";

interface NodePopupProps {
    sessionId?: string;
    selectedNode: any;
    popupPos: { x: number; y: number } | null;
    onClose: () => void;
    cytoscapeStylesheet?: any;
    cytoscapeLayout?: any;
    nodeColor?: string;
    onNodeSelected?: (node: any, pos: { x: number; y: number }) => void;
    onHighlightNodes?: (nodeIds: string[]) => void;
    onFocusNode?: (nodeId: string) => void;
    editorMode?: boolean;
    onEditNode?: (node: any) => void;
    onDeleteNode?: (nodeId: string) => void;
}

export default function NodePopup({
    sessionId,
    selectedNode,
    popupPos,
    onClose,
    cytoscapeStylesheet,
    cytoscapeLayout,
    nodeColor,
    onNodeSelected,
    onHighlightNodes,
    onFocusNode,
    editorMode = false,
    onEditNode,
    onDeleteNode,
}: NodePopupProps) {
    const [showLoopWindow, setShowLoopWindow] = useState(false);
    const [activeRegionIdx, setActiveRegionIdx] = useState(0);
    const [lineage, setLineage] = useState<NodeLineageResponse | null>(null);
    const [lineageLoading, setLineageLoading] = useState(false);
    const [lineageError, setLineageError] = useState<string | null>(null);

    useEffect(() => {
        setShowLoopWindow(false);
        setActiveRegionIdx(0);
        setLineage(null);
        setLineageError(null);
    }, [selectedNode?.id]);

    const regions: CytoscapeData[] = Array.isArray(selectedNode?.onnxData?.regions)
        ? selectedNode.onnxData.regions
        : [];
    const hasRegions = regions.length > 0;

    // Deep-clone, flatten any nested sub-loops, and drop any edges targeting outside nodes
    // so the Subgraph modal can never crash on outer-graph references.
    const activeSubgraphData = useMemo<CytoscapeData | null>(() => {
        if (!showLoopWindow || !hasRegions) return null;
        const raw = regions[activeRegionIdx];
        if (!raw) return null;
        const flattened = regionsToCompoundNodes(structuredClone(raw));
        const nodeIds = new Set(
            (flattened.elements?.nodes ?? []).map((n: any) => n?.data?.id).filter(Boolean),
        );
        const safeEdges = (flattened.elements?.edges ?? []).filter(
            (e: any) => nodeIds.has(e?.data?.source) && nodeIds.has(e?.data?.target),
        );
        return {
            ...flattened,
            elements: {
                nodes: flattened.elements?.nodes ?? [],
                edges: safeEdges,
            },
        };
    }, [showLoopWindow, hasRegions, regions, activeRegionIdx]);

    if (!selectedNode || !popupPos) return null;

    const onnxData = selectedNode.onnxData ?? {};
    const kind: string = onnxData.kind ?? (onnxData.tensorType ? "TensorNode" : onnxData.opType ? "OperationNode" : "ConstantNode");
    const metadata: Record<string, unknown> = onnxData.metadata ?? {};
    const loopMeta: LoopSemanticMeta | undefined =
        onnxData.loopSemanticMeta ?? (metadata["loopSemantics"] as LoopSemanticMeta | undefined);
    const dataLayout = metadata["dataLayout"] as string | undefined;

    const handleInspectLineage = async () => {
        if (!sessionId || !selectedNode.id) return;
        setLineageLoading(true);
        setLineageError(null);
        try {
            const res = await fetchNodeLineage(sessionId, selectedNode.id);
            setLineage(res);
        } catch (err) {
            setLineageError(err instanceof Error ? err.message : String(err));
        } finally {
            setLineageLoading(false);
        }
    };

    const popupLeft = Math.min(popupPos.x + 16, Math.max(12, window.innerWidth - 380));
    const popupTop = Math.min(popupPos.y + 16, Math.max(12, window.innerHeight - 360));

    return (
        <div>
            <div
                style={{ position: "fixed", inset: 0, zIndex: 9998 }}
                onClick={onClose}
            />
            <div
                className="nodepopup"
                style={{
                    position: "fixed",
                    left: popupLeft,
                    top: popupTop,
                    width: "350px",
                    maxHeight: "75vh",
                    overflowY: "auto",
                    background: "#16171d",
                    color: "#e5e5e7",
                    padding: "12px",
                    border: "2px solid #747474",
                    borderRadius: "8px",
                    zIndex: 9999,
                    fontSize: "12px",
                    display: "flex",
                    flexDirection: "column",
                    gap: "6px",
                }}
                onClick={(e) => e.stopPropagation()}
            >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <strong style={{ fontSize: "14px", color: "#ffffff" }}>{kind}</strong>
                    <button
                        onClick={onClose}
                        style={{
                            background: "transparent",
                            border: "1px solid #555",
                            color: "#ccc",
                            borderRadius: "4px",
                            padding: "2px 6px",
                            cursor: "pointer",
                        }}
                    >
                        ×
                    </button>
                </div>

                <div><strong>ID:</strong> <code>{selectedNode.id}</code></div>

                {kind === "TensorNode" && (
                    <>
                        <div><strong>Role:</strong> {onnxData.tensorType}</div>
                        <div><strong>Data Type:</strong> {formatDataType(onnxData.literalType)}</div>
                        <div>
                            <strong>Shape:</strong> [
                            {Array.isArray(onnxData.shape)
                                ? onnxData.shape.map((d: unknown) => (d === undefined || d === null ? "?" : String(d))).join(", ")
                                : ""}
                            ]
                        </div>
                    </>
                )}

                {kind === "RegionArgumentNode" && (
                    <>
                        <div><strong>Index:</strong> {onnxData.index}</div>
                        <div><strong>Original Name:</strong> {onnxData.originalName}</div>
                        <div><strong>Data Type:</strong> {formatDataType(onnxData.literalType)}</div>
                        <div>
                            <strong>Shape:</strong> [
                            {Array.isArray(onnxData.shape)
                                ? onnxData.shape.map((d: unknown) => (d === undefined || d === null ? "?" : String(d))).join(", ")
                                : ""}
                            ]
                        </div>
                    </>
                )}

                {kind === "OperationNode" && (
                    <>
                        <div><strong>OpType:</strong> <span style={{ color: "#ffc400" }}>{onnxData.opType}</span></div>
                        {dataLayout && (
                            <div>
                                <strong>Data Layout:</strong>{" "}
                                <span
                                    style={{
                                        background: "#1f3322",
                                        border: "1px solid #73d13d",
                                        color: "#b7eb8f",
                                        padding: "1px 6px",
                                        borderRadius: "4px",
                                        fontWeight: 600,
                                    }}
                                >
                                    {dataLayout}
                                </span>
                            </div>
                        )}
                        {Array.isArray(onnxData.inputs) && onnxData.inputs.length > 0 && (
                            <div style={{ overflowWrap: "anywhere", wordBreak: "break-word" }}>
                                <strong>Inputs:</strong> {onnxData.inputs.join(", ")}
                            </div>
                        )}
                        {onnxData.attributes && Object.keys(onnxData.attributes).length > 0 && (
                            <div>
                                <strong>Attributes:</strong>
                                <pre
                                    style={{
                                        margin: "4px 0 0 0",
                                        padding: "6px",
                                        background: "#222128",
                                        borderRadius: "4px",
                                        overflowX: "auto",
                                        fontSize: "11px",
                                    }}
                                >
                                    {JSON.stringify(onnxData.attributes, null, 2)}
                                </pre>
                            </div>
                        )}
                    </>
                )}

                {kind === "ConstantNode" && onnxData.proto && (
                    <>
                        <div><strong>Data Type:</strong> {formatDataType(onnxData.proto.dataType)}</div>
                        <div>
                            <strong>Dims:</strong> [
                            {Array.isArray(onnxData.proto.dims) ? onnxData.proto.dims.join(", ") : ""}
                            ]
                        </div>
                    </>
                )}

                {loopMeta && (
                    <div
                        style={{
                            background: "#231d33",
                            border: "1px solid #722ed1",
                            borderRadius: "6px",
                            padding: "8px",
                            marginTop: "2px",
                        }}
                    >
                        <div style={{ fontWeight: 700, color: "#d3adf7", marginBottom: "4px" }}>
                            LoopSemanticMeta ({loopMeta.granularity} · {loopMeta.indexingMode})
                        </div>
                        {loopMeta.tripCount !== undefined && (
                            <div>Trip Count: {String(loopMeta.tripCount)}</div>
                        )}
                        {Array.isArray(loopMeta.axes) && loopMeta.axes.length > 0 && (
                            <div>
                                Axes: [
                                {loopMeta.axes
                                    .map((a) => `${a.name ?? "d"}=${String(a.extent)}(${a.kind[0]})`)
                                    .join(", ")}
                                ]
                            </div>
                        )}
                        {loopMeta.vectorWidth !== undefined && (
                            <div>Vector Width: V={loopMeta.vectorWidth}</div>
                        )}
                        {loopMeta.tileSize !== undefined && (
                            <div>Tile Size: {loopMeta.tileSize}</div>
                        )}
                        {Array.isArray(loopMeta.aguPointers) && loopMeta.aguPointers.length > 0 && (
                            <div>
                                AGU Pointers ({loopMeta.aguPointers.length}):{" "}
                                {loopMeta.aguPointers
                                    .map(
                                        (p) =>
                                            `${p.baseTensorId ?? p.innerInputId}(${p.isUniformStep ? `+${p.uniformStep}` : `strides=[${p.strides.join(",")}]`})`,
                                    )
                                    .join(", ")}
                            </div>
                        )}
                        {Array.isArray(loopMeta.carries) && loopMeta.carries.length > 0 && (
                            <div>
                                Carries ({loopMeta.carries.length}):{" "}
                                {loopMeta.carries.map((c) => `${c.tag}:${c.role}`).join(", ")}
                            </div>
                        )}
                    </div>
                )}

                {Object.keys(metadata).length > 0 && (
                    <details>
                        <summary style={{ cursor: "pointer", color: "#b5b3bd" }}>
                            Raw Metadata ({Object.keys(metadata).length})
                        </summary>
                        <pre
                            style={{
                                margin: "4px 0 0 0",
                                padding: "6px",
                                background: "#222128",
                                borderRadius: "4px",
                                overflowX: "auto",
                                fontSize: "11px",
                            }}
                        >
                            {JSON.stringify(metadata, null, 2)}
                        </pre>
                    </details>
                )}

                <div style={{ display: "flex", gap: "6px", marginTop: "4px", flexWrap: "wrap" }}>
                    {editorMode && onEditNode && (
                        <button
                            type="button"
                            onClick={() => onEditNode(selectedNode)}
                            style={{
                                cursor: "pointer",
                                padding: "5px 8px",
                                background: "#1d3a5c",
                                borderColor: "#38bdf8",
                            }}
                        >
                            ✎ Edit Node
                        </button>
                    )}
                    {editorMode && onDeleteNode && (
                        <button
                            type="button"
                            onClick={() => onDeleteNode(selectedNode.id)}
                            style={{
                                cursor: "pointer",
                                padding: "5px 8px",
                                background: "#4a1c22",
                                borderColor: "#ef4444",
                                color: "#fecaca",
                            }}
                        >
                            ✕ Delete
                        </button>
                    )}
                    {hasRegions && (
                        <button
                            className="loop-btn"
                            onClick={() => setShowLoopWindow(true)}
                            style={{ cursor: "pointer", padding: "5px 8px" }}
                        >
                            <b>Open Subgraph ({regions.length})</b>
                        </button>
                    )}
                    {sessionId && (
                        <button
                            onClick={() => void handleInspectLineage()}
                            disabled={lineageLoading}
                            style={{ cursor: "pointer", padding: "5px 8px" }}
                        >
                            {lineageLoading ? "Loading..." : "Inspect Lineage"}
                        </button>
                    )}
                </div>

                {lineageError && (
                    <div style={{ color: "#ff7875", fontSize: "11px" }}>{lineageError}</div>
                )}

                {lineage && (
                    <div
                        style={{
                            background: "#1e242b",
                            border: "1px solid #3c5468",
                            borderRadius: "6px",
                            padding: "8px",
                            marginTop: "2px",
                        }}
                    >
                        <div style={{ fontWeight: 700, color: "#91d5ff", marginBottom: "4px" }}>
                            Node Provenance &amp; Lineage
                        </div>
                        <div>Direct Steps: {lineage.directHistory.length}</div>
                        <div>Transitive Lineage: {lineage.lineage.length}</div>
                        <div>Derived Live Nodes: {lineage.derivedNodes.length}</div>
                        {lineage.lineage.length > 0 && (
                            <ul style={{ margin: "6px 0 0 14px", padding: 0 }}>
                                {lineage.lineage.slice(0, 8).map((entry, idx) => (
                                    <li key={idx}>
                                        #{entry.stepIndex} [{entry.role}] {entry.description}
                                    </li>
                                ))}
                            </ul>
                        )}
                        {lineage.derivedNodes.length > 0 && (
                            <div style={{ marginTop: "6px", display: "flex", flexDirection: "column", gap: "4px" }}>
                                {onHighlightNodes && (
                                    <button
                                        onClick={() => onHighlightNodes(lineage.derivedNodes)}
                                        style={{
                                            fontSize: "11px",
                                            padding: "3px 7px",
                                            background: "#1c3347",
                                            color: "#91d5ff",
                                            border: "1px solid #40a9ff",
                                            borderRadius: "4px",
                                            alignSelf: "flex-start",
                                        }}
                                    >
                                        Highlight Derived ({lineage.derivedNodes.length})
                                    </button>
                                )}
                                <div style={{ display: "flex", flexWrap: "wrap", gap: "4px" }}>
                                    {lineage.derivedNodes.slice(0, 6).map((nid) => (
                                        <button
                                            key={nid}
                                            onClick={() => onFocusNode?.(nid)}
                                            style={{
                                                fontSize: "10px",
                                                padding: "2px 5px",
                                                background: "#223326",
                                                color: "#b7eb8f",
                                                border: "1px solid #52c41a",
                                                borderRadius: "4px",
                                            }}
                                            title={`Focus ${nid}`}
                                        >
                                            {nid}
                                        </button>
                                    ))}
                                    {lineage.derivedNodes.length > 6 && (
                                        <span style={{ color: "#b7eb8f" }}>
                                            +{lineage.derivedNodes.length - 6} more
                                        </span>
                                    )}
                                </div>
                            </div>
                        )}
                    </div>
                )}

                {showLoopWindow && hasRegions && (
                    <div
                        style={{
                            position: "fixed",
                            inset: 0,
                            zIndex: 10000,
                            background: "rgba(0, 0, 0, 0.58)",
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "center",
                        }}
                        onClick={() => setShowLoopWindow(false)}
                    >
                        <div
                            style={{
                                width: "min(1100px, 92vw)",
                                height: "min(640px, 86vh)",
                                background: "#1d1b20",
                                border: "2px solid #747474",
                                borderRadius: "8px",
                                padding: "12px",
                                display: "flex",
                                flexDirection: "column",
                                overflow: "hidden",
                            }}
                            onClick={(e) => e.stopPropagation()}
                        >
                            <div
                                style={{
                                    display: "flex",
                                    justifyContent: "space-between",
                                    alignItems: "center",
                                    marginBottom: "8px",
                                }}
                            >
                                <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                                    <strong>Subgraph Content ({selectedNode.id})</strong>
                                    {regions.length > 1 &&
                                        regions.map((_r, idx) => (
                                            <button
                                                key={idx}
                                                onClick={() => setActiveRegionIdx(idx)}
                                                style={{
                                                    padding: "3px 8px",
                                                    background:
                                                        activeRegionIdx === idx ? "#533b6e" : "#2c2a30",
                                                    color: "#fff",
                                                    border: "1px solid #666",
                                                    borderRadius: "4px",
                                                    cursor: "pointer",
                                                }}
                                            >
                                                Region {idx + 1}
                                            </button>
                                        ))}
                                </div>
                                <button
                                    className="close-btn"
                                    onClick={() => setShowLoopWindow(false)}
                                >
                                    Close
                                </button>
                            </div>
                            <CytoscapeGraph
                                style={{
                                    width: "100%",
                                    flex: "1 1 0%",
                                    minHeight: 0,
                                    overflow: "hidden",
                                    position: "relative",
                                    border: "2px solid rgb(74, 70, 82)",
                                    borderRadius: "5px",
                                    backgroundColor:
                                        !cytoscapeStylesheet ||
                                        cytoscapeStylesheet === defaultStylesheet
                                            ? "#F8FAFC"
                                            : "#1d1b20",
                                    backgroundImage:
                                        !cytoscapeStylesheet ||
                                        cytoscapeStylesheet === defaultStylesheet
                                            ? "radial-gradient(#cbd5e1 1px, transparent 1px)"
                                            : undefined,
                                    backgroundSize: "18px 18px",
                                }}
                                cytoscapeData={activeSubgraphData}
                                layout={cytoscapeLayout ?? { name: "dagre", rankDir: "LR" }}
                                stylesheet={cytoscapeStylesheet}
                                nodeColor={nodeColor}
                                onNodeSelected={onNodeSelected}
                            />
                        </div>
                    </div>
                )}
            </div>
        </div>
    );
}
