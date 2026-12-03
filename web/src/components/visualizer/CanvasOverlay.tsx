/**
 * @file CanvasOverlay.tsx
 * @description Floating canvas HUD providing Find Node search & jump, active highlight
 * indicator, quick zoom/fit/expand/collapse controls, and a collapsible Legend + Op Histogram
 * (clicking an op type highlights all matching nodes on the canvas).
 */

import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import type { CytoscapeData } from "@/types/Cytoscape.ts";
import type { GraphMetrics } from "@/types/Onnx.ts";

interface CanvasOverlayProps {
    cytoscapeData: CytoscapeData | null;
    metrics?: GraphMetrics | null;
    highlightedNodeIds: string[];
    onClearHighlight: () => void;
    onFocusNode: (nodeId: string) => void;
    onHighlightNodes: (nodeIds: string[]) => void;
    onFit: () => void;
    onZoomIn: () => void;
    onZoomOut: () => void;
    onExpandAll: () => void;
    onCollapseAll: () => void;
}

interface SearchItem {
    id: string;
    subtitle: string;
    opType?: string;
}

const LEGEND_ITEMS: Array<{ label: string; fill: string; border: string }> = [
    { label: "Input", fill: "#DCFCE7", border: "#15803D" },
    { label: "Output", fill: "#FEE2E2", border: "#B91C1C" },
    { label: "Compute Op", fill: "#DBEAFE", border: "#1D4ED8" },
    { label: "Data Movement", fill: "#EDE9FE", border: "#6D28D9" },
    { label: "Loop / Control", fill: "#FEF3C7", border: "#B45309" },
    { label: "Loop Region", fill: "#FFFBEB", border: "#D97706" },
    { label: "RegionArg", fill: "#CCFBF1", border: "#0F766E" },
    { label: "Constant", fill: "#F1F5F9", border: "#64748B" },
    { label: "Intermediate", fill: "#F8FAFC", border: "#94A3B8" },
];

const hudBtnStyle: CSSProperties = {
    padding: "4px 8px",
    fontSize: "11px",
    fontWeight: 600,
    background: "rgba(32, 30, 39, 0.92)",
    color: "#e5e5e7",
    border: "1px solid #5f5c66",
    borderRadius: "6px",
    cursor: "pointer",
};

export default function CanvasOverlay({
    cytoscapeData,
    metrics,
    highlightedNodeIds,
    onClearHighlight,
    onFocusNode,
    onHighlightNodes,
    onFit,
    onZoomIn,
    onZoomOut,
    onExpandAll,
    onCollapseAll,
}: CanvasOverlayProps) {
    const [query, setQuery] = useState("");
    const [searchFocused, setSearchFocused] = useState(false);
    const [showLegend, setShowLegend] = useState(false);
    const searchInputRef = useRef<HTMLInputElement | null>(null);

    // Ctrl+F / '/' focuses the Find Node box; Escape clears highlight
    useEffect(() => {
        const onKeyDown = (e: KeyboardEvent) => {
            const tag = (e.target as HTMLElement | null)?.tagName;
            const isTyping = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
            if (((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "f") || (!isTyping && e.key === "/")) {
                e.preventDefault();
                searchInputRef.current?.focus();
                searchInputRef.current?.select();
            } else if (e.key === "Escape" && !isTyping && highlightedNodeIds.length > 0) {
                onClearHighlight();
            }
        };
        window.addEventListener("keydown", onKeyDown);
        return () => window.removeEventListener("keydown", onKeyDown);
    }, [highlightedNodeIds.length, onClearHighlight]);

    const searchableNodes = useMemo<SearchItem[]>(() => {
        const nodes = cytoscapeData?.elements?.nodes ?? [];
        return nodes
            .map((raw: any): SearchItem | null => {
                const id = raw?.data?.id;
                if (!id) return null;
                const onnx = raw?.data?.onnxData;
                if (!onnx) return { id, subtitle: "node" };
                if (onnx.kind === "OperationNode") {
                    const meta = onnx.loopSemanticMeta ?? onnx.metadata?.loopSemantics;
                    const tag = meta?.granularity ? ` [${meta.granularity}]` : "";
                    return {
                        id,
                        subtitle: `${onnx.opType}${tag}`,
                        opType: onnx.opType,
                    };
                }
                if (onnx.kind === "TensorNode") {
                    return { id, subtitle: `tensor (${onnx.tensorType})` };
                }
                if (onnx.kind === "ConstantNode") {
                    return { id, subtitle: "constant" };
                }
                if (onnx.kind === "RegionArgumentNode") {
                    return { id, subtitle: `arg#${onnx.index}` };
                }
                return { id, subtitle: String(onnx.kind ?? "node") };
            })
            .filter((x): x is SearchItem => x !== null);
    }, [cytoscapeData]);

    const matches = useMemo(() => {
        const q = query.trim().toLowerCase();
        if (!q) return [];
        return searchableNodes
            .filter(
                (item) =>
                    item.id.toLowerCase().includes(q) || item.subtitle.toLowerCase().includes(q),
            )
            .slice(0, 12);
    }, [query, searchableNodes]);

    const sortedOps = useMemo(() => {
        const counts = metrics?.opCountsByType ?? {};
        return Object.entries(counts).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    }, [metrics]);

    const handleHighlightOpType = (opType: string) => {
        const matchingIds = searchableNodes
            .filter((n) => n.opType === opType)
            .map((n) => n.id);
        if (matchingIds.length > 0) {
            onHighlightNodes(matchingIds);
        }
    };

    const handlePickMatch = (item: SearchItem) => {
        onFocusNode(item.id);
        setSearchFocused(false);
    };

    return (
        <>
            {/* Top-left: Find Node + Highlight indicator */}
            <div
                style={{
                    position: "absolute",
                    top: "20px",
                    left: "20px",
                    zIndex: 1200,
                    display: "flex",
                    flexDirection: "column",
                    gap: "6px",
                    pointerEvents: "none",
                }}
            >
                <div
                    style={{
                        display: "flex",
                        alignItems: "center",
                        gap: "6px",
                        pointerEvents: "auto",
                    }}
                >
                    <div style={{ position: "relative", width: "240px" }}>
                        <input
                            ref={searchInputRef}
                            name="findNode"
                            type="text"
                            value={query}
                            placeholder="Find node (Ctrl+F)..."
                            onFocus={() => setSearchFocused(true)}
                            onBlur={() => setTimeout(() => setSearchFocused(false), 160)}
                            onChange={(e) => setQuery(e.target.value)}
                            onKeyDown={(e) => {
                                if (e.key === "Enter" && matches.length > 0) {
                                    handlePickMatch(matches[0]);
                                } else if (e.key === "Escape") {
                                    setQuery("");
                                    setSearchFocused(false);
                                }
                            }}
                            style={{
                                width: "100%",
                                padding: "6px 26px 6px 10px",
                                fontSize: "12px",
                                background: "rgba(25, 24, 31, 0.94)",
                                color: "#ffffff",
                                border: "1px solid #5f5c66",
                                borderRadius: "6px",
                                outline: "none",
                            }}
                        />
                        {query && (
                            <button
                                onClick={() => setQuery("")}
                                style={{
                                    position: "absolute",
                                    right: "4px",
                                    top: "50%",
                                    transform: "translateY(-50%)",
                                    background: "transparent",
                                    border: "none",
                                    color: "#9f9da7",
                                    padding: "0 4px",
                                    fontSize: "13px",
                                }}
                                title="Clear search"
                            >
                                ×
                            </button>
                        )}

                        {searchFocused && matches.length > 0 && (
                            <div
                                style={{
                                    position: "absolute",
                                    top: "calc(100% + 4px)",
                                    left: 0,
                                    right: 0,
                                    maxHeight: "240px",
                                    overflowY: "auto",
                                    background: "#1c1b23",
                                    border: "1px solid #5f5c66",
                                    borderRadius: "6px",
                                    boxShadow: "0 6px 20px rgba(0,0,0,0.45)",
                                }}
                            >
                                {matches.map((item) => (
                                    <button
                                        key={item.id}
                                        onMouseDown={(e) => {
                                            e.preventDefault();
                                            handlePickMatch(item);
                                        }}
                                        style={{
                                            width: "100%",
                                            textAlign: "left",
                                            background: "transparent",
                                            border: "none",
                                            borderBottom: "1px solid #2d2b36",
                                            borderRadius: 0,
                                            padding: "6px 8px",
                                            fontSize: "11px",
                                            display: "flex",
                                            justifyContent: "space-between",
                                            gap: "8px",
                                        }}
                                    >
                                        <span
                                            style={{
                                                overflow: "hidden",
                                                textOverflow: "ellipsis",
                                                whiteSpace: "nowrap",
                                                color: "#fff",
                                            }}
                                        >
                                            {item.id}
                                        </span>
                                        <span style={{ color: "#87e8de", flexShrink: 0 }}>
                                            {item.subtitle}
                                        </span>
                                    </button>
                                ))}
                            </div>
                        )}
                    </div>

                    {highlightedNodeIds.length > 0 && (
                        <div
                            style={{
                                display: "inline-flex",
                                alignItems: "center",
                                gap: "6px",
                                background: "rgba(24, 54, 78, 0.94)",
                                border: "1px solid #40a9ff",
                                borderRadius: "6px",
                                padding: "4px 8px",
                                fontSize: "11px",
                                color: "#bae7ff",
                            }}
                        >
                            <span>Highlighted: {highlightedNodeIds.length}</span>
                            <button
                                onClick={onClearHighlight}
                                style={{
                                    background: "transparent",
                                    border: "none",
                                    color: "#fff",
                                    padding: "0 2px",
                                    fontSize: "12px",
                                }}
                                title="Clear highlight"
                            >
                                ×
                            </button>
                        </div>
                    )}
                </div>
            </div>

            {/* Bottom-left: Quick Canvas Controls + Op Breakdown / Legend */}
            <div
                style={{
                    position: "absolute",
                    bottom: "22px",
                    left: "20px",
                    zIndex: 1200,
                    display: "flex",
                    flexDirection: "column",
                    alignItems: "flex-start",
                    gap: "8px",
                    pointerEvents: "none",
                }}
            >
                {showLegend && (
                    <div
                        style={{
                            pointerEvents: "auto",
                            width: "260px",
                            maxHeight: "320px",
                            overflowY: "auto",
                            background: "rgba(24, 23, 30, 0.96)",
                            border: "1px solid #5f5c66",
                            borderRadius: "8px",
                            padding: "10px",
                            fontSize: "11px",
                            color: "#e5e5e7",
                            display: "flex",
                            flexDirection: "column",
                            gap: "8px",
                            boxShadow: "0 6px 20px rgba(0,0,0,0.45)",
                        }}
                    >
                        <div>
                            <strong style={{ color: "#d3adf7" }}>Node Color Legend</strong>
                            <div
                                style={{
                                    display: "grid",
                                    gridTemplateColumns: "1fr 1fr",
                                    gap: "4px",
                                    marginTop: "6px",
                                }}
                            >
                                {LEGEND_ITEMS.map((item) => (
                                    <div
                                        key={item.label}
                                        style={{ display: "flex", alignItems: "center", gap: "5px" }}
                                    >
                                        <span
                                            style={{
                                                width: "11px",
                                                height: "11px",
                                                borderRadius: "3px",
                                                backgroundColor: item.fill,
                                                border: `1.5px solid ${item.border}`,
                                                flexShrink: 0,
                                            }}
                                        />
                                        <span>{item.label}</span>
                                    </div>
                                ))}
                            </div>
                        </div>

                        {sortedOps.length > 0 && (
                            <div>
                                <strong style={{ color: "#87e8de" }}>
                                    Op Breakdown (click to highlight)
                                </strong>
                                <div
                                    style={{
                                        display: "flex",
                                        flexDirection: "column",
                                        gap: "3px",
                                        marginTop: "5px",
                                    }}
                                >
                                    {sortedOps.map(([opType, count]) => (
                                        <button
                                            key={opType}
                                            onClick={() => handleHighlightOpType(opType)}
                                            style={{
                                                display: "flex",
                                                justifyContent: "space-between",
                                                padding: "3px 6px",
                                                fontSize: "11px",
                                                background: "#23212c",
                                                border: "1px solid #3c3948",
                                                borderRadius: "4px",
                                                color: "#e5e5e7",
                                            }}
                                        >
                                            <span>{opType}</span>
                                            <span style={{ color: "#ffc400", fontWeight: 700 }}>
                                                {count}
                                            </span>
                                        </button>
                                    ))}
                                </div>
                            </div>
                        )}
                    </div>
                )}

                <div style={{ display: "flex", gap: "5px", flexWrap: "wrap", pointerEvents: "auto" }}>
                    <button style={hudBtnStyle} onClick={onFit} title="Fit graph to viewport">
                        Fit
                    </button>
                    <button style={hudBtnStyle} onClick={onZoomIn} title="Zoom in">
                        +
                    </button>
                    <button style={hudBtnStyle} onClick={onZoomOut} title="Zoom out">
                        −
                    </button>
                    <button
                        style={hudBtnStyle}
                        onClick={onExpandAll}
                        title="Expand all nested Loop / If regions"
                    >
                        Expand All
                    </button>
                    <button
                        style={hudBtnStyle}
                        onClick={onCollapseAll}
                        title="Collapse all nested Loop / If regions"
                    >
                        Collapse All
                    </button>
                    <button
                        style={{
                            ...hudBtnStyle,
                            borderColor: showLegend ? "#b37feb" : "#5f5c66",
                            background: showLegend ? "#3e2e57" : "rgba(32, 30, 39, 0.92)",
                        }}
                        onClick={() => setShowLegend((v) => !v)}
                        title="Toggle color legend and operation count breakdown"
                    >
                        Ops &amp; Legend
                    </button>
                </div>
            </div>

            {/* Bottom-right: subtle interaction hint */}
            <div
                style={{
                    position: "absolute",
                    bottom: "14px",
                    right: "16px",
                    zIndex: 1100,
                    pointerEvents: "none",
                    fontSize: "10px",
                    color: "#64748B",
                    background: "rgba(248, 250, 252, 0.82)",
                    border: "1px solid rgba(148, 163, 184, 0.35)",
                    borderRadius: "6px",
                    padding: "3px 8px",
                }}
            >
                Click node to inspect · Double-click Loop to expand/collapse · Ctrl+F to find
            </div>
        </>
    );
}
