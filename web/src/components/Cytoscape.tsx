/**
 * @file Cytoscape.tsx
 * @description Core graph rendering component wrapping react-cytoscapejs. Manages Cytoscape.js
 * lifecycle, layout execution (fcose, dagre, elk, bfs, grid, concentric), compound node
 * expansion/collapse, radial context menus (cxtmenu), node/edge styling updates, and event handling.
 */

import CytoscapeComponent from "react-cytoscapejs";
import fcose from "cytoscape-fcose";
import cytoscape from "cytoscape";
import { useEffect, useRef, useState, type CSSProperties, type MutableRefObject } from "react";
import dagre from "cytoscape-dagre";
import cxtmenu from "cytoscape-cxtmenu";
import chroma from "chroma-js";
import expandCollapse from "cytoscape-expand-collapse";

import defaultStylesheet from "@/styles/cytoscape/default.ts";
import type { CytoscapeData } from "@/types/Cytoscape.ts";
import { needsAutoLayout } from "@/utils/EditorGraphOps.ts";

// Register core layout and UI plugins eagerly; cytoscape-elk (~1.5 MB) is lazy-loaded on demand.
cytoscape.use(dagre);
cytoscape.use(fcose);
cytoscape.use(cxtmenu);
expandCollapse(cytoscape);

let elkLoadPromise: Promise<void> | null = null;
function ensureElkLoaded(): Promise<void> {
    if (!elkLoadPromise) {
        elkLoadPromise = import("cytoscape-elk").then((mod) => {
            const plugin = (mod as any).default ?? mod;
            cytoscape.use(plugin);
        });
    }
    return elkLoadPromise;
}

// --- HELPER FUNCTIONS ---

/**
 * Tracks currently expanded subgraph region index for each compound operation node.
 * Maps `nodeId` -> `regionIndex`.
 */
const expandedRegionsMap = new Map<string, number>();

/**
 * Generates a human-friendly name for a subgraph region (e.g. If branch or Loop body).
 *
 * @param nodeData - The parent OperationNode's data object
 * @param region - Region data object
 * @param index - Index of the region within the operation's regions array
 * @returns Human-readable label for the region
 */
function getRegionName(nodeData: any, region: any, index: number): string {
    if (region?.name) return region.name;
    if (region?.data?.name) return region.data.name;
    const opType = nodeData?.onnxData?.opType;
    if (opType === "If") {
        return index === 0 ? "then_branch" : index === 1 ? "else_branch" : `branch_${index + 1}`;
    }
    if (opType === "Loop" || opType === "Scan") {
        return index === 0 ? "body" : `region_${index + 1}`;
    }
    return `Region ${index + 1}`;
}

/**
 * Expands a specific subgraph region within a compound node and adjusts the visibility of internal child elements.
 *
 * @param cy - The Cytoscape core instance
 * @param api - The cytoscape-expand-collapse API instance
 * @param nodeId - ID of the parent compound node
 * @param regionIndex - Index of the region to display
 */
function showRegion(cy: cytoscape.Core, api: any, nodeId: string, regionIndex: number) {
    const parentNode = cy.getElementById(nodeId);
    if (!parentNode || parentNode.empty()) return;

    if (api && api.isExpandable(parentNode)) {
        api.expand(parentNode);
    }

    expandedRegionsMap.set(nodeId, regionIndex);

    const children = cy.nodes(`[parent = "${nodeId}"]`);
    children.forEach((child) => {
        const childRegionIdx = child.data("regionIndex");
        if (childRegionIdx === regionIndex || childRegionIdx === undefined) {
            child.style("display", "element");
            child.connectedEdges().forEach((edge) => {
                const srcVis = cy.getElementById(edge.data("source")).style("display") !== "none";
                const tgtVis = cy.getElementById(edge.data("target")).style("display") !== "none";
                if (srcVis && tgtVis) {
                    edge.style("display", "element");
                }
            });
        } else {
            child.style("display", "none");
            child.connectedEdges().style("display", "none");
        }
    });
}

/**
 * Collapses and hides all child regions and elements within a compound node.
 *
 * @param cy - The Cytoscape core instance
 * @param api - The cytoscape-expand-collapse API instance
 * @param nodeId - ID of the parent compound node to collapse
 */
function hideAllRegions(cy: cytoscape.Core, api: any, nodeId: string) {
    const parentNode = cy.getElementById(nodeId);
    if (!parentNode || parentNode.empty()) return;

    expandedRegionsMap.delete(nodeId);

    if (api && api.isCollapsible(parentNode)) {
        api.collapse(parentNode);
    } else {
        const children = cy.nodes(`[parent = "${nodeId}"]`);
        children.style("display", "none");
        children.connectedEdges().style("display", "none");
    }
}

/**
 * Collapses all compound nodes across the entire graph.
 *
 * @param cy - The Cytoscape core instance
 * @param api - The cytoscape-expand-collapse API instance
 */
function handleCollapseAll(cy: cytoscape.Core, api: any) {
    expandedRegionsMap.clear();
    cy.elements().removeStyle("display");
    if (api && typeof api.collapseAll === "function") {
        api.collapseAll({ animate: false });
    }
}

/**
 * Expands all compound nodes across the entire graph.
 *
 * @param cy - The Cytoscape core instance
 * @param api - The cytoscape-expand-collapse API instance
 */
function handleExpandAll(cy: cytoscape.Core, api: any) {
    expandedRegionsMap.clear();
    if (api && typeof api.expandAll === "function") {
        api.expandAll({ animate: false });
    }
    cy.elements().removeStyle("display");
}

/**
 * Initializes interactive radial context menus for nodes, edges, and the canvas background.
 *
 * @param cy - The Cytoscape core instance
 * @param api - The cytoscape-expand-collapse API instance
 * @param editorMode - Boolean flag indicating if editor mode actions (add/edit/delete) should be enabled
 * @param onAddNodeRequested - Callback when user clicks 'Add Node' on canvas
 * @param onEditNodeRequested - Callback when user clicks 'Edit' on a node
 * @param onDeleteNodeRequested - Callback when user clicks 'Delete' on a node
 * @param onDeleteEdgeRequested - Callback when user clicks 'Delete' on an edge
 * @returns Array of initialized cxtmenu plugin instances
 */
const setupContextMenus = (
    cy: cytoscape.Core,
    api: any,
    editorMode: boolean = false,
    onAddNodeRequested?: (pos: any) => void,
    onEditNodeRequested?: (node: any) => void,
    onDeleteNodeRequested?: (nodeId: string) => void,
    onDeleteEdgeRequested?: (edgeId: string) => void
) => {
    let clickedPos = { x: 0, y: 0 };
    cy.on("cxttapstart", (e) => { if (e.position) clickedPos = e.position; });

    const nodeMenu = cy.cxtmenu({
        selector: "node",
        activeFillColor: "#2d293300",
        commands: (ele: any) => {
            const onnxData = ele.data("onnxData");
            const nodeId = ele.id();

            const cmds: any[] = [
                { fillColor: "rgba(64, 67, 75, 0.9)", content: "Log Info", select: (e: any) => console.log("Selected node ID:", e.id()) },
                ...(editorMode ? [
                    { fillColor: "rgba(64, 67, 75, 0.9)", content: "Edit", select: (e: any) => onEditNodeRequested?.(e.data()) },
                    { 
                        fillColor: "rgba(75, 26, 38, 0.9)", 
                        content: "Delete", 
                        select: (e: any) => {
                            const deletedId = e.id();
                            cy.remove(e);
                            onDeleteNodeRequested?.(deletedId);
                        } 
                    },
                ] : []),
            ];

            if (onnxData?.kind === "OperationNode" && Array.isArray(onnxData.regions) && onnxData.regions.length > 1) {
                const currentExpandedIdx = expandedRegionsMap.get(nodeId);

                onnxData.regions.forEach((region: any, idx: number) => {
                    const regionName = getRegionName(ele.data(), region, idx);
                    const isThisExpanded = currentExpandedIdx === idx;

                    if (isThisExpanded) {
                        cmds.push({
                            fillColor: "rgba(46, 117, 89, 0.9)",
                            content: `Collapse ${regionName}`,
                            select: () => hideAllRegions(cy, api, nodeId),
                        });
                    } else {
                        cmds.push({
                            fillColor: "rgba(46, 89, 117, 0.9)",
                            content: `Expand ${regionName}`,
                            select: () => showRegion(cy, api, nodeId, idx),
                        });
                    }
                });
            } else {
                if (api?.isCollapsible(ele)) {
                    cmds.push({ fillColor: "rgba(64, 67, 75, 0.9)", content: "Collapse", select: (e: any) => api.collapse(e) });
                }
                if (api?.isExpandable(ele)) {
                    cmds.push({ fillColor: "rgba(64, 67, 75, 0.9)", content: "Expand", select: (e: any) => api.expand(e) });
                }
            }

            return cmds;
        }
    });

    const edgeMenu = cy.cxtmenu({
        selector: "edge",
        activeFillColor: "#2d293300",
        commands: (_ele: any) => {
            const cmds: any[] = [
                {
                    fillColor: "rgba(64, 67, 75, 0.9)",
                    content: "Log Info",
                    select: (e: any) => console.log("Selected edge ID:", e.id())
                },
                ...(editorMode ? [
                    {
                        fillColor: "rgba(75, 26, 38, 0.9)",
                        content: "Delete",
                        select: (e: any) => {
                            const deletedId = e.id();
                            cy.remove(e);
                            onDeleteEdgeRequested?.(deletedId);
                        }
                    }
                ] : []),
            ];
            return cmds;
        }
    });

    const coreMenu = cy.cxtmenu({
        selector: "core",
        activeFillColor: "#533b6e00",
        commands: [
            ...(editorMode ? [
                { fillColor: "rgba(32, 70, 92, 0.79)", content: "＋ Add Node", select: () => onAddNodeRequested?.(clickedPos) },
            ] : []),
            { fillColor: "rgba(64, 67, 75, 0.9)", content: "Expand All", select: () => handleExpandAll(cy, api) },
            { fillColor: "rgba(64, 67, 75, 0.9)", content: "Collapse All", select: () => handleCollapseAll(cy, api) }
        ]
    });

    return [nodeMenu, edgeMenu, coreMenu];
};

/**
 * Updates dynamic styling on the Cytoscape graph (node background colors, highlight for selected node).
 *
 * @param cy - The Cytoscape core instance
 * @param options - Style parameters including active stylesheet, base nodeColor, and selectedNodeId
 */
const updateStyles = (
    cy: cytoscape.Core,
    { stylesheet, nodeColor, selectedNodeId, highlightedNodeIds = [], errorNodeIds = [] }: any,
) => {
    const isDotDefault = !stylesheet || stylesheet === defaultStylesheet;
    cy.nodes().removeStyle("background-color");
    cy.nodes().removeStyle("color");
    cy.nodes().removeStyle("border-color");
    cy.nodes().removeStyle("border-width");
    if (isDotDefault && nodeColor) {
        cy.nodes().style("background-color", nodeColor);
        const textContrast = chroma(nodeColor).luminance() > 0.45 ? "#0F172A" : "#FFFFFF";
        cy.nodes().style("color", textContrast);
    }
    if (Array.isArray(highlightedNodeIds) && highlightedNodeIds.length > 0) {
        for (const nid of highlightedNodeIds) {
            const ele = cy.getElementById(nid);
            if (ele?.nonempty()) {
                ele.style("border-color", "#0284C7");
                ele.style("border-width", 4);
                if (!isDotDefault) {
                    const baseColor = nodeColor || ele.style("background-color") || "#533b6e";
                    ele.style("background-color", chroma(baseColor).brighten(0.8).hex());
                } else {
                    ele.style("background-color", "#BAE6FD");
                }
            }
        }
    }
    if (Array.isArray(errorNodeIds) && errorNodeIds.length > 0) {
        for (const nid of errorNodeIds) {
            const ele = cy.getElementById(nid);
            if (ele?.nonempty()) {
                ele.style("background-color", isDotDefault ? "#FECACA" : "#6e1c26");
                ele.style("border-color", "#DC2626");
                ele.style("border-width", 4);
            }
        }
    }
    if (selectedNodeId) {
        const selected = cy.getElementById(selectedNodeId);
        if (selected?.nonempty()) {
            selected.style("border-color", "#D97706");
            selected.style("border-width", 3.5);
            if (!isDotDefault) {
                const baseColor = nodeColor || selected.style("background-color") || "#533b6e";
                selected.style("background-color", chroma(baseColor).brighten(1.2).hex());
            }
        }
    }
};

export interface CanvasActionsHandle {
    fit: () => void;
    zoomIn: () => void;
    zoomOut: () => void;
    expandAll: () => void;
    collapseAll: () => void;
    autoLayout: () => void;
    getNodePositions: () => Record<string, { x: number; y: number }>;
}

// --- MAIN COMPONENT ---

/**
 * Properties for the CytoscapeGraph component.
 */
type Props = {
    /** CSS styling container options */
    style: CSSProperties;
    /** The Cytoscape graph data payload containing nodes and edges */
    cytoscapeData: CytoscapeData | null;
    /** Layout options specification (e.g. fcose, dagre, elk) */
    layout: cytoscape.LayoutOptions;
    /** Active Cytoscape CSS stylesheet */
    stylesheet?: any;
    /** Base color used for node backgrounds */
    nodeColor?: string;
    /** Currently selected node ID for visual highlight */
    selectedNodeId?: string | null;
    /** Optional list of node IDs to highlight (search / lineage / op breakdown) */
    highlightedNodeIds?: string[];
    /** Optional list of node IDs failing Editor Mode validation (highlighted in red) */
    errorNodeIds?: string[];
    /** Imperative focus/zoom request targeting a specific node ID */
    focusRequest?: { nodeId: string; seq: number } | null;
    /** Ref populated with imperative canvas actions (fit, zoom, expandAll, collapseAll) */
    canvasActionsRef?: MutableRefObject<CanvasActionsHandle | null>;
    /** Callback fired when a node is tapped/selected */
    onNodeSelected?: (node: any, pos: { x: number; y: number }) => void;
    /** Callback fired when an edge is tapped/selected */
    onEdgeSelected?: (edge: any, pos: { x: number; y: number }) => void;
    /** Callback fired when user requests adding a node at a canvas position */
    onAddNodeRequested?: (pos: { x: number; y: number }) => void;
    /** Callback fired when user requests editing a specific node */
    onEditNodeRequested?: (node: any) => void;
    /** Callback fired when user requests deleting a specific node */
    onDeleteNodeRequested?: (nodeId: string) => void;
    /** Callback fired when user requests deleting a specific edge */
    onDeleteEdgeRequested?: (edgeId: string) => void;
    /** Flag indicating whether editor mode is currently active */
    editorMode?: boolean;
};


/**
 * Interactive Cytoscape graph canvas component for ONNX computation graph exploration and editing.
 *
 * @param props - Component properties (styling, data, layout, callbacks, editorMode flag)
 * @returns JSX element containing the Cytoscape canvas container
 */
export default function CytoscapeGraph({
    style,
    cytoscapeData,
    layout,
    stylesheet,
    nodeColor,
    selectedNodeId,
    highlightedNodeIds = [],
    errorNodeIds = [],
    focusRequest = null,
    canvasActionsRef,
    onNodeSelected,
    onEdgeSelected,
    onAddNodeRequested,
    onEditNodeRequested,
    onDeleteNodeRequested,
    onDeleteEdgeRequested,
    editorMode = false,
}: Props) {
    const cyRef = useRef<cytoscape.Core | null>(null);
    const apiRef = useRef<any>(null);
    const containerRef = useRef<HTMLDivElement | null>(null);
    const [cyInstance, setCyInstance] = useState<cytoscape.Core | null>(null);

    // Remount CytoscapeComponent cleanly whenever a new backend graph payload arrives in
    // Visualizer Mode so cytoscape-expand-collapse never leaks collapsed state across Reset/Reload/Pipeline.
    const mountKeyRef = useRef(0);
    const lastDataForKeyRef = useRef<CytoscapeData | null>(null);
    if (!editorMode && cytoscapeData !== lastDataForKeyRef.current) {
        lastDataForKeyRef.current = cytoscapeData;
        mountKeyRef.current += 1;
    }
    const mountKey = mountKeyRef.current;

    // Helper to safely fetch the instance without rewriting checks
    const getCy = () => cyRef.current && !cyRef.current.destroyed() ? cyRef.current : null;

    // 1. Resize Observer
    useEffect(() => {
        if (!containerRef.current) return;
        const observer = new ResizeObserver(() => {
            getCy()?.resize();
            getCy()?.fit();
        });
        observer.observe(containerRef.current);
        return () => observer.disconnect();
    }, []);

    // 2. Deterministic Expand/Collapse initialization, auto-collapse, layout, and fit
    useEffect(() => {
        const cy = cyInstance && !cyInstance.destroyed() ? cyInstance : null;
        if (!cy || !cytoscapeData) return;

        if (!apiRef.current || apiRef.current.__cy !== cy) {
            const api = (cy as any).expandCollapse({
                layoutBy: null,
                animate: false,
                cueEnabled: false,
            });
            api.__cy = cy;
            apiRef.current = api;
        }

        let cancelled = false;
        const runSelectedLayout = () => {
            if (cancelled || cy.destroyed()) return;
            const layoutRunner = cy.layout(layout);
            layoutRunner.run();
            cy.fit(undefined, 28);
        };

        if (!editorMode) {
            expandedRegionsMap.clear();
            try {
                if (apiRef.current && cy.nodes(":parent").length > 0) {
                    apiRef.current.collapseAll({ animate: false });
                }
            } catch {
                // Ignore expand-collapse edge cases on graphs without compound parents
            }
            if (layout.name === "elk") {
                void ensureElkLoaded().then(runSelectedLayout);
            } else {
                runSelectedLayout();
            }
            return () => {
                cancelled = true;
            };
        }

        // In Editor Mode, check whether nodes are stacked/unpositioned (e.g. right after backend compile)
        const liveCoords = new Set<string>();
        const leafNodes = cy.nodes().filter((n) => !n.isParent());
        leafNodes.forEach((n) => {
            const p = n.position();
            liveCoords.add(`${Math.round(p.x)},${Math.round(p.y)}`);
        });
        const liveStacked =
            leafNodes.length > 1 && liveCoords.size <= Math.max(1, Math.floor(leafNodes.length / 2));

        if (needsAutoLayout(cytoscapeData) || liveStacked) {
            if (layout.name === "elk") {
                void ensureElkLoaded().then(runSelectedLayout);
            } else {
                runSelectedLayout();
            }
        }
        return () => {
            cancelled = true;
        };
    }, [cyInstance, cytoscapeData, layout, editorMode]);

    // 3. Styling updates
    useEffect(() => {
        const cy = cyInstance && !cyInstance.destroyed() ? cyInstance : null;
        if (cy && cytoscapeData) {
            updateStyles(cy, { stylesheet, nodeColor, selectedNodeId, highlightedNodeIds, errorNodeIds });
            cy.resize();
        }
    }, [nodeColor, selectedNodeId, highlightedNodeIds, errorNodeIds, cytoscapeData, stylesheet, cyInstance]);

    // 3b. Imperative canvas action handle (Fit / Zoom / Expand / Collapse)
    useEffect(() => {
        if (!canvasActionsRef) return;
        const cy = cyInstance && !cyInstance.destroyed() ? cyInstance : null;
        if (!cy) {
            canvasActionsRef.current = null;
            return;
        }
        canvasActionsRef.current = {
            fit: () => cy.fit(undefined, 28),
            zoomIn: () =>
                cy.zoom({
                    level: Math.min(cy.maxZoom(), cy.zoom() * 1.25),
                    renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 },
                }),
            zoomOut: () =>
                cy.zoom({
                    level: Math.max(cy.minZoom(), cy.zoom() / 1.25),
                    renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 },
                }),
            expandAll: () => {
                handleExpandAll(cy, apiRef.current);
                cy.layout(layout).run();
                cy.fit(undefined, 28);
            },
            collapseAll: () => {
                handleCollapseAll(cy, apiRef.current);
                cy.layout(layout).run();
                cy.fit(undefined, 28);
            },
            autoLayout: () => {
                const run = () => {
                    if (cy.destroyed()) return;
                    cy.layout(layout).run();
                    cy.fit(undefined, 28);
                };
                if (layout.name === "elk") {
                    void ensureElkLoaded().then(run);
                } else {
                    run();
                }
            },
            getNodePositions: () => {
                const positions: Record<string, { x: number; y: number }> = {};
                cy.nodes().forEach((n) => {
                    if (!n.isParent()) {
                        const p = n.position();
                        positions[n.id()] = { x: Math.round(p.x), y: Math.round(p.y) };
                    }
                });
                return positions;
            },
        };
        return () => {
            canvasActionsRef.current = null;
        };
    }, [cyInstance, canvasActionsRef, layout]);

    // 3c. Imperative focus / jump-to-node (expands collapsed ancestor if needed)
    useEffect(() => {
        if (!focusRequest) return;
        const cy = cyInstance && !cyInstance.destroyed() ? cyInstance : null;
        if (!cy) return;

        let target = cy.getElementById(focusRequest.nodeId);
        const existsInGraph = Boolean(
            cytoscapeData?.elements?.nodes?.some(
                (n: any) => n?.data?.id === focusRequest.nodeId,
            ),
        );
        if (target.empty() && existsInGraph && apiRef.current) {
            // Node exists in graph but is hidden inside a collapsed Loop/If parent
            const collapsed = cy.nodes(".cy-expand-collapse-collapsed-node");
            if (collapsed.nonempty()) {
                handleExpandAll(cy, apiRef.current);
                cy.layout(layout).run();
                target = cy.getElementById(focusRequest.nodeId);
            }
        }
        if (target.nonempty()) {
            cy.animate({
                center: { eles: target },
                zoom: Math.max(cy.zoom(), 1.1),
                duration: 240,
            });
        }
    }, [focusRequest, cyInstance, layout]);

    // 4. Events & Context Menus
    useEffect(() => {
        const cy = cyInstance && !cyInstance.destroyed() ? cyInstance : null;
        if (!cy || !cytoscapeData) return;

        let pendingTapTimer: ReturnType<typeof setTimeout> | null = null;
        let lastTappedNodeId: string | null = null;
        let lastTapTime = 0;
        let lastToggledNodeId: string | null = null;
        let lastToggledAt = 0;

        const clearPendingTap = () => {
            if (pendingTapTimer !== null) {
                clearTimeout(pendingTapTimer);
                pendingTapTimer = null;
            }
        };

        const toggleCompoundNode = (ele: any): boolean => {
            if (!apiRef.current) return false;
            const nodeId = ele.id();
            const now = Date.now();
            // Prevent tap + native dbltap from double-toggling the same node back and forth
            if (lastToggledNodeId === nodeId && now - lastToggledAt < 450) {
                return false;
            }
            const onnxData = ele.data("onnxData");
            const isMultiRegion =
                onnxData?.kind === "OperationNode" &&
                Array.isArray(onnxData.regions) &&
                onnxData.regions.length > 1;

            let toggled = false;
            if (isMultiRegion) {
                if (expandedRegionsMap.has(nodeId)) {
                    hideAllRegions(cy, apiRef.current, nodeId);
                } else {
                    showRegion(cy, apiRef.current, nodeId, 0);
                }
                toggled = true;
            } else if (apiRef.current.isExpandable(ele)) {
                apiRef.current.expand(ele, { animate: false });
                toggled = true;
            } else if (apiRef.current.isCollapsible(ele)) {
                apiRef.current.collapse(ele, { animate: false });
                toggled = true;
            }

            if (toggled) {
                if (layout.name !== "elk") {
                    cy.layout(layout).run();
                    cy.fit(undefined, 28);
                }
                lastToggledNodeId = nodeId;
                lastToggledAt = Date.now();
            }
            return toggled;
        };

        const onNodeTap = (e: any) => {
            if (!e.target?.isNode?.()) return;
            const ele = e.target;
            const nodeId = ele.id();
            const onnxData = ele.data("onnxData");
            const isCompoundCapable =
                Boolean(apiRef.current?.isExpandable(ele)) ||
                Boolean(apiRef.current?.isCollapsible(ele)) ||
                (onnxData?.kind === "OperationNode" &&
                    Array.isArray(onnxData.regions) &&
                    onnxData.regions.length > 0);

            const now = Date.now();
            if (isCompoundCapable && lastTappedNodeId === nodeId && now - lastTapTime < 350) {
                // Rapid 2nd click on a Loop/If node: cancel single-click popup and toggle ONCE
                clearPendingTap();
                lastTappedNodeId = null;
                lastTapTime = 0;
                toggleCompoundNode(ele);
                return;
            }

            lastTappedNodeId = nodeId;
            lastTapTime = now;

            if (!onNodeSelected) return;
            const rect = containerRef.current?.getBoundingClientRect();
            const pos = e.renderedPosition;
            const screenPos = rect ? { x: rect.left + pos.x, y: rect.top + pos.y } : { x: 10, y: 10 };
            const nodeData = ele.data();

            if (isCompoundCapable) {
                // Delay NodePopup briefly so a 2nd click isn't intercepted by NodePopup's full-screen backdrop
                clearPendingTap();
                pendingTapTimer = setTimeout(() => {
                    pendingTapTimer = null;
                    onNodeSelected(nodeData, screenPos);
                }, 260);
            } else {
                onNodeSelected(nodeData, screenPos);
            }
        };
        cy.on("tap", "node", onNodeTap);

        const onNodeDblTap = (e: any) => {
            if (!e.target?.isNode?.()) return;
            clearPendingTap();
            lastTappedNodeId = null;
            lastTapTime = 0;
            toggleCompoundNode(e.target);
        };
        cy.on("dbltap", "node", onNodeDblTap);

        const onEdgeTap = (e: any) => {
            if (!e.target?.isEdge?.() || !onEdgeSelected) return;
            const rect = containerRef.current?.getBoundingClientRect();
            const pos = e.renderedPosition;
            if (onEdgeSelected) {
                onEdgeSelected(e.target.data(), rect ? { x: rect.left + pos.x, y: rect.top + pos.y } : { x: 10, y: 10 });
            }
        };
        cy.on("tap", "edge", onEdgeTap);

        const menus = setupContextMenus(cy, apiRef.current, editorMode, onAddNodeRequested, onEditNodeRequested, onDeleteNodeRequested, onDeleteEdgeRequested);

        return () => {
            clearPendingTap();
            cy.off("tap", "node", onNodeTap);
            cy.off("dbltap", "node", onNodeDblTap);
            cy.off("tap", "edge", onEdgeTap);
            menus.forEach(m => m.destroy());
        };
    }, [cyInstance, cytoscapeData, editorMode, layout, onNodeSelected, onEdgeSelected, onAddNodeRequested, onEditNodeRequested, onDeleteNodeRequested, onDeleteEdgeRequested]);

    return (
        <div style={style} ref={containerRef}>
            {cytoscapeData && (
                <CytoscapeComponent
                    key={mountKey}
                    elements={CytoscapeComponent.normalizeElements(cytoscapeData.elements as any)}
                    style={{ width: "100%", height: "100%" }}
                    stylesheet={stylesheet || defaultStylesheet}
                    layout={
                        editorMode || layout.name === "elk" ? { name: "preset" } : layout
                    }
                    cy={(cy) => {
                        if (cyRef.current !== cy) {
                            cyRef.current = cy;
                            apiRef.current = null;
                            setCyInstance(cy);
                        }
                    }}
                />
            )}
        </div>
    );
}