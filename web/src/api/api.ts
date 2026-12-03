/**
 * @file api.ts
 * @description Frontend REST API client and graph helpers for communicating with the
 * standalone ONNX-Flow Explorer backend server using relative `/api/...` routes.
 */

import type { CytoscapeData } from "@/types/Cytoscape.ts";
import type {
    ExplorerConfig,
    ExplorerGraphState,
    ExplorerHistoryStepSummary,
    ExplorerPassRunResult,
    ExplorerPipelineRunResult,
    ExplorerSnapshot,
    NodeLineageResponse,
    SampleWorkloadInfo,
    SchemaCatalog,
    ValidationReport,
    VerificationReport,
} from "@/types/Onnx.ts";

export interface StartSessionResponse extends ExplorerGraphState {
    success: boolean;
    sessionId: string;
    name: string;
    message?: string;
}

export interface TransformationOpportunity {
    id: string;
    description: string;
    recipeName: string;
    targetNodeId: string;
}

export interface ServerFileInfo {
    name: string;
    size: number;
    lastModified: string;
    kind?: "file";
}

export interface AvailableFilesResponse {
    files: ServerFileInfo[];
    samples: SampleWorkloadInfo[];
}

let cachedSchemas: SchemaCatalog = {
    ops: [],
    dataTypes: [],
    attributeTypes: [],
    targetProfiles: [],
    schedulePresets: ["none", "flat-loops", "sfu-loops", "cgra-tiled"],
    passes: [],
};
let schemasLoaded = false;
let schemasPromise: Promise<SchemaCatalog> | null = null;

/** Returns the most recently fetched schema catalog (synchronous access for editor widgets). */
export function getCachedSchemas(): SchemaCatalog {
    return cachedSchemas;
}

/** Fetches and caches operator schemas, target profiles, and pass names from `/api/schemas`. */
export async function fetchSchemas(): Promise<SchemaCatalog> {
    if (schemasLoaded) return cachedSchemas;
    if (schemasPromise) return schemasPromise;

    schemasPromise = fetch("/api/schemas")
        .then(async (res) => {
            if (!res.ok) throw new Error(`Failed to fetch /api/schemas (${res.status})`);
            const data = await res.json();
            cachedSchemas = {
                ops: Array.isArray(data.ops) ? data.ops : [],
                dataTypes: Array.isArray(data.dataTypes) ? data.dataTypes : [],
                attributeTypes: Array.isArray(data.attributeTypes) ? data.attributeTypes : [],
                targetProfiles: Array.isArray(data.targetProfiles) ? data.targetProfiles : [],
                schedulePresets: Array.isArray(data.schedulePresets)
                    ? data.schedulePresets
                    : cachedSchemas.schedulePresets,
                passes: Array.isArray(data.passes) ? data.passes : [],
            };
            schemasLoaded = true;
            return cachedSchemas;
        })
        .catch((err) => {
            schemasPromise = null;
            throw err;
        });

    return schemasPromise;
}

/**
 * Recursively flattens nested ONNX OperationNode regions (Loop bodies, If branches) into
 * Cytoscape compound nodes with parent-child relationships.
 */
export function regionsToCompoundNodes(graphData: any): CytoscapeData {
    if (!graphData || !graphData.elements || !Array.isArray(graphData.elements.nodes)) {
        return graphData;
    }

    // Deep-clone top-level arrays so Cytoscape / expand-collapse in-place edge mutations
    // can never corrupt nested `onnxData.regions[i].elements` snapshots.
    const allNodes = graphData.elements.nodes.map((n: any) => structuredClone(n));
    const allEdges = (graphData.elements.edges || []).map((e: any) => structuredClone(e));
    const existingNodeIds = new Set<string>(
        allNodes.map((n: any) => n.data?.id).filter(Boolean),
    );
    const existingEdgeIds = new Set<string>(
        allEdges.map((e: any) => e.data?.id).filter(Boolean),
    );

    function extractRegions(nodes: any[]) {
        for (const node of nodes) {
            const onnxData = node?.data?.onnxData;
            if (
                onnxData?.kind === "OperationNode" &&
                Array.isArray(onnxData.regions) &&
                onnxData.regions.length > 0
            ) {
                const parentId = node.data.id;

                for (let regionIdx = 0; regionIdx < onnxData.regions.length; regionIdx++) {
                    const region = onnxData.regions[regionIdx];
                    if (region?.elements?.nodes && Array.isArray(region.elements.nodes)) {
                        for (const innerNode of region.elements.nodes) {
                            if (!innerNode?.data?.id) continue;

                            if (!existingNodeIds.has(innerNode.data.id)) {
                                existingNodeIds.add(innerNode.data.id);
                                const clonedInner = structuredClone(innerNode);
                                clonedInner.data = {
                                    ...clonedInner.data,
                                    parent: parentId,
                                    regionIndex: regionIdx,
                                };
                                allNodes.push(clonedInner);
                            }
                        }
                    }

                    if (region?.elements?.edges && Array.isArray(region.elements.edges)) {
                        for (const edge of region.elements.edges) {
                            const eid = edge?.data?.id;
                            if (!eid || !existingEdgeIds.has(eid)) {
                                if (eid) existingEdgeIds.add(eid);
                                allEdges.push(structuredClone(edge));
                            }
                        }
                    }

                    if (region?.elements?.nodes) {
                        extractRegions(region.elements.nodes);
                    }
                }
            }
        }
    }

    extractRegions(allNodes);

    return {
        ...graphData,
        elements: {
            nodes: allNodes,
            edges: allEdges,
        },
    };
}

async function parseJsonOrThrow<T>(response: Response, fallbackMessage: string): Promise<T> {
    let data: any;
    try {
        data = await response.json();
    } catch {
        throw new Error(`${fallbackMessage} (HTTP ${response.status})`);
    }
    if (!response.ok || data?.success === false) {
        throw new Error(data?.error || data?.message || `${fallbackMessage} (HTTP ${response.status})`);
    }
    return data as T;
}

/** Fetches available disk model files and built-in sample workloads. */
export async function getAvailableFiles(): Promise<AvailableFilesResponse> {
    const response = await fetch("/api/files");
    const data = await parseJsonOrThrow<{
        success: boolean;
        files: ServerFileInfo[];
        samples: SampleWorkloadInfo[];
    }>(response, "Failed to fetch models");

    const files = [...(data.files || [])].sort((a, b) =>
        a.name.localeCompare(b.name, undefined, { sensitivity: "base", numeric: true }),
    );
    return {
        files,
        samples: data.samples || [],
    };
}

/** Starts a new session from a server model filename. */
export async function startFileSession(
    onnxFilename: string,
    config?: Partial<ExplorerConfig>,
): Promise<StartSessionResponse> {
    const response = await fetch("/api/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ onnxFilename, config }),
    });
    return parseJsonOrThrow<StartSessionResponse>(response, "Failed to start file session");
}

/** Starts a new session from a built-in sample workload ID. */
export async function startSampleSession(
    sampleId: string,
    config?: Partial<ExplorerConfig>,
): Promise<StartSessionResponse> {
    const response = await fetch("/api/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sampleId, config }),
    });
    return parseJsonOrThrow<StartSessionResponse>(response, "Failed to start sample session");
}

/** Starts a new blank graph session for interactive editing. */
export async function startBlankSession(name = "blank_graph"): Promise<StartSessionResponse> {
    const response = await fetch("/api/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ blank: true, name }),
    });
    return parseJsonOrThrow<StartSessionResponse>(response, "Failed to start blank session");
}

/** Uploads a local `.onnx` binary file or `.json` ONNX file to start a new session. */
export async function uploadModelSession(file: File): Promise<StartSessionResponse> {
    const isJson = file.name.toLowerCase().endsWith(".json");
    let body: Record<string, unknown>;

    if (isJson) {
        const text = await file.text();
        body = { filename: file.name, onnxJson: JSON.parse(text) };
    } else {
        const buf = await file.arrayBuffer();
        const bytes = new Uint8Array(buf);
        let binary = "";
        const chunkSize = 0x8000;
        for (let i = 0; i < bytes.length; i += chunkSize) {
            binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
        }
        body = { filename: file.name, contentBase64: btoa(binary) };
    }

    const response = await fetch("/api/sessions/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
    });
    return parseJsonOrThrow<StartSessionResponse>(response, "Failed to upload model");
}

/** Immediately deletes an active session on the backend. */
export async function endSession(sessionId: string): Promise<void> {
    const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, {
        method: "DELETE",
    });
    await parseJsonOrThrow(response, "Failed to delete session");
}

/** Fetches the full live state (graph, metrics, loopSummary, config, undo/redo flags) for a session. */
export async function fetchSessionState(sessionId: string): Promise<ExplorerGraphState> {
    const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/graph`);
    return parseJsonOrThrow<ExplorerGraphState>(response, "Failed to fetch session state");
}

/** Fetches the initial (pre-transformation) snapshot for side-by-side Before/After comparison. */
export async function fetchInitialSnapshot(sessionId: string): Promise<ExplorerSnapshot> {
    const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/initial`);
    return parseJsonOrThrow<ExplorerSnapshot>(response, "Failed to fetch initial snapshot");
}

/** Runs non-destructive validation on an edited Cytoscape graph and returns structured issues. */
export async function validateEditedGraph(
    sessionId: string,
    graphData: any,
): Promise<ValidationReport> {
    const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/validate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ graph: graphData }),
    });
    return parseJsonOrThrow<ValidationReport>(response, "Failed to validate edited graph");
}

/** Compiles a modified Cytoscape graph back into a validated ONNX-Flow IR graph. */
export async function compileOnnxModel(
    sessionId: string,
    graphData: any,
): Promise<{
    success: boolean;
    message?: string;
    error?: string;
    state?: ExplorerGraphState;
}> {
    const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/compile`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ graph: graphData }),
    });
    const json = await response.json();
    if (!response.ok || !json.success) {
        return {
            success: false,
            error: json.error || json.message || "Failed to compile ONNX Model",
        };
    }
    return {
        success: true,
        message: json.message,
        state: json as ExplorerGraphState,
    };
}

/** Queries available single-step transformation opportunities. */
export async function fetchTransformationOpportunities(
    sessionId: string,
): Promise<TransformationOpportunity[]> {
    const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/opportunities`);
    if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
    }
    return response.json();
}

/** Applies a single transformation opportunity by ID and returns updated session state. */
export async function applyTransformation(
    sessionId: string,
    opportunityId: string,
): Promise<ExplorerGraphState> {
    const response = await fetch(
        `/api/sessions/${encodeURIComponent(sessionId)}/apply/${encodeURIComponent(opportunityId)}`,
        { method: "POST" },
    );
    return parseJsonOrThrow<ExplorerGraphState>(response, "Failed to apply transformation");
}

/** Executes a single named compiler pass on the session. */
export async function runExplorerPass(
    sessionId: string,
    pass: string,
): Promise<ExplorerPassRunResult> {
    const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/run-pass`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pass }),
    });
    return parseJsonOrThrow<ExplorerPassRunResult>(response, `Failed to run pass '${pass}'`);
}

/** Executes the full compiler pipeline using session config (plus optional overrides). */
export async function runExplorerPipeline(
    sessionId: string,
    overrides?: Partial<ExplorerConfig>,
): Promise<ExplorerPipelineRunResult> {
    const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/run-pipeline`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(overrides ?? {}),
    });
    return parseJsonOrThrow<ExplorerPipelineRunResult>(response, "Failed to run pipeline");
}

/** Updates the session's compiler configuration. */
export async function updateSessionConfig(
    sessionId: string,
    patch: Partial<ExplorerConfig>,
): Promise<ExplorerConfig> {
    const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/config`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
    });
    const data = await parseJsonOrThrow<{ success: boolean; config: ExplorerConfig }>(
        response,
        "Failed to update compiler config",
    );
    return data.config;
}

/** Undoes the last history step. */
export async function undoTransformation(sessionId: string): Promise<ExplorerGraphState> {
    const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/undo`, {
        method: "POST",
    });
    return parseJsonOrThrow<ExplorerGraphState>(response, "Failed to undo");
}

/** Redoes the last undone history step. */
export async function redoTransformation(sessionId: string): Promise<ExplorerGraphState> {
    const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/redo`, {
        method: "POST",
    });
    return parseJsonOrThrow<ExplorerGraphState>(response, "Failed to redo");
}

/** Resets the session's graph and history back to its initial loaded state. */
export async function resetSession(sessionId: string): Promise<ExplorerGraphState> {
    const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/reset`, {
        method: "POST",
    });
    return parseJsonOrThrow<ExplorerGraphState>(response, "Failed to reset session");
}

/** Verifies numerical equivalence between original and current graphs using ONNX Runtime. */
export async function verifySessionEquivalence(
    sessionId: string,
    options?: { atol?: number; rtol?: number; seed?: number },
): Promise<VerificationReport> {
    const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/verify`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(options ?? {}),
    });
    const data = await parseJsonOrThrow<{ success: boolean; report: VerificationReport }>(
        response,
        "Failed to verify model equivalence",
    );
    return data.report;
}

export interface ActiveSessionInfo {
    sessionId: string;
    name: string;
    historyCount: number;
}

/** Lists currently active backend sessions (including any preloaded via CLI `--file`). */
export async function fetchActiveSessions(): Promise<ActiveSessionInfo[]> {
    const response = await fetch("/api/sessions");
    const data = await parseJsonOrThrow<{
        success: boolean;
        activeSessions: ActiveSessionInfo[];
    }>(response, "Failed to fetch active sessions");
    return data.activeSessions || [];
}

/** Fetches the history step list with selective undo feasibility. */
export async function fetchHistory(sessionId: string): Promise<ExplorerHistoryStepSummary[]> {
    const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/history`);
    const data = await parseJsonOrThrow<{
        success: boolean;
        steps: ExplorerHistoryStepSummary[];
    }>(response, "Failed to fetch history");
    return data.steps || [];
}

/** Selectively undoes a specific step index in the session history (optionally cascading). */
export async function undoHistoryStep(
    sessionId: string,
    stepIndex: number,
    options?: { cascade?: boolean },
): Promise<ExplorerGraphState> {
    const query = options?.cascade === true ? "?cascade=true" : "";
    const response = await fetch(
        `/api/sessions/${encodeURIComponent(sessionId)}/undo-step/${stepIndex}${query}`,
        { method: "POST" },
    );
    return parseJsonOrThrow<ExplorerGraphState>(response, `Failed to undo step #${stepIndex}`);
}

/** Selectively undoes the latest history step touching `nodeId` (optionally cascading). */
export async function undoNodeHistory(
    sessionId: string,
    nodeId: string,
    options?: { cascade?: boolean },
): Promise<ExplorerGraphState> {
    const query = options?.cascade === true ? "?cascade=true" : "";
    const response = await fetch(
        `/api/sessions/${encodeURIComponent(sessionId)}/undo-node/${encodeURIComponent(nodeId)}${query}`,
        { method: "POST" },
    );
    return parseJsonOrThrow<ExplorerGraphState>(response, `Failed to undo node '${nodeId}'`);
}

/** Fetches direct history, transitive derivation lineage, and derived live nodes for a node ID. */
export async function fetchNodeLineage(
    sessionId: string,
    nodeId: string,
): Promise<NodeLineageResponse> {
    const response = await fetch(
        `/api/sessions/${encodeURIComponent(sessionId)}/lineage/${encodeURIComponent(nodeId)}`,
    );
    return parseJsonOrThrow<NodeLineageResponse>(response, "Failed to fetch node lineage");
}
