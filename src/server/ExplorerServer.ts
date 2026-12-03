import crypto from "crypto";
import fs from "fs";
import { readdir, stat } from "fs/promises";
import type { Server } from "http";
import os from "os";
import path from "path";
import express from "express";
import type { Express, NextFunction, Request, Response } from "express";
import {
    AttributeType,
    DataType,
    OnnxGraph,
    OpRegistry,
    initializeSchemaRegistry,
    onnx2json,
    type RawOnnxModel,
} from "@specs-feup/onnx-flow";
import { createGraphFromCytoscape, validateCytoscapeGraph } from "./CytoscapeLoader.js";
import type { UnifiedExplorerJson } from "./ExplorerSerializer.js";
import {
    EXPLORER_PASS_NAMES,
    ExplorerSession,
    getExplorerProfileSummaries,
    type ExplorerConfig,
    type ExplorerPassName,
} from "./ExplorerSession.js";
import { SAMPLE_WORKLOADS, findSampleWorkload } from "./SampleWorkloads.js";

export interface ExplorerServerOptions {
    readonly port?: number;
    readonly modelsDir?: string;
    readonly webDistDir?: string;
    readonly initialFile?: string;
    readonly gracePeriodMs?: number;
}

export interface ExplorerAppHandle {
    readonly app: Express;
    readonly sessions: Map<string, ExplorerSession>;
    readonly clearTimers: () => void;
}

function resolveSafeModelPath(modelsDir: string, filename: string): string {
    const resolvedBase = path.resolve(modelsDir);
    const resolvedTarget = path.resolve(resolvedBase, filename);
    const rel = path.relative(resolvedBase, resolvedTarget);
    if (rel.startsWith("..") || path.isAbsolute(rel)) {
        throw new Error(`Invalid model filename '${filename}': path escapes models directory.`);
    }
    return resolvedTarget;
}

function makeSessionId(name: string): string {
    const slug = name
        .replace(/\.[^.]+$/, "")
        .replace(/[^a-zA-Z0-9_-]+/g, "_")
        .slice(0, 32);
    const suffix = crypto.randomBytes(3).toString("hex");
    return `${slug.length > 0 ? slug : "session"}_${suffix}`;
}

function buildSchemaCatalog(): Record<string, unknown> {
    initializeSchemaRegistry();
    const registry = OpRegistry.getInstance();
    const ops = registry.getAllLatestSchemas().map((schema) => ({
        opType: schema.opType,
        domain: schema.domain ?? "",
        sinceVersion: schema.sinceVersion,
        category: schema.category,
        inputs: schema.inputs,
        outputs: schema.outputs,
        attributes: schema.attributes,
    }));

    const dataTypes = Object.entries(DataType)
        .filter(([k]) => Number.isNaN(Number(k)))
        .map(([label, value]) => ({ label, value }));

    const attributeTypes = Object.entries(AttributeType)
        .filter(([k]) => Number.isNaN(Number(k)))
        .map(([label, value]) => ({ label, value }));

    return {
        ops,
        dataTypes,
        attributeTypes,
        targetProfiles: getExplorerProfileSummaries(),
        schedulePresets: ["none", "flat-loops", "sfu-loops", "cgra-tiled"],
        passes: EXPLORER_PASS_NAMES,
    };
}

/**
 * Creates a fully configured Express application for ONNX-Flow Explorer
 * (isolated from listening on a port so tests can exercise routes cleanly).
 */
export function createExplorerApp(options: ExplorerServerOptions = {}): ExplorerAppHandle {
    initializeSchemaRegistry();
    const modelsDir = options.modelsDir ?? path.resolve(process.cwd(), "models");
    const gracePeriodMs = options.gracePeriodMs ?? 5000;
    const sessions = new Map<string, ExplorerSession>();
    const pendingDeletions = new Map<string, ReturnType<typeof setTimeout>>();

    const app = express();
    app.use(express.json({ limit: "150mb" }));

    app.use((_req: Request, res: Response, next: NextFunction) => {
        res.header("Access-Control-Allow-Origin", "*");
        res.header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS");
        res.header("Access-Control-Allow-Headers", "Content-Type");
        if (_req.method === "OPTIONS") {
            res.sendStatus(204);
            return;
        }
        next();
    });

    const requireSession = (req: Request, res: Response, next: NextFunction): void => {
        const sessionId = String(req.params["sessionId"] ?? "");
        const session = sessions.get(sessionId);
        if (session === undefined) {
            res.status(404).json({
                success: false,
                error: `Session '${sessionId}' not found or expired.`,
            });
            return;
        }
        const pending = pendingDeletions.get(sessionId);
        if (pending !== undefined) {
            clearTimeout(pending);
            pendingDeletions.delete(sessionId);
        }
        res.locals["session"] = session;
        next();
    };

    // Health & Schema metadata
    app.get("/api/health", (_req: Request, res: Response) => {
        res.json({
            success: true,
            activeSessions: sessions.size,
            modelsDir,
        });
    });

    const cachedSchemas = buildSchemaCatalog();
    app.get("/api/schemas", (_req: Request, res: Response) => {
        res.json({ success: true, ...cachedSchemas });
    });

    // Files & built-in samples
    app.get("/api/files", async (_req: Request, res: Response) => {
        try {
            const diskFiles: Array<{
                name: string;
                size: number;
                lastModified: string;
                kind: "file";
            }> = [];

            if (fs.existsSync(modelsDir)) {
                const entries = await readdir(modelsDir, { withFileTypes: true });
                for (const entry of entries) {
                    if (
                        entry.isFile() &&
                        (entry.name.endsWith(".onnx") || entry.name.endsWith(".json"))
                    ) {
                        const fileStat = await stat(path.join(modelsDir, entry.name));
                        diskFiles.push({
                            name: entry.name,
                            size: fileStat.size,
                            lastModified: fileStat.mtime.toISOString(),
                            kind: "file",
                        });
                    }
                }
            }

            const samples = SAMPLE_WORKLOADS.map((s) => ({
                id: s.id,
                name: s.name,
                description: s.description,
                tags: s.tags,
                kind: "sample" as const,
            }));

            res.json({ success: true, files: diskFiles, samples });
        } catch (error) {
            res.status(500).json({ success: false, error: String(error) });
        }
    });

    // Create session from sample, server file, or blank graph
    app.post("/api/sessions", async (req: Request, res: Response) => {
        try {
            const body = (req.body ?? {}) as {
                onnxFilename?: string;
                sampleId?: string;
                blank?: boolean;
                name?: string;
                config?: Partial<ExplorerConfig>;
            };

            let session: ExplorerSession;
            let sessionName: string;

            if (body.blank === true) {
                sessionName = body.name ?? "blank_graph";
                session = new ExplorerSession(OnnxGraph.create(), sessionName, body.config);
            } else if (typeof body.sampleId === "string" && body.sampleId.length > 0) {
                const sample = findSampleWorkload(body.sampleId);
                if (sample === undefined) {
                    res.status(404).json({
                        success: false,
                        error: `Sample workload '${body.sampleId}' not found.`,
                    });
                    return;
                }
                sessionName = sample.name;
                session = new ExplorerSession(sample.build(), sessionName, body.config);
            } else if (typeof body.onnxFilename === "string" && body.onnxFilename.length > 0) {
                const safePath = resolveSafeModelPath(modelsDir, body.onnxFilename);
                if (!fs.existsSync(safePath)) {
                    res.status(404).json({
                        success: false,
                        error: `Model file '${body.onnxFilename}' not found.`,
                    });
                    return;
                }
                sessionName = body.onnxFilename;
                session = await ExplorerSession.fromFile(safePath, sessionName, body.config);
            } else {
                res.status(400).json({
                    success: false,
                    error: "Provide 'onnxFilename', 'sampleId', or 'blank: true'.",
                });
                return;
            }

            const sessionId = makeSessionId(sessionName);
            sessions.set(sessionId, session);

            res.status(201).json({
                success: true,
                sessionId,
                name: session.name,
                message: "New session started successfully.",
                ...session.getState(),
            });
        } catch (error) {
            res.status(400).json({
                success: false,
                error: error instanceof Error ? error.message : String(error),
            });
        }
    });

    // Create session from uploaded binary .onnx (base64) or raw ONNX JSON
    app.post("/api/sessions/upload", async (req: Request, res: Response) => {
        try {
            const body = (req.body ?? {}) as {
                filename?: string;
                contentBase64?: string;
                onnxJson?: RawOnnxModel;
                config?: Partial<ExplorerConfig>;
            };
            const filename = body.filename ?? "uploaded.onnx";
            let session: ExplorerSession;

            if (body.onnxJson !== undefined) {
                session = ExplorerSession.fromOnnxModel(body.onnxJson, filename, body.config);
            } else if (typeof body.contentBase64 === "string" && body.contentBase64.length > 0) {
                const rawBuf = Buffer.from(body.contentBase64, "base64");
                const tmpFile = path.join(
                    os.tmpdir(),
                    `onnx-flow-explorer-${crypto.randomBytes(6).toString("hex")}.onnx`,
                );
                try {
                    fs.writeFileSync(tmpFile, rawBuf);
                    const model = await onnx2json(tmpFile);
                    session = ExplorerSession.fromOnnxModel(model, filename, body.config);
                } finally {
                    if (fs.existsSync(tmpFile)) fs.unlinkSync(tmpFile);
                }
            } else {
                res.status(400).json({
                    success: false,
                    error: "Provide either 'contentBase64' (.onnx) or 'onnxJson'.",
                });
                return;
            }

            const sessionId = makeSessionId(filename);
            sessions.set(sessionId, session);

            res.status(201).json({
                success: true,
                sessionId,
                name: session.name,
                ...session.getState(),
            });
        } catch (error) {
            res.status(400).json({
                success: false,
                error: error instanceof Error ? error.message : String(error),
            });
        }
    });

    app.get("/api/sessions", (_req: Request, res: Response) => {
        const list = Array.from(sessions.entries()).map(([id, s]) => ({
            sessionId: id,
            name: s.name,
            historyCount: s.history.getHistory().length,
        }));
        res.json({ success: true, activeSessions: list });
    });

    app.delete("/api/sessions/:sessionId", (req: Request, res: Response) => {
        const sessionId = String(req.params["sessionId"] ?? "");
        const pending = pendingDeletions.get(sessionId);
        if (pending !== undefined) {
            clearTimeout(pending);
            pendingDeletions.delete(sessionId);
        }
        if (!sessions.delete(sessionId)) {
            res.status(404).json({ success: false, error: `Session '${sessionId}' not found.` });
            return;
        }
        res.json({ success: true, message: `Session '${sessionId}' deleted.` });
    });

    app.post("/api/sessions/:sessionId/end", (req: Request, res: Response) => {
        const sessionId = String(req.params["sessionId"] ?? "");
        if (!sessions.has(sessionId)) {
            res.status(404).json({ success: false, error: `Session '${sessionId}' not found.` });
            return;
        }
        if (!pendingDeletions.has(sessionId)) {
            const timer = setTimeout(() => {
                sessions.delete(sessionId);
                pendingDeletions.delete(sessionId);
            }, gracePeriodMs);
            pendingDeletions.set(sessionId, timer);
        }
        res.json({ success: true, message: `Session '${sessionId}' scheduled for cleanup.` });
    });

    // Session state & Cytoscape graph
    app.get("/api/sessions/:sessionId/graph", requireSession, (_req: Request, res: Response) => {
        try {
            const session = res.locals["session"] as ExplorerSession;
            res.json({ success: true, name: session.name, ...session.getState() });
        } catch (error) {
            res.status(500).json({ success: false, error: String(error) });
        }
    });

    // Initial pre-transformation snapshot (for side-by-side Before/After comparison)
    app.get("/api/sessions/:sessionId/initial", requireSession, (_req: Request, res: Response) => {
        try {
            const session = res.locals["session"] as ExplorerSession;
            res.json({ success: true, name: session.name, ...session.getInitialSnapshot() });
        } catch (error) {
            res.status(500).json({ success: false, error: String(error) });
        }
    });

    // Non-destructive validation diagnostics for Editor Mode
    app.post("/api/sessions/:sessionId/validate", requireSession, (req: Request, res: Response) => {
        try {
            const rawBody = (req.body ?? {}) as {
                graph?: UnifiedExplorerJson;
            } & Partial<UnifiedExplorerJson>;
            const cyJson = (rawBody.graph ?? rawBody) as UnifiedExplorerJson | undefined;
            if (
                cyJson === undefined ||
                !Array.isArray(cyJson.elements.nodes) ||
                !Array.isArray(cyJson.elements.edges)
            ) {
                res.status(400).json({
                    success: false,
                    error: "Invalid request payload: missing elements.nodes or elements.edges.",
                });
                return;
            }
            const report = validateCytoscapeGraph(cyJson);
            res.json({ success: true, ...report });
        } catch (error) {
            res.status(500).json({
                success: false,
                error: error instanceof Error ? error.message : String(error),
            });
        }
    });

    // Recompile edited Cytoscape graph back to OnnxGraph
    app.post("/api/sessions/:sessionId/compile", requireSession, (req: Request, res: Response) => {
        try {
            const rawBody = (req.body ?? {}) as {
                graph?: UnifiedExplorerJson;
            } & Partial<UnifiedExplorerJson>;
            const cyJson = (rawBody.graph ?? rawBody) as UnifiedExplorerJson | undefined;
            if (cyJson === undefined || !Array.isArray(cyJson.elements.nodes)) {
                res.status(400).json({
                    success: false,
                    error: "Invalid request payload: missing elements.nodes.",
                });
                return;
            }

            const newGraph = createGraphFromCytoscape(cyJson);
            const session = res.locals["session"] as ExplorerSession;
            const state = session.replaceGraph(newGraph);

            res.json({
                success: true,
                message: "ONNX graph compiled and validated successfully.",
                ...state,
            });
        } catch (error) {
            res.status(400).json({
                success: false,
                error: error instanceof Error ? error.message : String(error),
            });
        }
    });

    // Opportunities & single-step application
    app.get(
        "/api/sessions/:sessionId/opportunities",
        requireSession,
        (_req: Request, res: Response) => {
            try {
                const session = res.locals["session"] as ExplorerSession;
                const opps = session.getOpportunities().map((opp) => ({
                    id: opp.id,
                    description: opp.description,
                    recipeName: opp.recipeName,
                    targetNodeId: opp.targetNodeId,
                    ...(opp.passName !== undefined ? { passName: opp.passName } : {}),
                    sourceNodeIds: opp.sourceNodeIds,
                }));
                res.json(opps);
            } catch (error) {
                res.status(500).json({ success: false, error: String(error) });
            }
        },
    );

    app.post(
        "/api/sessions/:sessionId/apply/:id",
        requireSession,
        (req: Request, res: Response) => {
            try {
                const session = res.locals["session"] as ExplorerSession;
                const oppId = String(req.params["id"] ?? "");
                const applied = session.applyOpportunity(oppId);
                if (!applied) {
                    res.status(404).json({
                        success: false,
                        error: "Opportunity not found or no longer valid.",
                    });
                    return;
                }
                res.json({ success: true, ...session.getState() });
            } catch (error) {
                res.status(500).json({ success: false, error: String(error) });
            }
        },
    );

    // Pass-level & full-pipeline execution
    app.post("/api/sessions/:sessionId/run-pass", requireSession, (req: Request, res: Response) => {
        try {
            const session = res.locals["session"] as ExplorerSession;
            const passName = String(((req.body ?? {}) as { pass?: string }).pass ?? "");
            if (!(EXPLORER_PASS_NAMES as readonly string[]).includes(passName)) {
                res.status(400).json({
                    success: false,
                    error: `Unknown pass '${passName}'. Expected one of: ${EXPLORER_PASS_NAMES.join(", ")}.`,
                });
                return;
            }
            const result = session.runPass(passName as ExplorerPassName);
            res.json({ success: true, ...result });
        } catch (error) {
            res.status(500).json({
                success: false,
                error: error instanceof Error ? error.message : String(error),
            });
        }
    });

    app.post(
        "/api/sessions/:sessionId/run-pipeline",
        requireSession,
        (req: Request, res: Response) => {
            try {
                const session = res.locals["session"] as ExplorerSession;
                const overrides = (req.body ?? undefined) as Partial<ExplorerConfig> | undefined;
                const result = session.runPipeline(overrides);
                res.json({ success: true, ...result });
            } catch (error) {
                res.status(500).json({
                    success: false,
                    error: error instanceof Error ? error.message : String(error),
                });
            }
        },
    );

    // Undo / Redo / History / Lineage / Selective Undo
    app.post("/api/sessions/:sessionId/undo", requireSession, (_req: Request, res: Response) => {
        try {
            const session = res.locals["session"] as ExplorerSession;
            const patch = session.undo();
            res.json({ success: patch !== null, patch, ...session.getState() });
        } catch (error) {
            res.status(500).json({ success: false, error: String(error) });
        }
    });

    app.post("/api/sessions/:sessionId/redo", requireSession, (_req: Request, res: Response) => {
        try {
            const session = res.locals["session"] as ExplorerSession;
            const patch = session.redo();
            res.json({ success: patch !== null, patch, ...session.getState() });
        } catch (error) {
            res.status(500).json({ success: false, error: String(error) });
        }
    });

    app.post("/api/sessions/:sessionId/reset", requireSession, (_req: Request, res: Response) => {
        try {
            const session = res.locals["session"] as ExplorerSession;
            const state = session.reset();
            res.json({ success: true, name: session.name, ...state });
        } catch (error) {
            res.status(500).json({ success: false, error: String(error) });
        }
    });

    app.post(
        "/api/sessions/:sessionId/verify",
        requireSession,
        async (req: Request, res: Response) => {
            try {
                const session = res.locals["session"] as ExplorerSession;
                const body = (req.body ?? {}) as {
                    atol?: number;
                    rtol?: number;
                    seed?: number;
                };
                const report = await session.verifyEquivalence({
                    ...(typeof body.atol === "number" ? { atol: body.atol } : {}),
                    ...(typeof body.rtol === "number" ? { rtol: body.rtol } : {}),
                    ...(typeof body.seed === "number" ? { seed: body.seed } : {}),
                });
                res.json({ success: true, report });
            } catch (error) {
                res.status(500).json({
                    success: false,
                    error: error instanceof Error ? error.message : String(error),
                });
            }
        },
    );

    app.get("/api/sessions/:sessionId/history", requireSession, (_req: Request, res: Response) => {
        try {
            const session = res.locals["session"] as ExplorerSession;
            res.json({ success: true, steps: session.getHistorySummary() });
        } catch (error) {
            res.status(500).json({ success: false, error: String(error) });
        }
    });

    app.get(
        "/api/sessions/:sessionId/lineage/:nodeId",
        requireSession,
        (req: Request, res: Response) => {
            try {
                const session = res.locals["session"] as ExplorerSession;
                const nodeId = String(req.params["nodeId"] ?? "");
                res.json({
                    success: true,
                    nodeId,
                    directHistory: session.getNodeHistory(nodeId),
                    lineage: session.getNodeLineage(nodeId),
                    derivedNodes: session.getDerivedNodes(nodeId, true),
                    sourceNodes: session.getSourceNodes(nodeId),
                    undoCheck: session.canUndoNode(nodeId),
                });
            } catch (error) {
                res.status(500).json({ success: false, error: String(error) });
            }
        },
    );

    app.post(
        "/api/sessions/:sessionId/undo-step/:stepIndex",
        requireSession,
        (req: Request, res: Response) => {
            try {
                const session = res.locals["session"] as ExplorerSession;
                const stepIndex = Number(req.params["stepIndex"]);
                if (!Number.isInteger(stepIndex) || stepIndex < 0) {
                    res.status(400).json({ success: false, error: "Invalid stepIndex." });
                    return;
                }
                const body = (req.body ?? {}) as { cascade?: boolean };
                const cascade = req.query["cascade"] === "true" || body.cascade === true;
                if (cascade) {
                    const patches = session.undoStepCascade(stepIndex);
                    res.json({
                        success: true,
                        revertedCount: patches.length,
                        patches,
                        ...session.getState(),
                    });
                    return;
                }
                const check = session.canUndoStep(stepIndex);
                if (!check.canUndo) {
                    res.status(409).json({
                        success: false,
                        error: check.reason ?? "Step cannot be selectively undone.",
                        blockingStepIndices: check.blockingStepIndices,
                        dependentStepIndices: session.getDependentSteps(stepIndex),
                    });
                    return;
                }
                const patch = session.undoStep(stepIndex);
                res.json({ success: true, patch, ...session.getState() });
            } catch (error) {
                res.status(500).json({ success: false, error: String(error) });
            }
        },
    );

    app.post(
        "/api/sessions/:sessionId/undo-node/:nodeId",
        requireSession,
        (req: Request, res: Response) => {
            try {
                const session = res.locals["session"] as ExplorerSession;
                const nodeId = String(req.params["nodeId"] ?? "");
                if (session.getNodeHistory(nodeId).length === 0) {
                    res.status(404).json({
                        success: false,
                        error: `No recorded history steps found for node '${nodeId}'.`,
                    });
                    return;
                }
                const body = (req.body ?? {}) as { cascade?: boolean };
                const cascade = req.query["cascade"] === "true" || body.cascade === true;
                if (cascade) {
                    const patches = session.undoNodeCascade(nodeId);
                    res.json({
                        success: true,
                        revertedCount: patches.length,
                        patches,
                        ...session.getState(),
                    });
                    return;
                }
                const check = session.canUndoNode(nodeId);
                if (!check.canUndo) {
                    res.status(409).json({
                        success: false,
                        error: check.reason ?? `Node '${nodeId}' cannot be selectively undone.`,
                        blockingStepIndices: check.blockingStepIndices,
                    });
                    return;
                }
                const patch = session.undoNode(nodeId);
                res.json({ success: true, patch, ...session.getState() });
            } catch (error) {
                res.status(500).json({ success: false, error: String(error) });
            }
        },
    );

    // Compiler configuration
    app.get("/api/sessions/:sessionId/config", requireSession, (_req: Request, res: Response) => {
        const session = res.locals["session"] as ExplorerSession;
        res.json({ success: true, config: session.config });
    });

    app.put("/api/sessions/:sessionId/config", requireSession, (req: Request, res: Response) => {
        try {
            const session = res.locals["session"] as ExplorerSession;
            const updated = session.updateConfig((req.body ?? {}) as Partial<ExplorerConfig>);
            res.json({ success: true, config: updated });
        } catch (error) {
            res.status(400).json({ success: false, error: String(error) });
        }
    });

    // Exports: binary .onnx, ONNX JSON, Unified Cytoscape JSON, Graphviz DOT
    app.get(
        "/api/sessions/:sessionId/export/onnx",
        requireSession,
        async (_req: Request, res: Response) => {
            try {
                const session = res.locals["session"] as ExplorerSession;
                const buf = await session.getOutputOnnxBuffer();
                res.setHeader("Content-Disposition", "attachment; filename=onnxflow_output.onnx");
                res.setHeader("Content-Type", "application/octet-stream");
                res.send(Buffer.from(buf));
            } catch (error) {
                res.status(500).json({ success: false, error: String(error) });
            }
        },
    );

    app.get(
        "/api/sessions/:sessionId/export/onnx-json",
        requireSession,
        (_req: Request, res: Response) => {
            try {
                const session = res.locals["session"] as ExplorerSession;
                const jsonProto = session.getOutputOnnxJson();
                res.setHeader("Content-Disposition", "attachment; filename=onnxflow_output.json");
                res.setHeader("Content-Type", "application/json");
                res.send(JSON.stringify(jsonProto, null, 2));
            } catch (error) {
                res.status(500).json({ success: false, error: String(error) });
            }
        },
    );

    app.get(
        "/api/sessions/:sessionId/export/unified-json",
        requireSession,
        (_req: Request, res: Response) => {
            try {
                const session = res.locals["session"] as ExplorerSession;
                const cyJson = session.getOutputUnifiedJson();
                res.setHeader(
                    "Content-Disposition",
                    "attachment; filename=onnxflow_output_unified.json",
                );
                res.setHeader("Content-Type", "application/json");
                res.send(JSON.stringify(cyJson, null, 2));
            } catch (error) {
                res.status(500).json({ success: false, error: String(error) });
            }
        },
    );

    app.get(
        "/api/sessions/:sessionId/export/dot",
        requireSession,
        (_req: Request, res: Response) => {
            try {
                const session = res.locals["session"] as ExplorerSession;
                res.setHeader("Content-Disposition", "attachment; filename=onnxflow_output.dot");
                res.setHeader("Content-Type", "text/vnd.graphviz");
                res.send(session.getOutputDot());
            } catch (error) {
                res.status(500).json({ success: false, error: String(error) });
            }
        },
    );

    // Optional built frontend static serving
    if (options.webDistDir !== undefined && fs.existsSync(options.webDistDir)) {
        app.use(express.static(options.webDistDir));
        app.get(/^(?!\/api\/).*/, (_req: Request, res: Response) => {
            res.sendFile(path.join(options.webDistDir!, "index.html"));
        });
    }

    return {
        app,
        sessions,
        clearTimers: () => {
            for (const t of pendingDeletions.values()) clearTimeout(t);
            pendingDeletions.clear();
        },
    };
}

/**
 * Starts the ONNX-Flow Explorer HTTP server on `options.port` (default 3000).
 */
export async function startExplorerServer(
    options: ExplorerServerOptions = {},
): Promise<{ readonly server: Server; readonly handle: ExplorerAppHandle }> {
    const port = options.port ?? 3000;
    const handle = createExplorerApp(options);

    let preloadedSessionId: string | undefined;
    if (options.initialFile !== undefined && options.initialFile.length > 0) {
        const session = await ExplorerSession.fromFile(
            options.initialFile,
            path.basename(options.initialFile),
        );
        preloadedSessionId = makeSessionId(session.name);
        handle.sessions.set(preloadedSessionId, session);
    }

    const server = await new Promise<Server>((resolve) => {
        const srv = handle.app.listen(port, () => resolve(srv));
    });

    console.log(`\n======================================================`);
    console.log(`ONNX-Flow Explorer Server running at http://localhost:${port}`);
    if (preloadedSessionId !== undefined) {
        console.log(`Preloaded Session: http://localhost:${port}/app/${preloadedSessionId}`);
    }
    console.log(
        `API: http://localhost:${port}/api/health | /api/schemas | /api/files | /api/sessions`,
    );
    console.log(`======================================================\n`);

    return { server, handle };
}
