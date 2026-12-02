import path from "path";
import type { Server } from "http";
import { describe, expect, it } from "vitest";
import {
    ExplorerSession,
    SAMPLE_WORKLOADS,
    createExplorerApp,
    createGraphFromCytoscape,
    generateUnifiedExplorerJson,
} from "../../src/index.js";

describe("ONNX-Flow Explorer backend", () => {
    it("runs passes, full matrix-npu pipeline, lineage, undo/redo, and binary ONNX export", async () => {
        const sample = SAMPLE_WORKLOADS[0]; // Pointwise Residual (Dynamic NCHW)
        const session = new ExplorerSession(sample.build(), sample.name, {
            targetProfile: "matrix-npu",
            specializeShapes: { inputShapes: { mb_X: [1, 8, 3, 3] } },
        });

        const oppsBefore = session.getOpportunities();
        expect(oppsBefore.length).toBeGreaterThan(0);

        const pipelineRes = session.runPipeline();
        expect(pipelineRes.passes.length).toBeGreaterThan(0);
        expect(pipelineRes.state.loopSummary.tile).toBe(4);
        expect(pipelineRes.state.loopSummary.tileKernels).toBe(2);
        expect(pipelineRes.state.loopSummary.vector).toBe(2);
        expect(pipelineRes.state.canUndo).toBe(true);

        // Undo & redo
        expect(session.undo()).not.toBeNull();
        expect(session.getState().canRedo).toBe(true);
        expect(session.redo()).not.toBeNull();

        // Binary ONNX + DOT + Unified JSON exports
        const onnxBuf = await session.getOutputOnnxBuffer();
        expect(onnxBuf.byteLength).toBeGreaterThan(50);
        expect(session.getOutputDot()).toContain("digraph");
        const unified = session.getOutputUnifiedJson();
        expect(unified.elements.nodes.length).toBeGreaterThan(0);
    });

    it("roundtrips graphs (including nested Loop regions) through Cytoscape Unified JSON", () => {
        const sample = SAMPLE_WORKLOADS[1]; // Fusion Pipeline
        const session = new ExplorerSession(sample.build(), sample.name, {
            targetProfile: "vector-dsp",
            vectorWidth: 4,
            fuse: true,
        });
        session.runPipeline();

        const cyJson = generateUnifiedExplorerJson(session.graph);
        const rebuilt = createGraphFromCytoscape(cyJson);
        expect(rebuilt.getOperationNodes().length).toBe(session.graph.getOperationNodes().length);
        const origLoop = session.graph
            .getOperationNodes()
            .toArray()
            .find((o) => o.type === "Loop");
        const rebuiltLoop = rebuilt
            .getOperationNodes()
            .toArray()
            .find((o) => o.type === "Loop");
        expect(origLoop).toBeDefined();
        expect(rebuiltLoop).toBeDefined();
        expect(rebuiltLoop!.regions.length).toBe(origLoop!.regions.length);
    });

    it("serves REST API endpoints cleanly (schemas, files, sessions, passes, lineage, exports)", async () => {
        const handle = createExplorerApp();
        const server = await new Promise<Server>((resolve) => {
            const s = handle.app.listen(0, () => resolve(s));
        });
        try {
            const addr = server.address();
            const port = typeof addr === "object" && addr !== null ? addr.port : 0;
            const base = `http://127.0.0.1:${port}`;

            const health = (await (await fetch(`${base}/api/health`)).json()) as {
                success: boolean;
            };
            expect(health.success).toBe(true);

            const schemas = (await (await fetch(`${base}/api/schemas`)).json()) as {
                success: boolean;
                ops: unknown[];
                targetProfiles: unknown[];
            };
            expect(schemas.success).toBe(true);
            expect(schemas.ops.length).toBeGreaterThan(100);
            expect(schemas.targetProfiles.length).toBe(3);

            const created = (await (
                await fetch(`${base}/api/sessions`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ sampleId: "sample:residual-fork" }),
                })
            ).json()) as { success: boolean; sessionId: string };
            expect(created.success).toBe(true);

            const sid = created.sessionId;
            const passRes = (await (
                await fetch(`${base}/api/sessions/${sid}/run-pass`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ pass: "Canonicalization" }),
                })
            ).json()) as { success: boolean; changed: boolean };
            expect(passRes.success).toBe(true);
            expect(passRes.changed).toBe(true);

            const cseRes = (await (
                await fetch(`${base}/api/sessions/${sid}/run-pass`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ pass: "CommonSubexpressionElimination" }),
                })
            ).json()) as { success: boolean; changed: boolean };
            expect(cseRes.success).toBe(true);
            expect(cseRes.changed).toBe(true);

            const histRes = (await (await fetch(`${base}/api/sessions/${sid}/history`)).json()) as {
                success: boolean;
                steps: unknown[];
            };
            expect(histRes.success).toBe(true);
            expect(histRes.steps.length).toBeGreaterThan(0);

            const onnxResp = await fetch(`${base}/api/sessions/${sid}/export/onnx`);
            expect(onnxResp.status).toBe(200);
            expect((await onnxResp.arrayBuffer()).byteLength).toBeGreaterThan(50);

            // Path traversal rejection
            const badResp = await fetch(`${base}/api/sessions`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ onnxFilename: "../../package.json" }),
            });
            expect(badResp.status).toBe(400);
        } finally {
            handle.clearTimers();
            await new Promise<void>((resolve) => server.close(() => resolve()));
        }
    });

    it("serves built web/dist frontend SPA alongside /api routes and lineage endpoint", async () => {
        const webDistDir = path.resolve(process.cwd(), "web", "dist");
        const handle = createExplorerApp({ webDistDir });
        const server = await new Promise<Server>((resolve) => {
            const s = handle.app.listen(0, () => resolve(s));
        });
        try {
            const addr = server.address();
            const port = typeof addr === "object" && addr !== null ? addr.port : 0;
            const base = `http://127.0.0.1:${port}`;

            const htmlResp = await fetch(`${base}/`);
            expect(htmlResp.status).toBe(200);
            const html = await htmlResp.text();
            expect(html).toContain('<div id="root">');

            // SPA client-side route fallback
            const appRouteResp = await fetch(`${base}/app/sample_123`);
            expect(appRouteResp.status).toBe(200);
            expect(await appRouteResp.text()).toContain('<div id="root">');

            // Lineage endpoint after pipeline run
            const created = (await (
                await fetch(`${base}/api/sessions`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ sampleId: "sample:fusion-pipeline" }),
                })
            ).json()) as { success: boolean; sessionId: string };
            expect(created.success).toBe(true);

            const pipeRes = (await (
                await fetch(`${base}/api/sessions/${created.sessionId}/run-pipeline`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        targetProfile: "vector-dsp",
                        vectorWidth: 4,
                        fuse: true,
                    }),
                })
            ).json()) as {
                success: boolean;
                state: {
                    config: { targetProfile?: string; vectorWidth?: number; fuse: boolean };
                    historyCount: number;
                    graph: { elements: { nodes: Array<{ data: { id: string } }> } };
                };
            };
            expect(pipeRes.success).toBe(true);
            expect(pipeRes.state.config.vectorWidth).toBe(4);
            expect(pipeRes.state.config.fuse).toBe(true);
            expect(pipeRes.state.historyCount).toBeGreaterThan(0);

            const firstNodeId = pipeRes.state.graph.elements.nodes[0]?.data.id ?? "";
            const lineageRes = (await (
                await fetch(
                    `${base}/api/sessions/${created.sessionId}/lineage/${encodeURIComponent(firstNodeId)}`,
                )
            ).json()) as { success: boolean; nodeId: string };
            expect(lineageRes.success).toBe(true);
            expect(lineageRes.nodeId).toBe(firstNodeId);

            // Reset restores initial graph and clears history
            const resetRes = (await (
                await fetch(`${base}/api/sessions/${created.sessionId}/reset`, {
                    method: "POST",
                })
            ).json()) as {
                success: boolean;
                historyCount: number;
                metrics: { loopCount: number };
            };
            expect(resetRes.success).toBe(true);
            expect(resetRes.historyCount).toBe(0);
            expect(resetRes.metrics.loopCount).toBe(0);
        } finally {
            handle.clearTimers();
            await new Promise<void>((resolve) => server.close(() => resolve()));
        }
    });
});
