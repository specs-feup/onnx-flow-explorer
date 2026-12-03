import fs from "fs";
import type { Server } from "http";
import os from "os";
import path from "path";
import { afterEach, describe, expect, it } from "vitest";
import {
    ExplorerSession,
    SAMPLE_WORKLOADS,
    createExplorerApp,
    startExplorerServer,
    type ExplorerAppHandle,
} from "../../src/index.js";

async function listenEphemeral(handle: ExplorerAppHandle): Promise<{
    server: Server;
    base: string;
}> {
    const server = await new Promise<Server>((resolve) => {
        const s = handle.app.listen(0, () => resolve(s));
    });
    const addr = server.address();
    const port = typeof addr === "object" && addr !== null ? addr.port : 0;
    return { server, base: `http://127.0.0.1:${port}` };
}

describe("ExplorerServer REST API", () => {
    const cleanups: Array<() => Promise<void>> = [];

    afterEach(async () => {
        while (cleanups.length > 0) {
            const fn = cleanups.pop()!;
            await fn();
        }
    });

    it("discovers disk models, creates sessions (blank, disk, upload), and validates errors", async () => {
        const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "explorer-api-models-"));
        const sampleSession = new ExplorerSession(SAMPLE_WORKLOADS[1].build(), "fusion");
        const modelJson = sampleSession.getOutputOnnxJson();
        const modelBuf = Buffer.from(await sampleSession.getOutputOnnxBuffer());

        fs.writeFileSync(path.join(tmpDir, "disk_model.json"), JSON.stringify(modelJson), "utf8");
        fs.writeFileSync(path.join(tmpDir, "disk_model.onnx"), modelBuf);
        fs.writeFileSync(path.join(tmpDir, "ignored.txt"), "not a model", "utf8");

        const handle = createExplorerApp({ modelsDir: tmpDir, gracePeriodMs: 60 });
        const { server, base } = await listenEphemeral(handle);
        cleanups.push(async () => {
            handle.clearTimers();
            await new Promise<void>((r) => server.close(() => r()));
            fs.rmSync(tmpDir, { recursive: true, force: true });
        });

        // CORS preflight
        const optResp = await fetch(`${base}/api/health`, { method: "OPTIONS" });
        expect(optResp.status).toBe(204);

        // GET /api/files returns disk models + 5 samples (ignoring .txt)
        const filesRes = (await (await fetch(`${base}/api/files`)).json()) as {
            success: boolean;
            files: Array<{ name: string }>;
            samples: unknown[];
        };
        expect(filesRes.success).toBe(true);
        expect(filesRes.files.map((f) => f.name).sort()).toEqual([
            "disk_model.json",
            "disk_model.onnx",
        ]);
        expect(filesRes.samples.length).toBe(6);

        // Blank session
        const blankResp = await fetch(`${base}/api/sessions`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ blank: true, name: "my_blank" }),
        });
        expect(blankResp.status).toBe(201);
        const blankJson = (await blankResp.json()) as { sessionId: string; name: string };
        expect(blankJson.name).toBe("my_blank");

        // Disk .json & .onnx sessions
        const diskJsonResp = await fetch(`${base}/api/sessions`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ onnxFilename: "disk_model.json" }),
        });
        expect(diskJsonResp.status).toBe(201);

        const diskOnnxResp = await fetch(`${base}/api/sessions`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ onnxFilename: "disk_model.onnx" }),
        });
        expect(diskOnnxResp.status).toBe(201);

        // Upload JSON and upload binary base64 .onnx
        const upJsonResp = await fetch(`${base}/api/sessions/upload`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename: "up.json", onnxJson: modelJson }),
        });
        expect(upJsonResp.status).toBe(201);

        const upBinResp = await fetch(`${base}/api/sessions/upload`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                filename: "up.onnx",
                contentBase64: modelBuf.toString("base64"),
            }),
        });
        expect(upBinResp.status).toBe(201);

        // Error branches on session creation / upload
        expect(
            (
                await fetch(`${base}/api/sessions`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({}),
                })
            ).status,
        ).toBe(400);
        expect(
            (
                await fetch(`${base}/api/sessions`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ sampleId: "sample:missing" }),
                })
            ).status,
        ).toBe(404);
        expect(
            (
                await fetch(`${base}/api/sessions`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ onnxFilename: "missing.onnx" }),
                })
            ).status,
        ).toBe(404);
        expect(
            (
                await fetch(`${base}/api/sessions/upload`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({}),
                })
            ).status,
        ).toBe(400);

        // List active sessions & delete
        const listRes = (await (await fetch(`${base}/api/sessions`)).json()) as {
            activeSessions: Array<{ sessionId: string }>;
        };
        expect(listRes.activeSessions.length).toBe(5);

        const delOk = await fetch(`${base}/api/sessions/${blankJson.sessionId}`, {
            method: "DELETE",
        });
        expect(delOk.status).toBe(200);
        const delMissing = await fetch(`${base}/api/sessions/${blankJson.sessionId}`, {
            method: "DELETE",
        });
        expect(delMissing.status).toBe(404);

        // Missing session returns 404 on session routes
        expect((await fetch(`${base}/api/sessions/no_such_session/graph`)).status).toBe(404);
        expect(
            (await fetch(`${base}/api/sessions/no_such_session/end`, { method: "POST" })).status,
        ).toBe(404);

        // Graceful end timer deletes after gracePeriodMs
        const upData = (await upJsonResp.json()) as { sessionId: string };
        expect(
            (await fetch(`${base}/api/sessions/${upData.sessionId}/end`, { method: "POST" }))
                .status,
        ).toBe(200);
        await new Promise((r) => setTimeout(r, 120));
        expect((await fetch(`${base}/api/sessions/${upData.sessionId}/graph`)).status).toBe(404);
    });

    it("exercises opportunities, apply, undo/redo, selective undo, config, compile, and all 4 exports", async () => {
        const handle = createExplorerApp();
        const { server, base } = await listenEphemeral(handle);
        cleanups.push(async () => {
            handle.clearTimers();
            await new Promise<void>((r) => server.close(() => r()));
        });

        const created = (await (
            await fetch(`${base}/api/sessions`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ sampleId: "sample:softmax" }),
            })
        ).json()) as { sessionId: string; graph: unknown };
        const sid = created.sessionId;

        // GET & PUT config
        const cfgGet = (await (await fetch(`${base}/api/sessions/${sid}/config`)).json()) as {
            success: boolean;
            config: { targetProfile: string };
        };
        expect(cfgGet.success).toBe(true);
        const cfgPut = (await (
            await fetch(`${base}/api/sessions/${sid}/config`, {
                method: "PUT",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ targetProfile: "scalar-cgra", exactOnly: false }),
            })
        ).json()) as { success: boolean; config: { targetProfile: string } };
        expect(cfgPut.config.targetProfile).toBe("scalar-cgra");

        // Opportunities + Apply (valid & 404)
        const opps = (await (
            await fetch(`${base}/api/sessions/${sid}/opportunities`)
        ).json()) as Array<{ id: string }>;
        expect(opps.length).toBeGreaterThan(0);

        expect(
            (await fetch(`${base}/api/sessions/${sid}/apply/unknown_id`, { method: "POST" }))
                .status,
        ).toBe(404);
        const applyResp = await fetch(`${base}/api/sessions/${sid}/apply/${opps[0].id}`, {
            method: "POST",
        });
        expect(applyResp.status).toBe(200);

        // Unknown pass returns 400
        expect(
            (
                await fetch(`${base}/api/sessions/${sid}/run-pass`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ pass: "NoSuchPass" }),
                })
            ).status,
        ).toBe(400);

        // Undo & Redo
        expect(
            (
                (await (
                    await fetch(`${base}/api/sessions/${sid}/undo`, { method: "POST" })
                ).json()) as { success: boolean; canRedo: boolean }
            ).canRedo,
        ).toBe(true);
        expect(
            (
                (await (
                    await fetch(`${base}/api/sessions/${sid}/redo`, { method: "POST" })
                ).json()) as { success: boolean; historyCount: number }
            ).historyCount,
        ).toBe(1);

        // Selective undo: invalid index (400) & valid index (200)
        expect(
            (await fetch(`${base}/api/sessions/${sid}/undo-step/-1`, { method: "POST" })).status,
        ).toBe(400);
        expect(
            (await fetch(`${base}/api/sessions/${sid}/undo-step/0`, { method: "POST" })).status,
        ).toBe(200);

        // Compile: valid roundtrip & invalid payloads + /initial & /validate endpoints
        const initialResp = await fetch(`${base}/api/sessions/${sid}/initial`);
        expect(initialResp.status).toBe(200);
        const initialJson = (await initialResp.json()) as {
            success: boolean;
            metrics: { totalOps: number };
        };
        expect(initialJson.success).toBe(true);
        expect(initialJson.metrics.totalOps).toBeGreaterThan(0);

        const graphState = (await (await fetch(`${base}/api/sessions/${sid}/graph`)).json()) as {
            graph: unknown;
        };
        const valOk = (await (
            await fetch(`${base}/api/sessions/${sid}/validate`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ graph: graphState.graph }),
            })
        ).json()) as { success: boolean; valid: boolean; issues: unknown[] };
        expect(valOk.success).toBe(true);
        expect(valOk.valid).toBe(true);
        expect(valOk.issues).toEqual([]);

        const valBadPayload = await fetch(`${base}/api/sessions/${sid}/validate`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ graph: { elements: {} } }),
        });
        expect(valBadPayload.status).toBe(400);

        const compileOk = await fetch(`${base}/api/sessions/${sid}/compile`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ graph: graphState.graph }),
        });
        expect(compileOk.status).toBe(200);

        const compileBad = await fetch(`${base}/api/sessions/${sid}/compile`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ graph: { elements: {} } }),
        });
        expect(compileBad.status).toBe(400);

        // All 4 exports
        const onnxJsonResp = await fetch(`${base}/api/sessions/${sid}/export/onnx-json`);
        expect(onnxJsonResp.status).toBe(200);
        expect(await onnxJsonResp.text()).toContain("graph");

        const unifiedResp = await fetch(`${base}/api/sessions/${sid}/export/unified-json`);
        expect(unifiedResp.status).toBe(200);
        expect(await unifiedResp.text()).toContain("elements");

        const dotResp = await fetch(`${base}/api/sessions/${sid}/export/dot`);
        expect(dotResp.status).toBe(200);
        expect(await dotResp.text()).toContain("digraph");
    });

    it("starts via startExplorerServer() and preloads an initialFile session", async () => {
        const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "explorer-start-test-"));
        const sampleSession = new ExplorerSession(SAMPLE_WORKLOADS[4].build(), "softmax");
        const initFile = path.join(tmpDir, "init_softmax.json");
        fs.writeFileSync(initFile, JSON.stringify(sampleSession.getOutputOnnxJson()), "utf8");

        const { server, handle } = await startExplorerServer({
            port: 0,
            modelsDir: tmpDir,
            initialFile: initFile,
        });
        cleanups.push(async () => {
            handle.clearTimers();
            await new Promise<void>((r) => server.close(() => r()));
            fs.rmSync(tmpDir, { recursive: true, force: true });
        });

        expect(handle.sessions.size).toBe(1);
        const [session] = Array.from(handle.sessions.values());
        expect(session.name).toBe("init_softmax.json");
    });

    it("supports cascade undo-step, undo-node, and enriched opportunity/lineage metadata via REST", async () => {
        const handle = createExplorerApp();
        const { server, base } = await listenEphemeral(handle);
        cleanups.push(async () => {
            handle.clearTimers();
            await new Promise<void>((r) => server.close(() => r()));
        });

        const created = (await (
            await fetch(`${base}/api/sessions`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    sampleId: "sample:cnn-conv-bn-relu",
                    config: { targetProfile: "scalar-cgra", exactOnly: false },
                }),
            })
        ).json()) as { sessionId: string };
        const sid = created.sessionId;

        // Opportunities include passName and sourceNodeIds (including ConvBnFolding)
        const opps = (await (
            await fetch(`${base}/api/sessions/${sid}/opportunities`)
        ).json()) as Array<{
            id: string;
            passName?: string;
            recipeName: string;
            targetNodeId: string;
            sourceNodeIds?: string[];
        }>;
        const foldOpp = opps.find((o) => o.passName === "ConvBnFolding");
        expect(foldOpp).toBeDefined();
        expect(Array.isArray(foldOpp?.sourceNodeIds)).toBe(true);
        const convNodeId = foldOpp!.sourceNodeIds![0];

        // Apply ConvBnFolding (step 0), then lower the folded Conv via LoopLowering (step 1)
        expect(
            (
                await fetch(
                    `${base}/api/sessions/${sid}/apply/${encodeURIComponent(foldOpp!.id)}`,
                    {
                        method: "POST",
                    },
                )
            ).status,
        ).toBe(200);

        const afterFoldOpps = (await (
            await fetch(`${base}/api/sessions/${sid}/opportunities`)
        ).json()) as Array<{
            id: string;
            targetNodeId: string;
            recipeName: string;
            sourceNodeIds?: string[];
        }>;
        const convLoopOpp = afterFoldOpps.find(
            (o) =>
                o.targetNodeId === convNodeId || (o.sourceNodeIds?.includes(convNodeId) ?? false),
        );
        expect(convLoopOpp).toBeDefined();
        expect(
            (
                await fetch(
                    `${base}/api/sessions/${sid}/apply/${encodeURIComponent(convLoopOpp!.id)}`,
                    { method: "POST" },
                )
            ).status,
        ).toBe(200);

        // Step 0 is now blocked by Step 1 -> 409 with blockingStepIndices & dependentStepIndices
        const blockedResp = await fetch(`${base}/api/sessions/${sid}/undo-step/0`, {
            method: "POST",
        });
        expect(blockedResp.status).toBe(409);
        const blockedBody = (await blockedResp.json()) as {
            success: boolean;
            blockingStepIndices: number[];
            dependentStepIndices: number[];
        };
        expect(blockedBody.success).toBe(false);
        expect(blockedBody.blockingStepIndices).toContain(1);
        expect(blockedBody.dependentStepIndices).toContain(1);

        // Lineage exposes sourceNodes & undoCheck
        const lineageBody = (await (
            await fetch(`${base}/api/sessions/${sid}/lineage/${encodeURIComponent(convNodeId)}`)
        ).json()) as {
            success: boolean;
            sourceNodes: string[];
            undoCheck: { canUndo: boolean };
        };
        expect(lineageBody.success).toBe(true);
        expect(Array.isArray(lineageBody.sourceNodes)).toBe(true);
        expect(typeof lineageBody.undoCheck.canUndo).toBe("boolean");

        // undo-node returns 404 for unknown node
        expect(
            (
                await fetch(`${base}/api/sessions/${sid}/undo-node/nonexistent_node_id`, {
                    method: "POST",
                })
            ).status,
        ).toBe(404);

        // Cascade undo on step 0 reverts both dependent steps cleanly
        const cascadeResp = await fetch(`${base}/api/sessions/${sid}/undo-step/0?cascade=true`, {
            method: "POST",
        });
        expect(cascadeResp.status).toBe(200);
        const cascadeBody = (await cascadeResp.json()) as {
            success: boolean;
            revertedCount: number;
            historyCount: number;
        };
        expect(cascadeBody.success).toBe(true);
        expect(cascadeBody.revertedCount).toBe(2);
        expect(cascadeBody.historyCount).toBe(0);

        // Re-apply ConvBnFolding and undo it via POST /undo-node/:nodeId
        expect(
            (
                await fetch(
                    `${base}/api/sessions/${sid}/apply/${encodeURIComponent(foldOpp!.id)}`,
                    {
                        method: "POST",
                    },
                )
            ).status,
        ).toBe(200);
        const undoNodeResp = await fetch(
            `${base}/api/sessions/${sid}/undo-node/${encodeURIComponent(convNodeId)}`,
            { method: "POST" },
        );
        expect(undoNodeResp.status).toBe(200);
        const undoNodeBody = (await undoNodeResp.json()) as {
            success: boolean;
            historyCount: number;
        };
        expect(undoNodeBody.success).toBe(true);
        expect(undoNodeBody.historyCount).toBe(0);
    });
});
