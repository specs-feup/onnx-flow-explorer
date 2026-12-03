import type { Server } from "http";
import { describe, expect, it } from "vitest";
import {
    ExplorerSession,
    collectGraphInputSpecs,
    createExplorerApp,
    findSampleWorkload,
} from "../../src/index.js";

describe("ModelVerifier & ORT Equivalence Endpoint", () => {
    it("collects dynamic and static top-level graph input specs", () => {
        const pw = findSampleWorkload("sample:pointwise-residual")!;
        const pwSpecs = collectGraphInputSpecs(pw.build());
        expect(pwSpecs.length).toBe(1);
        expect(pwSpecs[0].id).toBe("mb_X");
        expect(pwSpecs[0].isDynamic).toBe(true);

        const fus = findSampleWorkload("sample:fusion-pipeline")!;
        const fusSpecs = collectGraphInputSpecs(fus.build());
        expect(fusSpecs.length).toBe(2);
        expect(fusSpecs.every((s) => !s.isDynamic)).toBe(true);
    });

    it("verifies numerical equivalence via ORT WASM after matrix-npu lowering on Pointwise Residual", async () => {
        const pw = findSampleWorkload("sample:pointwise-residual")!;
        const session = new ExplorerSession(pw.build(), pw.name, {
            targetProfile: "matrix-npu",
            specializeShapes: { inputShapes: { mb_X: [1, 8, 3, 3] } },
        });
        session.runPipeline();

        const report = await session.verifyEquivalence();
        expect(report.error).toBeUndefined();
        expect(report.passed).toBe(true);
        expect(report.inputShapes["mb_X"]).toEqual([1, 8, 3, 3]);
        expect(report.inputPreviews["mb_X"].sample.length).toBeGreaterThan(0);
        expect(report.outputs.length).toBe(1);
        expect(report.outputs[0].shapeMatch).toBe(true);
        expect(report.outputs[0].currentShape).toEqual([1, 8, 3, 3]);
        expect(report.outputs[0].elementCount).toBe(72);
        expect(report.outputs[0].sampleCurrent.length).toBe(8);
        expect(report.outputs[0].sampleOriginal.length).toBe(8);
        expect(report.outputs[0].maxAbsDiff).toBeLessThan(1e-4);
    }, 30000);

    it("verifies equivalence over POST /api/sessions/:id/verify on vector-dsp Fusion Pipeline", async () => {
        const handle = createExplorerApp();
        const server = await new Promise<Server>((resolve) => {
            const s = handle.app.listen(0, () => resolve(s));
        });
        try {
            const addr = server.address();
            const port = typeof addr === "object" && addr !== null ? addr.port : 0;
            const base = `http://127.0.0.1:${port}`;

            const created = (await (
                await fetch(`${base}/api/sessions`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ sampleId: "sample:fusion-pipeline" }),
                })
            ).json()) as {
                success: boolean;
                sessionId: string;
                inputSpecs: Array<{ id: string; isDynamic: boolean }>;
            };
            expect(created.success).toBe(true);
            expect(created.inputSpecs.length).toBe(2);

            await fetch(`${base}/api/sessions/${created.sessionId}/run-pipeline`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ targetProfile: "vector-dsp", vectorWidth: 4, fuse: true }),
            });

            const verifyResp = await fetch(`${base}/api/sessions/${created.sessionId}/verify`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ seed: 7 }),
            });
            expect(verifyResp.status).toBe(200);
            const verifyJson = (await verifyResp.json()) as {
                success: boolean;
                report: {
                    passed: boolean;
                    outputs: Array<{ passed: boolean; maxAbsDiff: number }>;
                };
            };
            expect(verifyJson.success).toBe(true);
            expect(verifyJson.report.passed).toBe(true);
            expect(verifyJson.report.outputs[0].maxAbsDiff).toBeLessThan(1e-4);
        } finally {
            handle.clearTimers();
            await new Promise<void>((resolve) => server.close(() => resolve()));
        }
    }, 30000);

    it("verifies equivalence on the 6th sample workload (2-Layer MLP Block) under matrix-npu", async () => {
        const mlp = findSampleWorkload("sample:mlp-block")!;
        const session = new ExplorerSession(mlp.build(), mlp.name, {
            targetProfile: "matrix-npu",
        });
        const res = session.runPipeline();
        expect(res.state.loopSummary.tile).toBeGreaterThan(0);

        const report = await session.verifyEquivalence();
        expect(report.error).toBeUndefined();
        expect(report.passed).toBe(true);
        expect(report.outputs[0].currentShape).toEqual([4, 4]);
        expect(report.outputs[0].maxAbsDiff).toBeLessThan(1e-4);
    }, 30000);
});
