import fs from "fs";
import os from "os";
import path from "path";
import { describe, expect, it } from "vitest";
import { validateGraph } from "@specs-feup/onnx-flow";
import {
    EXPLORER_PASS_NAMES,
    ExplorerSession,
    SAMPLE_WORKLOADS,
    findSampleWorkload,
    getExplorerProfileSummaries,
    resolveExplorerProfile,
} from "../../src/index.js";

describe("SampleWorkloads & ExplorerSession", () => {
    it("builds and validates all 6 built-in sample workloads", () => {
        expect(SAMPLE_WORKLOADS.length).toBe(6);
        for (const sample of SAMPLE_WORKLOADS) {
            expect(findSampleWorkload(sample.id)).toBe(sample);
            const g = sample.build();
            expect(g.getOperationNodes().length).toBeGreaterThan(0);
            expect(() =>
                validateGraph(g, { checkDanglingEdges: true, checkScope: true }),
            ).not.toThrow();
        }
        expect(findSampleWorkload("sample:does-not-exist")).toBeUndefined();
    });

    it("resolves all target profiles and generates profile summaries", () => {
        expect(resolveExplorerProfile("none")).toBeUndefined();
        expect(resolveExplorerProfile(undefined)).toBeUndefined();
        expect(resolveExplorerProfile("scalar-cgra")?.name).toBe("scalar-cgra");
        expect(resolveExplorerProfile("vector-dsp")?.name).toBe("vector-dsp");
        expect(resolveExplorerProfile("matrix-npu")?.name).toBe("matrix-npu");

        const summaries = getExplorerProfileSummaries();
        expect(summaries.map((s) => s.name)).toEqual(["scalar-cgra", "vector-dsp", "matrix-npu"]);
        const npu = summaries.find((s) => s.name === "matrix-npu");
        expect(npu?.preferredLayout).toBe("NHWC");
        expect(npu?.matrixTile).toEqual([4, 4, 4]);
        expect(npu?.vectorWidth).toBe(4);
        expect(npu?.nativePrimitives.length).toBeGreaterThan(0);
        expect(Array.isArray(npu?.nativeTensorOps)).toBe(true);
    });

    it("resolves custom ISA profiles and enforces nativePrimitives / nativeTensorOps during lowering", () => {
        const customProfile = resolveExplorerProfile({
            targetProfile: "custom",
            schedulePreset: "none",
            exactOnly: false,
            customNativePrimitives: ["Add", "Mul", "Relu", "Loop", "Gather"],
            customNativeTensorOps: ["Transpose"],
            preferredLayout: "NHWC",
            vectorWidth: 8,
            matrixTile: [2, 2, 2],
        });
        expect(customProfile).toBeDefined();
        expect(customProfile?.name).toBe("custom-isa");
        expect(customProfile?.nativePrimitives.has("Relu")).toBe(true);
        // Every nativeTensorOp must also be preserved as a nativePrimitive
        expect(customProfile?.nativePrimitives.has("Transpose")).toBe(true);
        expect(customProfile?.nativeTensorOps?.has("Transpose")).toBe(true);
        expect(customProfile?.nativePrimitives.has("Gemm")).toBe(false);
        expect(customProfile?.preferredLayout).toBe("NHWC");
        expect(customProfile?.vectorWidth).toBe(8);
        expect(customProfile?.matrixTile).toEqual([2, 2, 2]);

        // Test Canonicalization on MLP Block: when Relu is in custom ISA, Relu stays; Gemm gets lowered.
        const mlp = findSampleWorkload("sample:mlp-block")!;
        const keepReluSession = new ExplorerSession(mlp.build(), mlp.name, {
            targetProfile: "custom",
            customNativePrimitives: ["Add", "Mul", "Relu", "MatMul"],
            exactOnly: false,
        });
        keepReluSession.runPass("Canonicalization");
        const keepOps = new Set(
            Array.from(keepReluSession.graph.getOperationNodes()).map((n) => n.type),
        );
        expect(keepOps.has("Relu")).toBe(true);
        expect(keepOps.has("Gemm")).toBe(false);

        // When Relu is NOT in custom ISA, Canonicalization decomposes Relu (e.g. into Max).
        const lowerReluSession = new ExplorerSession(mlp.build(), mlp.name, {
            targetProfile: "custom",
            customNativePrimitives: ["Add", "Mul", "Max", "MatMul"],
            exactOnly: false,
        });
        lowerReluSession.runPass("Canonicalization");
        const lowerOps = new Set(
            Array.from(lowerReluSession.graph.getOperationNodes()).map((n) => n.type),
        );
        expect(lowerOps.has("Relu")).toBe(false);
    });

    it("exercises all 14 individual passes via runPass()", () => {
        // 1. CNN Block: ConvBnFolding + LoopLowering + LoopTiling + InferShapes
        const cnn = findSampleWorkload("sample:cnn-conv-bn-relu")!;
        const cnnSession = new ExplorerSession(cnn.build(), cnn.name, {
            targetProfile: "scalar-cgra",
            tileSize: 4,
        });
        const foldRes = cnnSession.runPass("ConvBnFolding");
        expect(foldRes.passName).toBe("ConvBnFolding");
        expect(foldRes.changed).toBe(true);

        // 2. Pointwise Residual: SpecializeShapes + LayoutLegalization + MatrixTileLowering + VectorLoopLowering
        const pw = findSampleWorkload("sample:pointwise-residual")!;
        const pwSession = new ExplorerSession(pw.build(), pw.name, {
            targetProfile: "matrix-npu",
            specializeShapes: { defaultDim: 1 },
        });
        expect(pwSession.runPass("SpecializeShapes").changed).toBe(true);
        expect(pwSession.runPass("LayoutLegalization").changed).toBe(true);
        expect(pwSession.getState().loopSummary.nhwcOps).toBeGreaterThan(0);
        expect(pwSession.runPass("MatrixTileLowering").changed).toBe(true);
        expect(pwSession.runPass("VectorLoopLowering").changed).toBe(true);
        expect(pwSession.runPass("LoopTiling").passName).toBe("LoopTiling");

        // 3. Softmax & Residual Fork: remaining optimization/lowering passes
        const fork = findSampleWorkload("sample:residual-fork")!;
        const forkSession = new ExplorerSession(fork.build(), fork.name, {
            targetProfile: "scalar-cgra",
            exactOnly: false,
        });
        const remainingPasses = [
            "Canonicalization",
            "CommonSubexpressionElimination",
            "ConstantFolding",
            "AlgebraicSimplification",
            "ShapeOptimization",
            "DeadCodeElimination",
            "LoopLowering",
            "InferShapes",
        ] as const;
        for (const p of remainingPasses) {
            const r = forkSession.runPass(p);
            expect(r.passName).toBe(p);
            expect(r.durationMs).toBeGreaterThanOrEqual(0);
        }
        expect(forkSession.getState().loopSummary.scalar).toBeGreaterThan(0);

        // Confirm all 14 declared pass names were covered
        expect(EXPLORER_PASS_NAMES.length).toBe(14);
    });

    it("applies single-step opportunities, tracks lineage, and supports selective undo/reset", () => {
        const sm = findSampleWorkload("sample:softmax")!;
        const session = new ExplorerSession(sm.build(), sm.name, {
            targetProfile: "scalar-cgra",
            schedulePreset: "sfu-loops",
            exactOnly: true,
        });

        // Verify toDecompositionOptions populates schedule, exactOnly, tileSize, etc.
        const decompOpts = session.toDecompositionOptions({
            tileSize: 8,
            vectorWidth: 4,
            matrixTile: [4, 4, 4],
            preferredLayout: "NHWC",
            specializeShapes: { defaultDim: 2 },
        });
        expect(decompOpts.schedule).toBeDefined();
        expect(decompOpts.recipeFilter).toEqual({ exactOnly: true });
        expect(decompOpts.tileSize).toBe(8);
        expect(decompOpts.vectorWidth).toBe(4);
        expect(decompOpts.matrixTile).toEqual([4, 4, 4]);
        expect(decompOpts.preferredLayout).toBe("NHWC");
        expect(decompOpts.specializeShapes).toEqual({ defaultDim: 2 });

        // Empty undo/redo returns null safely
        expect(session.undo()).toBeNull();
        expect(session.redo()).toBeNull();

        // Find and apply an opportunity
        session.updateConfig({ exactOnly: false });
        const opps = session.getOpportunities();
        expect(opps.length).toBeGreaterThan(0);
        expect(session.applyOpportunity("nonexistent-id")).toBe(false);
        expect(session.applyOpportunity(opps[0].id)).toBe(true);

        const hist = session.getHistorySummary();
        expect(hist.length).toBe(1);
        expect(hist[0].canUndoStep).toBe(true);

        // Node history, lineage, and derived nodes
        const targetId = opps[0].targetNodeId.split(",")[0];
        expect(session.getNodeHistory(targetId).length).toBeGreaterThan(0);
        expect(session.getNodeLineage(targetId).length).toBeGreaterThan(0);
        expect(Array.isArray(session.getDerivedNodes(targetId, true))).toBe(true);

        // Selective undo on step 0
        expect(session.canUndoStep(0).canUndo).toBe(true);
        expect(session.undoStep(0)).toBeDefined();
        expect(session.getHistorySummary().length).toBe(0);

        // Run pipeline then reset()
        session.runPipeline({
            targetProfile: "vector-dsp",
            vectorWidth: 4,
            schedulePreset: "none",
        });
        expect(session.getState().historyCount).toBeGreaterThan(0);
        const resetState = session.reset();
        expect(resetState.historyCount).toBe(0);
        expect(resetState.canUndo).toBe(false);
        expect(resetState.canRedo).toBe(false);
    });

    it("loads sessions cleanly from .json and binary .onnx files via fromFile() and fromOnnxModel()", async () => {
        const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "explorer-session-test-"));
        try {
            const sample = findSampleWorkload("sample:fusion-pipeline")!;
            const orig = new ExplorerSession(sample.build(), sample.name);

            const jsonPath = path.join(tmpDir, "model.json");
            const onnxPath = path.join(tmpDir, "model.onnx");

            const rawJson = orig.getOutputOnnxJson();
            fs.writeFileSync(jsonPath, JSON.stringify(rawJson), "utf8");
            fs.writeFileSync(onnxPath, Buffer.from(await orig.getOutputOnnxBuffer()));

            const fromModel = ExplorerSession.fromOnnxModel(rawJson, "in_mem.json");
            expect(fromModel.graph.getOperationNodes().length).toBe(
                orig.graph.getOperationNodes().length,
            );

            const fromJson = await ExplorerSession.fromFile(jsonPath, "model.json");
            expect(fromJson.graph.getOperationNodes().length).toBe(
                orig.graph.getOperationNodes().length,
            );

            const fromOnnx = await ExplorerSession.fromFile(onnxPath, "model.onnx");
            expect(fromOnnx.graph.getOperationNodes().length).toBe(
                orig.graph.getOperationNodes().length,
            );
        } finally {
            fs.rmSync(tmpDir, { recursive: true, force: true });
        }
    });
});
