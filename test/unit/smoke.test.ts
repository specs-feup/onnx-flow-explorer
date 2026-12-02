import { describe, it, expect } from "vitest";
import { runSampleReluLowering } from "../../src/index.js";

describe("onnx-flow-template smoke test", () => {
    it("lowers a sample ONNX graph via @specs-feup/onnx-flow", () => {
        const metrics = runSampleReluLowering("vector-dsp");
        expect(metrics.totalOps).toBeGreaterThan(0);
        expect(metrics.loopCount).toBeGreaterThanOrEqual(1);
    });
});
