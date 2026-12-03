/**
 * @file OrtResultModal.tsx
 * @description Detailed modal displaying ONNX Runtime (WASM) execution results alongside
 * numerical equivalence checks between the original and current graphs: seeded input
 * previews, per-output shapes, min/max/mean stats, maxAbsDiff, and sample value comparisons.
 */

import type { VerificationReport } from "@/types/Onnx.ts";

interface OrtResultModalProps {
    isOpen: boolean;
    report: VerificationReport | null;
    running: boolean;
    onClose: () => void;
    onRerun: (seed: number) => void;
}

function fmtNum(n: number | undefined): string {
    if (n === undefined || Number.isNaN(n)) return "—";
    if (!Number.isFinite(n)) return String(n);
    if (Math.abs(n) !== 0 && (Math.abs(n) < 1e-3 || Math.abs(n) >= 1e5)) {
        return n.toExponential(2);
    }
    return Number(n.toFixed(4)).toString();
}

function fmtSample(vals: number[] | undefined): string {
    if (!vals || vals.length === 0) return "[]";
    return `[${vals.map((v) => fmtNum(v)).join(", ")}${vals.length >= 6 ? ", …" : ""}]`;
}

export default function OrtResultModal({
    isOpen,
    report,
    running,
    onClose,
    onRerun,
}: OrtResultModalProps) {
    if (!isOpen || !report) return null;

    const passed = report.passed;
    const inputEntries = Object.entries(
        report.inputPreviews ??
            Object.fromEntries(
                Object.entries(report.inputShapes).map(([k, shape]) => [k, { shape, sample: [] }]),
            ),
    );
    const maxDiffOverall =
        report.outputs.length > 0
            ? Math.max(...report.outputs.map((o) => o.maxAbsDiff))
            : undefined;

    return (
        <div
            style={{
                position: "fixed",
                inset: 0,
                backgroundColor: "rgba(0, 0, 0, 0.68)",
                backdropFilter: "blur(3px)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                zIndex: 10050,
            }}
            onClick={onClose}
        >
            <div
                style={{
                    width: "min(760px, 92vw)",
                    maxHeight: "86vh",
                    overflowY: "auto",
                    background: "#1b1a22",
                    border: `2px solid ${passed ? "#22c55e" : "#ef4444"}`,
                    borderRadius: "10px",
                    padding: "20px",
                    color: "#e5e5e7",
                    display: "flex",
                    flexDirection: "column",
                    gap: "14px",
                    boxShadow: "0 12px 36px rgba(0, 0, 0, 0.6)",
                }}
                onClick={(e) => e.stopPropagation()}
            >
                {/* Header */}
                <div
                    style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        gap: "12px",
                    }}
                >
                    <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                        <span
                            style={{
                                fontSize: "16px",
                                fontWeight: 800,
                                color: passed ? "#4ade80" : "#f87171",
                            }}
                        >
                            {passed
                                ? "✓ ONNX Runtime Execution & Equivalence Passed"
                                : "✕ ONNX Runtime Verification Failed"}
                        </span>
                    </div>
                    <button type="button" onClick={onClose} style={{ padding: "4px 10px" }}>
                        Close
                    </button>
                </div>

                {/* Summary stats strip */}
                <div
                    style={{
                        display: "flex",
                        flexWrap: "wrap",
                        gap: "8px",
                        fontSize: "12px",
                        background: passed ? "rgba(22, 101, 52, 0.25)" : "rgba(127, 29, 29, 0.28)",
                        border: `1px solid ${passed ? "#15803d" : "#b91c1c"}`,
                        borderRadius: "8px",
                        padding: "10px 12px",
                    }}
                >
                    <span>
                        <strong>Runtime:</strong> {report.durationMs.toFixed(1)} ms (WASM)
                    </span>
                    <span>·</span>
                    <span>
                        <strong>Seed:</strong> {report.seed ?? 42}
                    </span>
                    <span>·</span>
                    <span>
                        <strong>Tolerance:</strong> atol={report.atol}, rtol={report.rtol}
                    </span>
                    {maxDiffOverall !== undefined && (
                        <>
                            <span>·</span>
                            <span>
                                <strong>Max Abs Diff:</strong>{" "}
                                <code style={{ color: passed ? "#86efac" : "#fca5a5" }}>
                                    {maxDiffOverall.toExponential(2)}
                                </code>
                            </span>
                        </>
                    )}
                </div>

                {report.error && (
                    <div
                        style={{
                            background: "rgba(239, 68, 68, 0.14)",
                            border: "1px solid #ef4444",
                            borderRadius: "6px",
                            padding: "10px",
                            color: "#fecaca",
                            fontFamily: "monospace",
                            fontSize: "12px",
                            whiteSpace: "pre-wrap",
                        }}
                    >
                        {report.error}
                    </div>
                )}

                {/* Inputs Fed */}
                {inputEntries.length > 0 && (
                    <div>
                        <div style={{ fontWeight: 700, fontSize: "13px", color: "#93c5fd", marginBottom: "6px" }}>
                            Seeded Inputs Fed ({inputEntries.length})
                        </div>
                        <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
                            {inputEntries.map(([name, info]) => (
                                <div
                                    key={name}
                                    style={{
                                        background: "#24232d",
                                        border: "1px solid #3c3a4a",
                                        borderRadius: "6px",
                                        padding: "8px 10px",
                                        fontSize: "12px",
                                        display: "flex",
                                        flexDirection: "column",
                                        gap: "3px",
                                    }}
                                >
                                    <div style={{ display: "flex", justifyContent: "space-between" }}>
                                        <strong>
                                            <code>{name}</code>
                                        </strong>
                                        <span style={{ color: "#86efac" }}>
                                            [{info.shape.join(" × ")}]
                                        </span>
                                    </div>
                                    {info.sample.length > 0 && (
                                        <div style={{ fontSize: "11px", color: "#a1a1aa", fontFamily: "monospace" }}>
                                            values: {fmtSample(info.sample)}
                                        </div>
                                    )}
                                </div>
                            ))}
                        </div>
                    </div>
                )}

                {/* Outputs Produced & Numerical Equivalence */}
                {report.outputs.length > 0 && (
                    <div>
                        <div style={{ fontWeight: 700, fontSize: "13px", color: "#c4b5fd", marginBottom: "6px" }}>
                            Model Outputs &amp; Numerical Equivalence ({report.outputs.length})
                        </div>
                        <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
                            {report.outputs.map((out) => (
                                <div
                                    key={out.name}
                                    style={{
                                        background: "#24232d",
                                        border: `1px solid ${out.passed ? "#2e5c3e" : "#7f1d1d"}`,
                                        borderRadius: "6px",
                                        padding: "10px 12px",
                                        fontSize: "12px",
                                        display: "flex",
                                        flexDirection: "column",
                                        gap: "5px",
                                    }}
                                >
                                    <div
                                        style={{
                                            display: "flex",
                                            justifyContent: "space-between",
                                            alignItems: "center",
                                            flexWrap: "wrap",
                                            gap: "6px",
                                        }}
                                    >
                                        <div>
                                            <strong>
                                                <code>{out.name}</code>
                                            </strong>
                                            {out.originalName !== out.name && (
                                                <span style={{ color: "#a1a1aa", marginLeft: "6px" }}>
                                                    (orig: <code>{out.originalName}</code>)
                                                </span>
                                            )}
                                        </div>
                                        <span
                                            style={{
                                                padding: "2px 8px",
                                                borderRadius: "999px",
                                                fontSize: "11px",
                                                fontWeight: 700,
                                                background: out.passed ? "#14532d" : "#7f1d1d",
                                                color: out.passed ? "#bbf7d0" : "#fecaca",
                                            }}
                                        >
                                            {out.passed ? "MATCH" : "MISMATCH"} · maxDiff=
                                            {out.maxAbsDiff.toExponential(2)}
                                        </span>
                                    </div>

                                    <div
                                        style={{
                                            display: "flex",
                                            flexWrap: "wrap",
                                            gap: "12px",
                                            fontSize: "11px",
                                            color: "#cbd5e1",
                                        }}
                                    >
                                        <span>
                                            Shape:{" "}
                                            <strong>[{out.currentShape.join(" × ")}]</strong>
                                            {!out.shapeMatch && (
                                                <span style={{ color: "#fca5a5" }}>
                                                    {" "}
                                                    (orig: [{out.originalShape.join(" × ")}])
                                                </span>
                                            )}
                                        </span>
                                        {out.elementCount !== undefined && (
                                            <span>Elements: {out.elementCount}</span>
                                        )}
                                        {out.minVal !== undefined && out.maxVal !== undefined && (
                                            <span>
                                                Range: [{fmtNum(out.minVal)} .. {fmtNum(out.maxVal)}]
                                            </span>
                                        )}
                                        {out.meanVal !== undefined && (
                                            <span>Mean: {fmtNum(out.meanVal)}</span>
                                        )}
                                    </div>

                                    {out.sampleCurrent && out.sampleCurrent.length > 0 && (
                                        <div
                                            style={{
                                                background: "#18171f",
                                                borderRadius: "5px",
                                                padding: "6px 8px",
                                                fontFamily: "monospace",
                                                fontSize: "11px",
                                                display: "flex",
                                                flexDirection: "column",
                                                gap: "2px",
                                            }}
                                        >
                                            <div style={{ color: "#93c5fd" }}>
                                                Current : {fmtSample(out.sampleCurrent)}
                                            </div>
                                            {out.sampleOriginal && out.sampleOriginal.length > 0 && (
                                                <div style={{ color: "#a1a1aa" }}>
                                                    Original: {fmtSample(out.sampleOriginal)}
                                                </div>
                                            )}
                                        </div>
                                    )}
                                </div>
                            ))}
                        </div>
                    </div>
                )}

                {/* Footer Actions */}
                <div style={{ display: "flex", justifyContent: "flex-end", gap: "8px" }}>
                    <button
                        type="button"
                        disabled={running}
                        onClick={() => onRerun((report.seed ?? 42) + 1)}
                        style={{
                            background: "#262534",
                            borderColor: "#6366f1",
                            color: "#ffffff",
                        }}
                    >
                        {running ? "Running..." : "↻ Re-run with New Seed"}
                    </button>
                    <button
                        type="button"
                        onClick={onClose}
                        style={{
                            background: passed ? "#15803d" : "#b91c1c",
                            borderColor: passed ? "#22c55e" : "#ef4444",
                            color: "#ffffff",
                            fontWeight: 700,
                        }}
                    >
                        Done
                    </button>
                </div>
            </div>
        </div>
    );
}
