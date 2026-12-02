/**
 * @file MenuBar.tsx
 * @description Top navigation bar and toolbar for ONNX-Flow Explorer. Shows live graph
 * metrics and lowering badges (tile / vec / AGU / NHWC), layout/theme/color pickers,
 * backend-driven Undo/Redo, export downloads (.onnx, .json, unified .json, .dot),
 * and Visualizer / Editor mode switching.
 */

import { useEffect, useState, type CSSProperties } from "react";
import { Link, useParams } from "react-router-dom";

import Dropdown from "@/components/visualizer/LayoutSelector";
import ColorPicker from "@/components/visualizer/ColorPicker.tsx";
import ThemeSelector from "@/components/visualizer/ThemeSelector.tsx";
import {
    redoTransformation,
    resetSession,
    undoTransformation,
    verifySessionEquivalence,
} from "@/api/api.ts";
import type {
    ExplorerGraphState,
    GraphMetrics,
    LoopGranularitySummary,
    VerificationReport,
} from "@/types/Onnx.ts";

interface MenuBarProps {
    style: CSSProperties;
    sessionName?: string;
    metrics?: GraphMetrics | null;
    loopSummary?: LoopGranularitySummary | null;
    canUndo: boolean;
    canRedo: boolean;
    historyCount: number;
    onStateUpdated: (state: ExplorerGraphState) => void;
    onRefreshOpportunities?: () => Promise<void>;
    panelVisibility: { isVisible: boolean; setVisibility: (visible: boolean) => void };
    setLayout: (layout: string) => void;
    setStylesheet: (stylesheet: any) => void;
    nodeColor?: string;
    setNodeColor?: (c: string) => void;
    editorMode: {
        isActive: boolean;
        setMode: (activate: boolean) => void;
    };
    compareMode?: {
        isActive: boolean;
        setMode: (activate: boolean) => void;
    };
    onCompileOnnxModel?: () => void;
    onValidateGraph?: () => void;
}

const pillStyle: CSSProperties = {
    display: "inline-flex",
    alignItems: "center",
    gap: "4px",
    padding: "2px 8px",
    borderRadius: "999px",
    fontSize: "11px",
    fontWeight: 600,
    backgroundColor: "#2c2a30",
    border: "1px solid #5f5c66",
    color: "#e5e5e7",
};

export default function MenuBar(props: MenuBarProps) {
    const { sessionId } = useParams();
    const [busy, setBusy] = useState(false);
    const [verifying, setVerifying] = useState(false);
    const [verifyReport, setVerifyReport] = useState<VerificationReport | null>(null);

    // Clear stale verification status whenever the graph changes
    useEffect(() => {
        setVerifyReport(null);
    }, [props.historyCount, props.metrics?.totalOps, sessionId]);

    const handleVerify = async () => {
        if (!sessionId || verifying) return;
        setVerifying(true);
        try {
            const report = await verifySessionEquivalence(sessionId);
            setVerifyReport(report);
        } catch (err) {
            setVerifyReport({
                passed: false,
                durationMs: 0,
                atol: 1e-4,
                rtol: 1e-3,
                inputShapes: {},
                outputs: [],
                error: err instanceof Error ? err.message : String(err),
            });
        } finally {
            setVerifying(false);
        }
    };

    const handleUndo = async () => {
        if (!sessionId || !props.canUndo || busy) return;
        setBusy(true);
        try {
            const nextState = await undoTransformation(sessionId);
            props.onStateUpdated(nextState);
        } catch (err) {
            console.error("Undo failed:", err);
        } finally {
            setBusy(false);
        }
    };

    const handleRedo = async () => {
        if (!sessionId || !props.canRedo || busy) return;
        setBusy(true);
        try {
            const nextState = await redoTransformation(sessionId);
            props.onStateUpdated(nextState);
        } catch (err) {
            console.error("Redo failed:", err);
        } finally {
            setBusy(false);
        }
    };

    const handleReset = async () => {
        if (!sessionId || busy) return;
        setBusy(true);
        try {
            const nextState = await resetSession(sessionId);
            props.onStateUpdated(nextState);
        } catch (err) {
            console.error("Reset failed:", err);
        } finally {
            setBusy(false);
        }
    };

    const encodedId = encodeURIComponent(sessionId ?? "");
    const metrics = props.metrics;
    const ls = props.loopSummary;

    return (
        <header style={props.style}>
            <div
                style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    flexWrap: "wrap",
                    gap: "10px",
                    marginBottom: "8px",
                }}
            >
                <div style={{ display: "flex", alignItems: "center", gap: "12px", flexWrap: "wrap" }}>
                    <Link
                        to="/"
                        style={{
                            color: "#d3adf7",
                            textDecoration: "none",
                            fontWeight: 700,
                            fontSize: "14px",
                            border: "1px solid #533b6e",
                            padding: "4px 10px",
                            borderRadius: "6px",
                            background: "#262033",
                        }}
                    >
                        ← Home
                    </Link>
                    <h1 style={{ fontSize: "18px", margin: 0 }}>
                        {props.sessionName || sessionId || "ONNX-Flow Explorer"}
                    </h1>
                </div>

                {metrics && (
                    <div style={{ display: "flex", alignItems: "center", gap: "6px", flexWrap: "wrap" }}>
                        <span style={pillStyle}>Ops: {metrics.totalOps}</span>
                        <span style={pillStyle}>Loops: {metrics.loopCount}</span>
                        {ls && ls.tile > 0 && (
                            <span style={{ ...pillStyle, borderColor: "#b37feb", color: "#d3adf7" }}>
                                tile: {ls.tile} ({ls.tileKernels} kernels)
                            </span>
                        )}
                        {ls && ls.vector > 0 && (
                            <span style={{ ...pillStyle, borderColor: "#5cdbd3", color: "#87e8de" }}>
                                vec: {ls.vector}
                            </span>
                        )}
                        {ls && ls.scalar > 0 && (
                            <span style={{ ...pillStyle, borderColor: "#ffd666", color: "#ffe58f" }}>
                                scalar: {ls.scalar}
                            </span>
                        )}
                        {ls && ls.aguPointers > 0 && (
                            <span style={{ ...pillStyle, borderColor: "#ff9c6e", color: "#ffbb96" }}>
                                AGU: {ls.aguPointers}
                            </span>
                        )}
                        {ls && ls.nhwcOps + (ls.nhwcTensors ?? 0) > 0 && (
                            <span style={{ ...pillStyle, borderColor: "#95de64", color: "#b7eb8f" }}>
                                NHWC{ls.nhwcOps > 0 ? `: ${ls.nhwcOps}` : ""}
                            </span>
                        )}
                        <span style={pillStyle}>Steps: {props.historyCount}</span>
                        {verifyReport && (
                            <span
                                title={
                                    verifyReport.error
                                        ? verifyReport.error
                                        : verifyReport.outputs
                                              .map(
                                                  (o) =>
                                                      `${o.name}: [${o.currentShape.join("×")}] maxDiff=${o.maxAbsDiff.toExponential(2)}`,
                                              )
                                              .join(" | ")
                                }
                                style={{
                                    ...pillStyle,
                                    borderColor: verifyReport.passed ? "#52c41a" : "#ff4d4f",
                                    backgroundColor: verifyReport.passed ? "#162b17" : "#32191c",
                                    color: verifyReport.passed ? "#b7eb8f" : "#ff9c9e",
                                }}
                            >
                                {verifyReport.passed
                                    ? `ORT PASS (maxDiff=${Math.max(
                                          0,
                                          ...verifyReport.outputs.map((o) => o.maxAbsDiff),
                                      ).toExponential(1)}, ${verifyReport.durationMs.toFixed(0)}ms)`
                                    : `ORT FAIL${verifyReport.error ? `: ${verifyReport.error.slice(0, 48)}` : ""}`}
                            </span>
                        )}
                    </div>
                )}
            </div>

            <div className="button-group" style={{ flexWrap: "wrap", gap: "6px" }}>
                <Dropdown setLayout={props.setLayout} />
                <ThemeSelector setStylesheet={props.setStylesheet} />
                <div style={{ display: "flex", alignItems: "center" }}>
                    <ColorPicker
                        value={props.nodeColor}
                        onChange={(c) => props.setNodeColor?.(c)}
                    />
                </div>

                {!props.editorMode.isActive ? (
                    <button
                        onClick={async () => {
                            const nextVisible = !props.panelVisibility.isVisible;
                            props.panelVisibility.setVisibility(nextVisible);
                            if (nextVisible && props.onRefreshOpportunities) {
                                await props.onRefreshOpportunities();
                            }
                        }}
                    >
                        {props.panelVisibility.isVisible ? "Hide Compiler Panel" : "Compiler & Passes"}
                    </button>
                ) : (
                    <>
                        <button
                            onClick={() =>
                                props.panelVisibility.setVisibility(!props.panelVisibility.isVisible)
                            }
                        >
                            &#9776; Node Editor
                        </button>
                        {props.onValidateGraph && (
                            <button
                                onClick={props.onValidateGraph}
                                style={{ borderColor: "#40a9ff", backgroundColor: "#1a2b3b" }}
                            >
                                ✓ Validate
                            </button>
                        )}
                        <button onClick={props.onCompileOnnxModel}>
                            Compile ONNX Model
                        </button>
                    </>
                )}

                {!props.editorMode.isActive && sessionId && (
                    <>
                        <button disabled={!props.canUndo || busy} onClick={handleUndo}>
                            ↩ Undo
                        </button>
                        <button disabled={!props.canRedo || busy} onClick={handleRedo}>
                            ↪ Redo
                        </button>
                        <button
                            disabled={props.historyCount === 0 || busy}
                            onClick={handleReset}
                            title="Reset graph and history back to initial loaded model"
                        >
                            ↺ Reset
                        </button>
                        <button
                            disabled={verifying || busy}
                            onClick={() => void handleVerify()}
                            title="Run original vs current model in ONNX Runtime (WASM) to verify numerical equivalence"
                            style={{
                                borderColor: "#52c41a",
                                backgroundColor: "#1d2e20",
                            }}
                        >
                            {verifying ? "Verifying..." : "✓ Verify (ORT)"}
                        </button>
                        {props.compareMode && (
                            <button
                                onClick={() =>
                                    props.compareMode!.setMode(!props.compareMode!.isActive)
                                }
                                title="Toggle side-by-side Original vs Current graph comparison"
                                style={{
                                    borderColor: props.compareMode.isActive ? "#b37feb" : undefined,
                                    backgroundColor: props.compareMode.isActive
                                        ? "#432c61"
                                        : undefined,
                                }}
                            >
                                {props.compareMode.isActive ? "⇄ Exit Compare" : "⇄ Compare"}
                            </button>
                        )}
                        <a href={`/api/sessions/${encodedId}/export/onnx`} download>
                            &#10515; .onnx
                        </a>
                        <a href={`/api/sessions/${encodedId}/export/onnx-json`} download>
                            &#10515; ONNX .json
                        </a>
                        <a href={`/api/sessions/${encodedId}/export/unified-json`} download>
                            &#10515; Unified .json
                        </a>
                        <a href={`/api/sessions/${encodedId}/export/dot`} download>
                            &#10515; .dot
                        </a>
                    </>
                )}

                <button
                    onClick={() => props.editorMode.setMode(!props.editorMode.isActive)}
                >
                    {!props.editorMode.isActive ? "Editor Mode" : "Visualizer Mode"}
                </button>
            </div>
        </header>
    );
}
