/**
 * @file MenuBar.tsx
 * @description Top navigation bar and functionally grouped toolbar for ONNX-Flow Explorer.
 * Organizes controls into clear visual groups:
 *   Row 1: Navigation + Model Title + Visualizer/Editor Segmented Switch + Live Metric Pills
 *   Row 2: [Primary Actions] | [History] | [View & Style] | [Export ▾]
 */

import { useCallback, useEffect, useState, type CSSProperties } from "react";
import { Link, useParams } from "react-router-dom";
import * as DropdownMenu from "@radix-ui/react-dropdown-menu";

import Dropdown from "@/components/visualizer/LayoutSelector";
import ColorPicker from "@/components/visualizer/ColorPicker.tsx";
import ThemeSelector from "@/components/visualizer/ThemeSelector.tsx";
import OrtResultModal from "@/components/visualizer/OrtResultModal.tsx";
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
    setNodeColor?: (c: string | undefined) => void;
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
    onAutoLayout?: () => void;
    hasUncompiledEdits?: boolean;
}

const pillStyle: CSSProperties = {
    display: "inline-flex",
    alignItems: "center",
    gap: "4px",
    padding: "2px 8px",
    borderRadius: "999px",
    fontSize: "11px",
    fontWeight: 600,
    backgroundColor: "#25242d",
    border: "1px solid #4d4a59",
    color: "#e5e5e7",
};

const groupBoxStyle: CSSProperties = {
    display: "inline-flex",
    alignItems: "center",
    gap: "5px",
    padding: "3px 6px",
    borderRadius: "7px",
    backgroundColor: "rgba(255, 255, 255, 0.03)",
    border: "1px solid #353342",
};

const groupLabelStyle: CSSProperties = {
    fontSize: "10px",
    fontWeight: 700,
    textTransform: "uppercase",
    letterSpacing: "0.06em",
    color: "#8f8d9e",
    marginRight: "2px",
    userSelect: "none",
};

export default function MenuBar(props: MenuBarProps) {
    const { sessionId } = useParams();
    const [busy, setBusy] = useState(false);
    const [verifying, setVerifying] = useState(false);
    const [verifyReport, setVerifyReport] = useState<VerificationReport | null>(null);
    const [showOrtModal, setShowOrtModal] = useState(false);

    useEffect(() => {
        setVerifyReport(null);
        setShowOrtModal(false);
    }, [props.historyCount, props.metrics?.totalOps, sessionId]);

    const handleUndo = useCallback(async () => {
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
    }, [sessionId, props, busy]);

    const handleRedo = useCallback(async () => {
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
    }, [sessionId, props, busy]);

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

    const handleVerify = async (seed?: number) => {
        if (!sessionId || verifying) return;
        setVerifying(true);
        try {
            const report = await verifySessionEquivalence(
                sessionId,
                seed !== undefined ? { seed } : undefined,
            );
            setVerifyReport(report);
            setShowOrtModal(true);
        } catch (err) {
            setVerifyReport({
                passed: false,
                durationMs: 0,
                atol: 1e-4,
                rtol: 1e-3,
                seed: seed ?? 42,
                inputShapes: {},
                outputs: [],
                error: err instanceof Error ? err.message : String(err),
            });
            setShowOrtModal(true);
        } finally {
            setVerifying(false);
        }
    };

    // Global Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z shortcuts in Visualizer Mode
    useEffect(() => {
        const onKeyDown = (e: KeyboardEvent) => {
            if (props.editorMode.isActive) return;
            const tag = (e.target as HTMLElement | null)?.tagName;
            if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
            if ((e.ctrlKey || e.metaKey) && !e.altKey) {
                const k = e.key.toLowerCase();
                if (k === "z" && !e.shiftKey) {
                    e.preventDefault();
                    void handleUndo();
                } else if (k === "y" || (k === "z" && e.shiftKey)) {
                    e.preventDefault();
                    void handleRedo();
                }
            }
        };
        window.addEventListener("keydown", onKeyDown);
        return () => window.removeEventListener("keydown", onKeyDown);
    }, [props.editorMode.isActive, handleUndo, handleRedo]);

    const encodedId = encodeURIComponent(sessionId ?? "");
    const metrics = props.metrics;
    const ls = props.loopSummary;

    return (
        <header style={props.style}>
            {/* Row 1: Identity + Mode Switch + Live Telemetry */}
            <div
                style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    flexWrap: "wrap",
                    gap: "10px",
                    marginBottom: "10px",
                }}
            >
                <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
                    <Link
                        to="/"
                        style={{
                            color: "#d3adf7",
                            textDecoration: "none",
                            fontWeight: 700,
                            fontSize: "12px",
                            border: "1px solid #533b6e",
                            padding: "4px 10px",
                            borderRadius: "6px",
                            background: "#262033",
                        }}
                    >
                        ← Home
                    </Link>

                    <h1 style={{ fontSize: "16px", fontWeight: 700, margin: 0, color: "#ffffff" }}>
                        {props.sessionName || sessionId || "ONNX-Flow Explorer"}
                    </h1>

                    {/* Distinctive Segmented Mode Switcher */}
                    <div
                        role="group"
                        aria-label="Workspace Mode"
                        style={{
                            display: "inline-flex",
                            background: "#131218",
                            border: "1px solid #494557",
                            borderRadius: "8px",
                            padding: "2px",
                            gap: "2px",
                        }}
                    >
                        <button
                            type="button"
                            onClick={() => props.editorMode.setMode(false)}
                            style={{
                                padding: "3px 10px",
                                fontSize: "12px",
                                fontWeight: !props.editorMode.isActive ? 700 : 500,
                                borderRadius: "6px",
                                border: "none",
                                background: !props.editorMode.isActive ? "#2563eb" : "transparent",
                                color: !props.editorMode.isActive ? "#ffffff" : "#9f9da7",
                            }}
                        >
                            Visualizer
                        </button>
                        <button
                            type="button"
                            onClick={() => props.editorMode.setMode(true)}
                            style={{
                                padding: "3px 10px",
                                fontSize: "12px",
                                fontWeight: props.editorMode.isActive ? 700 : 500,
                                borderRadius: "6px",
                                border: "none",
                                background: props.editorMode.isActive ? "#d97706" : "transparent",
                                color: props.editorMode.isActive ? "#ffffff" : "#9f9da7",
                            }}
                        >
                            Editor
                        </button>
                    </div>
                </div>

                {metrics && (
                    <div style={{ display: "flex", alignItems: "center", gap: "6px", flexWrap: "wrap" }}>
                        {props.editorMode.isActive && props.hasUncompiledEdits && (
                            <span
                                style={{
                                    ...pillStyle,
                                    borderColor: "#f59e0b",
                                    backgroundColor: "#451a03",
                                    color: "#fde68a",
                                }}
                            >
                                Uncompiled edits
                            </span>
                        )}
                        <span style={pillStyle}>Ops: {metrics.totalOps}</span>
                        <span style={pillStyle}>Loops: {metrics.loopCount}</span>
                        {ls && ls.tile > 0 && (
                            <span style={{ ...pillStyle, borderColor: "#8b5cf6", color: "#ddd6fe" }}>
                                tile: {ls.tile} ({ls.tileKernels} kernels)
                            </span>
                        )}
                        {ls && ls.vector > 0 && (
                            <span style={{ ...pillStyle, borderColor: "#14b8a6", color: "#99f6e4" }}>
                                vec: {ls.vector}
                            </span>
                        )}
                        {ls && ls.scalar > 0 && (
                            <span style={{ ...pillStyle, borderColor: "#f59e0b", color: "#fde68a" }}>
                                scalar: {ls.scalar}
                            </span>
                        )}
                        {ls && ls.aguPointers > 0 && (
                            <span style={{ ...pillStyle, borderColor: "#f97316", color: "#fed7aa" }}>
                                AGU: {ls.aguPointers}
                            </span>
                        )}
                        {ls && ls.nhwcOps + (ls.nhwcTensors ?? 0) > 0 && (
                            <span style={{ ...pillStyle, borderColor: "#22c55e", color: "#bbf7d0" }}>
                                NHWC{ls.nhwcOps > 0 ? `: ${ls.nhwcOps}` : ""}
                            </span>
                        )}
                        <span style={pillStyle}>Steps: {props.historyCount}</span>
                        {verifyReport && (
                            <button
                                type="button"
                                onClick={() => setShowOrtModal(true)}
                                title="Click to inspect full ONNX Runtime input/output values and equivalence report"
                                style={{
                                    ...pillStyle,
                                    cursor: "pointer",
                                    borderColor: verifyReport.passed ? "#22c55e" : "#ef4444",
                                    backgroundColor: verifyReport.passed ? "#14532d" : "#7f1d1d",
                                    color: verifyReport.passed ? "#dcfce7" : "#fee2e2",
                                }}
                            >
                                {verifyReport.passed
                                    ? `ORT PASS · maxDiff=${Math.max(
                                          0,
                                          ...verifyReport.outputs.map((o) => o.maxAbsDiff),
                                      ).toExponential(1)} (${verifyReport.durationMs.toFixed(0)}ms) ↗`
                                    : `ORT FAIL ↗`}
                            </button>
                        )}
                    </div>
                )}
            </div>

            {/* Row 2: Functionally Grouped Toolbar */}
            <div
                style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    flexWrap: "wrap",
                    gap: "8px",
                }}
            >
                <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: "8px" }}>
                    {/* Group 1: Primary Workbench Actions */}
                    <div style={groupBoxStyle}>
                        <span style={groupLabelStyle}>
                            {props.editorMode.isActive ? "Build" : "Analyze"}
                        </span>

                        {!props.editorMode.isActive ? (
                            <>
                                {sessionId && (
                                    <button
                                        type="button"
                                        disabled={verifying || busy}
                                        onClick={() => void handleVerify()}
                                        title="Run original vs current model in ONNX Runtime (WASM)"
                                        style={{
                                            background: "linear-gradient(135deg, #15803d, #166534)",
                                            borderColor: "#22c55e",
                                            color: "#ffffff",
                                            fontWeight: 700,
                                        }}
                                    >
                                        {verifying ? "Verifying..." : "✓ Verify (ORT)"}
                                    </button>
                                )}

                                {props.compareMode && (
                                    <button
                                        type="button"
                                        onClick={() =>
                                            props.compareMode!.setMode(!props.compareMode!.isActive)
                                        }
                                        title="Toggle side-by-side Original vs Current graph comparison"
                                        style={{
                                            background: props.compareMode.isActive
                                                ? "linear-gradient(135deg, #7c3aed, #5b21b6)"
                                                : "#282238",
                                            borderColor: props.compareMode.isActive
                                                ? "#c4b5fd"
                                                : "#6d28d9",
                                            color: "#ffffff",
                                            fontWeight: 600,
                                        }}
                                    >
                                        {props.compareMode.isActive ? "⇄ Exit Compare" : "⇄ Compare"}
                                    </button>
                                )}

                                <button
                                    type="button"
                                    onClick={async () => {
                                        const nextVisible = !props.panelVisibility.isVisible;
                                        props.panelVisibility.setVisibility(nextVisible);
                                        if (nextVisible && props.onRefreshOpportunities) {
                                            await props.onRefreshOpportunities();
                                        }
                                    }}
                                    style={{
                                        background: props.panelVisibility.isVisible
                                            ? "#312e81"
                                            : "#242538",
                                        borderColor: props.panelVisibility.isVisible
                                            ? "#818cf8"
                                            : "#4f46e5",
                                        color: "#ffffff",
                                        fontWeight: 600,
                                    }}
                                >
                                    {props.panelVisibility.isVisible
                                        ? "◫ Hide Panel"
                                        : "◫ Compiler"}
                                </button>
                            </>
                        ) : (
                            <>
                                <button
                                    type="button"
                                    onClick={props.onCompileOnnxModel}
                                    style={{
                                        background: "linear-gradient(135deg, #15803d, #166534)",
                                        borderColor: "#22c55e",
                                        color: "#ffffff",
                                        fontWeight: 700,
                                    }}
                                >
                                    ▶ Compile ONNX
                                </button>
                                {props.onValidateGraph && (
                                    <button
                                        type="button"
                                        onClick={props.onValidateGraph}
                                        style={{
                                            background: "linear-gradient(135deg, #0369a1, #075985)",
                                            borderColor: "#38bdf8",
                                            color: "#ffffff",
                                            fontWeight: 600,
                                        }}
                                    >
                                        ✓ Validate
                                    </button>
                                )}
                                {sessionId && (
                                    <button
                                        type="button"
                                        disabled={
                                            verifying ||
                                            busy ||
                                            Boolean(props.hasUncompiledEdits) ||
                                            (metrics?.totalOps ?? 0) === 0
                                        }
                                        onClick={() => void handleVerify()}
                                        title={
                                            props.hasUncompiledEdits
                                                ? "Compile your edited graph first to run ONNX Runtime"
                                                : (metrics?.totalOps ?? 0) === 0
                                                  ? "Add and compile at least one operation to run ONNX Runtime"
                                                  : "Run the compiled model in ONNX Runtime (WASM)"
                                        }
                                        style={{
                                            background: "#1c3324",
                                            borderColor: "#22c55e",
                                            color: "#dcfce7",
                                            fontWeight: 600,
                                        }}
                                    >
                                        {verifying ? "Running ORT..." : "✓ Run ORT"}
                                    </button>
                                )}
                                {props.onAutoLayout && (
                                    <button
                                        type="button"
                                        onClick={props.onAutoLayout}
                                        title="Re-run automatic graph layout in Editor Mode"
                                    >
                                        ⊞ Auto-Layout
                                    </button>
                                )}
                                <button
                                    type="button"
                                    onClick={() =>
                                        props.panelVisibility.setVisibility(
                                            !props.panelVisibility.isVisible,
                                        )
                                    }
                                    style={{
                                        background: props.panelVisibility.isVisible
                                            ? "#312e81"
                                            : "#242538",
                                        borderColor: "#6366f1",
                                        color: "#ffffff",
                                        fontWeight: 600,
                                    }}
                                >
                                    &#9776; Node Editor
                                </button>
                            </>
                        )}
                    </div>

                    {/* Group 2: History Controls */}
                    {!props.editorMode.isActive && sessionId && (
                        <div style={groupBoxStyle}>
                            <span style={groupLabelStyle}>History</span>
                            <button
                                type="button"
                                disabled={!props.canUndo || busy}
                                onClick={() => void handleUndo()}
                                title="Undo last step (Ctrl+Z)"
                            >
                                ↩ Undo
                            </button>
                            <button
                                type="button"
                                disabled={!props.canRedo || busy}
                                onClick={() => void handleRedo()}
                                title="Redo step (Ctrl+Y)"
                            >
                                ↪ Redo
                            </button>
                            <button
                                type="button"
                                disabled={props.historyCount === 0 || busy}
                                onClick={() => void handleReset()}
                                title="Reset graph and history back to initial loaded model"
                                style={{
                                    borderColor: props.historyCount > 0 ? "#b45309" : undefined,
                                }}
                            >
                                ↺ Reset
                            </button>
                        </div>
                    )}

                    {/* Group 3: View & Styling Controls */}
                    <div style={groupBoxStyle}>
                        <span style={groupLabelStyle}>View</span>
                        <Dropdown setLayout={props.setLayout} />
                        <ThemeSelector setStylesheet={props.setStylesheet} />
                        <ColorPicker
                            value={props.nodeColor}
                            onChange={(c) => props.setNodeColor?.(c)}
                        />
                    </div>
                </div>

                {/* Group 4: Consolidated Export Dropdown */}
                {!props.editorMode.isActive && sessionId && (
                    <div style={groupBoxStyle}>
                        <DropdownMenu.Root>
                            <DropdownMenu.Trigger asChild>
                                <button
                                    type="button"
                                    style={{
                                        background: "#1e293b",
                                        borderColor: "#475569",
                                        color: "#f8fafc",
                                        fontWeight: 600,
                                    }}
                                >
                                    &#10515; Export ▾
                                </button>
                            </DropdownMenu.Trigger>
                            <DropdownMenu.Portal>
                                <DropdownMenu.Content
                                    className="DropdownMenuContent"
                                    sideOffset={6}
                                    align="end"
                                    style={{ minWidth: "185px", padding: "4px" }}
                                >
                                    <DropdownMenu.Item asChild>
                                        <a
                                            className="DropdownMenuItem"
                                            style={{
                                                display: "block",
                                                width: "100%",
                                                border: "none",
                                                background: "transparent",
                                                fontSize: "13px",
                                            }}
                                            href={`/api/sessions/${encodedId}/export/onnx`}
                                            download
                                        >
                                            &#10515; Binary Model (.onnx)
                                        </a>
                                    </DropdownMenu.Item>
                                    <DropdownMenu.Item asChild>
                                        <a
                                            className="DropdownMenuItem"
                                            style={{
                                                display: "block",
                                                width: "100%",
                                                border: "none",
                                                background: "transparent",
                                                fontSize: "13px",
                                            }}
                                            href={`/api/sessions/${encodedId}/export/onnx-json`}
                                            download
                                        >
                                            &#10515; ONNX Proto (.json)
                                        </a>
                                    </DropdownMenu.Item>
                                    <DropdownMenu.Item asChild>
                                        <a
                                            className="DropdownMenuItem"
                                            style={{
                                                display: "block",
                                                width: "100%",
                                                border: "none",
                                                background: "transparent",
                                                fontSize: "13px",
                                            }}
                                            href={`/api/sessions/${encodedId}/export/unified-json`}
                                            download
                                        >
                                            &#10515; Unified Graph (.json)
                                        </a>
                                    </DropdownMenu.Item>
                                    <DropdownMenu.Item asChild>
                                        <a
                                            className="DropdownMenuItem"
                                            style={{
                                                display: "block",
                                                width: "100%",
                                                border: "none",
                                                background: "transparent",
                                                fontSize: "13px",
                                            }}
                                            href={`/api/sessions/${encodedId}/export/dot`}
                                            download
                                        >
                                            &#10515; Graphviz DOT (.dot)
                                        </a>
                                    </DropdownMenu.Item>
                                </DropdownMenu.Content>
                            </DropdownMenu.Portal>
                        </DropdownMenu.Root>
                    </div>
                )}
            </div>

            <OrtResultModal
                isOpen={showOrtModal}
                report={verifyReport}
                running={verifying}
                onClose={() => setShowOrtModal(false)}
                onRerun={(nextSeed) => void handleVerify(nextSeed)}
            />
        </header>
    );
}
