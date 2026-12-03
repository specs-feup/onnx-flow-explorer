/**
 * @file TransformationOps.tsx
 * @description Modern 3-tab side panel for Visualizer Mode:
 *   1. Compiler & Passes — TargetProfile selector, hardware-lowering knobs, Run Full Pipeline
 *      with pass telemetry, and Run Single Pass controls.
 *   2. Opportunities — Step-by-step recipe opportunity discovery and single-click application.
 *   3. History — Session history timeline with selective step undo via HistoryManager.
 */

import { useEffect, useRef, useState, type CSSProperties } from "react";
import { useParams } from "react-router-dom";
import {
    applyTransformation,
    fetchHistory,
    fetchTransformationOpportunities,
    getCachedSchemas,
    runExplorerPass,
    runExplorerPipeline,
    undoHistoryStep,
    updateSessionConfig,
    type TransformationOpportunity,
} from "@/api/api.ts";
import {
    formatDataType,
    type ExplorerConfig,
    type ExplorerGraphState,
    type ExplorerHistoryStepSummary,
    type ExplorerPipelineRunResult,
    type GraphInputSpec,
} from "@/types/Onnx.ts";

interface TransformationOpsProps {
    style?: CSSProperties;
    config: ExplorerConfig | null;
    inputSpecs?: GraphInputSpec[];
    transformationOps: {
        ops: TransformationOpportunity[];
        setOps: (ops: TransformationOpportunity[]) => void;
    };
    onStateUpdated: (state: ExplorerGraphState) => void;
    onHighlightNodes?: (nodeIds: string[]) => void;
    historyCount: number;
}

type PanelTab = "compiler" | "opportunities" | "history";

const DEFAULT_PASSES = [
    "SpecializeShapes",
    "ConvBnFolding",
    "LayoutLegalization",
    "Canonicalization",
    "DeadCodeElimination",
    "ConstantFolding",
    "AlgebraicSimplification",
    "CommonSubexpressionElimination",
    "ShapeOptimization",
    "MatrixTileLowering",
    "VectorLoopLowering",
    "LoopLowering",
    "LoopTiling",
    "InferShapes",
];

const QUICK_PASSES = [
    "LayoutLegalization",
    "Canonicalization",
    "MatrixTileLowering",
    "VectorLoopLowering",
    "LoopLowering",
    "CommonSubexpressionElimination",
    "DeadCodeElimination",
];

const COMMON_ISA_OPS = [
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Max",
    "Min",
    "Abs",
    "Neg",
    "Sqrt",
    "Exp",
    "Relu",
    "Sigmoid",
    "Tanh",
    "Softmax",
    "MatMul",
    "Gemm",
    "Conv",
    "Where",
    "Equal",
    "Greater",
    "Less",
    "Cast",
    "Loop",
    "If",
    "Gather",
    "ScatterElements",
    "Slice",
    "Reshape",
    "Transpose",
    "Pad",
];

const sectionCardStyle: CSSProperties = {
    background: "#232129",
    border: "1px solid #494554",
    borderRadius: "8px",
    padding: "10px",
    display: "flex",
    flexDirection: "column",
    gap: "8px",
    fontSize: "12px",
    color: "#e5e5e7",
};

const inputStyle: CSSProperties = {
    background: "#19181f",
    color: "#ffffff",
    border: "1px solid #5f5c66",
    borderRadius: "5px",
    padding: "4px 6px",
    fontSize: "12px",
    width: "100%",
};

export default function TransformationOps({
    config,
    inputSpecs = [],
    transformationOps,
    onStateUpdated,
    onHighlightNodes,
    historyCount,
}: TransformationOpsProps) {
    const { sessionId } = useParams();

    const [activeTab, setActiveTab] = useState<PanelTab>("compiler");
    const [busy, setBusy] = useState(false);
    const [statusMsg, setStatusMsg] = useState<string | null>(null);
    const [errorMsg, setErrorMsg] = useState<string | null>(null);
    const localActionInFlightRef = useRef(false);

    // Clear stale sidebar status banners when MenuBar Undo / Redo / Reset mutates history externally
    useEffect(() => {
        if (localActionInFlightRef.current) {
            localActionInFlightRef.current = false;
            return;
        }
        setStatusMsg(null);
        setErrorMsg(null);
    }, [historyCount]);

    const [localConfig, setLocalConfig] = useState<ExplorerConfig>(() => ({
        targetProfile: "vector-dsp",
        canonicalize: true,
        loopLowering: true,
        optimize: true,
        fuse: true,
        fuseMultiOutput: true,
        useScanOutputs: false,
        coalesce: true,
        recurse: true,
        indexingMode: "pointer",
        exactOnly: false,
        schedulePreset: "none",
        ...config,
    }));

    const [matrixTileText, setMatrixTileText] = useState<string>(
        config?.matrixTile ? config.matrixTile.join(",") : "",
    );
    const [inputShapeTexts, setInputShapeTexts] = useState<Record<string, string>>({});
    const [customIsaText, setCustomIsaText] = useState<string>(
        config?.customNativePrimitives ? config.customNativePrimitives.join(", ") : "",
    );
    const [customTensorOpsText, setCustomTensorOpsText] = useState<string>(
        config?.customNativeTensorOps ? config.customNativeTensorOps.join(", ") : "",
    );
    const [selectedPass, setSelectedPass] = useState<string>("Canonicalization");
    const [pipelineReport, setPipelineReport] = useState<ExplorerPipelineRunResult | null>(
        null,
    );
    const [historySteps, setHistorySteps] = useState<ExplorerHistoryStepSummary[]>([]);

    useEffect(() => {
        if (config) {
            setLocalConfig(config);
            setMatrixTileText(config.matrixTile ? config.matrixTile.join(",") : "");
            setCustomIsaText(
                config.customNativePrimitives ? config.customNativePrimitives.join(", ") : "",
            );
            setCustomTensorOpsText(
                config.customNativeTensorOps ? config.customNativeTensorOps.join(", ") : "",
            );
            if (config.specializeShapes?.inputShapes) {
                const nextTexts: Record<string, string> = {};
                for (const [k, dims] of Object.entries(config.specializeShapes.inputShapes)) {
                    nextTexts[k] = dims.join(",");
                }
                setInputShapeTexts(nextTexts);
            }
        }
    }, [config]);

    const loadHistory = async () => {
        if (!sessionId) return;
        try {
            const steps = await fetchHistory(sessionId);
            setHistorySteps(steps);
        } catch (err) {
            console.error("Failed to fetch history:", err);
        }
    };

    const loadOpportunities = async () => {
        if (!sessionId) return;
        try {
            const opps = await fetchTransformationOpportunities(sessionId);
            transformationOps.setOps(opps);
        } catch (err) {
            console.error("Failed to fetch opportunities:", err);
        }
    };

    useEffect(() => {
        if (activeTab === "history") {
            void loadHistory();
        } else if (activeTab === "opportunities") {
            void loadOpportunities();
        }
    }, [activeTab, historyCount, sessionId]);

    const parseMatrixTile = (text: string): [number, number, number] | undefined => {
        const trimmed = text.trim();
        if (!trimmed) return undefined;
        const parts = trimmed.split(",").map((p) => Number(p.trim()));
        if (parts.length === 3 && parts.every((n) => Number.isInteger(n) && n > 0)) {
            return [parts[0], parts[1], parts[2]];
        }
        return undefined;
    };

    const parseInputShapes = (): Record<string, number[]> | undefined => {
        const parsed: Record<string, number[]> = {};
        for (const [id, text] of Object.entries(inputShapeTexts)) {
            const trimmed = text.trim();
            if (!trimmed) continue;
            const dims = trimmed.split(",").map((p) => Number(p.trim()));
            if (dims.length > 0 && dims.every((n) => Number.isInteger(n) && n > 0)) {
                parsed[id] = dims;
            }
        }
        return Object.keys(parsed).length > 0 ? parsed : undefined;
    };

    const parseOpList = (text: string): string[] | undefined => {
        const items = Array.from(
            new Set(
                text
                    .split(",")
                    .map((s) => s.trim())
                    .filter((s) => s.length > 0),
            ),
        );
        return items.length > 0 ? items : undefined;
    };

    const activeCustomIsaSet = new Set(parseOpList(customIsaText) ?? []);

    const toggleCustomIsaOp = (opName: string) => {
        const next = new Set(activeCustomIsaSet);
        if (next.has(opName)) next.delete(opName);
        else next.add(opName);
        setCustomIsaText(Array.from(next).sort().join(", "));
    };

    const loadPresetIsa = (presetName: string) => {
        const profile = getCachedSchemas().targetProfiles.find((p) => p.name === presetName);
        if (!profile) return;
        setCustomIsaText((profile.nativePrimitives ?? []).join(", "));
        setCustomTensorOpsText((profile.nativeTensorOps ?? []).join(", "));
    };

    const buildEffectiveConfig = (): ExplorerConfig => {
        const inputShapes = parseInputShapes();
        const defaultDim = localConfig.specializeShapes?.defaultDim;
        const specializeShapes =
            inputShapes !== undefined || defaultDim !== undefined
                ? {
                      ...(inputShapes !== undefined ? { inputShapes } : {}),
                      ...(defaultDim !== undefined ? { defaultDim } : {}),
                  }
                : undefined;

        const customNativePrimitives = parseOpList(customIsaText);
        const customNativeTensorOps = parseOpList(customTensorOpsText);

        return {
            ...localConfig,
            matrixTile: parseMatrixTile(matrixTileText),
            specializeShapes,
            customNativePrimitives,
            customNativeTensorOps,
        };
    };

    const handleSyncConfig = async (nextCfg: ExplorerConfig) => {
        setLocalConfig(nextCfg);
        if (!sessionId) return;
        try {
            const updated = await updateSessionConfig(sessionId, nextCfg);
            setLocalConfig(updated);
        } catch (err) {
            setErrorMsg(err instanceof Error ? err.message : String(err));
        }
    };

    const handleRunPipeline = async () => {
        if (!sessionId || busy) return;
        setBusy(true);
        localActionInFlightRef.current = true;
        setErrorMsg(null);
        setStatusMsg(null);
        try {
            const cfg = buildEffectiveConfig();
            const res = await runExplorerPipeline(sessionId, cfg);
            setPipelineReport(res);
            onStateUpdated(res.state);
            const modifiedCount = res.passes.filter((p) => p.changed).length;
            setStatusMsg(
                `Pipeline finished in ${res.totalDurationMs.toFixed(1)} ms (${modifiedCount}/${res.passes.length} passes modified graph).`,
            );
        } catch (err) {
            setErrorMsg(err instanceof Error ? err.message : String(err));
        } finally {
            setBusy(false);
        }
    };

    const handleRunSinglePass = async (passName: string) => {
        if (!sessionId || busy) return;
        setBusy(true);
        localActionInFlightRef.current = true;
        setErrorMsg(null);
        setStatusMsg(null);
        try {
            await updateSessionConfig(sessionId, buildEffectiveConfig());
            const res = await runExplorerPass(sessionId, passName);
            onStateUpdated(res.state);
            setStatusMsg(
                `${res.passName}: ${res.changed ? "modified graph" : "no change"} (${res.durationMs.toFixed(1)} ms).`,
            );
        } catch (err) {
            setErrorMsg(err instanceof Error ? err.message : String(err));
        } finally {
            setBusy(false);
        }
    };

    const handleApplyOpportunity = async (opp: TransformationOpportunity) => {
        if (!sessionId || busy) return;
        setBusy(true);
        localActionInFlightRef.current = true;
        setErrorMsg(null);
        setStatusMsg(null);
        try {
            const nextState = await applyTransformation(sessionId, opp.id);
            onStateUpdated(nextState);
            await loadOpportunities();
            setStatusMsg(`Applied ${opp.recipeName} on ${opp.targetNodeId}.`);
        } catch (err) {
            setErrorMsg(err instanceof Error ? err.message : String(err));
        } finally {
            setBusy(false);
        }
    };

    const handleUndoStep = async (stepIndex: number) => {
        if (!sessionId || busy) return;
        setBusy(true);
        localActionInFlightRef.current = true;
        setErrorMsg(null);
        setStatusMsg(null);
        try {
            const nextState = await undoHistoryStep(sessionId, stepIndex);
            onStateUpdated(nextState);
            await loadHistory();
            setStatusMsg(`Selectively undid step #${stepIndex}.`);
        } catch (err) {
            setErrorMsg(err instanceof Error ? err.message : String(err));
        } finally {
            setBusy(false);
        }
    };

    const availablePasses =
        getCachedSchemas().passes.length > 0 ? getCachedSchemas().passes : DEFAULT_PASSES;

    return (
        <div style={{ display: "flex", flexDirection: "column", gap: "10px", color: "#e5e5e7" }}>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: "4px" }}>
                {(["compiler", "opportunities", "history"] as PanelTab[]).map((tab) => (
                    <button
                        key={tab}
                        onClick={() => setActiveTab(tab)}
                        style={{
                            padding: "6px 4px",
                            fontSize: "12px",
                            fontWeight: activeTab === tab ? 700 : 500,
                            background: activeTab === tab ? "#533b6e" : "#232129",
                            color: "#fff",
                            border: "1px solid #5f5c66",
                            borderRadius: "6px",
                            cursor: "pointer",
                        }}
                    >
                        {tab === "compiler"
                            ? "Compiler"
                            : tab === "opportunities"
                              ? `Opps (${transformationOps.ops.length})`
                              : `History (${historyCount})`}
                    </button>
                ))}
            </div>

            {errorMsg && (
                <div
                    style={{
                        background: "rgba(255, 77, 79, 0.15)",
                        border: "1px solid #ff4d4f",
                        borderRadius: "6px",
                        padding: "8px",
                        color: "#ff9c9e",
                        fontSize: "11px",
                    }}
                >
                    {errorMsg}
                </div>
            )}

            {statusMsg && (
                <div
                    style={{
                        background: "rgba(115, 209, 61, 0.12)",
                        border: "1px solid #52c41a",
                        borderRadius: "6px",
                        padding: "8px",
                        color: "#b7eb8f",
                        fontSize: "11px",
                    }}
                >
                    {statusMsg}
                </div>
            )}

            {activeTab === "compiler" && (
                <>
                    <div style={sectionCardStyle}>
                        <strong style={{ color: "#d3adf7" }}>Target Profile &amp; Hardware Knobs</strong>

                        <label>
                            Target Profile
                            <select
                                name="targetProfile"
                                style={inputStyle}
                                value={localConfig.targetProfile ?? "vector-dsp"}
                                onChange={(e) => {
                                    const profile = e.target.value as ExplorerConfig["targetProfile"];
                                    const presetPatch: Partial<ExplorerConfig> = {
                                        targetProfile: profile,
                                    };
                                    if (profile === "matrix-npu") {
                                        presetPatch.preferredLayout = "NHWC";
                                        presetPatch.vectorWidth = 4;
                                        presetPatch.matrixTile = [4, 4, 4];
                                        setMatrixTileText("4,4,4");
                                    } else if (profile === "vector-dsp") {
                                        presetPatch.preferredLayout = undefined;
                                        presetPatch.vectorWidth = 4;
                                        presetPatch.matrixTile = undefined;
                                        setMatrixTileText("");
                                    } else if (profile === "scalar-cgra") {
                                        presetPatch.preferredLayout = undefined;
                                        presetPatch.vectorWidth = undefined;
                                        presetPatch.matrixTile = undefined;
                                        setMatrixTileText("");
                                    } else if (profile === "custom" && customIsaText.trim().length === 0) {
                                        loadPresetIsa("scalar-cgra");
                                    }
                                    void handleSyncConfig({ ...localConfig, ...presetPatch });
                                }}
                            >
                                <option value="vector-dsp">vector-dsp (SIMD V=4)</option>
                                <option value="matrix-npu">matrix-npu (NHWC + 4×4×4 + V=4)</option>
                                <option value="scalar-cgra">scalar-cgra (Full scalar loops)</option>
                                <option value="custom">custom (Custom ISA set)</option>
                                <option value="none">none (No target profile)</option>
                            </select>
                        </label>

                        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px" }}>
                            <label>
                                Layout
                                <select
                                    name="preferredLayout"
                                    style={inputStyle}
                                    value={localConfig.preferredLayout ?? ""}
                                    onChange={(e) => {
                                        const val = e.target.value;
                                        setLocalConfig((prev) => ({
                                            ...prev,
                                            preferredLayout:
                                                val === "NHWC" || val === "NCHW" ? val : undefined,
                                        }));
                                    }}
                                >
                                    <option value="">Auto / NCHW</option>
                                    <option value="NHWC">NHWC</option>
                                    <option value="NCHW">NCHW</option>
                                </select>
                            </label>

                            <label>
                                Indexing Mode
                                <select
                                    name="indexingMode"
                                    style={inputStyle}
                                    value={localConfig.indexingMode}
                                    onChange={(e) =>
                                        setLocalConfig((prev) => ({
                                            ...prev,
                                            indexingMode: e.target.value as ExplorerConfig["indexingMode"],
                                        }))
                                    }
                                >
                                    <option value="pointer">pointer (AGU)</option>
                                    <option value="radix">radix (div/mod)</option>
                                </select>
                            </label>
                        </div>

                        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px" }}>
                            <label>
                                Matrix Tile (M,N,K)
                                <input
                                    name="matrixTile"
                                    style={inputStyle}
                                    placeholder="e.g. 4,4,4"
                                    value={matrixTileText}
                                    onChange={(e) => setMatrixTileText(e.target.value)}
                                />
                            </label>

                            <label>
                                Vector Width (V)
                                <input
                                    name="vectorWidth"
                                    style={inputStyle}
                                    type="number"
                                    min={1}
                                    placeholder="e.g. 4"
                                    value={localConfig.vectorWidth ?? ""}
                                    onChange={(e) => {
                                        const v = e.target.value ? Number(e.target.value) : undefined;
                                        setLocalConfig((prev) => ({ ...prev, vectorWidth: v }));
                                    }}
                                />
                            </label>
                        </div>

                        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px" }}>
                            <label>
                                Default Dim
                                <input
                                    name="defaultDim"
                                    style={inputStyle}
                                    type="number"
                                    min={1}
                                    placeholder="fallback dim"
                                    value={localConfig.specializeShapes?.defaultDim ?? ""}
                                    onChange={(e) => {
                                        const v = e.target.value ? Number(e.target.value) : undefined;
                                        setLocalConfig((prev) => ({
                                            ...prev,
                                            specializeShapes:
                                                v !== undefined
                                                    ? { ...prev.specializeShapes, defaultDim: v }
                                                    : prev.specializeShapes?.inputShapes
                                                      ? { inputShapes: prev.specializeShapes.inputShapes }
                                                      : undefined,
                                        }));
                                    }}
                                />
                            </label>

                            <label>
                                Tile Size (LoopTiling)
                                <input
                                    name="tileSize"
                                    style={inputStyle}
                                    type="number"
                                    min={1}
                                    placeholder="e.g. 16"
                                    value={localConfig.tileSize ?? ""}
                                    onChange={(e) => {
                                        const v = e.target.value ? Number(e.target.value) : undefined;
                                        setLocalConfig((prev) => ({ ...prev, tileSize: v }));
                                    }}
                                />
                            </label>
                        </div>

                        {inputSpecs.length > 0 && (
                            <details open={inputSpecs.some((s) => s.isDynamic)}>
                                <summary
                                    style={{
                                        cursor: "pointer",
                                        fontWeight: 600,
                                        color: inputSpecs.some((s) => s.isDynamic)
                                            ? "#ffd666"
                                            : "#b5b3bd",
                                    }}
                                >
                                    Input Shapes ({inputSpecs.length}
                                    {inputSpecs.some((s) => s.isDynamic) ? " · dynamic" : ""})
                                </summary>
                                <div
                                    style={{
                                        display: "flex",
                                        flexDirection: "column",
                                        gap: "6px",
                                        marginTop: "6px",
                                    }}
                                >
                                    {inputSpecs.map((spec) => {
                                        const shapeLabel = spec.shape
                                            .map((d) =>
                                                d === undefined || d === null || (typeof d === "number" && d < 0)
                                                    ? "?"
                                                    : String(d),
                                            )
                                            .join(", ");
                                        return (
                                            <label
                                                key={spec.id}
                                                style={{
                                                    display: "flex",
                                                    flexDirection: "column",
                                                    gap: "2px",
                                                    fontSize: "11px",
                                                }}
                                            >
                                                <span
                                                    style={{
                                                        display: "flex",
                                                        justifyContent: "space-between",
                                                        gap: "6px",
                                                    }}
                                                >
                                                    <code>{spec.id}</code>
                                                    <span style={{ color: spec.isDynamic ? "#ffd666" : "#8f8d99" }}>
                                                        {formatDataType(spec.literalType)} [{shapeLabel}]
                                                    </span>
                                                </span>
                                                <input
                                                    name={`inputShape_${spec.id}`}
                                                    style={inputStyle}
                                                    placeholder={
                                                        spec.isDynamic
                                                            ? `e.g. ${spec.shape.map((d) => (typeof d === "number" && d > 0 ? d : 1)).join(",")}`
                                                            : shapeLabel
                                                    }
                                                    value={inputShapeTexts[spec.id] ?? ""}
                                                    onChange={(e) =>
                                                        setInputShapeTexts((prev) => ({
                                                            ...prev,
                                                            [spec.id]: e.target.value,
                                                        }))
                                                    }
                                                />
                                            </label>
                                        );
                                    })}
                                </div>
                            </details>
                        )}

                        <label>
                            Schedule Preset
                            <select
                                name="schedulePreset"
                                style={inputStyle}
                                value={localConfig.schedulePreset ?? "none"}
                                onChange={(e) =>
                                    setLocalConfig((prev) => ({
                                        ...prev,
                                        schedulePreset: e.target.value as ExplorerConfig["schedulePreset"],
                                    }))
                                }
                            >
                                <option value="none">none (standard pipeline)</option>
                                <option value="flat-loops">flat-loops</option>
                                <option value="sfu-loops">sfu-loops</option>
                                <option value="cgra-tiled">cgra-tiled</option>
                            </select>
                        </label>

                        {/* Custom ISA (Native Primitives + Native Tensor Ops) */}
                        <details open={localConfig.targetProfile === "custom" || activeCustomIsaSet.size > 0}>
                            <summary
                                style={{
                                    cursor: "pointer",
                                    fontWeight: 600,
                                    color:
                                        localConfig.targetProfile === "custom" || activeCustomIsaSet.size > 0
                                            ? "#87e8de"
                                            : "#b5b3bd",
                                }}
                            >
                                Custom ISA{" "}
                                {activeCustomIsaSet.size > 0
                                    ? `(${activeCustomIsaSet.size} ops)`
                                    : "(preset default)"}
                            </summary>
                            <div
                                style={{
                                    display: "flex",
                                    flexDirection: "column",
                                    gap: "6px",
                                    marginTop: "6px",
                                }}
                            >
                                <div style={{ display: "flex", flexWrap: "wrap", gap: "4px" }}>
                                    {(["scalar-cgra", "vector-dsp", "matrix-npu"] as const).map((p) => (
                                        <button
                                            key={p}
                                            type="button"
                                            onClick={() => loadPresetIsa(p)}
                                            style={{
                                                fontSize: "10px",
                                                padding: "2px 6px",
                                                background: "#2d2a3a",
                                                borderColor: "#534c6b",
                                                color: "#d3adf7",
                                            }}
                                        >
                                            Copy {p}
                                        </button>
                                    ))}
                                    <button
                                        type="button"
                                        onClick={() => {
                                            setCustomIsaText("");
                                            setCustomTensorOpsText("");
                                        }}
                                        style={{
                                            fontSize: "10px",
                                            padding: "2px 6px",
                                            background: "#302226",
                                            borderColor: "#6e3b42",
                                            color: "#ffccc7",
                                        }}
                                    >
                                        Clear
                                    </button>
                                </div>

                                <div style={{ display: "flex", flexWrap: "wrap", gap: "3px" }}>
                                    {COMMON_ISA_OPS.map((op) => {
                                        const active = activeCustomIsaSet.has(op);
                                        return (
                                            <button
                                                key={op}
                                                type="button"
                                                onClick={() => toggleCustomIsaOp(op)}
                                                style={{
                                                    fontSize: "10px",
                                                    padding: "2px 6px",
                                                    borderRadius: "999px",
                                                    background: active ? "#134e4a" : "#1c1b22",
                                                    borderColor: active ? "#14b8a6" : "#444050",
                                                    color: active ? "#ccfbf1" : "#9f9da7",
                                                    fontWeight: active ? 700 : 500,
                                                }}
                                            >
                                                {op}
                                            </button>
                                        );
                                    })}
                                </div>

                                <label style={{ fontSize: "11px" }}>
                                    Native Primitives (skip Canonicalization)
                                    <textarea
                                        name="customNativePrimitives"
                                        rows={2}
                                        style={{ ...inputStyle, fontFamily: "monospace", fontSize: "11px" }}
                                        placeholder="e.g. Add, Mul, Exp, Relu, Loop, Gather"
                                        value={customIsaText}
                                        onChange={(e) => setCustomIsaText(e.target.value)}
                                    />
                                </label>

                                <label style={{ fontSize: "11px" }}>
                                    Native Tensor Ops (also skip LoopLowering)
                                    <input
                                        name="customNativeTensorOps"
                                        style={{ ...inputStyle, fontFamily: "monospace", fontSize: "11px" }}
                                        placeholder="e.g. Transpose, Pad, Slice, Conv"
                                        value={customTensorOpsText}
                                        onChange={(e) => setCustomTensorOpsText(e.target.value)}
                                    />
                                </label>
                            </div>
                        </details>

                        <div
                            style={{
                                display: "grid",
                                gridTemplateColumns: "1fr 1fr",
                                gap: "4px",
                                fontSize: "11px",
                            }}
                        >
                            {(
                                [
                                    ["canonicalize", "Canonicalize"],
                                    ["loopLowering", "Loop Lowering"],
                                    ["optimize", "Optimize"],
                                    ["fuse", "Loop Fusion"],
                                    ["fuseMultiOutput", "Multi-Out Fusion"],
                                    ["useScanOutputs", "Scan Outputs"],
                                    ["coalesce", "Coalesce"],
                                    ["exactOnly", "Exact Tile Only"],
                                ] as const
                            ).map(([key, label]) => (
                                <label
                                    key={key}
                                    style={{ display: "flex", alignItems: "center", gap: "5px" }}
                                >
                                    <input
                                        name={`opt_${key}`}
                                        type="checkbox"
                                        checked={Boolean(localConfig[key])}
                                        onChange={(e) =>
                                            setLocalConfig((prev) => ({
                                                ...prev,
                                                [key]: e.target.checked,
                                            }))
                                        }
                                    />
                                    {label}
                                </label>
                            ))}
                        </div>

                        <button
                            disabled={busy}
                            onClick={() => void handleRunPipeline()}
                            style={{
                                padding: "8px",
                                fontWeight: 700,
                                background: "linear-gradient(135deg, #722ed1, #533b6e)",
                                color: "#fff",
                                border: "1px solid #b37feb",
                                borderRadius: "6px",
                                cursor: busy ? "wait" : "pointer",
                            }}
                        >
                            {busy ? "Running..." : "▶ Run Full Pipeline"}
                        </button>
                    </div>

                    {pipelineReport && (
                        <details style={sectionCardStyle} open>
                            <summary style={{ cursor: "pointer", fontWeight: 700, color: "#87e8de" }}>
                                Pipeline Report ({pipelineReport.totalDurationMs.toFixed(1)} ms)
                            </summary>
                            <div style={{ fontSize: "11px", color: "#b5b3bd" }}>
                                Ops: <strong>{pipelineReport.state.metrics.totalOps}</strong> | Loops:{" "}
                                <strong>{pipelineReport.state.metrics.loopCount}</strong>
                            </div>
                            <div style={{ maxHeight: "180px", overflowY: "auto", fontSize: "11px" }}>
                                {pipelineReport.passes.map((p, idx) => (
                                    <div
                                        key={`${p.name}-${idx}`}
                                        style={{
                                            display: "flex",
                                            justifyContent: "space-between",
                                            padding: "2px 0",
                                            borderBottom: "1px solid #322f3b",
                                            color: p.changed ? "#b7eb8f" : "#8f8d99",
                                        }}
                                    >
                                        <span>{p.name}</span>
                                        <span>
                                            {p.opCountBefore}→{p.opCountAfter} ({p.durationMs.toFixed(1)}ms)
                                        </span>
                                    </div>
                                ))}
                            </div>
                        </details>
                    )}

                    <div style={sectionCardStyle}>
                        <strong style={{ color: "#d3adf7" }}>Run Single Pass</strong>
                        <div style={{ display: "flex", gap: "6px" }}>
                            <select
                                name="singlePass"
                                style={inputStyle}
                                value={selectedPass}
                                onChange={(e) => setSelectedPass(e.target.value)}
                            >
                                {availablePasses.map((p) => (
                                    <option key={p} value={p}>
                                        {p}
                                    </option>
                                ))}
                            </select>
                            <button
                                disabled={busy}
                                onClick={() => void handleRunSinglePass(selectedPass)}
                                style={{
                                    padding: "4px 10px",
                                    background: "#3e3c46",
                                    color: "#fff",
                                    border: "1px solid #6b6778",
                                    borderRadius: "5px",
                                    cursor: "pointer",
                                }}
                            >
                                Run
                            </button>
                        </div>

                        <div style={{ display: "flex", flexWrap: "wrap", gap: "4px" }}>
                            {QUICK_PASSES.map((passName) => (
                                <button
                                    key={passName}
                                    disabled={busy}
                                    onClick={() => void handleRunSinglePass(passName)}
                                    style={{
                                        fontSize: "11px",
                                        padding: "3px 6px",
                                        background: "#2e2b36",
                                        color: "#d9d7e0",
                                        border: "1px solid #514d5c",
                                        borderRadius: "4px",
                                        cursor: "pointer",
                                    }}
                                >
                                    {passName}
                                </button>
                            ))}
                        </div>
                    </div>
                </>
            )}

            {activeTab === "opportunities" && (
                <div style={sectionCardStyle}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                        <strong style={{ color: "#d3adf7" }}>Step-by-Step Recipes</strong>
                        <button
                            disabled={busy}
                            onClick={() => void loadOpportunities()}
                            style={{
                                fontSize: "11px",
                                padding: "3px 8px",
                                background: "#3e3c46",
                                color: "#fff",
                                border: "1px solid #666",
                                borderRadius: "4px",
                                cursor: "pointer",
                            }}
                        >
                            ↻ Refresh
                        </button>
                    </div>

                    {transformationOps.ops.length === 0 ? (
                        <div style={{ color: "#9f9da7", fontSize: "12px" }}>
                            No single-step recipe opportunities detected for the current graph. Try
                            running a pass or pipeline in the Compiler tab.
                        </div>
                    ) : (
                        transformationOps.ops.map((op) => (
                            <div
                                key={op.id}
                                style={{
                                    background: "#1c1a22",
                                    border: "1px solid #3f3c4a",
                                    borderRadius: "6px",
                                    padding: "8px",
                                    display: "flex",
                                    flexDirection: "column",
                                    gap: "4px",
                                }}
                            >
                                <button
                                    disabled={busy}
                                    onClick={() => void handleApplyOpportunity(op)}
                                    style={{
                                        textAlign: "left",
                                        fontWeight: 600,
                                        background: "#372c4a",
                                        color: "#fff",
                                        border: "1px solid #6b5394",
                                        borderRadius: "5px",
                                        padding: "5px 8px",
                                        cursor: "pointer",
                                    }}
                                >
                                    {op.recipeName} — {op.targetNodeId}
                                </button>
                                <span style={{ fontSize: "11px", color: "#b5b3bd" }}>
                                    {op.description}
                                </span>
                            </div>
                        ))
                    )}
                </div>
            )}

            {activeTab === "history" && (
                <div style={sectionCardStyle}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                        <strong style={{ color: "#d3adf7" }}>Transformation History</strong>
                        <button
                            disabled={busy}
                            onClick={() => void loadHistory()}
                            style={{
                                fontSize: "11px",
                                padding: "3px 8px",
                                background: "#3e3c46",
                                color: "#fff",
                                border: "1px solid #666",
                                borderRadius: "4px",
                                cursor: "pointer",
                            }}
                        >
                            ↻ Refresh
                        </button>
                    </div>

                    {historySteps.length === 0 ? (
                        <div style={{ color: "#9f9da7", fontSize: "12px" }}>
                            No recorded transformations yet.
                        </div>
                    ) : (
                        historySteps.map((step) => (
                            <div
                                key={step.index}
                                style={{
                                    background: "#1c1a22",
                                    border: "1px solid #3f3c4a",
                                    borderRadius: "6px",
                                    padding: "8px",
                                    display: "flex",
                                    flexDirection: "column",
                                    gap: "4px",
                                }}
                            >
                                <div
                                    style={{
                                        display: "flex",
                                        justifyContent: "space-between",
                                        alignItems: "center",
                                        gap: "6px",
                                    }}
                                >
                                    <strong>#{step.index}</strong>
                                    <span style={{ fontSize: "11px", color: "#9f9da7" }}>
                                        {step.actionsCount} actions
                                    </span>
                                    {onHighlightNodes &&
                                        step.sourceNodeIds &&
                                        step.sourceNodeIds.length > 0 && (
                                            <button
                                                onClick={() => onHighlightNodes(step.sourceNodeIds!)}
                                                title={`Highlight ${step.sourceNodeIds.join(", ")}`}
                                                style={{
                                                    fontSize: "11px",
                                                    padding: "2px 6px",
                                                    background: "#1c3347",
                                                    color: "#91d5ff",
                                                    border: "1px solid #3c6e91",
                                                    borderRadius: "4px",
                                                    cursor: "pointer",
                                                }}
                                            >
                                                Locate
                                            </button>
                                        )}
                                    <button
                                        disabled={busy || !step.canUndoStep}
                                        title={
                                            step.canUndoStep
                                                ? "Selectively undo this step"
                                                : step.undoBlockReason || "Blocked by downstream steps"
                                        }
                                        onClick={() => void handleUndoStep(step.index)}
                                        style={{
                                            fontSize: "11px",
                                            padding: "2px 7px",
                                            background: step.canUndoStep
                                                ? "#4a2e2e"
                                                : "#2b2a30",
                                            color: step.canUndoStep ? "#ffccc7" : "#6f6d78",
                                            border: "1px solid #5f5c66",
                                            borderRadius: "4px",
                                            cursor: step.canUndoStep
                                                ? "pointer"
                                                : "not-allowed",
                                        }}
                                    >
                                        Undo Step
                                    </button>
                                </div>
                                <div style={{ fontSize: "11px", color: "#d5d3dc" }}>
                                    {step.description}
                                </div>
                                {!step.canUndoStep && step.undoBlockReason && (
                                    <div style={{ fontSize: "10px", color: "#faad14" }}>
                                        Blocked: {step.undoBlockReason}
                                    </div>
                                )}
                            </div>
                        ))
                    )}
                </div>
            )}
        </div>
    );
}
