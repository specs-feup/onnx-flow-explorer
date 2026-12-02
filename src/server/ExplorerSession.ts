import fs from "fs";
import {
    AlgebraicSimplificationPass,
    BUILTIN_TARGET_PROFILES,
    CanonicalizationPass,
    CommonSubexpressionEliminationPass,
    ConstantFoldingPass,
    ConvBnFoldingPass,
    DeadCodeEliminationPass,
    HistoryManager,
    InferShapesPass,
    LayoutLegalizationPass,
    LoopFusionMatcher,
    LoopLoweringPass,
    LoopTilingPass,
    MatrixTileLoweringPass,
    OnnxDotFormatter,
    OnnxGraphTransformer,
    Schedule,
    ShapeOptimizationPass,
    SpecializeShapesPass,
    TrackedGraphBuilder,
    TransformationRegistry,
    VectorLoopLoweringPass,
    collectGraphMetrics,
    convertFlowGraphToOnnxJson,
    createDefaultCanonicalizationRecipes,
    createGraph,
    defaultDecompositionOptions,
    exportGraphToOnnxBuffer,
    inferShapes,
    initializeSchemaRegistry,
    onnx2json,
    resolveTargetProfile,
    type DecompositionOptions,
    type DecompositionRecipe,
    type GraphMetrics,
    type IndexingMode,
    type MutationPatch,
    type NodeHistoryEntry,
    type OnnxGraph,
    type PassExecutionEntry,
    type PreferredLayout,
    type RawOnnxModel,
    type SchedulePresetName,
    type SelectiveUndoCheck,
    type ShapeSpecializationOptions,
    type TargetProfile,
    type TransformationOpportunity,
} from "@specs-feup/onnx-flow";
import {
    collectLoopGranularitySummary,
    generateUnifiedExplorerJson,
    type LoopGranularitySummary,
    type UnifiedExplorerJson,
} from "./ExplorerSerializer.js";
import {
    collectGraphInputSpecs,
    verifyGraphEquivalence,
    type GraphInputSpec,
    type VerificationReport,
    type VerifyEquivalenceOptions,
} from "./ModelVerifier.js";

/** Custom matrix-tile + SIMD + NHWC NPU preset exposed in Explorer alongside built-in profiles. */
export const MATRIX_NPU_EXPLORER_PROFILE: TargetProfile = {
    name: "matrix-npu",
    description:
        "NHWC tensor-tile NPU with native [4,4,4] MatMul micro-kernels, [V=4] vector ALU, and DMA packing",
    preferredLayout: "NHWC",
    matrixTile: [4, 4, 4],
    vectorWidth: 4,
    nativePrimitives: new Set([
        "MatMul",
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Max",
        "Min",
        "Abs",
        "Neg",
        "And",
        "Or",
        "Xor",
        "Not",
        "Where",
        "Equal",
        "Greater",
        "Less",
        "Cast",
        "Loop",
        "If",
        "Gather",
        "ScatterElements",
        "Reshape",
        "Squeeze",
        "Unsqueeze",
        "Transpose",
        "Pad",
        "Slice",
        "Identity",
        "Constant",
        "ConstantOfShape",
        "Shape",
        "Size",
    ]),
    nativeTensorOps: new Set(["Transpose", "Pad", "Slice"]),
    defaultOptions: {
        recurse: true,
        fuse: true,
        coalesce: true,
    },
};

export const EXPLORER_PASS_NAMES = [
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
] as const;

export type ExplorerPassName = (typeof EXPLORER_PASS_NAMES)[number];

/** JSON-serializable compiler configuration controlled by the Explorer UI. */
export interface ExplorerConfig {
    targetProfile?: "none" | "scalar-cgra" | "vector-dsp" | "matrix-npu";
    canonicalize: boolean;
    loopLowering: boolean;
    optimize: boolean;
    fuse: boolean;
    fuseMultiOutput: boolean;
    useScanOutputs: boolean;
    coalesce: boolean;
    recurse: boolean;
    indexingMode: IndexingMode;
    exactOnly: boolean;
    schedulePreset?: SchedulePresetName | "none";
    tileSize?: number | undefined;
    vectorWidth?: number | undefined;
    matrixTile?: readonly [number, number, number] | undefined;
    preferredLayout?: PreferredLayout | undefined;
    specializeShapes?: ShapeSpecializationOptions | undefined;
}

export interface ExplorerSnapshot {
    readonly graph: UnifiedExplorerJson;
    readonly metrics: GraphMetrics;
    readonly loopSummary: LoopGranularitySummary;
}

export interface ExplorerGraphState extends ExplorerSnapshot {
    readonly inputSpecs: readonly GraphInputSpec[];
    readonly config: ExplorerConfig;
    readonly historyCount: number;
    readonly canUndo: boolean;
    readonly canRedo: boolean;
}

export interface ExplorerPassRunResult {
    readonly passName: string;
    readonly changed: boolean;
    readonly durationMs: number;
    readonly state: ExplorerGraphState;
}

export interface ExplorerPipelineRunResult {
    readonly passes: readonly PassExecutionEntry[];
    readonly totalDurationMs: number;
    readonly state: ExplorerGraphState;
}

export interface ExplorerHistoryStepSummary {
    readonly index: number;
    readonly id: string;
    readonly description: string;
    readonly passName?: string;
    readonly recipeName?: string;
    readonly sourceNodeIds?: readonly string[];
    readonly sourceOpTypes?: readonly string[];
    readonly actionsCount: number;
    readonly canUndoStep: boolean;
    readonly undoBlockReason?: string;
}

export function createDefaultExplorerConfig(): ExplorerConfig {
    return {
        targetProfile: "vector-dsp",
        canonicalize: defaultDecompositionOptions.canonicalize,
        loopLowering: defaultDecompositionOptions.loopLowering,
        optimize: true,
        fuse: defaultDecompositionOptions.fuse,
        fuseMultiOutput: false,
        useScanOutputs: false,
        coalesce: defaultDecompositionOptions.coalesce,
        recurse: defaultDecompositionOptions.recurse,
        indexingMode: defaultDecompositionOptions.indexingMode,
        exactOnly: false,
        schedulePreset: "none",
    };
}

export function resolveExplorerProfile(
    name: ExplorerConfig["targetProfile"],
): TargetProfile | undefined {
    if (name === undefined || name === "none") return undefined;
    if (name === "matrix-npu") return MATRIX_NPU_EXPLORER_PROFILE;
    return resolveTargetProfile(name);
}

/**
 * Stateful interactive compilation & inspection session powering ONNX-Flow Explorer.
 */
export class ExplorerSession {
    public history: HistoryManager;
    public registry: TransformationRegistry;
    public config: ExplorerConfig;
    private redoDepth: number = 0;
    private initialOnnxJson: RawOnnxModel;
    private cachedInitialSnapshot?: ExplorerSnapshot;

    public static async fromFile(
        filePath: string,
        displayName: string,
        config?: Partial<ExplorerConfig>,
    ): Promise<ExplorerSession> {
        initializeSchemaRegistry();
        const onnxObject: RawOnnxModel = filePath.endsWith(".json")
            ? (JSON.parse(fs.readFileSync(filePath, "utf8")) as RawOnnxModel)
            : await onnx2json(filePath);
        const graph = createGraph(onnxObject);
        return new ExplorerSession(graph, displayName, config);
    }

    public static fromOnnxModel(
        onnxObject: RawOnnxModel,
        displayName: string,
        config?: Partial<ExplorerConfig>,
    ): ExplorerSession {
        initializeSchemaRegistry();
        const graph = createGraph(onnxObject);
        return new ExplorerSession(graph, displayName, config);
    }

    constructor(
        public graph: OnnxGraph.Class,
        public readonly name: string,
        initialConfig: Partial<ExplorerConfig> = {},
        customRecipes?: DecompositionRecipe[],
    ) {
        initializeSchemaRegistry();
        this.config = { ...createDefaultExplorerConfig(), ...initialConfig };
        this.history = new HistoryManager(graph);
        this.registry = new TransformationRegistry(
            customRecipes ?? createDefaultCanonicalizationRecipes(),
        );
        this.initialOnnxJson = convertFlowGraphToOnnxJson(graph);
    }

    /** Resets the session's graph and history back to its initial loaded snapshot. */
    public reset(): ExplorerGraphState {
        const restored = createGraph(this.initialOnnxJson);
        inferShapes(restored);
        this.graph = restored;
        this.history = new HistoryManager(restored);
        this.redoDepth = 0;
        return this.getState();
    }

    /** Replaces the active graph (e.g., after interactive Cytoscape compilation) and clears history. */
    public replaceGraph(newGraph: OnnxGraph.Class): ExplorerGraphState {
        this.graph = newGraph;
        this.history = new HistoryManager(newGraph);
        this.redoDepth = 0;
        this.initialOnnxJson = convertFlowGraphToOnnxJson(newGraph);
        delete this.cachedInitialSnapshot;
        return this.getState();
    }

    /** Returns the cached initial (pre-transformation) graph & metrics snapshot for side-by-side comparison. */
    public getInitialSnapshot(): ExplorerSnapshot {
        if (this.cachedInitialSnapshot === undefined) {
            const orig = createGraph(this.initialOnnxJson);
            inferShapes(orig);
            this.cachedInitialSnapshot = {
                graph: generateUnifiedExplorerJson(orig),
                metrics: collectGraphMetrics(orig),
                loopSummary: collectLoopGranularitySummary(orig),
            };
        }
        return this.cachedInitialSnapshot;
    }

    public toDecompositionOptions(
        overrides?: Partial<ExplorerConfig>,
    ): Partial<DecompositionOptions> {
        const cfg: ExplorerConfig = { ...this.config, ...(overrides ?? {}) };
        const profile = resolveExplorerProfile(cfg.targetProfile);
        const schedule =
            cfg.schedulePreset !== undefined && cfg.schedulePreset !== "none"
                ? Schedule.preset(cfg.schedulePreset)
                : undefined;

        return {
            canonicalize: cfg.canonicalize,
            loopLowering: cfg.loopLowering,
            optimize: cfg.optimize,
            fuse: cfg.fuse,
            fuseMultiOutput: cfg.fuseMultiOutput,
            useScanOutputs: cfg.useScanOutputs,
            coalesce: cfg.coalesce,
            recurse: cfg.recurse,
            indexingMode: cfg.indexingMode,
            ...(profile !== undefined ? { targetProfile: profile } : {}),
            ...(schedule !== undefined ? { schedule } : {}),
            ...(cfg.exactOnly ? { recipeFilter: { exactOnly: true } } : {}),
            ...(cfg.tileSize !== undefined && cfg.tileSize > 1 ? { tileSize: cfg.tileSize } : {}),
            ...(cfg.vectorWidth !== undefined && cfg.vectorWidth > 1
                ? { vectorWidth: cfg.vectorWidth }
                : {}),
            ...(cfg.matrixTile !== undefined ? { matrixTile: cfg.matrixTile } : {}),
            ...(cfg.preferredLayout !== undefined ? { preferredLayout: cfg.preferredLayout } : {}),
            ...(cfg.specializeShapes !== undefined
                ? { specializeShapes: cfg.specializeShapes }
                : {}),
        };
    }

    public updateConfig(patch: Partial<ExplorerConfig>): ExplorerConfig {
        this.config = { ...this.config, ...patch };
        return this.config;
    }

    public getState(): ExplorerGraphState {
        const historyCount = this.history.getHistory().length;
        return {
            graph: generateUnifiedExplorerJson(this.graph),
            metrics: collectGraphMetrics(this.graph),
            loopSummary: collectLoopGranularitySummary(this.graph),
            inputSpecs: collectGraphInputSpecs(this.graph),
            config: this.config,
            historyCount,
            canUndo: historyCount > 0,
            canRedo: this.redoDepth > 0,
        };
    }

    /**
     * Verifies numerical equivalence between the initial loaded model and the current
     * transformed graph using ONNX Runtime (`onnxruntime-web` WASM).
     */
    public async verifyEquivalence(
        options: Omit<VerifyEquivalenceOptions, "specializeShapes"> = {},
    ): Promise<VerificationReport> {
        const originalGraph = createGraph(this.initialOnnxJson);
        inferShapes(originalGraph);
        return verifyGraphEquivalence(originalGraph, this.graph, {
            ...options,
            specializeShapes: this.config.specializeShapes,
        });
    }

    public getOpportunities(): TransformationOpportunity[] {
        const opportunities: TransformationOpportunity[] = [];
        const profile = resolveExplorerProfile(this.config.targetProfile);
        const recipeFilter = this.config.exactOnly ? { exactOnly: true } : undefined;

        const canonOpps = this.registry.findAllOpportunities(this.graph);
        opportunities.push(...canonOpps);

        const singleOpMatcher = new LoopFusionMatcher({
            coalesce: this.config.coalesce,
            fuse: false,
            indexingMode: this.config.indexingMode,
            useScanOutputs: this.config.useScanOutputs,
            ...(profile !== undefined ? { targetProfile: profile } : {}),
            ...(recipeFilter !== undefined ? { recipeFilter } : {}),
        });
        opportunities.push(...singleOpMatcher.findOpportunities(this.graph));

        if (this.config.fuse) {
            const fusionMatcher = new LoopFusionMatcher({
                coalesce: this.config.coalesce,
                fuse: true,
                fuseMultiOutput: this.config.fuseMultiOutput,
                indexingMode: this.config.indexingMode,
                useScanOutputs: this.config.useScanOutputs,
                ...(profile !== undefined ? { targetProfile: profile } : {}),
                ...(recipeFilter !== undefined ? { recipeFilter } : {}),
            });
            const fusedOpps = fusionMatcher
                .findOpportunities(this.graph)
                .filter((opp) => opp.targetNodeId.includes(","));
            opportunities.push(...fusedOpps);
        }

        return opportunities;
    }

    public applyOpportunity(opportunityId: string): boolean {
        const opps = this.getOpportunities();
        const targetOpp = opps.find((o) => o.id === opportunityId);
        if (targetOpp === undefined) return false;

        const builder = new TrackedGraphBuilder(
            this.graph,
            targetOpp.id,
            targetOpp.description,
            "explorer_interactive",
        );
        targetOpp.apply(builder);
        this.history.pushPatch(
            builder.commitPatch({
                passName: "ExplorerInteractive",
                recipeName: targetOpp.recipeName,
                sourceNodeIds: targetOpp.targetNodeId.split(","),
            }),
        );
        this.redoDepth = 0;
        inferShapes(this.graph);
        return true;
    }

    public runPass(passName: ExplorerPassName): ExplorerPassRunResult {
        const profile = resolveExplorerProfile(this.config.targetProfile);
        const recipeFilter = this.config.exactOnly ? { exactOnly: true } : undefined;
        const t0 = performance.now();
        let changed = false;

        switch (passName) {
            case "SpecializeShapes": {
                const spec = this.config.specializeShapes ?? { defaultDim: 1 };
                changed = new SpecializeShapesPass(spec).run(this.graph);
                break;
            }
            case "ConvBnFolding":
                changed = new ConvBnFoldingPass().run(this.graph, this.history);
                break;
            case "LayoutLegalization": {
                const targetLayout: PreferredLayout =
                    this.config.preferredLayout ?? profile?.preferredLayout ?? "NHWC";
                changed = new LayoutLegalizationPass({ targetLayout }).run(
                    this.graph,
                    this.history,
                );
                break;
            }
            case "Canonicalization":
                changed = new CanonicalizationPass(undefined, {
                    loopLowering: this.config.loopLowering,
                    recurse: this.config.recurse,
                    ...(profile !== undefined ? { targetProfile: profile } : {}),
                    ...(recipeFilter !== undefined ? { recipeFilter } : {}),
                }).run(this.graph, this.history);
                break;
            case "DeadCodeElimination":
                changed = new DeadCodeEliminationPass(true).run(this.graph, this.history);
                break;
            case "ConstantFolding":
                changed = new ConstantFoldingPass(4096, true).run(this.graph, this.history);
                break;
            case "AlgebraicSimplification":
                changed = new AlgebraicSimplificationPass(4096, true).run(this.graph, this.history);
                break;
            case "CommonSubexpressionElimination":
                changed = new CommonSubexpressionEliminationPass(true).run(
                    this.graph,
                    this.history,
                );
                break;
            case "ShapeOptimization":
                changed = new ShapeOptimizationPass(true).run(this.graph, this.history);
                break;
            case "MatrixTileLowering": {
                const tile = this.config.matrixTile ?? profile?.matrixTile ?? ([4, 4, 4] as const);
                changed = new MatrixTileLoweringPass({
                    matrixTile: tile,
                    indexingMode: this.config.indexingMode,
                }).run(this.graph, this.history);
                break;
            }
            case "VectorLoopLowering": {
                const vw = this.config.vectorWidth ?? profile?.vectorWidth ?? 4;
                changed = new VectorLoopLoweringPass({
                    vectorWidth: vw,
                    fuse: this.config.fuse,
                    indexingMode: this.config.indexingMode,
                    ...(profile !== undefined ? { targetProfile: profile } : {}),
                }).run(this.graph, this.history);
                break;
            }
            case "LoopLowering":
                changed = new LoopLoweringPass({
                    coalesce: this.config.coalesce,
                    fuse: this.config.fuse,
                    fuseMultiOutput: this.config.fuseMultiOutput,
                    useScanOutputs: this.config.useScanOutputs,
                    indexingMode: this.config.indexingMode,
                    recurse: this.config.recurse,
                    ...(profile !== undefined ? { targetProfile: profile } : {}),
                    ...(recipeFilter !== undefined ? { recipeFilter } : {}),
                }).run(this.graph, this.history);
                break;
            case "LoopTiling": {
                const tileSize = this.config.tileSize ?? 4;
                changed = new LoopTilingPass({ tileSize }).run(this.graph, this.history);
                break;
            }
            case "InferShapes":
                changed = new InferShapesPass().run(this.graph);
                break;
        }

        if (changed) {
            this.redoDepth = 0;
            inferShapes(this.graph);
        }

        return {
            passName,
            changed,
            durationMs: performance.now() - t0,
            state: this.getState(),
        };
    }

    public runPipeline(overrides?: Partial<ExplorerConfig>): ExplorerPipelineRunResult {
        if (overrides !== undefined && Object.keys(overrides).length > 0) {
            this.config = { ...this.config, ...overrides };
        }
        const opts = this.toDecompositionOptions();
        const transformer = new OnnxGraphTransformer(opts);
        const pm = transformer.buildPassManager();
        const report = pm.runWithReport(this.graph, this.history);
        this.redoDepth = 0;
        return {
            passes: report.passes,
            totalDurationMs: report.totalDurationMs,
            state: this.getState(),
        };
    }

    public undo(): MutationPatch | null {
        const patch = this.history.undo();
        if (patch !== null) {
            this.redoDepth++;
            inferShapes(this.graph);
        }
        return patch;
    }

    public redo(): MutationPatch | null {
        const patch = this.history.redo();
        if (patch !== null) {
            this.redoDepth = Math.max(0, this.redoDepth - 1);
            inferShapes(this.graph);
        }
        return patch;
    }

    public getHistorySummary(): ExplorerHistoryStepSummary[] {
        const patches = this.history.getHistory();
        return patches.map((p, index) => {
            const check = this.history.canUndoStep(index);
            return {
                index,
                id: p.opportunityId,
                description: p.description,
                ...(p.meta?.passName !== undefined ? { passName: p.meta.passName } : {}),
                ...(p.meta?.recipeName !== undefined ? { recipeName: p.meta.recipeName } : {}),
                ...(p.meta?.sourceNodeIds !== undefined
                    ? { sourceNodeIds: p.meta.sourceNodeIds }
                    : {}),
                ...(p.meta?.sourceOpTypes !== undefined
                    ? { sourceOpTypes: p.meta.sourceOpTypes }
                    : {}),
                actionsCount: p.actions.length,
                canUndoStep: check.canUndo,
                ...(check.reason !== undefined ? { undoBlockReason: check.reason } : {}),
            };
        });
    }

    public getNodeHistory(nodeId: string): readonly NodeHistoryEntry[] {
        return this.history.getNodeHistory(nodeId);
    }

    public getNodeLineage(nodeId: string): readonly NodeHistoryEntry[] {
        return this.history.getNodeLineage(nodeId);
    }

    public getDerivedNodes(originalNodeId: string, liveOnly: boolean = true): string[] {
        return this.history.getDerivedNodes(originalNodeId, liveOnly);
    }

    public canUndoStep(stepIndex: number): SelectiveUndoCheck {
        return this.history.canUndoStep(stepIndex);
    }

    public undoStep(stepIndex: number): MutationPatch {
        const patch = this.history.undoStep(stepIndex);
        inferShapes(this.graph);
        return patch;
    }

    public getOutputOnnxJson(): RawOnnxModel {
        return convertFlowGraphToOnnxJson(this.graph);
    }

    public async getOutputOnnxBuffer(): Promise<Uint8Array> {
        return exportGraphToOnnxBuffer(this.graph);
    }

    public getOutputUnifiedJson(): UnifiedExplorerJson {
        return generateUnifiedExplorerJson(this.graph);
    }

    public getOutputDot(): string {
        return this.graph.toString(new OnnxDotFormatter());
    }
}

export function getExplorerProfileSummaries(): readonly {
    readonly name: string;
    readonly description: string;
    readonly preferredLayout?: PreferredLayout;
    readonly matrixTile?: readonly [number, number, number];
    readonly vectorWidth?: number;
}[] {
    const all: TargetProfile[] = [
        BUILTIN_TARGET_PROFILES["scalar-cgra"],
        BUILTIN_TARGET_PROFILES["vector-dsp"],
        MATRIX_NPU_EXPLORER_PROFILE,
    ];
    return all.map((p) => ({
        name: p.name,
        description: p.description,
        ...(p.preferredLayout !== undefined ? { preferredLayout: p.preferredLayout } : {}),
        ...(p.matrixTile !== undefined ? { matrixTile: p.matrixTile } : {}),
        ...(p.vectorWidth !== undefined ? { vectorWidth: p.vectorWidth } : {}),
    }));
}
