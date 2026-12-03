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
    type RecipeSelectionStrategy,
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
    targetProfile?: "none" | "scalar-cgra" | "vector-dsp" | "matrix-npu" | "custom";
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
    /** Recipe selection strategy (`"isa-guided"` by default when a target profile is active). */
    recipeSelection?: RecipeSelectionStrategy | undefined;
    schedulePreset?: SchedulePresetName | "none";
    tileSize?: number | undefined;
    vectorWidth?: number | undefined;
    matrixTile?: readonly [number, number, number] | undefined;
    preferredLayout?: PreferredLayout | undefined;
    specializeShapes?: ShapeSpecializationOptions | undefined;
    /** Optional custom native primitive ISA list (ops skipped by CanonicalizationPass). */
    customNativePrimitives?: readonly string[] | undefined;
    /** Optional custom native tensor-level ops (subset also skipped by LoopLoweringPass). */
    customNativeTensorOps?: readonly string[] | undefined;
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
    readonly blockingStepIndices: readonly number[];
    readonly dependentStepIndices: readonly number[];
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
    nameOrConfig: ExplorerConfig["targetProfile"] | Partial<ExplorerConfig>,
): TargetProfile | undefined {
    const isConfig = typeof nameOrConfig === "object";
    const name = isConfig ? nameOrConfig.targetProfile : nameOrConfig;
    const customPrims = isConfig ? nameOrConfig.customNativePrimitives : undefined;
    const customTensorOps = isConfig ? nameOrConfig.customNativeTensorOps : undefined;
    const recipeSelection = isConfig ? nameOrConfig.recipeSelection : undefined;
    const hasCustomIsa =
        name === "custom" ||
        (customPrims !== undefined && customPrims.length > 0) ||
        (customTensorOps !== undefined && customTensorOps.length > 0);

    let base: TargetProfile | undefined;
    if (name === "matrix-npu") {
        base = MATRIX_NPU_EXPLORER_PROFILE;
    } else if (name === "scalar-cgra" || name === "vector-dsp") {
        base = resolveTargetProfile(name);
    }

    if (!hasCustomIsa) {
        if (base !== undefined && recipeSelection !== undefined) {
            return { ...base, recipeSelection };
        }
        return base;
    }

    const primSet =
        customPrims !== undefined && customPrims.length > 0
            ? new Set(customPrims.map((s) => s.trim()).filter((s) => s.length > 0))
            : new Set(base?.nativePrimitives ?? []);

    const tensorSet =
        customTensorOps !== undefined && customTensorOps.length > 0
            ? new Set(customTensorOps.map((s) => s.trim()).filter((s) => s.length > 0))
            : base?.nativeTensorOps !== undefined
              ? new Set(base.nativeTensorOps)
              : undefined;

    // Ensure every nativeTensorOp is also included in nativePrimitives so canonicalization doesn't decompose it
    if (tensorSet !== undefined) {
        for (const op of tensorSet) primSet.add(op);
    }

    const preferredLayout =
        (isConfig ? nameOrConfig.preferredLayout : undefined) ?? base?.preferredLayout;
    const vectorWidth = (isConfig ? nameOrConfig.vectorWidth : undefined) ?? base?.vectorWidth;
    const matrixTile = (isConfig ? nameOrConfig.matrixTile : undefined) ?? base?.matrixTile;

    return {
        name: name === "custom" ? "custom-isa" : `${base?.name ?? "custom"}-isa`,
        description: `Custom ISA (${primSet.size} native primitives${tensorSet !== undefined ? `, ${tensorSet.size} native tensor ops` : ""})`,
        nativePrimitives: primSet,
        ...(tensorSet !== undefined ? { nativeTensorOps: tensorSet } : {}),
        ...(preferredLayout !== undefined ? { preferredLayout } : {}),
        ...(vectorWidth !== undefined ? { vectorWidth } : {}),
        ...(matrixTile !== undefined ? { matrixTile } : {}),
        ...(recipeSelection !== undefined ? { recipeSelection } : {}),
        ...(base?.defaultOptions !== undefined ? { defaultOptions: base.defaultOptions } : {}),
    };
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
    private readonly customRecipes?: DecompositionRecipe[];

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
        if (customRecipes !== undefined) {
            this.customRecipes = customRecipes;
        }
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
        const profile = resolveExplorerProfile(cfg);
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
            ...(cfg.recipeSelection !== undefined ? { recipeSelection: cfg.recipeSelection } : {}),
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
        const profile = resolveExplorerProfile(this.config);
        const recipeFilter = this.config.exactOnly ? { exactOnly: true } : undefined;
        const recipeSelection = this.config.recipeSelection;
        const schedule =
            this.config.schedulePreset !== undefined && this.config.schedulePreset !== "none"
                ? Schedule.preset(this.config.schedulePreset).toConfig()
                : undefined;

        // 1. High-level algebraic/graph fusions (Conv + BatchNormalization)
        opportunities.push(...new ConvBnFoldingPass().findOpportunities(this.graph));

        // 2. Canonicalization opportunities (all matching recipes per op, ordered by target ISA / priority)
        const canonPass = new CanonicalizationPass(this.customRecipes, {
            loopLowering: false,
            recurse: this.config.recurse,
            ...(profile !== undefined ? { targetProfile: profile } : {}),
            ...(recipeFilter !== undefined ? { recipeFilter } : {}),
            ...(recipeSelection !== undefined ? { recipeSelection } : {}),
            ...(schedule !== undefined ? { schedule } : {}),
        });
        opportunities.push(
            ...canonPass.findOpportunities(this.graph, { allMatchingRecipes: true }),
        );

        // 3. Matrix-tile lowering opportunities (when matrixTile is configured or provided by profile)
        const matrixTile = this.config.matrixTile ?? profile?.matrixTile;
        if (matrixTile !== undefined) {
            opportunities.push(
                ...new MatrixTileLoweringPass({
                    matrixTile,
                    indexingMode: this.config.indexingMode,
                    ...(profile !== undefined ? { targetProfile: profile } : {}),
                    ...(schedule !== undefined ? { schedule } : {}),
                }).findOpportunities(this.graph),
            );
        }

        // 4. Vector SIMD loop lowering opportunities (when vectorWidth > 1)
        const vectorWidth = this.config.vectorWidth ?? profile?.vectorWidth;
        if (vectorWidth !== undefined && vectorWidth > 1) {
            opportunities.push(
                ...new VectorLoopLoweringPass({
                    vectorWidth,
                    fuse: this.config.fuse,
                    indexingMode: this.config.indexingMode,
                    ...(profile !== undefined ? { targetProfile: profile } : {}),
                }).findOpportunities(this.graph),
            );
        }

        // 5. Scalar single-op and fused loop lowering opportunities
        const singleOpMatcher = new LoopFusionMatcher({
            coalesce: this.config.coalesce,
            fuse: false,
            indexingMode: this.config.indexingMode,
            useScanOutputs: this.config.useScanOutputs,
            ...(profile !== undefined ? { targetProfile: profile } : {}),
            ...(recipeFilter !== undefined ? { recipeFilter } : {}),
            ...(recipeSelection !== undefined ? { recipeSelection } : {}),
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
                ...(recipeSelection !== undefined ? { recipeSelection } : {}),
            });
            const fusedOpps = fusionMatcher
                .findOpportunities(this.graph)
                .filter((opp) => opp.targetNodeId.includes(","));
            opportunities.push(...fusedOpps);
        }

        // 6. Loop tiling opportunities (when tileSize > 1)
        if (this.config.tileSize !== undefined && this.config.tileSize > 1) {
            opportunities.push(
                ...new LoopTilingPass({ tileSize: this.config.tileSize }).findOpportunities(
                    this.graph,
                ),
            );
        }

        return opportunities;
    }

    public applyOpportunity(opportunityId: string): boolean {
        const opps = this.getOpportunities();
        const targetOpp = opps.find((o) => o.id === opportunityId);
        if (targetOpp === undefined) return false;

        const targetGraph = targetOpp.targetGraph ?? this.graph;
        const builder = new TrackedGraphBuilder(
            targetGraph,
            targetOpp.id,
            targetOpp.description,
            targetOpp.scopeTag ?? "explorer_interactive",
        );
        targetOpp.apply(builder);
        this.history.pushPatch(
            builder.commitPatch({
                passName: targetOpp.passName ?? "ExplorerInteractive",
                recipeName: targetOpp.recipeName,
                sourceNodeIds: targetOpp.sourceNodeIds,
                ...(targetOpp.sourceOpTypes !== undefined
                    ? { sourceOpTypes: targetOpp.sourceOpTypes }
                    : {}),
            }),
        );
        this.redoDepth = 0;
        inferShapes(this.graph);
        return true;
    }

    public runPass(passName: ExplorerPassName): ExplorerPassRunResult {
        const profile = resolveExplorerProfile(this.config);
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
                changed = new CanonicalizationPass(this.customRecipes, {
                    loopLowering: this.config.loopLowering,
                    recurse: this.config.recurse,
                    ...(profile !== undefined ? { targetProfile: profile } : {}),
                    ...(recipeFilter !== undefined ? { recipeFilter } : {}),
                    ...(this.config.recipeSelection !== undefined
                        ? { recipeSelection: this.config.recipeSelection }
                        : {}),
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
                const schedule =
                    this.config.schedulePreset !== undefined &&
                    this.config.schedulePreset !== "none"
                        ? Schedule.preset(this.config.schedulePreset).toConfig()
                        : undefined;
                changed = new MatrixTileLoweringPass({
                    matrixTile: tile,
                    indexingMode: this.config.indexingMode,
                    ...(profile !== undefined ? { targetProfile: profile } : {}),
                    ...(schedule !== undefined ? { schedule } : {}),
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
                    ...(this.config.recipeSelection !== undefined
                        ? { recipeSelection: this.config.recipeSelection }
                        : {}),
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
            const dependentStepIndices = this.history.getDependentSteps(index);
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
                blockingStepIndices: check.blockingStepIndices,
                dependentStepIndices,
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

    public getSourceNodes(nodeId: string): string[] {
        return this.history.getSourceNodes(nodeId);
    }

    public canUndoStep(stepIndex: number): SelectiveUndoCheck {
        return this.history.canUndoStep(stepIndex);
    }

    public getDependentSteps(stepIndex: number): number[] {
        return this.history.getDependentSteps(stepIndex);
    }

    public undoStep(stepIndex: number): MutationPatch {
        const patch = this.history.undoStep(stepIndex);
        this.redoDepth++;
        inferShapes(this.graph);
        return patch;
    }

    public undoStepCascade(stepIndex: number): MutationPatch[] {
        const patches = this.history.undoStepCascade(stepIndex);
        this.redoDepth += patches.length;
        inferShapes(this.graph);
        return patches;
    }

    public canUndoNode(nodeId: string): SelectiveUndoCheck {
        return this.history.canUndoNode(nodeId);
    }

    public undoNode(nodeId: string): MutationPatch {
        const patch = this.history.undoNode(nodeId);
        this.redoDepth++;
        inferShapes(this.graph);
        return patch;
    }

    public undoNodeCascade(nodeId: string): MutationPatch[] {
        const patches = this.history.undoNodeCascade(nodeId);
        this.redoDepth += patches.length;
        inferShapes(this.graph);
        return patches;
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
    readonly nativePrimitives: readonly string[];
    readonly nativeTensorOps: readonly string[];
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
        nativePrimitives: Array.from(p.nativePrimitives).sort(),
        nativeTensorOps: Array.from(p.nativeTensorOps ?? []).sort(),
    }));
}
