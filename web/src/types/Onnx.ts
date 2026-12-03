/**
 * @file Onnx.ts
 * @description Self-contained frontend TypeScript definitions representing ONNX types,
 * operator schemas, graph elements, loop semantic metadata, compiler config, and
 * Explorer session payloads (decoupled from @specs-feup/onnx-flow internals).
 */

import type { CytoscapeData } from "@/types/Cytoscape.ts";

/** ONNX TensorProto.DataType enum values (aligned with onnx-flow / ONNX spec). */
export enum DataType {
    UNDEFINED = 0,
    FLOAT = 1,
    UINT8 = 2,
    INT8 = 3,
    UINT16 = 4,
    INT16 = 5,
    INT32 = 6,
    INT64 = 7,
    STRING = 8,
    BOOL = 9,
    FLOAT16 = 10,
    DOUBLE = 11,
    UINT32 = 12,
    UINT64 = 13,
    COMPLEX64 = 14,
    COMPLEX128 = 15,
    BFLOAT16 = 16,
    FLOAT8E4M3FN = 17,
    FLOAT8E4M3FNUZ = 18,
    FLOAT8E5M2 = 19,
    FLOAT8E5M2FNUZ = 20,
    UINT4 = 21,
    INT4 = 22,
    FLOAT4E2M1 = 23,
    FLOAT8E8M0 = 24,
}

/** ONNX AttributeProto.AttributeType enum values. */
export enum AttributeType {
    UNDEFINED = 0,
    FLOAT = 1,
    INT = 2,
    STRING = 3,
    TENSOR = 4,
    GRAPH = 5,
    FLOATS = 6,
    INTS = 7,
    STRINGS = 8,
    TENSORS = 9,
    GRAPHS = 10,
    SPARSE_TENSOR = 11,
    SPARSE_TENSORS = 12,
    TYPE_PROTO = 13,
    TYPE_PROTOS = 14,
}

export type TensorKind = "input" | "output" | "intermediate" | "index" | "index_aux";

export type StaticDimension = number;
export type SymbolicDimension = string;
export type UnknownDimension = undefined;
export type Dimension = StaticDimension | SymbolicDimension | UnknownDimension;
export type Shape = Dimension[];
export type KnownShape = StaticDimension[];

export type AttributeValue = unknown;
export type AttributeMap = Record<string, AttributeValue>;

export interface TensorProto {
    name?: string;
    dataType: DataType;
    dims: KnownShape;
    rawData?: Uint8Array | number[] | string;
    floatData?: number[];
    int32Data?: number[];
    int64Data?: Array<number | string | bigint>;
    stringData?: string[];
    doubleData?: number[];
    uint64Data?: Array<number | string | bigint>;
    [key: string]: unknown;
}

export interface IOInterface {
    name: string;
    typeConstraint: string;
    variadic?: boolean;
    optional?: boolean;
    description?: string;
}

export interface AttributeDefinition {
    name: string;
    type: AttributeType;
    required?: boolean;
    defaultValue?: AttributeValue;
    description?: string;
}

export interface OpSchema {
    opType: string;
    domain?: string;
    sinceVersion: number;
    category?: string;
    inputs: IOInterface[];
    outputs: IOInterface[];
    attributes: Record<string, AttributeDefinition>;
}

export interface DataTypeOption {
    value: DataType;
    label: string;
    color?: string;
}

export const dataTypeOptions: DataTypeOption[] = Object.entries(DataType)
    .filter(([key]) => Number.isNaN(Number(key)))
    .map(([key, val]) => ({
        value: val as DataType,
        label: key,
        color: "white",
    }));

export function formatDataType(dt: DataType | number | undefined): string {
    if (dt === undefined || dt === null) return "UNDEFINED";
    return DataType[dt] ?? String(dt);
}

/** Logical axis descriptor for a lowered loop's iteration space. */
export interface LoopAxisDescriptor {
    name?: string;
    extent: number | string;
    kind: "parallel" | "reduction";
}

/** Structured AGU pointer descriptor for a stepped pointer carry. */
export interface AguPointerDescriptor {
    carryIndex: number;
    innerInputId: string;
    baseTensorId?: string;
    dims: Array<number | string>;
    strides: Array<number | string>;
    initialOffset: number | string;
    isUniformStep: boolean;
    uniformStep?: number;
}

/** Per-carry semantic descriptor for an ONNX Loop carried state variable. */
export interface LoopCarryDescriptor {
    carryIndex: number;
    tag: string;
    innerInputId: string;
    initialValId: string;
    outerOutputId: string;
    elemType: DataType;
    shape: Array<number | string>;
    role: string;
    reductionKind?: string;
}

/** Semantic metadata attached to lowered Loop nodes (matrix tiles, vector SIMD, scalar AGU). */
export interface LoopSemanticMeta {
    granularity: "scalar" | "vector" | "tile";
    indexingMode: "pointer" | "radix";
    tripCount: number | string;
    axes: LoopAxisDescriptor[];
    carries: LoopCarryDescriptor[];
    aguPointers: AguPointerDescriptor[];
    scanOutputCount: number;
    vectorWidth?: number;
    tileSize?: number;
}

export interface LoopGranularitySummary {
    tile: number;
    vector: number;
    scalar: number;
    aguPointers: number;
    nhwcOps: number;
    nhwcTensors?: number;
    tileKernels: number;
}

export interface GraphMetrics {
    totalOps: number;
    topLevelOps: number;
    loopCount: number;
    maxLoopDepth: number;
    regionCount: number;
    nodeCount: number;
    edgeCount: number;
    opCountsByType: Record<string, number>;
}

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
    indexingMode: "pointer" | "radix";
    exactOnly: boolean;
    recipeSelection?: "isa-guided" | "priority";
    schedulePreset?: "none" | "flat-loops" | "sfu-loops" | "cgra-tiled";
    tileSize?: number;
    vectorWidth?: number;
    matrixTile?: [number, number, number];
    preferredLayout?: "NCHW" | "NHWC";
    specializeShapes?: {
        defaultDim?: number;
        dimOverrides?: Record<string, number>;
        inputShapes?: Record<string, number[]>;
    };
    customNativePrimitives?: string[];
    customNativeTensorOps?: string[];
}

export interface GraphInputSpec {
    id: string;
    literalType: DataType;
    shape: Array<number | string | undefined>;
    isDynamic: boolean;
}

export interface InputPreviewEntry {
    shape: number[];
    sample: number[];
}

export interface OutputVerificationEntry {
    name: string;
    originalName: string;
    shapeMatch: boolean;
    originalShape: number[];
    currentShape: number[];
    elementCount?: number;
    maxAbsDiff: number;
    minVal?: number;
    maxVal?: number;
    meanVal?: number;
    sampleOriginal?: number[];
    sampleCurrent?: number[];
    passed: boolean;
}

export interface VerificationReport {
    passed: boolean;
    durationMs: number;
    atol: number;
    rtol: number;
    seed?: number;
    inputShapes: Record<string, number[]>;
    inputPreviews?: Record<string, InputPreviewEntry>;
    outputs: OutputVerificationEntry[];
    error?: string;
}

export interface ExplorerSnapshot {
    graph: CytoscapeData;
    metrics: GraphMetrics;
    loopSummary: LoopGranularitySummary;
}

export interface ValidationIssue {
    severity: "error" | "warning";
    nodeId?: string;
    message: string;
}

export interface ValidationReport {
    valid: boolean;
    issues: ValidationIssue[];
}

export interface ExplorerGraphState extends ExplorerSnapshot {
    success?: boolean;
    name?: string;
    sessionId?: string;
    inputSpecs?: GraphInputSpec[];
    config: ExplorerConfig;
    historyCount: number;
    canUndo: boolean;
    canRedo: boolean;
}

export interface PassExecutionEntry {
    name: string;
    iteration: number;
    changed: boolean;
    durationMs: number;
    patchesAdded: number;
    opCountBefore: number;
    opCountAfter: number;
}

export interface ExplorerPassRunResult {
    success: boolean;
    passName: string;
    changed: boolean;
    durationMs: number;
    state: ExplorerGraphState;
}

export interface ExplorerPipelineRunResult {
    success: boolean;
    passes: PassExecutionEntry[];
    totalDurationMs: number;
    state: ExplorerGraphState;
}

export interface ExplorerHistoryStepSummary {
    index: number;
    id: string;
    description: string;
    passName?: string;
    recipeName?: string;
    sourceNodeIds?: string[];
    sourceOpTypes?: string[];
    actionsCount: number;
    canUndoStep: boolean;
    blockingStepIndices?: number[];
    dependentStepIndices?: number[];
    undoBlockReason?: string;
}

export interface NodeHistoryEntry {
    stepIndex: number;
    opportunityId: string;
    description: string;
    role: string;
    passName?: string;
    recipeName?: string;
    sourceNodeIds: string[];
    sourceOpTypes: string[];
}

export interface SelectiveUndoCheck {
    canUndo: boolean;
    blockingStepIndices: number[];
    reason?: string;
}

export interface NodeLineageResponse {
    success: boolean;
    nodeId: string;
    directHistory: NodeHistoryEntry[];
    lineage: NodeHistoryEntry[];
    derivedNodes: string[];
    sourceNodes?: string[];
    undoCheck?: SelectiveUndoCheck;
}

export interface SampleWorkloadInfo {
    id: string;
    name: string;
    description: string;
    tags: string[];
    kind: "sample";
}

export interface TargetProfileSummary {
    name: string;
    description: string;
    preferredLayout?: string;
    vectorWidth?: number;
    matrixTile?: readonly [number, number, number];
    nativePrimitives?: string[];
    nativeTensorOps?: string[];
}

export interface SchemaCatalog {
    ops: OpSchema[];
    dataTypes: Array<{ label: string; value: number }>;
    attributeTypes: Array<{ label: string; value: number }>;
    targetProfiles: TargetProfileSummary[];
    schedulePresets: string[];
    passes: string[];
}

export interface TensorOnnxData {
    id: string;
    kind: "TensorNode";
    tensorType: TensorKind;
    literalType: DataType;
    shape: Shape;
    metadata: AttributeMap;
}

export interface OperationOnnxData {
    id: string;
    kind: "OperationNode";
    opType: string;
    attributes: AttributeMap | undefined;
    inputs: string[];
    regions: CytoscapeData[] | undefined;
    metadata: AttributeMap;
    loopSemanticMeta?: LoopSemanticMeta;
}

export interface ConstantOnnxData {
    id: string;
    kind: "ConstantNode";
    isInput: boolean;
    proto: TensorProto;
    metadata: AttributeMap;
}

export interface RegionArgumentOnnxData {
    id: string;
    kind: "RegionArgumentNode";
    index: number;
    originalName: string;
    literalType: DataType;
    shape: Shape;
    metadata: AttributeMap;
}

export type OnnxData =
    | TensorOnnxData
    | OperationOnnxData
    | ConstantOnnxData
    | RegionArgumentOnnxData;
