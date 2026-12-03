import {
    DataType,
    TensorNode,
    exportGraphToOnnxBuffer,
    type OnnxGraph,
    type ShapeSpecializationOptions,
} from "@specs-feup/onnx-flow";

export interface GraphInputSpec {
    readonly id: string;
    readonly literalType: DataType;
    readonly shape: readonly (number | string | undefined)[];
    readonly isDynamic: boolean;
}

export interface InputPreviewEntry {
    readonly shape: readonly number[];
    readonly sample: readonly number[];
}

export interface OutputVerificationEntry {
    readonly name: string;
    readonly originalName: string;
    readonly shapeMatch: boolean;
    readonly originalShape: readonly number[];
    readonly currentShape: readonly number[];
    readonly elementCount: number;
    readonly maxAbsDiff: number;
    readonly minVal: number;
    readonly maxVal: number;
    readonly meanVal: number;
    readonly sampleOriginal: readonly number[];
    readonly sampleCurrent: readonly number[];
    readonly passed: boolean;
}

export interface VerificationReport {
    readonly passed: boolean;
    readonly durationMs: number;
    readonly atol: number;
    readonly rtol: number;
    readonly seed: number;
    readonly inputShapes: Readonly<Record<string, readonly number[]>>;
    readonly inputPreviews: Readonly<Record<string, InputPreviewEntry>>;
    readonly outputs: readonly OutputVerificationEntry[];
    readonly error?: string;
}

export interface VerifyEquivalenceOptions {
    readonly atol?: number;
    readonly rtol?: number;
    readonly seed?: number;
    readonly specializeShapes?: ShapeSpecializationOptions | undefined;
}

/** Collects top-level graph input tensor metadata (for dynamic shape UI and ORT verification). */
export function collectGraphInputSpecs(graph: OnnxGraph.Class): GraphInputSpec[] {
    const specs: GraphInputSpec[] = [];
    for (const node of graph.getTensorNodes().toArray()) {
        if (!node.is(TensorNode)) continue;
        const t = node.as(TensorNode);
        if (t.type !== "input") continue;
        const shape = [...t.shape];
        const isDynamic = shape.some(
            (d) => typeof d !== "number" || !Number.isInteger(d) || d <= 0,
        );
        specs.push({
            id: t.id,
            literalType: t.literalType,
            shape,
            isDynamic,
        });
    }
    return specs;
}

function resolveConcreteShape(
    spec: GraphInputSpec,
    specialize?: ShapeSpecializationOptions,
): number[] {
    const explicit = specialize?.inputShapes?.[spec.id];
    if (explicit !== undefined && explicit.length === spec.shape.length) {
        return explicit.map((d) => (Number.isInteger(d) && d > 0 ? d : 1));
    }
    const fallback = specialize?.defaultDim ?? 1;
    return spec.shape.map((dim) => {
        if (typeof dim === "number" && Number.isInteger(dim) && dim > 0) return dim;
        if (typeof dim === "string" && specialize?.dimOverrides?.[dim] !== undefined) {
            return specialize.dimOverrides[dim];
        }
        return fallback;
    });
}

interface OrtTensorLike {
    readonly dims: readonly number[];
    readonly data: ArrayLike<number | bigint | boolean>;
}

interface OrtModuleLike {
    readonly Tensor: new (
        type: string,
        data: Float32Array | Float64Array | Int32Array | BigInt64Array | Uint8Array | Int8Array,
        dims: readonly number[],
    ) => OrtTensorLike;
    readonly InferenceSession: {
        create(
            buffer: Uint8Array,
            options?: { executionProviders?: string[]; intraOpNumThreads?: number },
        ): Promise<{
            readonly inputNames: readonly string[];
            readonly outputNames: readonly string[];
            run(
                feeds: Record<string, OrtTensorLike>,
            ): Promise<Record<string, OrtTensorLike | undefined>>;
            release(): Promise<void>;
        }>;
    };
}

function makeSeededTensor(
    ort: OrtModuleLike,
    dtype: DataType,
    dims: readonly number[],
    seed: number,
): OrtTensorLike {
    const total = dims.length === 0 ? 1 : dims.reduce((a, b) => a * b, 1);
    const nextVal = (i: number): number => Math.sin((seed + 1) * 13.37 + (i + 1) * 0.731);

    switch (dtype) {
        case DataType.DOUBLE: {
            const arr = new Float64Array(total);
            for (let i = 0; i < total; i++) arr[i] = nextVal(i);
            return new ort.Tensor("float64", arr, dims);
        }
        case DataType.INT32: {
            const arr = new Int32Array(total);
            for (let i = 0; i < total; i++) arr[i] = Math.round(nextVal(i) * 4);
            return new ort.Tensor("int32", arr, dims);
        }
        case DataType.INT64: {
            const arr = new BigInt64Array(total);
            for (let i = 0; i < total; i++) arr[i] = BigInt(Math.round(nextVal(i) * 4));
            return new ort.Tensor("int64", arr, dims);
        }
        case DataType.BOOL: {
            const arr = new Uint8Array(total);
            for (let i = 0; i < total; i++) arr[i] = i % 2 === 0 ? 1 : 0;
            return new ort.Tensor("bool", arr, dims);
        }
        case DataType.UINT8: {
            const arr = new Uint8Array(total);
            for (let i = 0; i < total; i++) arr[i] = Math.abs(Math.round(nextVal(i) * 10));
            return new ort.Tensor("uint8", arr, dims);
        }
        case DataType.INT8: {
            const arr = new Int8Array(total);
            for (let i = 0; i < total; i++) arr[i] = Math.round(nextVal(i) * 10);
            return new ort.Tensor("int8", arr, dims);
        }
        case DataType.FLOAT:
        default: {
            const arr = new Float32Array(total);
            for (let i = 0; i < total; i++) arr[i] = nextVal(i);
            return new ort.Tensor("float32", arr, dims);
        }
    }
}

/**
 * Executes both the original and current ONNX graphs in ONNX Runtime (`onnxruntime-web` WASM)
 * on identical deterministic seeded inputs and compares every output tensor numerically.
 */
export async function verifyGraphEquivalence(
    originalGraph: OnnxGraph.Class,
    currentGraph: OnnxGraph.Class,
    options: VerifyEquivalenceOptions = {},
): Promise<VerificationReport> {
    const t0 = performance.now();
    const atol = options.atol ?? 1e-4;
    const rtol = options.rtol ?? 1e-3;
    const seed = options.seed ?? 42;

    let ort: OrtModuleLike;
    try {
        ort = (await import("onnxruntime-web")) as unknown as OrtModuleLike;
    } catch {
        return {
            passed: false,
            durationMs: performance.now() - t0,
            atol,
            rtol,
            seed,
            inputShapes: {},
            inputPreviews: {},
            outputs: [],
            error: "onnxruntime-web is not installed. Run `npm install onnxruntime-web` to enable live semantic verification.",
        };
    }

    const sampleSlice = (data: ArrayLike<number | bigint | boolean>, limit = 8): number[] => {
        const out: number[] = [];
        const n = Math.min(data.length, limit);
        for (let i = 0; i < n; i++) out.push(Number(data[i]));
        return out;
    };

    const currentSpecs = collectGraphInputSpecs(currentGraph);
    const originalSpecs = collectGraphInputSpecs(originalGraph);
    const specById = new Map<string, GraphInputSpec>();
    for (const s of originalSpecs) specById.set(s.id, s);
    for (const s of currentSpecs) specById.set(s.id, s);

    const concreteShapes: Record<string, number[]> = {};
    const inputPreviews: Record<string, InputPreviewEntry> = {};
    const allFeeds: Record<string, OrtTensorLike> = {};
    let idx = 0;
    for (const spec of specById.values()) {
        const dims = resolveConcreteShape(spec, options.specializeShapes);
        concreteShapes[spec.id] = dims;
        const tensor = makeSeededTensor(ort, spec.literalType, dims, seed + idx * 17);
        allFeeds[spec.id] = tensor;
        inputPreviews[spec.id] = { shape: dims, sample: sampleSlice(tensor.data, 6) };
        idx++;
    }

    let origSess: Awaited<ReturnType<OrtModuleLike["InferenceSession"]["create"]>> | undefined;
    let currSess: Awaited<ReturnType<OrtModuleLike["InferenceSession"]["create"]>> | undefined;

    try {
        const [origBuf, currBuf] = await Promise.all([
            exportGraphToOnnxBuffer(originalGraph),
            exportGraphToOnnxBuffer(currentGraph),
        ]);

        const sessionOpts = { executionProviders: ["wasm"], intraOpNumThreads: 1 };
        origSess = await ort.InferenceSession.create(origBuf, sessionOpts);
        currSess = await ort.InferenceSession.create(currBuf, sessionOpts);

        const origFeeds: Record<string, OrtTensorLike> = {};
        for (const name of origSess.inputNames) {
            if (name in allFeeds) origFeeds[name] = allFeeds[name];
        }
        const currFeeds: Record<string, OrtTensorLike> = {};
        for (const name of currSess.inputNames) {
            if (name in allFeeds) currFeeds[name] = allFeeds[name];
        }

        const [origOuts, currOuts] = await Promise.all([
            origSess.run(origFeeds),
            currSess.run(currFeeds),
        ]);

        const origOutNames = [...origSess.outputNames];
        const currOutNames = [...currSess.outputNames];
        const outputs: OutputVerificationEntry[] = [];
        let allPassed = origOutNames.length === currOutNames.length && currOutNames.length > 0;

        for (let i = 0; i < currOutNames.length; i++) {
            const currName = currOutNames[i];
            const origName = currName in origOuts ? currName : (origOutNames[i] ?? currName);
            const currTensor = currOuts[currName];
            const origTensor = origOuts[origName];

            if (currTensor === undefined || origTensor === undefined) {
                allPassed = false;
                outputs.push({
                    name: currName,
                    originalName: origName,
                    shapeMatch: false,
                    originalShape: origTensor !== undefined ? [...origTensor.dims] : [],
                    currentShape: currTensor !== undefined ? [...currTensor.dims] : [],
                    elementCount: currTensor !== undefined ? currTensor.data.length : 0,
                    maxAbsDiff: Number.POSITIVE_INFINITY,
                    minVal: 0,
                    maxVal: 0,
                    meanVal: 0,
                    sampleOriginal: origTensor !== undefined ? sampleSlice(origTensor.data) : [],
                    sampleCurrent: currTensor !== undefined ? sampleSlice(currTensor.data) : [],
                    passed: false,
                });
                continue;
            }

            const origShape = [...origTensor.dims];
            const currShape = [...currTensor.dims];
            const shapeMatch =
                origShape.length === currShape.length &&
                origShape.every((d, j) => d === currShape[j]);

            let maxAbsDiff = 0;
            let minVal = Number.POSITIVE_INFINITY;
            let maxVal = Number.NEGATIVE_INFINITY;
            let sumVal = 0;
            let finiteCount = 0;
            let elemOk = shapeMatch && origTensor.data.length === currTensor.data.length;
            const len = Math.min(origTensor.data.length, currTensor.data.length);
            for (let j = 0; j < len; j++) {
                const a = Number(origTensor.data[j]);
                const b = Number(currTensor.data[j]);
                if (Number.isFinite(b)) {
                    if (b < minVal) minVal = b;
                    if (b > maxVal) maxVal = b;
                    sumVal += b;
                    finiteCount++;
                }
                if (Number.isNaN(a) && Number.isNaN(b)) continue;
                if (!Number.isFinite(a) || !Number.isFinite(b)) {
                    if (a !== b) {
                        maxAbsDiff = Number.POSITIVE_INFINITY;
                        elemOk = false;
                    }
                    continue;
                }
                const diff = Math.abs(a - b);
                if (diff > maxAbsDiff) maxAbsDiff = diff;
                if (diff > atol + rtol * Math.abs(a)) {
                    elemOk = false;
                }
            }

            if (!elemOk) allPassed = false;
            outputs.push({
                name: currName,
                originalName: origName,
                shapeMatch,
                originalShape: origShape,
                currentShape: currShape,
                elementCount: currTensor.data.length,
                maxAbsDiff,
                minVal: finiteCount > 0 ? minVal : 0,
                maxVal: finiteCount > 0 ? maxVal : 0,
                meanVal: finiteCount > 0 ? sumVal / finiteCount : 0,
                sampleOriginal: sampleSlice(origTensor.data),
                sampleCurrent: sampleSlice(currTensor.data),
                passed: elemOk,
            });
        }

        return {
            passed: allPassed,
            durationMs: performance.now() - t0,
            atol,
            rtol,
            seed,
            inputShapes: concreteShapes,
            inputPreviews,
            outputs,
        };
    } catch (error) {
        return {
            passed: false,
            durationMs: performance.now() - t0,
            atol,
            rtol,
            seed,
            inputShapes: concreteShapes,
            inputPreviews,
            outputs: [],
            error: error instanceof Error ? error.message : String(error),
        };
    } finally {
        await Promise.allSettled([origSess?.release(), currSess?.release()]);
    }
}
