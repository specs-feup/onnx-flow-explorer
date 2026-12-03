/**
 * @file NodeAdder.tsx
 * @description Refactored 2-tab Editor sidebar matching the Compiler sidebar aesthetic:
 *   1. `+ Node` / `Edit Node` — compact card-based form with segmented Tensor / Operation / Constant
 *      switcher, smart defaults, semantic ID auto-generation, live validation, and subgraph regions.
 *   2. `Graph Nodes (N)` — searchable node inventory with quick Focus, Edit, and Delete actions.
 */

import { useEffect, useMemo, useState, type CSSProperties } from "react";
import {
    AttributeType,
    DataType,
    formatDataType,
    type AttributeValue,
    type KnownShape,
    type OnnxData,
    type OpSchema,
    type Shape,
    type TensorKind,
} from "@/types/Onnx.ts";

import TensorNodeAdder from "./TensorNodeAdder.tsx";
import OperationNodeAdder, {
    FALLBACK_OP_SCHEMA,
    getOperationTypeOptions,
    getPattern,
} from "./OperationNodeAdder.tsx";
import ConstantNodeAdder from "./ConstantNodeAdder.tsx";

interface NodeAdderProps {
    /** Coordinates on the Cytoscape canvas where the new node should be placed */
    position?: { x: number; y: number } | null;
    /** Callback invoked with the completed node payload and coordinate position upon submission */
    onSubmit?: (nodePayload: any, pos: { x: number; y: number } | null) => void;
    /** Optional callback to cancel editing an existing node */
    onCancelEdit?: () => void;
    /** List of value nodes available for operation input binding */
    valueNodes: Array<unknown>;
    /** Full list of graph nodes for region/parent mapping and inventory list */
    graphNodes?: Array<unknown>;
    /** Node object to populate when editing an existing graph node */
    nodeToEdit?: any;
    /** Quick actions for the Graph Nodes inventory tab */
    onEditNode?: (nodeData: any) => void;
    onDeleteNode?: (nodeId: string) => void;
    onFocusNode?: (nodeId: string) => void;
}

type EditorTab = "create" | "nodes";
type EditorNodeKind = "tensor" | "operation" | "constant";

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

const textInputStyle = (hasError: boolean): CSSProperties => ({
    background: hasError ? "#321d23" : "#19181f",
    color: "#ffffff",
    border: hasError ? "1px solid #ff4d4f" : "1px solid #5f5c66",
    borderRadius: "5px",
    padding: "4px 7px",
    fontSize: "12px",
    width: "100%",
    boxSizing: "border-box",
    outline: "none",
});

const smallBtnStyle: CSSProperties = {
    padding: "4px 8px",
    fontSize: "11px",
    fontWeight: 600,
    background: "#2c2a34",
    color: "#e5e5e7",
    border: "1px solid #5f5c66",
    borderRadius: "5px",
    cursor: "pointer",
};

function getNodeBadge(onnx: any): { label: string; bg: string; border: string; color: string } {
    if (!onnx) {
        return { label: "NODE", bg: "#2b2a33", border: "#5f5c66", color: "#d9d7e0" };
    }
    if (onnx.kind === "OperationNode") {
        return { label: "OP", bg: "#1b2e44", border: "#4f83bd", color: "#91caff" };
    }
    if (onnx.kind === "ConstantNode") {
        return { label: "CONST", bg: "#2e2d38", border: "#6e6b7d", color: "#d6d3e6" };
    }
    if (onnx.kind === "TensorNode") {
        if (onnx.tensorType === "input") {
            return { label: "IN", bg: "#173620", border: "#49aa19", color: "#95de64" };
        }
        if (onnx.tensorType === "output") {
            return { label: "OUT", bg: "#3b1b1e", border: "#d32029", color: "#ffa39e" };
        }
        return { label: "TENSOR", bg: "#2a2736", border: "#6c6487", color: "#d3adf7" };
    }
    return { label: "NODE", bg: "#2b2a33", border: "#5f5c66", color: "#d9d7e0" };
}

function getNodeSubtitle(onnx: any): string {
    if (!onnx) return "";
    if (onnx.kind === "OperationNode") {
        const inputsCount = Array.isArray(onnx.inputs) ? onnx.inputs.length : 0;
        return `${onnx.opType || "Op"} · ${inputsCount} in`;
    }
    if (onnx.kind === "TensorNode") {
        const dt = formatDataType(onnx.literalType);
        const shape = Array.isArray(onnx.shape) ? `[${onnx.shape.join(", ")}]` : "[]";
        return `${dt} ${shape}`;
    }
    if (onnx.kind === "ConstantNode") {
        const dt = formatDataType(onnx.proto?.dataType);
        const dims = Array.isArray(onnx.proto?.dims) ? `[${onnx.proto.dims.join(", ")}]` : "[]";
        return `${dt} ${dims}`;
    }
    return "";
}

function generateNextId(
    prefix: string,
    existingNodes: Array<unknown>,
): string {
    const used = new Set<string>();
    for (const raw of existingNodes as any[]) {
        const id = raw?.data?.id || raw?.id;
        if (typeof id === "string") used.add(id);
    }
    let idx = 1;
    while (used.has(`${prefix}_${idx}`)) {
        idx++;
    }
    return `${prefix}_${idx}`;
}

export default function NodeAdder({
    position,
    onSubmit,
    onCancelEdit,
    valueNodes,
    graphNodes,
    nodeToEdit,
    onEditNode,
    onDeleteNode,
    onFocusNode,
}: NodeAdderProps) {
    const [activeTab, setActiveTab] = useState<EditorTab>("create");
    const [nodeFilter, setNodeFilter] = useState<string>("");

    /* General Attributes */
    const [nodeId, setNodeId] = useState<string>("");
    const [nodeKind, setNodeKind] = useState<EditorNodeKind>(() =>
        valueNodes.length === 0 ? "tensor" : "operation",
    );

    /* Constant Attributes */
    const [constantProtoName, setConstantProtoName] = useState<string>("");
    const [constantDataType, setConstantDataType] = useState<DataType>(DataType.FLOAT);
    const [constantShape, setConstantShape] = useState<KnownShape>([]);
    const [protoData, setProtoData] = useState<(number | bigint | string)[]>([0]);

    /* Tensor Attributes */
    const [tensorDataType, setTensorDataType] = useState<DataType>(DataType.FLOAT);
    const [tensorShapeValue, setTensorShapeValue] = useState<Shape>([1, 4]);
    const [tensorKind, setTensorKind] = useState<TensorKind>("input");

    /* Operation Attributes */
    const [operationType, setOperationType] = useState<OpSchema>(
        () => getOperationTypeOptions()[0]?.value ?? FALLBACK_OP_SCHEMA,
    );
    const [operationInputs, setOperationInputs] = useState<string[]>([]);
    const [operationAttributes, setOperationAttributes] = useState<AttributeValue[]>([]);

    /* Validation Errors State */
    const [errors, setErrors] = useState<Record<string, string>>({});

    /* Populate form when editing an existing node */
    useEffect(() => {
        if (nodeToEdit) {
            setActiveTab("create");
            setErrors({});
            const onnx = nodeToEdit.onnxData;
            setNodeId(onnx?.id || nodeToEdit.id || "");

            if (onnx?.kind === "TensorNode") {
                setNodeKind("tensor");
                setTensorDataType(onnx.literalType ?? DataType.FLOAT);
                setTensorShapeValue(onnx.shape || []);
                setTensorKind(onnx.tensorType || "input");
            } else if (onnx?.kind === "OperationNode") {
                setNodeKind("operation");

                const opOptions = getOperationTypeOptions();
                const opMatch = opOptions.find((op) => op.value.opType === onnx.opType);
                const matchedOp = opMatch
                    ? opMatch.value
                    : (opOptions[0]?.value ?? FALLBACK_OP_SCHEMA);
                setOperationType(matchedOp);

                const flatInputs = onnx.inputs || [];
                const formInputs: string[] = [];
                let flatIndex = 0;

                matchedOp.inputs.forEach((schemaInput, i) => {
                    if (schemaInput.variadic) {
                        formInputs[i] = flatInputs.slice(flatIndex).join(",");
                        flatIndex = flatInputs.length;
                    } else {
                        formInputs[i] = flatInputs[flatIndex] || "";
                        flatIndex++;
                    }
                });

                setOperationInputs(formInputs);

                if (matchedOp.attributes) {
                    let regionIndex = 0;
                    const mappedAttributes = Object.values(matchedOp.attributes).map((attr) => {
                        const existingVal = onnx.attributes?.[attr.name];
                        if (existingVal !== undefined) {
                            if (
                                attr.type === AttributeType.GRAPH ||
                                attr.type === AttributeType.GRAPHS
                            ) {
                                regionIndex++;
                                if (Array.isArray(existingVal)) return existingVal;
                                if (typeof existingVal === "string") {
                                    return existingVal
                                        .split(",")
                                        .map((s) => s.trim())
                                        .filter(Boolean);
                                }
                                if (typeof existingVal === "object" && existingVal !== null) {
                                    if (
                                        "elements" in existingVal &&
                                        (existingVal as any).elements?.nodes
                                    ) {
                                        return (existingVal as any).elements.nodes.map(
                                            (n: any) => n.data?.id || n.id,
                                        );
                                    }
                                    return existingVal;
                                }
                            }
                            if (
                                attr.type === AttributeType.TENSOR ||
                                attr.type === AttributeType.SPARSE_TENSOR ||
                                attr.type === AttributeType.TENSORS ||
                                attr.type === AttributeType.SPARSE_TENSORS
                            ) {
                                return existingVal;
                            }
                            return Array.isArray(existingVal)
                                ? existingVal.join(",")
                                : existingVal;
                        }
                        if (
                            attr.type === AttributeType.GRAPH ||
                            attr.type === AttributeType.GRAPHS
                        ) {
                            if (onnx.regions && onnx.regions[regionIndex]?.elements?.nodes) {
                                const ids = onnx.regions[regionIndex].elements.nodes
                                    .map((n: any) => n.data?.id || n.id)
                                    .filter(Boolean);
                                regionIndex++;
                                return ids;
                            }
                            if (graphNodes && Array.isArray(graphNodes)) {
                                const childIds = graphNodes
                                    .filter(
                                        (n: any) =>
                                            (n as any)?.data?.parent === onnx.id &&
                                            ((n as any)?.data?.regionIndex === regionIndex ||
                                                (n as any)?.data?.regionIndex === undefined),
                                    )
                                    .map((n: any) => (n as any)?.data?.id || (n as any)?.id)
                                    .filter(Boolean);
                                if (childIds.length > 0) {
                                    regionIndex++;
                                    return childIds;
                                }
                            }
                            regionIndex++;
                            return [];
                        }
                        if (
                            attr.type === AttributeType.TENSOR ||
                            attr.type === AttributeType.SPARSE_TENSOR ||
                            attr.type === AttributeType.TENSORS ||
                            attr.type === AttributeType.SPARSE_TENSORS
                        ) {
                            return {
                                dataType: DataType.FLOAT,
                                dims: [],
                            };
                        }
                        return attr.defaultValue !== undefined ? attr.defaultValue : "";
                    });
                    setOperationAttributes(mappedAttributes);
                }
            } else if (onnx?.kind === "ConstantNode") {
                setNodeKind("constant");
                setConstantProtoName(onnx.proto?.name || onnx.id || "");
                const dType = onnx.proto?.dataType ?? DataType.FLOAT;
                setConstantDataType(dType);
                setConstantShape(onnx.proto?.dims || []);

                let selectedArray: any[] = [];
                switch (dType) {
                    case DataType.FLOAT:
                        selectedArray = onnx.proto?.floatData || [];
                        break;
                    case DataType.DOUBLE:
                    case DataType.COMPLEX128:
                        selectedArray = onnx.proto?.doubleData || [];
                        break;
                    case DataType.INT64:
                        selectedArray = onnx.proto?.int64Data || [];
                        break;
                    case DataType.UINT64:
                        selectedArray = onnx.proto?.uint64Data || [];
                        break;
                    case DataType.STRING:
                        selectedArray = onnx.proto?.stringData || [];
                        break;
                    case DataType.INT32:
                    case DataType.INT16:
                    case DataType.UINT16:
                    case DataType.INT8:
                    case DataType.UINT8:
                    case DataType.BOOL:
                    case DataType.FLOAT16:
                    case DataType.BFLOAT16:
                    case DataType.INT4:
                        selectedArray = onnx.proto?.int32Data || [];
                        break;
                    default:
                        selectedArray = onnx.proto?.rawData || [];
                        break;
                }
                setProtoData(selectedArray);
            }
        }
    }, [nodeToEdit, graphNodes]);

    const normalizedGraphNodes = useMemo(() => {
        return ((graphNodes || []) as any[])
            .filter((n) => Boolean(n?.data?.id || n?.id))
            .map((n) => ({
                id: String(n?.data?.id ?? n?.id),
                data: n?.data ?? n,
                onnxData: n?.data?.onnxData ?? n?.onnxData,
            }));
    }, [graphNodes]);

    const inventoryCounts = useMemo(() => {
        let inputs = 0;
        let ops = 0;
        let consts = 0;
        let outputs = 0;
        for (const item of normalizedGraphNodes) {
            const onnx = item.onnxData;
            if (onnx?.kind === "OperationNode") ops++;
            else if (onnx?.kind === "ConstantNode") consts++;
            else if (onnx?.kind === "TensorNode") {
                if (onnx.tensorType === "input") inputs++;
                else if (onnx.tensorType === "output") outputs++;
            }
        }
        return { inputs, ops, consts, outputs };
    }, [normalizedGraphNodes]);

    const filteredGraphNodes = useMemo(() => {
        const q = nodeFilter.trim().toLowerCase();
        if (!q) return normalizedGraphNodes;
        return normalizedGraphNodes.filter((item) => {
            const idMatch = item.id.toLowerCase().includes(q);
            const opMatch = String(item.onnxData?.opType || "")
                .toLowerCase()
                .includes(q);
            const kindMatch = String(item.onnxData?.kind || "")
                .toLowerCase()
                .includes(q);
            return idMatch || opMatch || kindMatch;
        });
    }, [normalizedGraphNodes, nodeFilter]);

    const handleSuggestId = () => {
        const prefix =
            nodeKind === "tensor"
                ? tensorKind === "output"
                    ? "out"
                    : tensorKind === "input"
                      ? "in"
                      : "t"
                : nodeKind === "constant"
                  ? "const"
                  : (operationType?.opType || "op").toLowerCase();
        const generated = generateNextId(prefix, graphNodes || valueNodes || []);
        setNodeId(generated);
        if (nodeKind === "constant" && !constantProtoName.trim()) {
            setConstantProtoName(generated);
        }
        if (errors.nodeId) {
            setErrors((prev) => {
                const next = { ...prev };
                delete next.nodeId;
                return next;
            });
        }
    };

    const validateForm = (): Record<string, string> => {
        const newErrors: Record<string, string> = {};

        // 1. Validate Node ID
        const trimmedId = nodeId.trim();
        if (!trimmedId) {
            newErrors["nodeId"] = "Node ID is required";
        } else {
            const allNodes = (graphNodes || valueNodes || []) as any[];
            const isDuplicate = allNodes.some((n: any) => {
                const existingId = n?.data?.id || n?.id;
                if (!existingId) return false;
                if (nodeToEdit && existingId === nodeToEdit.id) return false;
                return existingId === trimmedId;
            });
            if (isDuplicate) {
                newErrors["nodeId"] = `Node ID '${trimmedId}' already exists in graph`;
            }
        }

        // 2. Validate Node Kind specific fields
        if (nodeKind === "tensor") {
            if (
                tensorDataType === undefined ||
                tensorDataType === null ||
                typeof tensorDataType !== "number"
            ) {
                newErrors["tensorDataType"] = "Data Type is required";
            }
            if (!tensorKind) {
                newErrors["tensorKind"] = "Tensor Role is required";
            }
            if (Array.isArray(tensorShapeValue)) {
                for (let i = 0; i < tensorShapeValue.length; i++) {
                    const dim = tensorShapeValue[i];
                    if (
                        dim !== undefined &&
                        dim !== null &&
                        dim !== "" &&
                        typeof dim === "number"
                    ) {
                        if (dim < 0 || !Number.isInteger(dim)) {
                            newErrors["tensorShape"] =
                                `Dimension D${i} must be a non-negative integer or symbol`;
                            break;
                        }
                    }
                }
            }
        } else if (nodeKind === "constant") {
            if (
                constantDataType === undefined ||
                constantDataType === null ||
                typeof constantDataType !== "number"
            ) {
                newErrors["constantDataType"] = "Data Type is required";
            }
            let isShapeValid = true;
            for (let i = 0; i < constantShape.length; i++) {
                const dim = constantShape[i];
                if (typeof dim !== "number" || dim < 0 || !Number.isInteger(dim)) {
                    newErrors["constantShape"] =
                        `Constant dimension D${i} must be a non-negative integer`;
                    isShapeValid = false;
                    break;
                }
            }
            if (isShapeValid) {
                const expectedCount =
                    constantShape.length === 0
                        ? 1
                        : constantShape.reduce((acc, v) => acc * (Number(v) || 1), 1);
                if (protoData.length !== expectedCount) {
                    newErrors["protoData"] =
                        `Expected ${expectedCount} value${expectedCount === 1 ? "" : "s"} for shape [${constantShape.join(",")}], got ${protoData.length}`;
                } else {
                    for (let i = 0; i < protoData.length; i++) {
                        const item = protoData[i];
                        if (
                            constantDataType === DataType.FLOAT ||
                            constantDataType === DataType.DOUBLE ||
                            constantDataType === DataType.FLOAT16 ||
                            constantDataType === DataType.BFLOAT16
                        ) {
                            if (isNaN(Number(item))) {
                                newErrors["protoData"] =
                                    `Value at index ${i} ('${item}') is not a valid float`;
                                break;
                            }
                        } else if (
                            constantDataType === DataType.INT32 ||
                            constantDataType === DataType.INT64 ||
                            constantDataType === DataType.INT16 ||
                            constantDataType === DataType.INT8 ||
                            constantDataType === DataType.UINT32 ||
                            constantDataType === DataType.UINT64 ||
                            constantDataType === DataType.UINT16 ||
                            constantDataType === DataType.UINT8
                        ) {
                            if (isNaN(Number(item)) || !Number.isInteger(Number(item))) {
                                newErrors["protoData"] =
                                    `Value at index ${i} ('${item}') is not a valid integer`;
                                break;
                            }
                        }
                    }
                }
            }
        } else if (nodeKind === "operation") {
            if (!operationType) {
                newErrors["operationType"] = "Operation Type is required";
            } else {
                operationType.inputs.forEach((input, index) => {
                    const isOptional = input.optional || false;
                    const isRequired = !isOptional;
                    const val = operationInputs[index];
                    const inputKey = `input_${input.name || index}`;

                    if (isRequired) {
                        if (!val || (typeof val === "string" && val.trim() === "")) {
                            newErrors[inputKey] = `Input '${input.name}' is required`;
                        }
                    }
                });

                if (operationType.attributes) {
                    Object.values(operationType.attributes).forEach((att, index) => {
                        const val = operationAttributes[index];
                        const attrKey = `attr_${att.name}`;
                        const isGraphAttr =
                            att.type === AttributeType.GRAPH ||
                            att.type === AttributeType.GRAPHS;
                        const isTensorAttr =
                            att.type === AttributeType.TENSOR ||
                            att.type === AttributeType.SPARSE_TENSOR ||
                            att.type === AttributeType.TENSORS ||
                            att.type === AttributeType.SPARSE_TENSORS;

                        if (att.required) {
                            if (val === undefined || val === null || val === "") {
                                newErrors[attrKey] = `Attribute '${att.name}' is required`;
                            } else if (isGraphAttr && Array.isArray(val) && val.length === 0) {
                                newErrors[attrKey] =
                                    `Attribute '${att.name}' requires at least one selected node`;
                            } else if (isTensorAttr) {
                                const tVal = val as any;
                                if (
                                    !tVal ||
                                    (tVal.dataType === undefined && tVal.literalType === undefined)
                                ) {
                                    newErrors[attrKey] =
                                        `Attribute '${att.name}' requires a valid tensor definition`;
                                }
                            }
                        }

                        if (
                            val !== undefined &&
                            val !== null &&
                            val !== "" &&
                            !isGraphAttr &&
                            !isTensorAttr
                        ) {
                            const patternStr = getPattern(att.type);
                            if (patternStr) {
                                const regex = new RegExp(patternStr);
                                const strVal = Array.isArray(val) ? val.join(",") : String(val);
                                if (!regex.test(strVal)) {
                                    newErrors[attrKey] =
                                        `Value '${strVal}' does not match format for ${AttributeType[att.type] ?? att.type}`;
                                }
                            }
                        }
                    });
                }
            }
        }

        return newErrors;
    };

    const handleCreateClick = () => {
        const validationErrors = validateForm();
        setErrors(validationErrors);

        if (Object.keys(validationErrors).length > 0) {
            return;
        }

        const trimmedId = nodeId.trim();
        let onnxData: OnnxData;

        if (nodeKind === "tensor") {
            onnxData = {
                id: trimmedId,
                kind: "TensorNode",
                tensorType: tensorKind,
                literalType: tensorDataType,
                shape: tensorShapeValue,
                metadata: {},
            };
        } else if (nodeKind === "operation") {
            const parsedAttributes: Record<string, AttributeValue> = {};
            const constructedRegions: any[] = [];

            if (operationType?.attributes) {
                let regionIdx = 0;
                Object.values(operationType.attributes).forEach((attr, index) => {
                    const val = operationAttributes[index];

                    if (val !== "" && val !== undefined && val !== null) {
                        if (attr.type === AttributeType.INT || attr.type === AttributeType.FLOAT) {
                            parsedAttributes[attr.name] = Number(val);
                        } else if (
                            attr.type === AttributeType.INTS ||
                            attr.type === AttributeType.FLOATS
                        ) {
                            parsedAttributes[attr.name] = Array.isArray(val)
                                ? val.map(Number)
                                : String(val).split(",").map(Number);
                        } else if (attr.type === AttributeType.STRINGS) {
                            parsedAttributes[attr.name] = Array.isArray(val)
                                ? val.map((s) => String(s).trim())
                                : String(val)
                                      .split(",")
                                      .map((s) => s.trim());
                        } else if (
                            attr.type === AttributeType.GRAPH ||
                            attr.type === AttributeType.GRAPHS
                        ) {
                            const nodeIds: string[] = Array.isArray(val)
                                ? val.map((v: any) =>
                                      typeof v === "string"
                                          ? v
                                          : v?.value || v?.id || v?.data?.id || String(v),
                                  )
                                : typeof val === "string" && val.length > 0
                                  ? val
                                        .split(",")
                                        .map((s) => s.trim())
                                        .filter(Boolean)
                                  : [];
                            parsedAttributes[attr.name] = nodeIds;

                            const selectedIdSet = new Set(nodeIds);
                            const allNodes = (graphNodes || valueNodes || []) as any[];
                            const regionNodes = allNodes
                                .filter((n: any) => selectedIdSet.has(n?.data?.id || n?.id))
                                .map((n: any) => ({
                                    ...JSON.parse(JSON.stringify(n)),
                                    data: {
                                        ...(n?.data || {}),
                                        parent: trimmedId,
                                        regionIndex: regionIdx,
                                    },
                                }));
                            constructedRegions.push({
                                elements: {
                                    nodes: regionNodes,
                                    edges: [],
                                },
                            });
                            regionIdx++;
                        } else if (
                            attr.type === AttributeType.TENSOR ||
                            attr.type === AttributeType.SPARSE_TENSOR ||
                            attr.type === AttributeType.TENSORS ||
                            attr.type === AttributeType.SPARSE_TENSORS
                        ) {
                            if (typeof val === "object" && val !== null) {
                                const tVal = val as any;
                                parsedAttributes[attr.name] = {
                                    name: attr.name,
                                    dataType: tVal.dataType ?? tVal.literalType ?? DataType.FLOAT,
                                    dims: tVal.dims ?? tVal.shape ?? [],
                                    ...tVal,
                                };
                            } else {
                                parsedAttributes[attr.name] = val;
                            }
                        } else {
                            parsedAttributes[attr.name] = val;
                        }
                    }
                });
            }

            const parsedInputs = operationInputs
                .filter(Boolean)
                .flatMap((input) => input.split(",").map((i) => i.trim()))
                .filter(Boolean);

            onnxData = {
                id: trimmedId,
                kind: "OperationNode",
                opType: operationType!.opType,
                inputs: parsedInputs,
                regions: constructedRegions,
                attributes: parsedAttributes,
                metadata: {},
            };
        } else {
            const effectiveProtoName = constantProtoName.trim() || trimmedId;
            onnxData = {
                id: trimmedId,
                kind: "ConstantNode",
                isInput: false,
                proto: {
                    name: effectiveProtoName,
                    dataType: constantDataType,
                    dims: constantShape,
                    rawData: undefined,
                    floatData: [],
                    int32Data: [],
                    int64Data: [],
                    stringData: [],
                    doubleData: [],
                    uint64Data: [],
                },
                metadata: {},
            };

            let selectedArray: string;
            switch (constantDataType) {
                case DataType.FLOAT:
                    selectedArray = "floatData";
                    break;
                case DataType.DOUBLE:
                case DataType.COMPLEX128:
                    selectedArray = "doubleData";
                    break;
                case DataType.INT64:
                    selectedArray = "int64Data";
                    break;
                case DataType.UINT64:
                    selectedArray = "uint64Data";
                    break;
                case DataType.STRING:
                    selectedArray = "stringData";
                    break;
                case DataType.INT32:
                case DataType.INT16:
                case DataType.UINT16:
                case DataType.INT8:
                case DataType.UINT8:
                case DataType.BOOL:
                case DataType.FLOAT16:
                case DataType.BFLOAT16:
                case DataType.INT4:
                    selectedArray = "int32Data";
                    break;
                default:
                    selectedArray = "rawData";
                    break;
            }
            let processedProtoData: any[];
            if (
                selectedArray === "floatData" ||
                selectedArray === "doubleData" ||
                selectedArray === "int32Data"
            ) {
                processedProtoData = protoData
                    .map((item) => Number(item))
                    .filter((n) => !isNaN(n));
            } else if (selectedArray === "int64Data" || selectedArray === "uint64Data") {
                processedProtoData = protoData.map((item) => {
                    try {
                        return BigInt(item);
                    } catch {
                        return Number(item) || 0;
                    }
                });
            } else if (selectedArray === "stringData") {
                processedProtoData = protoData.map((item) => String(item));
            } else {
                processedProtoData = protoData;
            }
            (onnxData.proto as any)[selectedArray] = processedProtoData;
        }

        const nodePayload = {
            onnxData,
            label: trimmedId,
            schemaOutputs:
                nodeKind === "operation" ? operationType?.outputs || [{ name: "output" }] : [],
        };

        if (onSubmit) {
            onSubmit(nodePayload, position || null);
        }

        if (!nodeToEdit) {
            setNodeId("");
            setConstantProtoName("");
            setProtoData([0]);
            setConstantShape([]);
            setOperationInputs([]);
            setErrors({});
        }
    };

    const hasErrors = Object.keys(errors).length > 0;

    return (
        <div
            style={{
                display: "flex",
                flexDirection: "column",
                gap: "10px",
                color: "#e5e5e7",
                fontSize: "12px",
            }}
        >
            {/* 2-tab header matching Compiler sidebar */}
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "4px" }}>
                <button
                    type="button"
                    onClick={() => setActiveTab("create")}
                    style={{
                        padding: "6px 4px",
                        fontSize: "12px",
                        fontWeight: activeTab === "create" ? 700 : 500,
                        background: activeTab === "create" ? "#533b6e" : "#232129",
                        color: "#fff",
                        border: "1px solid #5f5c66",
                        borderRadius: "6px",
                        cursor: "pointer",
                    }}
                >
                    {nodeToEdit ? "Edit Node" : "+ Add Node"}
                </button>
                <button
                    type="button"
                    onClick={() => setActiveTab("nodes")}
                    style={{
                        padding: "6px 4px",
                        fontSize: "12px",
                        fontWeight: activeTab === "nodes" ? 700 : 500,
                        background: activeTab === "nodes" ? "#533b6e" : "#232129",
                        color: "#fff",
                        border: "1px solid #5f5c66",
                        borderRadius: "6px",
                        cursor: "pointer",
                    }}
                >
                    Graph Nodes ({normalizedGraphNodes.length})
                </button>
            </div>

            {activeTab === "create" && (
                <>
                    {nodeToEdit && (
                        <div
                            style={{
                                display: "flex",
                                justifyContent: "space-between",
                                alignItems: "center",
                                gap: "8px",
                                padding: "6px 10px",
                                borderRadius: "6px",
                                background: "rgba(250, 173, 20, 0.14)",
                                border: "1px solid #d48806",
                                color: "#ffd666",
                                fontSize: "12px",
                            }}
                        >
                            <span
                                style={{
                                    overflow: "hidden",
                                    textOverflow: "ellipsis",
                                    whiteSpace: "nowrap",
                                }}
                            >
                                Editing <strong>{nodeToEdit.id}</strong>
                            </span>
                            {onCancelEdit && (
                                <button
                                    type="button"
                                    onClick={onCancelEdit}
                                    style={{
                                        ...smallBtnStyle,
                                        background: "transparent",
                                        borderColor: "#d48806",
                                        color: "#ffd666",
                                        padding: "2px 7px",
                                    }}
                                >
                                    Cancel
                                </button>
                            )}
                        </div>
                    )}

                    {hasErrors && (
                        <div
                            style={{
                                background: "rgba(255, 77, 79, 0.15)",
                                border: "1px solid #ff4d4f",
                                borderRadius: "6px",
                                padding: "7px 9px",
                                color: "#ff9c9e",
                                fontSize: "11px",
                            }}
                        >
                            Fix the highlighted fields below before saving.
                        </div>
                    )}

                    {/* Card 1: Node Identity & Kind */}
                    <div style={sectionCardStyle}>
                        <div
                            style={{
                                display: "flex",
                                justifyContent: "space-between",
                                alignItems: "center",
                            }}
                        >
                            <strong style={{ fontSize: "12px", color: "#d3adf7" }}>
                                Node Identity
                            </strong>
                            {position && !nodeToEdit && (
                                <span style={{ fontSize: "10px", color: "#8f8d99" }}>
                                    @ ({Math.round(position.x)}, {Math.round(position.y)})
                                </span>
                            )}
                        </div>

                        <div style={{ display: "flex", flexDirection: "column", gap: "3px" }}>
                            <label
                                htmlFor="editor-node-id"
                                style={{ fontSize: "11px", color: "#b5b3bd" }}
                            >
                                Node ID *
                            </label>
                            <div style={{ display: "flex", gap: "5px" }}>
                                <input
                                    id="editor-node-id"
                                    name="id"
                                    type="text"
                                    placeholder={
                                        nodeKind === "tensor"
                                            ? "e.g. x_in"
                                            : nodeKind === "constant"
                                              ? "e.g. weights_1"
                                              : "e.g. relu_1"
                                    }
                                    value={nodeId}
                                    onChange={(e) => {
                                        setNodeId(e.target.value);
                                        if (errors.nodeId) {
                                            setErrors((prev) => {
                                                const next = { ...prev };
                                                delete next.nodeId;
                                                return next;
                                            });
                                        }
                                    }}
                                    style={textInputStyle(Boolean(errors.nodeId))}
                                />
                                <button
                                    type="button"
                                    onClick={handleSuggestId}
                                    title="Generate a unique ID based on node kind"
                                    style={{ ...smallBtnStyle, flexShrink: 0 }}
                                >
                                    Auto
                                </button>
                            </div>
                            {errors.nodeId && (
                                <span style={{ color: "#ff7875", fontSize: "11px" }}>
                                    {errors.nodeId}
                                </span>
                            )}
                        </div>

                        <div style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
                            <span style={{ fontSize: "11px", color: "#b5b3bd" }}>Node Kind</span>
                            <div
                                role="group"
                                aria-label="Node Kind"
                                style={{
                                    display: "grid",
                                    gridTemplateColumns: "1fr 1fr 1fr",
                                    gap: "4px",
                                }}
                            >
                                {(
                                    [
                                        { id: "tensor", label: "Tensor" },
                                        { id: "operation", label: "Operation" },
                                        { id: "constant", label: "Constant" },
                                    ] as Array<{ id: EditorNodeKind; label: string }>
                                ).map((opt) => {
                                    const active = nodeKind === opt.id;
                                    return (
                                        <button
                                            key={opt.id}
                                            type="button"
                                            disabled={Boolean(nodeToEdit)}
                                            onClick={() => {
                                                setNodeKind(opt.id);
                                                setErrors({});
                                            }}
                                            style={{
                                                padding: "5px 4px",
                                                fontSize: "11px",
                                                fontWeight: active ? 700 : 500,
                                                background: active ? "#533b6e" : "#19181f",
                                                color: active ? "#ffffff" : "#c7c5d0",
                                                border: active
                                                    ? "1px solid #8b68b5"
                                                    : "1px solid #494554",
                                                borderRadius: "5px",
                                                cursor: nodeToEdit ? "not-allowed" : "pointer",
                                                opacity: nodeToEdit && !active ? 0.45 : 1,
                                            }}
                                        >
                                            {opt.label}
                                        </button>
                                    );
                                })}
                            </div>
                        </div>
                    </div>

                    {/* Card 2: Kind-Specific Configuration */}
                    <div style={sectionCardStyle}>
                        <strong style={{ fontSize: "12px", color: "#d3adf7" }}>
                            {nodeKind === "tensor"
                                ? "Tensor Specification"
                                : nodeKind === "operation"
                                  ? "Operation Schema & Inputs"
                                  : "Constant Tensor Values"}
                        </strong>

                        {nodeKind === "constant" && (
                            <ConstantNodeAdder
                                constantProtoName={constantProtoName}
                                constantDataType={constantDataType}
                                constantShape={constantShape}
                                protoData={protoData}
                                setConstantProtoName={(v) => {
                                    setConstantProtoName(v);
                                    if (errors.constantProtoName) {
                                        setErrors((prev) => {
                                            const n = { ...prev };
                                            delete n.constantProtoName;
                                            return n;
                                        });
                                    }
                                }}
                                setConstantDataType={(v) => {
                                    setConstantDataType(v);
                                    if (errors.constantDataType) {
                                        setErrors((prev) => {
                                            const n = { ...prev };
                                            delete n.constantDataType;
                                            return n;
                                        });
                                    }
                                }}
                                setConstantShape={(v) => {
                                    setConstantShape(v);
                                    if (errors.constantShape || errors.protoData) {
                                        setErrors((prev) => {
                                            const n = { ...prev };
                                            delete n.constantShape;
                                            delete n.protoData;
                                            return n;
                                        });
                                    }
                                }}
                                setProtoData={(v) => {
                                    setProtoData(v);
                                    if (errors.protoData) {
                                        setErrors((prev) => {
                                            const n = { ...prev };
                                            delete n.protoData;
                                            return n;
                                        });
                                    }
                                }}
                                errors={errors}
                            />
                        )}

                        {nodeKind === "operation" && (
                            <OperationNodeAdder
                                setOperationType={(v) => {
                                    setOperationType(v);
                                    if (errors.operationType) {
                                        setErrors((prev) => {
                                            const n = { ...prev };
                                            delete n.operationType;
                                            return n;
                                        });
                                    }
                                }}
                                setOperationInputs={(v) => {
                                    setOperationInputs(v);
                                    setErrors((prev) => {
                                        const next = { ...prev };
                                        Object.keys(next)
                                            .filter((k) => k.startsWith("input_"))
                                            .forEach((k) => delete next[k]);
                                        return next;
                                    });
                                }}
                                setOperationAttributes={(v) => {
                                    setOperationAttributes(v);
                                    setErrors((prev) => {
                                        const next = { ...prev };
                                        Object.keys(next)
                                            .filter((k) => k.startsWith("attr_"))
                                            .forEach((k) => delete next[k]);
                                        return next;
                                    });
                                }}
                                valueNodes={valueNodes}
                                graphNodes={graphNodes || valueNodes}
                                operationType={operationType}
                                operationInputs={operationInputs}
                                operationAttributes={operationAttributes}
                                errors={errors}
                            />
                        )}

                        {nodeKind === "tensor" && (
                            <TensorNodeAdder
                                setTensorDataType={(v) => {
                                    setTensorDataType(v);
                                    if (errors.tensorDataType) {
                                        setErrors((prev) => {
                                            const n = { ...prev };
                                            delete n.tensorDataType;
                                            return n;
                                        });
                                    }
                                }}
                                setTensorShapeValue={(v) => {
                                    setTensorShapeValue(v);
                                    if (errors.tensorShape) {
                                        setErrors((prev) => {
                                            const n = { ...prev };
                                            delete n.tensorShape;
                                            return n;
                                        });
                                    }
                                }}
                                tensorShapeValue={tensorShapeValue}
                                setTensorKind={(v) => {
                                    setTensorKind(v);
                                    if (errors.tensorKind) {
                                        setErrors((prev) => {
                                            const n = { ...prev };
                                            delete n.tensorKind;
                                            return n;
                                        });
                                    }
                                }}
                                tensorDataType={tensorDataType}
                                tensorKind={tensorKind}
                                errors={errors}
                            />
                        )}
                    </div>

                    {/* Primary Submit Action */}
                    <div style={{ display: "flex", gap: "6px" }}>
                        <button
                            type="button"
                            onClick={handleCreateClick}
                            style={{
                                flex: 1,
                                padding: "8px 10px",
                                fontSize: "12px",
                                fontWeight: 700,
                                background: "#6b4794",
                                color: "#ffffff",
                                border: "1px solid #8b68b5",
                                borderRadius: "6px",
                                cursor: "pointer",
                            }}
                        >
                            {nodeToEdit ? "✓ Save Changes" : "+ Create Node"}
                        </button>
                        {nodeToEdit && onCancelEdit && (
                            <button
                                type="button"
                                onClick={onCancelEdit}
                                style={{
                                    padding: "8px 10px",
                                    fontSize: "12px",
                                    background: "#232129",
                                    color: "#e5e5e7",
                                    border: "1px solid #5f5c66",
                                    borderRadius: "6px",
                                    cursor: "pointer",
                                }}
                            >
                                Cancel
                            </button>
                        )}
                    </div>

                    <div
                        style={{
                            fontSize: "11px",
                            color: "#9f9da8",
                            background: "rgba(255,255,255,0.03)",
                            border: "1px solid #3c3947",
                            borderRadius: "6px",
                            padding: "7px 9px",
                            lineHeight: 1.45,
                        }}
                    >
                        <strong>Workflow:</strong> Add <em>Input Tensors</em> &amp;{" "}
                        <em>Operations</em>, click <strong>Compile ONNX</strong> to infer shapes and
                        persist the graph, then click <strong>Run ORT</strong> to execute.
                        Right-click the canvas or any node for quick edit/delete.
                    </div>
                </>
            )}

            {activeTab === "nodes" && (
                <div style={sectionCardStyle}>
                    <div
                        style={{
                            display: "flex",
                            justifyContent: "space-between",
                            alignItems: "center",
                            fontSize: "11px",
                            color: "#b5b3bd",
                        }}
                    >
                        <span>
                            In: <strong style={{ color: "#95de64" }}>{inventoryCounts.inputs}</strong>
                            {" · "}Op:{" "}
                            <strong style={{ color: "#91caff" }}>{inventoryCounts.ops}</strong>
                            {" · "}Const:{" "}
                            <strong style={{ color: "#d6d3e6" }}>{inventoryCounts.consts}</strong>
                            {" · "}Out:{" "}
                            <strong style={{ color: "#ffa39e" }}>{inventoryCounts.outputs}</strong>
                        </span>
                    </div>

                    <input
                        id="editor-node-filter"
                        name="filterEditorNodes"
                        type="text"
                        placeholder="Filter by ID, op type, or kind..."
                        value={nodeFilter}
                        onChange={(e) => setNodeFilter(e.target.value)}
                        style={textInputStyle(false)}
                    />

                    {filteredGraphNodes.length === 0 ? (
                        <div
                            style={{
                                textAlign: "center",
                                padding: "16px 8px",
                                color: "#8f8d99",
                                fontSize: "11px",
                            }}
                        >
                            {normalizedGraphNodes.length === 0
                                ? "Graph is empty. Switch to '+ Add Node' to create your first input tensor."
                                : "No nodes match that filter."}
                        </div>
                    ) : (
                        <div
                            style={{
                                display: "flex",
                                flexDirection: "column",
                                gap: "6px",
                                maxHeight: "520px",
                                overflowY: "auto",
                                paddingRight: "2px",
                            }}
                        >
                            {filteredGraphNodes.map((item) => {
                                const badge = getNodeBadge(item.onnxData);
                                const subtitle = getNodeSubtitle(item.onnxData);
                                const isBeingEdited = nodeToEdit?.id === item.id;

                                return (
                                    <div
                                        key={item.id}
                                        style={{
                                            display: "flex",
                                            flexDirection: "column",
                                            gap: "5px",
                                            padding: "6px 8px",
                                            borderRadius: "6px",
                                            background: isBeingEdited ? "#2e2640" : "#19181f",
                                            border: isBeingEdited
                                                ? "1px solid #8b68b5"
                                                : "1px solid #3c3947",
                                        }}
                                    >
                                        <div
                                            style={{
                                                display: "flex",
                                                alignItems: "center",
                                                gap: "6px",
                                                minWidth: 0,
                                            }}
                                        >
                                            <span
                                                style={{
                                                    fontSize: "9px",
                                                    fontWeight: 700,
                                                    padding: "1px 5px",
                                                    borderRadius: "4px",
                                                    background: badge.bg,
                                                    border: `1px solid ${badge.border}`,
                                                    color: badge.color,
                                                    flexShrink: 0,
                                                }}
                                            >
                                                {badge.label}
                                            </span>
                                            <span
                                                title={item.id}
                                                style={{
                                                    fontWeight: 600,
                                                    fontSize: "12px",
                                                    color: "#ffffff",
                                                    overflow: "hidden",
                                                    textOverflow: "ellipsis",
                                                    whiteSpace: "nowrap",
                                                    flex: 1,
                                                }}
                                            >
                                                {item.id}
                                            </span>
                                        </div>

                                        <div
                                            style={{
                                                display: "flex",
                                                justifyContent: "space-between",
                                                alignItems: "center",
                                                gap: "6px",
                                            }}
                                        >
                                            <span
                                                style={{
                                                    fontSize: "11px",
                                                    color: "#9f9da8",
                                                    overflow: "hidden",
                                                    textOverflow: "ellipsis",
                                                    whiteSpace: "nowrap",
                                                }}
                                            >
                                                {subtitle}
                                            </span>

                                            <div style={{ display: "flex", gap: "4px", flexShrink: 0 }}>
                                                {onFocusNode && (
                                                    <button
                                                        type="button"
                                                        onClick={() => onFocusNode(item.id)}
                                                        title="Center & highlight node on canvas"
                                                        style={{
                                                            ...smallBtnStyle,
                                                            padding: "2px 6px",
                                                            fontSize: "10px",
                                                        }}
                                                    >
                                                        Focus
                                                    </button>
                                                )}
                                                {onEditNode && (
                                                    <button
                                                        type="button"
                                                        onClick={() => {
                                                            onEditNode(item.data);
                                                            setActiveTab("create");
                                                        }}
                                                        title="Edit node properties"
                                                        style={{
                                                            ...smallBtnStyle,
                                                            padding: "2px 6px",
                                                            fontSize: "10px",
                                                            background: "#352847",
                                                            borderColor: "#6d528f",
                                                            color: "#e6d4fb",
                                                        }}
                                                    >
                                                        Edit
                                                    </button>
                                                )}
                                                {onDeleteNode && (
                                                    <button
                                                        type="button"
                                                        onClick={() => onDeleteNode(item.id)}
                                                        title="Delete node"
                                                        style={{
                                                            ...smallBtnStyle,
                                                            padding: "2px 6px",
                                                            fontSize: "10px",
                                                            background: "#381c20",
                                                            borderColor: "#a8242b",
                                                            color: "#ffa39e",
                                                        }}
                                                    >
                                                        ×
                                                    </button>
                                                )}
                                            </div>
                                        </div>
                                    </div>
                                );
                            })}
                        </div>
                    )}
                </div>
            )}
        </div>
    );
}
