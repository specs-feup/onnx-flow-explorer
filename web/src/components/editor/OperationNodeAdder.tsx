/**
 * @file OperationNodeAdder.tsx
 * @description Compact sub-form for configuring an ONNX OperationNode (schema selector,
 * clean input bindings, and collapsible typed attributes) matching the Compiler sidebar.
 */

import { useEffect, useMemo, useState, type CSSProperties } from "react";
import Select from "react-select";
import {
    AttributeType,
    DataType,
    type AttributeDefinition,
    type AttributeValue,
    type IOInterface,
    type OpSchema,
} from "@/types/Onnx.ts";
import { fetchSchemas, getCachedSchemas } from "@/api/api.ts";
import TensorNodeAdder from "./TensorNodeAdder.tsx";

export const FALLBACK_OP_SCHEMA: OpSchema = {
    opType: "Relu",
    domain: "",
    sinceVersion: 14,
    inputs: [{ name: "X", typeConstraint: "T" }],
    outputs: [{ name: "Y", typeConstraint: "T" }],
    attributes: {},
};

export function getOperationTypeOptions(ops?: OpSchema[]): Array<{ value: OpSchema; label: string }> {
    const source = ops && ops.length > 0 ? ops : getCachedSchemas().ops;
    const list = source.length > 0 ? source : [FALLBACK_OP_SCHEMA];
    return list
        .map((op) => ({ value: op, label: op.opType }))
        .sort((a, b) => a.label.localeCompare(b.label));
}

export function getPattern(type: AttributeType): string | undefined {
    switch (type) {
        default:
        case AttributeType.UNDEFINED:
            return ".*";
        case AttributeType.FLOAT:
            return "^-?\\d+(\\.\\d+)?([eE][+\\-]?\\d+)?$";
        case AttributeType.INT:
            return "^-?\\d+$";
        case AttributeType.STRING:
            return "^[a-zA-Z0-9_\\-\\.\\/\\s]+$";
        case AttributeType.FLOATS:
            return "^-?\\d+(\\.\\d+)?([eE][+\\-]?\\d+)?(,-?\\d+(\\.\\d+)?([eE][+\\-]?\\d+)?)*$";
        case AttributeType.INTS:
            return "^-?\\d+(,-?\\d+)*$";
        case AttributeType.STRINGS:
            return "^[a-zA-Z0-9_\\-\\.\\/\\s]+(,[a-zA-Z0-9_\\-\\.\\/\\s]+)*$";
    }
}

const compactSelectStyles = (hasError: boolean) => ({
    control: (base: any, state: any) => ({
        ...base,
        minHeight: "30px",
        fontSize: "12px",
        backgroundColor: hasError ? "#321d23" : "#19181f",
        borderColor: hasError ? "#ff4d4f" : state.isFocused ? "#8b5cf6" : "#5f5c66",
        boxShadow: "none",
        "&:hover": { borderColor: hasError ? "#ff4d4f" : "#8b5cf6" },
    }),
    valueContainer: (base: any) => ({ ...base, padding: "0 6px" }),
    input: (base: any) => ({ ...base, color: "#ffffff", margin: 0, padding: 0 }),
    singleValue: (base: any) => ({ ...base, color: "#ffffff" }),
    placeholder: (base: any) => ({ ...base, color: "#8f8d99" }),
    indicatorsContainer: (base: any) => ({ ...base, height: "28px" }),
    menu: (base: any) => ({
        ...base,
        backgroundColor: "#1d1b24",
        border: "1px solid #5f5c66",
        fontSize: "12px",
        zIndex: 40,
    }),
    option: (base: any, state: any) => ({
        ...base,
        padding: "5px 8px",
        backgroundColor: state.isFocused ? "#3b2f52" : "transparent",
        color: "#ffffff",
    }),
    multiValue: (base: any) => ({ ...base, backgroundColor: "#372c4a", borderRadius: "4px" }),
    multiValueLabel: (base: any) => ({ ...base, color: "#ffffff", fontSize: "11px" }),
    multiValueRemove: (base: any) => ({
        ...base,
        color: "#d3adf7",
        ":hover": { backgroundColor: "#533b6e", color: "#fff" },
    }),
});

const textInputStyle = (hasError: boolean): CSSProperties => ({
    background: hasError ? "#321d23" : "#19181f",
    color: "#ffffff",
    border: hasError ? "1px solid #ff4d4f" : "1px solid #5f5c66",
    borderRadius: "5px",
    padding: "4px 6px",
    fontSize: "12px",
    width: "100%",
});

interface OperationNodeAdderProps {
    reactSelectStyles?: any;
    setOperationType: (value: OpSchema) => void;
    setOperationInputs: (value: string[]) => void;
    setOperationAttributes: (value: AttributeValue[]) => void;
    valueNodes: Array<unknown>;
    graphNodes?: Array<unknown>;
    operationType: OpSchema;
    operationInputs: string[];
    operationAttributes: AttributeValue[];
    errors?: Record<string, string>;
}

export default function OperationNodeAdder({
    setOperationType,
    setOperationInputs,
    setOperationAttributes,
    valueNodes,
    graphNodes,
    operationType,
    operationInputs,
    operationAttributes,
    errors = {},
}: OperationNodeAdderProps) {
    const [schemaOps, setSchemaOps] = useState<OpSchema[]>(() => getCachedSchemas().ops);
    useEffect(() => {
        if (schemaOps.length === 0) {
            fetchSchemas()
                .then((cat) => setSchemaOps(cat.ops))
                .catch((err) => console.error("Failed to load op schemas:", err));
        }
    }, [schemaOps.length]);

    const operationsTypes = useMemo(() => getOperationTypeOptions(schemaOps), [schemaOps]);

    const [enabledInputs, setEnabledInputs] = useState<boolean[]>(() =>
        operationType.inputs.map((inp, idx) => !inp.optional || Boolean(operationInputs[idx])),
    );
    const [disabledAttr, setDisabledAttr] = useState<boolean[]>(() =>
        operationType.attributes ? Object.values(operationType.attributes).map(() => false) : [],
    );

    useEffect(() => {
        setEnabledInputs(
            operationType.inputs.map((inp, idx) => !inp.optional || Boolean(operationInputs[idx])),
        );
        setDisabledAttr(
            operationType.attributes ? Object.values(operationType.attributes).map(() => false) : [],
        );
    }, [operationType]);

    const valueNodeOptions = useMemo(
        () =>
            valueNodes
                .map((node: any) => node?.data?.id)
                .filter(Boolean)
                .map((id: string) => ({ value: id, label: id })),
        [valueNodes],
    );

    const graphNodeOptions = useMemo(() => {
        const all = (graphNodes && graphNodes.length > 0 ? graphNodes : valueNodes) || [];
        return Array.from(
            new Map(
                all
                    .filter((node: any) => Boolean(node?.data?.id || node?.id))
                    .map((node: any) => {
                        const id = node?.data?.id || node?.id;
                        return [id, { value: id, label: id }];
                    }),
            ).values(),
        );
    }, [graphNodes, valueNodes]);

    const attrList = operationType.attributes ? Object.values(operationType.attributes) : [];
    const hasRequiredAttr = attrList.some((a) => a.required);

    return (
        <div style={{ display: "flex", flexDirection: "column", gap: "8px", fontSize: "12px" }}>
            <div style={{ display: "flex", flexDirection: "column", gap: "3px" }}>
                <label htmlFor="op_type_select">Operator Type *</label>
                <Select
                    inputId="op_type_select"
                    isSearchable
                    name="operation-type"
                    options={operationsTypes}
                    styles={compactSelectStyles(Boolean(errors.operationType))}
                    onChange={(op) => {
                        if (!op) return;
                        const newOp = op.value;
                        setOperationType(newOp);
                        setOperationInputs([]);
                        const newAttributes = newOp.attributes
                            ? Object.values(newOp.attributes).map((att) => {
                                  if (
                                      att.type === AttributeType.GRAPH ||
                                      att.type === AttributeType.GRAPHS
                                  ) {
                                      return [];
                                  }
                                  if (
                                      att.type === AttributeType.TENSOR ||
                                      att.type === AttributeType.SPARSE_TENSOR ||
                                      att.type === AttributeType.TENSORS ||
                                      att.type === AttributeType.SPARSE_TENSORS
                                  ) {
                                      return { dataType: DataType.UNDEFINED, dims: [] };
                                  }
                                  return att.defaultValue !== undefined ? att.defaultValue : "";
                              })
                            : [];
                        setOperationAttributes(newAttributes);
                    }}
                    value={operationsTypes.find((op) => op.value.opType === operationType.opType) || null}
                />
                {errors.operationType && (
                    <span style={{ color: "#ff7875", fontSize: "11px" }}>{errors.operationType}</span>
                )}
            </div>

            {/* Compact Inputs Section */}
            <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
                <div style={{ fontWeight: 700, color: "#87e8de", fontSize: "11px" }}>
                    Inputs ({operationType.inputs.length})
                </div>
                {operationType.inputs.map((input: IOInterface, index: number) => {
                    const isOptional = Boolean(input.optional);
                    const isEnabled = enabledInputs[index] ?? !isOptional;
                    const inputErrorKey = `input_${input.name || index}`;
                    const hasInputError = Boolean(errors[inputErrorKey]);

                    return (
                        <div
                            key={input.name || index}
                            style={{
                                display: "flex",
                                flexDirection: "column",
                                gap: "4px",
                                background: "#1b1a22",
                                border: hasInputError ? "1px solid #ff4d4f" : "1px solid #3c3948",
                                borderRadius: "6px",
                                padding: "6px 8px",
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
                                <label
                                    htmlFor={`op_input_${index}`}
                                    style={{ fontWeight: 600, fontSize: "11px" }}
                                >
                                    {input.name}
                                    {!isOptional && <span style={{ color: "#ff7875" }}> *</span>}
                                    {input.variadic && (
                                        <span style={{ color: "#87e8de", marginLeft: "4px" }}>
                                            [multi]
                                        </span>
                                    )}
                                </label>
                                {isOptional ? (
                                    <label
                                        style={{
                                            display: "inline-flex",
                                            alignItems: "center",
                                            gap: "4px",
                                            fontSize: "10px",
                                            color: "#9f9da7",
                                        }}
                                    >
                                        <input
                                            name={`op_input_opt_${index}`}
                                            type="checkbox"
                                            checked={isEnabled}
                                            onChange={(e) => {
                                                const checked = e.target.checked;
                                                if (!checked) {
                                                    const next = [...operationInputs];
                                                    next[index] = "";
                                                    setOperationInputs(next);
                                                }
                                                setEnabledInputs((prev) => {
                                                    const next = [...prev];
                                                    next[index] = checked;
                                                    return next;
                                                });
                                            }}
                                        />
                                        optional
                                    </label>
                                ) : (
                                    <span style={{ fontSize: "10px", color: "#8f8d99" }}>
                                        {input.typeConstraint}
                                    </span>
                                )}
                            </div>

                            {input.variadic ? (
                                <Select
                                    inputId={`op_input_${index}`}
                                    isDisabled={!isEnabled}
                                    isSearchable
                                    isClearable
                                    isMulti
                                    placeholder="Select value nodes..."
                                    options={valueNodeOptions}
                                    onChange={(selected) => {
                                        const next = [...operationInputs];
                                        next[index] = selected
                                            ? selected.map((s) => s.value).join(",")
                                            : "";
                                        setOperationInputs(next);
                                    }}
                                    value={
                                        operationInputs[index]
                                            ? operationInputs[index]
                                                  .split(",")
                                                  .filter(Boolean)
                                                  .map((id) => ({ value: id, label: id }))
                                            : []
                                    }
                                    styles={compactSelectStyles(hasInputError)}
                                    name={`input-${input.name}`}
                                />
                            ) : (
                                <Select
                                    inputId={`op_input_${index}`}
                                    isDisabled={!isEnabled}
                                    isSearchable
                                    isClearable
                                    placeholder={
                                        valueNodeOptions.length === 0
                                            ? "Create a Tensor/Constant first..."
                                            : "Select input tensor..."
                                    }
                                    options={valueNodeOptions}
                                    onChange={(selected) => {
                                        const next = [...operationInputs];
                                        next[index] = selected ? selected.value : "";
                                        setOperationInputs(next);
                                    }}
                                    value={
                                        operationInputs[index]
                                            ? {
                                                  value: operationInputs[index],
                                                  label: operationInputs[index],
                                              }
                                            : null
                                    }
                                    styles={compactSelectStyles(hasInputError)}
                                    name={`input-${input.name}`}
                                />
                            )}

                            {errors[inputErrorKey] && (
                                <span style={{ color: "#ff7875", fontSize: "11px" }}>
                                    {errors[inputErrorKey]}
                                </span>
                            )}
                        </div>
                    );
                })}
            </div>

            {/* Collapsible Attributes Section */}
            {attrList.length > 0 && (
                <details open={hasRequiredAttr}>
                    <summary
                        style={{
                            cursor: "pointer",
                            fontWeight: 700,
                            fontSize: "11px",
                            color: hasRequiredAttr ? "#ffd666" : "#b5b3bd",
                        }}
                    >
                        Attributes ({attrList.length})
                    </summary>
                    <div
                        style={{
                            display: "flex",
                            flexDirection: "column",
                            gap: "6px",
                            marginTop: "6px",
                        }}
                    >
                        {attrList.map((att: AttributeDefinition, index: number) => {
                            const isAttrDisabled = att.required ? false : disabledAttr[index];
                            const currentVal = operationAttributes[index];
                            const attrErrorKey = `attr_${att.name}`;
                            const hasAttrError = Boolean(errors[attrErrorKey]);

                            const isGraphAttr =
                                att.type === AttributeType.GRAPH ||
                                att.type === AttributeType.GRAPHS;
                            const isTensorAttr =
                                att.type === AttributeType.TENSOR ||
                                att.type === AttributeType.SPARSE_TENSOR ||
                                att.type === AttributeType.TENSORS ||
                                att.type === AttributeType.SPARSE_TENSORS;

                            return (
                                <div
                                    key={att.name}
                                    title={att.description}
                                    style={{
                                        display: "flex",
                                        flexDirection: "column",
                                        gap: "4px",
                                        background: "#1b1a22",
                                        padding: "6px 8px",
                                        borderRadius: "6px",
                                        border: hasAttrError
                                            ? "1px solid #ff4d4f"
                                            : "1px solid #3c3948",
                                    }}
                                >
                                    <div
                                        style={{
                                            display: "flex",
                                            justifyContent: "space-between",
                                            alignItems: "center",
                                        }}
                                    >
                                        <label
                                            htmlFor={`op_attr_${att.name}`}
                                            style={{ fontWeight: 600, fontSize: "11px" }}
                                        >
                                            {att.name}
                                            {att.required && (
                                                <span style={{ color: "#ff7875" }}> *</span>
                                            )}{" "}
                                            <span style={{ color: "#8f8d99", fontWeight: 400 }}>
                                                ({AttributeType[att.type] ?? att.type})
                                            </span>
                                        </label>
                                        {!att.required && (
                                            <input
                                                name={`op_attr_en_${att.name}`}
                                                aria-label={`Enable attribute ${att.name}`}
                                                type="checkbox"
                                                checked={!disabledAttr[index]}
                                                onChange={(e) => {
                                                    const nextAttrs = [...operationAttributes];
                                                    const nextDisabled = [...disabledAttr];
                                                    nextDisabled[index] = !e.target.checked;
                                                    if (!e.target.checked) {
                                                        nextAttrs[index] = "";
                                                    } else if (isGraphAttr) {
                                                        nextAttrs[index] = [];
                                                    } else if (isTensorAttr) {
                                                        nextAttrs[index] = {
                                                            dataType: DataType.UNDEFINED,
                                                            dims: [],
                                                        };
                                                    } else {
                                                        nextAttrs[index] =
                                                            att.defaultValue !== undefined
                                                                ? att.defaultValue
                                                                : "";
                                                    }
                                                    setOperationAttributes(nextAttrs);
                                                    setDisabledAttr(nextDisabled);
                                                }}
                                            />
                                        )}
                                    </div>

                                    {isGraphAttr ? (
                                        <Select
                                            inputId={`op_attr_${att.name}`}
                                            isMulti
                                            isSearchable
                                            isClearable
                                            isDisabled={isAttrDisabled}
                                            name={`attr-${att.name}`}
                                            options={graphNodeOptions}
                                            styles={compactSelectStyles(hasAttrError)}
                                            placeholder="Select subgraph nodes..."
                                            value={
                                                Array.isArray(currentVal)
                                                    ? (currentVal as any[]).map((val: any) => {
                                                          const id =
                                                              typeof val === "string"
                                                                  ? val
                                                                  : val?.value ||
                                                                    val?.id ||
                                                                    val?.data?.id ||
                                                                    String(val);
                                                          return { value: id, label: id };
                                                      })
                                                    : typeof currentVal === "string" &&
                                                        currentVal !== ""
                                                      ? currentVal
                                                            .split(",")
                                                            .filter(Boolean)
                                                            .map((id) => ({
                                                                value: id.trim(),
                                                                label: id.trim(),
                                                            }))
                                                      : []
                                            }
                                            onChange={(selected) => {
                                                const next = [...operationAttributes];
                                                next[index] = selected
                                                    ? (selected as any[]).map((opt) => opt.value)
                                                    : [];
                                                setOperationAttributes(next);
                                            }}
                                        />
                                    ) : isTensorAttr ? (
                                        <TensorNodeAdder
                                            idPrefix={`attr_${att.name}`}
                                            setTensorDataType={(newDataType) => {
                                                const next = [...operationAttributes];
                                                const prev: Record<string, any> =
                                                    typeof next[index] === "object" &&
                                                    next[index] !== null
                                                        ? (next[index] as Record<string, any>)
                                                        : {};
                                                next[index] = {
                                                    ...prev,
                                                    dataType: newDataType,
                                                    literalType: newDataType,
                                                    dims: prev.dims ?? prev.shape ?? [],
                                                    shape: prev.shape ?? prev.dims ?? [],
                                                };
                                                setOperationAttributes(next);
                                            }}
                                            setTensorShapeValue={(newShape) => {
                                                const next = [...operationAttributes];
                                                const prev: Record<string, any> =
                                                    typeof next[index] === "object" &&
                                                    next[index] !== null
                                                        ? (next[index] as Record<string, any>)
                                                        : {};
                                                next[index] = {
                                                    ...prev,
                                                    dims: newShape,
                                                    shape: newShape,
                                                    dataType:
                                                        prev.dataType ??
                                                        prev.literalType ??
                                                        DataType.UNDEFINED,
                                                    literalType:
                                                        prev.literalType ??
                                                        prev.dataType ??
                                                        DataType.UNDEFINED,
                                                };
                                                setOperationAttributes(next);
                                            }}
                                            tensorDataType={
                                                typeof currentVal === "object" && currentVal !== null
                                                    ? ((currentVal as any).dataType ??
                                                      (currentVal as any).literalType ??
                                                      DataType.UNDEFINED)
                                                    : DataType.UNDEFINED
                                            }
                                            tensorShapeValue={
                                                typeof currentVal === "object" && currentVal !== null
                                                    ? ((currentVal as any).dims ??
                                                      (currentVal as any).shape ??
                                                      [])
                                                    : []
                                            }
                                            showTensorKind={false}
                                            disabled={isAttrDisabled}
                                            errors={{
                                                tensorDataType: errors[`${attrErrorKey}_dataType`],
                                                tensorShape: errors[`${attrErrorKey}_shape`],
                                            }}
                                        />
                                    ) : (
                                        <input
                                            id={`op_attr_${att.name}`}
                                            type="text"
                                            pattern={getPattern(att.type)}
                                            disabled={isAttrDisabled}
                                            name={att.name}
                                            value={
                                                typeof currentVal === "string" ||
                                                typeof currentVal === "number"
                                                    ? currentVal
                                                    : Array.isArray(currentVal)
                                                      ? currentVal.join(",")
                                                      : ""
                                            }
                                            style={textInputStyle(hasAttrError)}
                                            onChange={(e) => {
                                                const next = [...operationAttributes];
                                                next[index] = e.target.value;
                                                setOperationAttributes(next);
                                            }}
                                        />
                                    )}
                                    {errors[attrErrorKey] && (
                                        <span style={{ color: "#ff7875", fontSize: "11px" }}>
                                            {errors[attrErrorKey]}
                                        </span>
                                    )}
                                </div>
                            );
                        })}
                    </div>
                </details>
            )}
        </div>
    );
}
