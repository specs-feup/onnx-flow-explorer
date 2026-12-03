/**
 * @file TensorNodeAdder.tsx
 * @description Compact sub-form for configuring an ONNX TensorNode matching the Compiler sidebar.
 */

import type { CSSProperties } from "react";
import { DimensionBuilder } from "./DimensionBuilder.tsx";
import { DataType, dataTypeOptions, type Shape, type TensorKind } from "@/types/Onnx.ts";

const TENSOR_KIND_OPTIONS: Array<{ value: TensorKind; label: string }> = [
    { value: "input", label: "Input" },
    { value: "output", label: "Output" },
    { value: "intermediate", label: "Intermediate" },
    { value: "index", label: "Index" },
    { value: "index_aux", label: "Index Aux" },
];

const inputStyle = (hasError: boolean): CSSProperties => ({
    background: hasError ? "#321d23" : "#19181f",
    color: "#ffffff",
    border: hasError ? "1px solid #ff4d4f" : "1px solid #5f5c66",
    borderRadius: "5px",
    padding: "4px 6px",
    fontSize: "12px",
    width: "100%",
});

interface TensorNodeAdderProps {
    reactSelectStyles?: any;
    setTensorDataType: (value: DataType) => void;
    setTensorShapeValue: (value: Shape) => void;
    tensorShapeValue: Shape;
    setTensorKind?: (value: TensorKind) => void;
    tensorDataType: DataType;
    tensorKind?: TensorKind;
    showTensorKind?: boolean;
    disabled?: boolean;
    errors?: Record<string, string>;
    idPrefix?: string;
}

export default function TensorNodeAdder({
    setTensorDataType,
    setTensorShapeValue,
    tensorShapeValue,
    setTensorKind,
    tensorDataType,
    tensorKind,
    showTensorKind = true,
    disabled = false,
    errors = {},
    idPrefix = "tensor",
}: TensorNodeAdderProps) {
    return (
        <div
            style={{
                display: "flex",
                flexDirection: "column",
                gap: "8px",
                fontSize: "12px",
                opacity: disabled ? 0.55 : 1,
                pointerEvents: disabled ? "none" : "auto",
            }}
        >
            <div
                style={{
                    display: "grid",
                    gridTemplateColumns: showTensorKind && setTensorKind ? "1fr 1fr" : "1fr",
                    gap: "6px",
                }}
            >
                {showTensorKind && setTensorKind && (
                    <label style={{ display: "flex", flexDirection: "column", gap: "3px" }}>
                        <span>Role *</span>
                        <select
                            id={`${idPrefix}_kind`}
                            name={`${idPrefix}_kind`}
                            disabled={disabled}
                            style={inputStyle(Boolean(errors.tensorKind))}
                            value={tensorKind ?? "input"}
                            onChange={(e) => setTensorKind(e.target.value as TensorKind)}
                        >
                            {TENSOR_KIND_OPTIONS.map((opt) => (
                                <option key={opt.value} value={opt.value}>
                                    {opt.label}
                                </option>
                            ))}
                        </select>
                    </label>
                )}

                <label style={{ display: "flex", flexDirection: "column", gap: "3px" }}>
                    <span>Data Type *</span>
                    <select
                        id={`${idPrefix}_dtype`}
                        name={`${idPrefix}_dtype`}
                        disabled={disabled}
                        style={inputStyle(Boolean(errors.tensorDataType))}
                        value={tensorDataType}
                        onChange={(e) => setTensorDataType(Number(e.target.value) as DataType)}
                    >
                        {dataTypeOptions.map((opt) => (
                            <option key={opt.value} value={opt.value}>
                                {opt.label}
                            </option>
                        ))}
                    </select>
                </label>
            </div>

            {errors.tensorKind && (
                <span style={{ color: "#ff7875", fontSize: "11px" }}>{errors.tensorKind}</span>
            )}
            {errors.tensorDataType && (
                <span style={{ color: "#ff7875", fontSize: "11px" }}>{errors.tensorDataType}</span>
            )}

            <div style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
                <span>Shape</span>
                <DimensionBuilder
                    value={tensorShapeValue || []}
                    onChange={setTensorShapeValue}
                    hasError={Boolean(errors.tensorShape)}
                    idPrefix={`${idPrefix}_dim`}
                />
                {errors.tensorShape && (
                    <span style={{ color: "#ff7875", fontSize: "11px" }}>{errors.tensorShape}</span>
                )}
            </div>
        </div>
    );
}
