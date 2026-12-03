/**
 * @file ConstantNodeAdder.tsx
 * @description Compact sub-form for configuring an ONNX ConstantNode matching the Compiler sidebar.
 */

import type { CSSProperties } from "react";
import { dataTypeOptions, type DataType, type KnownShape } from "@/types/Onnx.ts";
import { DimensionBuilder } from "./DimensionBuilder.tsx";

const inputStyle = (hasError: boolean): CSSProperties => ({
    background: hasError ? "#321d23" : "#19181f",
    color: "#ffffff",
    border: hasError ? "1px solid #ff4d4f" : "1px solid #5f5c66",
    borderRadius: "5px",
    padding: "4px 6px",
    fontSize: "12px",
    width: "100%",
});

interface ConstantNodeAdderProps {
    reactSelectStyles?: any;
    constantProtoName: string;
    constantDataType: DataType;
    constantShape: KnownShape;
    protoData: (number | bigint | string)[];
    setConstantProtoName: (value: string) => void;
    setConstantDataType: (value: DataType) => void;
    setConstantShape: (value: KnownShape) => void;
    setProtoData: (value: (number | bigint | string)[]) => void;
    errors?: Record<string, string>;
}

export default function ConstantNodeAdder({
    constantProtoName,
    constantDataType,
    constantShape,
    protoData,
    setConstantProtoName,
    setConstantDataType,
    setConstantShape,
    setProtoData,
    errors = {},
}: ConstantNodeAdderProps) {
    const expectedValuesCount =
        constantShape.length === 0
            ? 1
            : constantShape.reduce((acc, v) => acc * (Number(v) || 1), 1);

    return (
        <div style={{ display: "flex", flexDirection: "column", gap: "8px", fontSize: "12px" }}>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px" }}>
                <label style={{ display: "flex", flexDirection: "column", gap: "3px" }}>
                    <span>Proto Name *</span>
                    <input
                        id="const_proto_name"
                        name="tensorName"
                        type="text"
                        placeholder="e.g. W1"
                        onChange={(e) => setConstantProtoName(e.target.value)}
                        value={constantProtoName}
                        style={inputStyle(Boolean(errors.constantProtoName))}
                    />
                </label>

                <label style={{ display: "flex", flexDirection: "column", gap: "3px" }}>
                    <span>Data Type *</span>
                    <select
                        id="const_dtype"
                        name="constantDataType"
                        style={inputStyle(Boolean(errors.constantDataType))}
                        value={constantDataType}
                        onChange={(e) => setConstantDataType(Number(e.target.value) as DataType)}
                    >
                        {dataTypeOptions.map((opt) => (
                            <option key={opt.value} value={opt.value}>
                                {opt.label}
                            </option>
                        ))}
                    </select>
                </label>
            </div>

            {errors.constantProtoName && (
                <span style={{ color: "#ff7875", fontSize: "11px" }}>{errors.constantProtoName}</span>
            )}
            {errors.constantDataType && (
                <span style={{ color: "#ff7875", fontSize: "11px" }}>{errors.constantDataType}</span>
            )}

            <div style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
                <span>Shape</span>
                <DimensionBuilder
                    value={constantShape}
                    onChange={setConstantShape}
                    hasError={Boolean(errors.constantShape)}
                    idPrefix="const_dim"
                />
                {errors.constantShape && (
                    <span style={{ color: "#ff7875", fontSize: "11px" }}>{errors.constantShape}</span>
                )}
            </div>

            <label style={{ display: "flex", flexDirection: "column", gap: "3px" }}>
                <span style={{ display: "flex", justifyContent: "space-between" }}>
                    <span>Values * (comma-separated)</span>
                    <span
                        style={{
                            fontSize: "11px",
                            color: protoData.length === expectedValuesCount ? "#86efac" : "#ffd666",
                        }}
                    >
                        {protoData.length} / {expectedValuesCount}
                    </span>
                </span>
                <textarea
                    id="const_proto_data"
                    name="data"
                    rows={3}
                    placeholder="e.g. 0.5, -0.25, 1.0, 0.0"
                    style={{
                        ...inputStyle(Boolean(errors.protoData)),
                        fontFamily: "monospace",
                        fontSize: "11px",
                    }}
                    onChange={(e) =>
                        setProtoData(
                            e.target.value
                                .split(",")
                                .map((s) => s.trim())
                                .filter(Boolean),
                        )
                    }
                    value={protoData.join(", ")}
                />
            </label>
            {errors.protoData && (
                <span style={{ color: "#ff7875", fontSize: "11px" }}>{errors.protoData}</span>
            )}
        </div>
    );
}
