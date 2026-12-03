/**
 * @file DimensionBuilder.tsx
 * @description Compact tensor shape builder matching the Compiler sidebar visual language.
 */

import React from "react";
import type { KnownShape, Shape } from "@/types/Onnx.ts";

interface DimensionBuilderProps {
    value: Shape | KnownShape;
    onChange: ((shape: KnownShape) => void) | ((shape: Shape) => void);
    hasError?: boolean;
    errorIndices?: number[];
    idPrefix?: string;
}

export const DimensionBuilder: React.FC<DimensionBuilderProps> = ({
    value = [],
    onChange,
    hasError = false,
    errorIndices = [],
    idPrefix = "dim",
}) => {
    const shapeList = value || [];
    const emitShape = onChange as (shape: Shape) => void;

    const addDimension = () => {
        emitShape([...shapeList, 1]);
    };

    const removeDimension = (indexToRemove: number) => {
        emitShape(shapeList.filter((_, idx) => idx !== indexToRemove));
    };

    const updateDimension = (index: number, rawValue: string) => {
        const nextShape: Shape = [...shapeList];
        const trimmed = rawValue.trim();

        if (trimmed === "" || trimmed === "?" || trimmed === "undefined") {
            nextShape[index] = undefined;
        } else if (/^-?\d+$/.test(trimmed)) {
            nextShape[index] = Number(trimmed);
        } else {
            nextShape[index] = trimmed;
        }

        emitShape(nextShape);
    };

    return (
        <div style={{ display: "flex", flexDirection: "column", gap: "5px" }}>
            <div style={{ display: "flex", flexWrap: "wrap", gap: "4px", alignItems: "center" }}>
                {shapeList.map((dim, idx) => {
                    const isDimError = hasError || errorIndices.includes(idx);
                    return (
                        <div
                            key={idx}
                            style={{
                                display: "inline-flex",
                                alignItems: "center",
                                background: isDimError ? "#321d23" : "#19181f",
                                border: isDimError ? "1px solid #ff4d4f" : "1px solid #5f5c66",
                                borderRadius: "5px",
                                padding: "2px 5px",
                                gap: "3px",
                            }}
                        >
                            <span style={{ fontSize: "10px", color: isDimError ? "#ff7875" : "#8f8d99" }}>
                                D{idx}:
                            </span>
                            <input
                                id={`${idPrefix}_${idx}`}
                                name={`${idPrefix}_${idx}`}
                                aria-label={`Dimension ${idx}`}
                                type="text"
                                value={dim === undefined ? "" : String(dim)}
                                placeholder="?"
                                onChange={(e) => updateDimension(idx, e.target.value)}
                                style={{
                                    width: "42px",
                                    background: "transparent",
                                    border: "none",
                                    color: "#ffffff",
                                    fontSize: "12px",
                                    outline: "none",
                                }}
                            />
                            <button
                                type="button"
                                onClick={() => removeDimension(idx)}
                                title={`Remove dimension ${idx}`}
                                style={{
                                    background: "transparent",
                                    border: "none",
                                    color: "#ff7875",
                                    cursor: "pointer",
                                    padding: "0 2px",
                                    fontSize: "12px",
                                }}
                            >
                                ×
                            </button>
                        </div>
                    );
                })}
                <button
                    type="button"
                    onClick={addDimension}
                    style={{
                        padding: "3px 8px",
                        borderRadius: "5px",
                        background: "#2e2b36",
                        color: "#e5e5e7",
                        border: "1px solid #5f5c66",
                        cursor: "pointer",
                        fontSize: "11px",
                    }}
                >
                    + Dim (Rank {shapeList.length})
                </button>
            </div>
        </div>
    );
};
