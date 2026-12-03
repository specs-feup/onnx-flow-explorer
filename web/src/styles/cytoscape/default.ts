/**
 * @file default.ts
 * @description Default Cytoscape.js visual theme aligned with `OnnxDotFormatter` SVG output
 * used across `@specs-feup/onnx-flow` and `onnx-flow-atlas`.
 *
 * Palette & Shapes (matching OnnxDotFormatter):
 *  - Input Tensor:        ellipse, #DCFCE7 / #15803D / #14532D
 *  - Output Tensor:       ellipse, #FEE2E2 / #B91C1C / #7F1D1D
 *  - Index Tensor:        ellipse, #FAE8FF / #A21CAF / #701A75
 *  - Intermediate Tensor: compact ellipse, #F8FAFC / #94A3B8 / #475569
 *  - RegionArgumentNode:  ellipse, #CCFBF1 / #0F766E / #134E4A
 *  - ConstantNode:        cut-rectangle (DOT note), #F1F5F9 / #64748B / #334155
 *  - Compute Op:          round-rectangle, #DBEAFE / #1D4ED8 / #1E3A8A
 *  - Data Movement Op:    round-rectangle, #EDE9FE / #6D28D9 / #4C1D95
 *  - Control Flow Op:     round-rectangle, #FEF3C7 / #B45309 / #78350F
 *  - Expanded Region:     dashed round-rectangle cluster, #FFFBEB / #D97706 / #92400E
 */

import { formatDataType } from "@/types/Onnx.ts";

const DATA_MOVEMENT_OPS = new Set([
    "Gather",
    "GatherElements",
    "GatherND",
    "Scatter",
    "ScatterElements",
    "ScatterND",
    "Slice",
    "Concat",
    "Pad",
    "Reshape",
    "Transpose",
    "Unsqueeze",
    "Squeeze",
    "Expand",
    "Tile",
    "Split",
]);

const CONTROL_FLOW_OPS = new Set(["Loop", "If", "Scan"]);

function formatShapeInline(shape: unknown): string {
    if (!Array.isArray(shape)) return "";
    if (shape.length === 0) return "0D";
    const parts = shape.map((d) =>
        d === undefined || d === null || (typeof d === "number" && d < 0) ? "?" : String(d),
    );
    return `[${parts.join("×")}]`;
}

function formatEdgeShape(shape: unknown): string {
    if (!Array.isArray(shape)) return "";
    if (shape.length === 0) return "";
    const parts = shape.map((d) =>
        d === undefined || d === null || (typeof d === "number" && d < 0) ? "?" : String(d),
    );
    return `{${parts.join(",")}}`;
}

function extractInlineConstantPreview(proto: any): string | null {
    if (!proto || typeof proto !== "object") return null;
    const candidates = [
        proto.floatData,
        proto.doubleData,
        proto.int32Data,
        proto.int64Data,
        proto.uint64Data,
    ];
    for (const arr of candidates) {
        if (Array.isArray(arr) && arr.length > 0 && arr.length <= 4) {
            const formatted = arr.map((v: any) => {
                const n = Number(v);
                if (Number.isNaN(n)) return String(v);
                return Number.isInteger(n) ? String(n) : String(Number(n.toFixed(2)));
            });
            return `[${formatted.join(", ")}]`;
        }
    }
    return null;
}

export function getNodeLabel(ele: any): string {
    const onnx = ele.data("onnxData");
    if (!onnx) return String(ele.id() ?? "");

    if (onnx.kind === "OperationNode") {
        const meta = onnx.loopSemanticMeta ?? onnx.metadata?.loopSemantics;
        if (onnx.opType === "Loop") {
            const granTag = meta?.granularity
                ? meta.granularity === "tile"
                    ? "tile"
                    : meta.granularity === "vector"
                      ? `vec${meta.vectorWidth ? ` V=${meta.vectorWidth}` : ""}`
                      : "scalar"
                : null;
            if (ele.isParent?.()) {
                return granTag ? `Loop (${onnx.id}) [${granTag}]` : `Loop (${onnx.id})`;
            }
            return granTag ? `Loop\n[${granTag}]` : "Loop";
        }
        if (onnx.opType === "If" && ele.isParent?.()) {
            return `If (${onnx.id})`;
        }
        const layout = onnx.metadata?.dataLayout;
        if (typeof layout === "string" && layout.length > 0) {
            return `${onnx.opType}\n[${layout}]`;
        }
        if (onnx.metadata?.tiledMatrixKernel === true) {
            return `${onnx.opType}\n[tile]`;
        }
        return String(onnx.opType ?? ele.id());
    }

    if (onnx.kind === "TensorNode") {
        const shapeStr = formatShapeInline(onnx.shape);
        if (onnx.tensorType === "intermediate") {
            return shapeStr || "•";
        }
        const shortId = String(onnx.id ?? onnx.tensorType ?? "tensor");
        const displayId = shortId.length > 18 ? `${shortId.slice(0, 16)}…` : shortId;
        return shapeStr ? `${displayId}\n${shapeStr}` : displayId;
    }

    if (onnx.kind === "ConstantNode") {
        const preview = extractInlineConstantPreview(onnx.proto);
        if (preview) return preview;
        const shapeStr = formatShapeInline(onnx.proto?.dims);
        if (shapeStr && shapeStr !== "0D") return `const ${shapeStr}`;
        return `const ${formatDataType(onnx.proto?.dataType)}`;
    }

    if (onnx.kind === "RegionArgumentNode") {
        const name = String(onnx.originalName || `arg#${onnx.index ?? 0}`);
        const shortName = name.length > 18 ? `${name.slice(0, 16)}…` : name;
        const shapeStr = formatShapeInline(onnx.shape);
        return shapeStr && shapeStr !== "0D" ? `${shortName}\n${shapeStr}` : shortName;
    }

    return String(ele.id() ?? "");
}

function getNodeFillColor(ele: any): string {
    const onnx = ele.data("onnxData");
    if (!onnx) return "#F3F4F6";

    if (onnx.kind === "OperationNode") {
        if (CONTROL_FLOW_OPS.has(onnx.opType)) return "#FEF3C7";
        if (DATA_MOVEMENT_OPS.has(onnx.opType)) return "#EDE9FE";
        return "#DBEAFE";
    }

    if (onnx.kind === "TensorNode") {
        if (onnx.tensorType === "input") return "#DCFCE7";
        if (onnx.tensorType === "output") return "#FEE2E2";
        if (onnx.tensorType === "index" || onnx.tensorType === "index_aux") return "#FAE8FF";
        return "#F8FAFC";
    }

    if (onnx.kind === "ConstantNode") return "#F1F5F9";
    if (onnx.kind === "RegionArgumentNode") return "#CCFBF1";

    return "#F3F4F6";
}

function getNodeBorderColor(ele: any): string {
    const onnx = ele.data("onnxData");
    if (!onnx) return "#6B7280";

    if (onnx.kind === "OperationNode") {
        if (CONTROL_FLOW_OPS.has(onnx.opType)) {
            const meta = onnx.loopSemanticMeta ?? onnx.metadata?.loopSemantics;
            if (meta?.granularity === "tile") return "#7C3AED";
            if (meta?.granularity === "vector") return "#0F766E";
            return "#B45309";
        }
        if (onnx.metadata?.dataLayout === "NHWC") return "#15803D";
        if (DATA_MOVEMENT_OPS.has(onnx.opType)) return "#6D28D9";
        return "#1D4ED8";
    }

    if (onnx.kind === "TensorNode") {
        if (onnx.tensorType === "input") return "#15803D";
        if (onnx.tensorType === "output") return "#B91C1C";
        if (onnx.tensorType === "index" || onnx.tensorType === "index_aux") return "#A21CAF";
        return "#94A3B8";
    }

    if (onnx.kind === "ConstantNode") return "#64748B";
    if (onnx.kind === "RegionArgumentNode") return "#0F766E";

    return "#6B7280";
}

function getNodeTextColor(ele: any): string {
    const onnx = ele.data("onnxData");
    if (!onnx) return "#1F2937";

    if (onnx.kind === "OperationNode") {
        if (CONTROL_FLOW_OPS.has(onnx.opType)) return "#78350F";
        if (DATA_MOVEMENT_OPS.has(onnx.opType)) return "#4C1D95";
        return "#1E3A8A";
    }

    if (onnx.kind === "TensorNode") {
        if (onnx.tensorType === "input") return "#14532D";
        if (onnx.tensorType === "output") return "#7F1D1D";
        if (onnx.tensorType === "index" || onnx.tensorType === "index_aux") return "#701A75";
        return "#475569";
    }

    if (onnx.kind === "ConstantNode") return "#334155";
    if (onnx.kind === "RegionArgumentNode") return "#134E4A";

    return "#1F2937";
}

function getNodeShape(ele: any): string {
    const kind = ele.data("onnxData")?.kind;
    if (kind === "OperationNode") return "round-rectangle";
    if (kind === "TensorNode" || kind === "RegionArgumentNode") return "ellipse";
    if (kind === "ConstantNode") return "cut-rectangle";
    return "round-rectangle";
}

function getNodeFontSize(ele: any): string {
    const onnx = ele.data("onnxData");
    if (onnx?.kind === "TensorNode" && onnx.tensorType === "intermediate") return "9px";
    if (onnx?.kind === "ConstantNode") return "9px";
    return "11px";
}

function getNodeWidth(ele: any): number {
    const onnx = ele.data("onnxData");
    const lines = getNodeLabel(ele).split("\n");
    const maxChars = Math.max(...lines.map((l) => l.length), 3);
    if (onnx?.kind === "TensorNode" && onnx.tensorType === "intermediate") {
        return Math.max(46, Math.min(130, maxChars * 6.0 + 18));
    }
    if (onnx?.kind === "ConstantNode") {
        return Math.max(54, Math.min(160, maxChars * 6.2 + 18));
    }
    return Math.max(72, Math.min(200, maxChars * 7.1 + 26));
}

function getNodeHeight(ele: any): number {
    const onnx = ele.data("onnxData");
    const lines = getNodeLabel(ele).split("\n");
    if (onnx?.kind === "TensorNode" && onnx.tensorType === "intermediate") {
        return Math.max(24, lines.length * 13 + 10);
    }
    if (onnx?.kind === "ConstantNode") {
        return Math.max(28, lines.length * 14 + 12);
    }
    return Math.max(36, lines.length * 15 + 16);
}

const defaultStylesheet = [
    {
        selector: "node",
        style: {
            label: getNodeLabel,
            "font-family": "Helvetica, Arial, sans-serif",
            "text-wrap": "wrap",
            "text-valign": "center",
            "text-halign": "center",
            color: getNodeTextColor,
            "font-size": getNodeFontSize,
            "font-weight": 600,
            "background-color": getNodeFillColor,
            "border-width": 1.6,
            "border-color": getNodeBorderColor,
            shape: getNodeShape,
            width: getNodeWidth,
            height: getNodeHeight,
            padding: "8px",
        },
    },
    {
        selector: "edge",
        style: {
            width: 1.7,
            "line-color": "#64748B",
            "target-arrow-color": "#64748B",
            "curve-style": "bezier",
            "target-arrow-shape": "triangle",
            "arrow-scale": 0.85,
            label: (ele: any) => formatEdgeShape(ele.data("onnxData")?.shape),
            "font-family": "Helvetica, Arial, sans-serif",
            "font-size": "8px",
            color: "#475569",
            "text-background-color": "#F8FAFC",
            "text-background-opacity": 0.85,
            "text-background-padding": "2px",
            "text-rotation": "none",
        },
    },
    {
        selector: ":parent",
        style: {
            shape: "round-rectangle",
            "background-color": "#FFFBEB",
            "background-opacity": 0.78,
            "border-style": "dashed",
            "border-width": 2,
            "border-color": "#D97706",
            color: "#92400E",
            "font-size": "11px",
            "font-weight": 700,
            "text-valign": "top",
            "text-halign": "center",
            "text-margin-y": -8,
            padding: "20px",
        },
    },
    {
        selector: ".cy-expand-collapse-collapsed-node",
        style: {
            "background-color": "#FEF3C7",
            "border-style": "double",
            "border-width": 3.5,
            "border-color": getNodeBorderColor,
            color: "#78350F",
        },
    },
    {
        selector: ".cross-graph-capture",
        style: {
            width: 1.6,
            "line-style": "dashed",
            "line-color": "#0F766E",
            "target-arrow-color": "#0F766E",
            "curve-style": "bezier",
            "target-arrow-shape": "triangle",
            label: "capture",
            "font-size": "8px",
            color: "#0F766E",
            "text-background-color": "#F8FAFC",
            "text-background-opacity": 0.85,
            "text-background-padding": "2px",
        },
    },
];

export default defaultStylesheet;
