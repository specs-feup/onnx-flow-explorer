/**
 * @file default.ts
 * @description Default semantic visual theme for Cytoscape.js ONNX graphs.
 * Color-codes and auto-sizes OperationNodes (including Loop [tile|vec|scalar] and [NHWC]),
 * TensorNodes (input/output/intermediate + shape), ConstantNodes (readable DataType + dims),
 * and RegionArgumentNodes (arg#i).
 */

import { formatDataType } from "@/types/Onnx.ts";

function formatCompactShape(shape: unknown): string {
    if (!Array.isArray(shape) || shape.length === 0) return "";
    const parts = shape.map((d) => (d === undefined || d === null ? "?" : String(d)));
    return `[${parts.join("×")}]`;
}

function getNodeLabel(ele: any): string {
    const onnx = ele.data("onnxData");
    if (!onnx) return String(ele.id() ?? "");

    if (onnx.kind === "OperationNode") {
        const meta = onnx.loopSemanticMeta ?? onnx.metadata?.loopSemantics;
        if (onnx.opType === "Loop" && meta?.granularity) {
            const tag =
                meta.granularity === "tile"
                    ? "tile"
                    : meta.granularity === "vector"
                      ? `vec${meta.vectorWidth ? ` V=${meta.vectorWidth}` : ""}`
                      : "scalar";
            return `Loop\n[${tag}]`;
        }
        const layout = onnx.metadata?.dataLayout;
        if (typeof layout === "string" && layout.length > 0) {
            return `${onnx.opType}\n[${layout}]`;
        }
        return String(onnx.opType ?? ele.id());
    }

    if (onnx.kind === "TensorNode") {
        const shapeStr = formatCompactShape(onnx.shape);
        const role = onnx.tensorType || "tensor";
        return shapeStr ? `${role}\n${shapeStr}` : role;
    }

    if (onnx.kind === "ConstantNode") {
        const dt = formatDataType(onnx.proto?.dataType);
        const shapeStr = formatCompactShape(onnx.proto?.dims);
        return shapeStr ? `const ${dt}\n${shapeStr}` : `const ${dt}`;
    }

    if (onnx.kind === "RegionArgumentNode") {
        const idx = onnx.index ?? "";
        const name = onnx.originalName ? ` ${onnx.originalName}` : "";
        return `arg#${idx}${name}`;
    }

    return String(ele.id() ?? "");
}

function getNodeColor(ele: any): string {
    const onnx = ele.data("onnxData");
    if (!onnx) return "#533b6e";

    if (onnx.kind === "OperationNode") {
        const meta = onnx.loopSemanticMeta ?? onnx.metadata?.loopSemantics;
        if (onnx.opType === "Loop") {
            if (meta?.granularity === "tile") return "#722ed1";
            if (meta?.granularity === "vector") return "#137a7a";
            if (meta?.granularity === "scalar") return "#a66f14";
            return "#5b3a8a";
        }
        if (onnx.metadata?.dataLayout === "NHWC") return "#2b6b3f";
        if (onnx.metadata?.tiledMatrixKernel === true) return "#9254de";
        return "#533b6e";
    }

    if (onnx.kind === "TensorNode") {
        if (onnx.tensorType === "input") return "#24557a";
        if (onnx.tensorType === "output") return "#236b52";
        if (onnx.tensorType === "index" || onnx.tensorType === "index_aux") return "#4a4e69";
        return "#384054";
    }

    if (onnx.kind === "ConstantNode") return "#4a4254";
    if (onnx.kind === "RegionArgumentNode") return "#2b5863";

    return "#533b6e";
}

function getNodeShape(ele: any): string {
    const kind = ele.data("onnxData")?.kind;
    if (kind === "OperationNode") return "round-rectangle";
    if (kind === "TensorNode") return "ellipse";
    if (kind === "RegionArgumentNode") return "round-hexagon";
    return "cut-rectangle";
}

function getNodeWidth(ele: any): number {
    const lines = getNodeLabel(ele).split("\n");
    const maxChars = Math.max(...lines.map((l) => l.length), 5);
    return Math.max(66, Math.min(200, maxChars * 7.2 + 22));
}

function getNodeHeight(ele: any): number {
    const lines = getNodeLabel(ele).split("\n");
    return Math.max(36, lines.length * 16 + 16);
}

const defaultStylesheet = [
    {
        selector: "node",
        style: {
            label: getNodeLabel,
            "text-wrap": "wrap",
            "text-valign": "center",
            "text-halign": "center",
            color: "#ffffff",
            "font-size": "11px",
            "font-weight": 600,
            "background-color": getNodeColor,
            "border-width": 1.5,
            "border-color": "rgba(255, 255, 255, 0.28)",
            shape: getNodeShape,
            width: getNodeWidth,
            height: getNodeHeight,
            padding: "8px",
        },
    },
    {
        selector: "edge",
        style: {
            width: 2,
            "line-color": "#8e8b99",
            "target-arrow-color": "#8e8b99",
            "curve-style": "bezier",
            "target-arrow-shape": "triangle",
            "arrow-scale": 0.9,
        },
    },
    {
        selector: ":parent",
        style: {
            "background-opacity": 0.18,
            "border-style": "dashed",
            "border-width": 2,
            "border-color": "#a892c9",
            "text-valign": "top",
            "text-halign": "center",
            "text-margin-y": -6,
            padding: "16px",
        },
    },
    {
        selector: ".cy-expand-collapse-collapsed-node",
        style: {
            "border-style": "double",
            "border-width": 3,
            "border-color": "#d3adf7",
        },
    },
    {
        selector: ".cross-graph-capture",
        style: {
            width: 2,
            "line-style": "dashed",
            "line-color": "#b4bfca",
            "target-arrow-color": "#b4bfca",
            "curve-style": "bezier",
            "target-arrow-shape": "triangle",
        },
    },
];

export default defaultStylesheet;
