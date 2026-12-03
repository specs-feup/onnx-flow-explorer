/**
 * @file mono.ts
 * @description 'Mono' theme stylesheet for Cytoscape.js graphs.
 * Features a minimalist monochromatic black and white aesthetic with chevron arrow pointers.
 */

import { getNodeLabel } from "./default.ts";

const mono = [

  {
    selector: "node",
    layout: {
      name: "mono"
    },
    style: {
      "label": getNodeLabel,
      "text-wrap": "wrap",
      "text-valign": "center",
      color: "#ffffff",
      "font-size": "11px",
      "background-color": "#000000",
      "shape": (ele:any) => {
        if((ele.data("onnxData")?.kind == "OperationNode")){
          return ("ellipse")
        }else if ((ele.data("onnxData")?.kind == "TensorNode")){
          return ("pentagon")
        }else{
          return ("diamond")
        }
      },
      width: "76px",
      height: "44px",
    },
  },
  {
    selector: ':parent',
    style: {
      'background-opacity': 0.25
    }
  },
  {
    selector: "edge",
    style: {
      width: 2,
      "line-color": "#ffffff",
      "target-arrow-color": "#ffffff",
      "curve-style": "straight",
      "target-arrow-shape": "chevron",
    },
  },
  {
    selector: ".cross-graph-capture",
    style: {
      width: 2,
      'line-style': 'dashed',
      "line-color": "#808080",
      "target-arrow-color": "#808080",
      "curve-style": "straight",
      "target-arrow-shape": "chevron",
    },
  },
]
//node shape: "star" "ellipse" "circle" "triangle" "pentagon" "tag" "octagon" "vee" "rhomboid" "rectangle" "diamond"
//line style: "straight" "taxi" "segments" "bezier" "unbundled-bezier" "haystack" "loop"
//pointer style: "triangle" "circle-triangle" "circle" "chevron" "diamond" "tee" "vee" "triangle-tee" "triangle-cross" "triangle-backcurve" "circle" "none"
export default mono;