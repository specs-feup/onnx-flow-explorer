/**
 * @file ss1.ts
 * @description 'Eyestrain' theme stylesheet for Cytoscape.js graphs.
 * Features ultra-saturated high-contrast neon yellow and cyan colors with red text.
 */

import { getNodeLabel } from "./default.ts";

const ss1 = [

  {
    selector: "node",
    layout: {
      name: "ss1"
    },
    style: {
      "label": getNodeLabel,
      "text-wrap": "wrap",
      "text-valign": "center",
      color: "#ff0404",
      "font-size": "11px",
      "background-color": "#eeff00",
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
      "line-color": "#00ffff",
      "target-arrow-color": "#33ff00",
      "curve-style": "straight",
      "target-arrow-shape": "triangle",
    },
  },
  {
    selector: ".cross-graph-capture",
    style: {
      width: 2,
      'line-style': 'dashed',
      "line-color": "#b4bfca",
      "target-arrow-color": "#b4bfca",
      "curve-style": "straight",
      "target-arrow-shape": "triangle",
    },
  },
]
//node shape: "star" "ellipse" "circle" "triangle" "pentagon" "tag" "octagon" "vee" "rhomboid" "rectangle" "diamond"
//line style: "straight" "taxi" "segments" "bezier" "unbundled-bezier" "haystack" "loop"
//pointer style: "triangle" "circle-triangle" "circle" "chevron" "diamond" "tee" "vee" "triangle-tee" "triangle-cross" "triangle-backcurve" "circle" "none"
export default ss1;