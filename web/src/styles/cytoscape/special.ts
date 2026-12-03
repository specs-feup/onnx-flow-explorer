/**
 * @file special.ts
 * @description 'Easter Egg / Special' theme stylesheet for Cytoscape.js graphs.
 * Features crimson nodes, star-shaped tensor nodes, and chevron arrows.
 */

import { getNodeLabel } from "./default.ts";

const special = [

  {
    selector: "node",
    layout: {
      name: "special"
    },
    style: {
      "label": getNodeLabel,
      "text-wrap": "wrap",
      "text-valign": "center",
      color: "#ffffff",
      "font-size": "11px",
      "background-color": "#C70B38",
      "shape": (ele:any) => {
        if((ele.data("onnxData")?.kind == "OperationNode")){
          return ("ellipse")
        }else if ((ele.data("onnxData")?.kind == "TensorNode")){
          return ("star")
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
      "line-color": "#282D30",
      "target-arrow-color": "#282D30",
      "curve-style": "straight",
      "target-arrow-shape": "chevron",
    },
  },
  {
    selector: ".cross-graph-capture",
    style: {
      width: 2,
      'line-style': 'dashed',
      "line-color": "#ffffff",
      "target-arrow-color": "#ffffff",
      "curve-style": "straight",
      "target-arrow-shape": "chevron",
    },
  },
]
//node shape: "star" "ellipse" "circle" "triangle" "pentagon" "tag" "octagon" "vee" "rhomboid" "rectangle" "diamond"
//line style: "straight" "taxi" "segments" "bezier" "unbundled-bezier" "haystack" "loop"
//pointer style: "triangle" "circle-triangle" "circle" "chevron" "diamond" "tee" "vee" "triangle-tee" "triangle-cross" "triangle-backcurve" "circle" "none"
export default special;