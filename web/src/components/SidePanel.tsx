/**
 * @file SidePanel.tsx
 * @description Dynamic side panel switching between NodeAdder (Editor Mode) and
 * TransformationOps (Compiler / Passes / Opportunities / History in Visualizer Mode).
 */

import type { CSSProperties } from "react";
import type { TransformationOpportunity } from "@/api/api.ts";
import type { ExplorerConfig, ExplorerGraphState, GraphInputSpec } from "@/types/Onnx.ts";
import TransformationOps from "@/components/visualizer/TransformationOps.tsx";
import NodeAdder from "@/components/editor/NodeAdder.tsx";

interface SidePanelProps {
    style: CSSProperties;
    config: ExplorerConfig | null;
    inputSpecs?: GraphInputSpec[];
    historyCount: number;
    transformationOps: {
        ops: TransformationOpportunity[];
        setOps: (transformationOps: TransformationOpportunity[]) => void;
    };
    onStateUpdated: (state: ExplorerGraphState) => void;
    onHighlightNodes?: (nodeIds: string[]) => void;
    editorMode: {
        isActive: boolean;
        setMode: (activate: boolean) => void;
    };
    newNodePosition?: { x: number; y: number } | null;
    onCreateNode?: (nodePayload: any, pos: { x: number; y: number } | null) => void;
    onCancelEdit?: () => void;
    onEditNode?: (nodeData: any) => void;
    onDeleteNode?: (nodeId: string) => void;
    onFocusNode?: (nodeId: string) => void;
    valueNodes: Array<unknown>;
    graphNodes?: Array<unknown>;
    nodeToEdit?: any;
}

export default function SidePanel(props: SidePanelProps) {
    return (
        <aside style={props.style}>
            {props.editorMode.isActive ? (
                <NodeAdder
                    key={props.nodeToEdit ? props.nodeToEdit.id : "new-node"}
                    position={props.newNodePosition}
                    onSubmit={props.onCreateNode}
                    onCancelEdit={props.onCancelEdit}
                    onEditNode={props.onEditNode}
                    onDeleteNode={props.onDeleteNode}
                    onFocusNode={props.onFocusNode}
                    valueNodes={props.valueNodes}
                    graphNodes={props.graphNodes}
                    nodeToEdit={props.nodeToEdit}
                />
            ) : (
                <TransformationOps
                    config={props.config}
                    inputSpecs={props.inputSpecs}
                    historyCount={props.historyCount}
                    transformationOps={props.transformationOps}
                    onStateUpdated={props.onStateUpdated}
                    onHighlightNodes={props.onHighlightNodes}
                />
            )}
        </aside>
    );
}
