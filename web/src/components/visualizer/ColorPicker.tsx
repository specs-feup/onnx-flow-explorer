/**
 * @file ColorPicker.tsx
 * @description Color picker component providing an interactive HTML5 color input
 * for customizing node background tinting across the Cytoscape graph, with a one-click
 * reset back to semantic node colors.
 */

interface ColorPickerProps {
    /** Current hex color string value (undefined = semantic theme colors) */
    value?: string;
    /** Callback fired when a new color is picked or reset to undefined */
    onChange?: (v: string | undefined) => void;
}

export default function ColorPicker({ value, onChange }: ColorPickerProps) {
    return (
        <div style={{ display: "inline-flex", alignItems: "center", gap: "4px" }}>
            <button className="button-group" type="button" style={{ gap: "6px" }}>
                Color
                <input
                    name="nodeColor"
                    type="color"
                    value={value || "#533b6e"}
                    onChange={(e) => onChange?.(e.target.value)}
                    style={{
                        width: "18px",
                        height: "18px",
                        padding: "0px",
                        border: "none",
                        background: "transparent",
                    }}
                />
            </button>
            {value && (
                <button
                    type="button"
                    onClick={() => onChange?.(undefined)}
                    title="Reset to semantic node colors"
                    style={{ padding: "5px 7px", fontSize: "12px" }}
                >
                    ×
                </button>
            )}
        </div>
    );
}
