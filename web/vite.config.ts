import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import path from "path";

export default defineConfig({
    plugins: [react()],
    resolve: {
        alias: {
            "@": path.resolve(__dirname, "./src"),
        },
    },
    build: {
        rollupOptions: {
            output: {
                manualChunks(id) {
                    if (!id.includes("node_modules")) return undefined;
                    if (id.includes("elkjs") || id.includes("cytoscape-elk")) {
                        return "layout-elk";
                    }
                    if (
                        id.includes("cytoscape") ||
                        id.includes("dagre") ||
                        id.includes("cose-base") ||
                        id.includes("layout-base") ||
                        id.includes("graphlib")
                    ) {
                        return "cytoscape-vendor";
                    }
                    if (id.includes("react-dom") || id.includes("react-router") || id.includes("/react/")) {
                        return "react-vendor";
                    }
                    if (
                        id.includes("react-select") ||
                        id.includes("@radix-ui") ||
                        id.includes("chroma-js")
                    ) {
                        return "ui-vendor";
                    }
                    return undefined;
                },
            },
        },
    },
    server: {
        port: 5173,
        proxy: {
            "/api": {
                target: "http://localhost:3000",
                changeOrigin: true,
            },
        },
    },
});
