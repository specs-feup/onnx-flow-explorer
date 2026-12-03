import path from "path";
import { defineConfig, configDefaults } from "vitest/config";

export default defineConfig({
    resolve: {
        alias: {
            "@": path.resolve(import.meta.dirname, "web/src"),
        },
    },
    test: {
        globals: true,
        environment: "node",
        testTimeout: 30000,
        hookTimeout: 30000,
        include: [
            "test/unit/**/*.test.ts",
            "test/integration/**/*.test.ts",
            "web/src/**/*.test.ts",
        ],
        exclude: [...configDefaults.exclude, "out/**", "web/dist/**"],
        coverage: {
            provider: "v8",
            reporter: ["text", "json", "html"],
            include: ["src/**/*.ts"],
        },
    },
});
