import { defineConfig, configDefaults } from "vitest/config";

export default defineConfig({
    test: {
        globals: true,
        environment: "node",
        testTimeout: 30000,
        hookTimeout: 30000,
        include: ["test/unit/**/*.test.ts", "test/integration/**/*.test.ts"],
        exclude: [...configDefaults.exclude, "out/**"],
        coverage: {
            provider: "v8",
            reporter: ["text", "json", "html"],
            include: ["src/**/*.ts"],
        },
    },
});
