#!/usr/bin/env node
import path from "path";
import { fileURLToPath } from "url";
import yargs from "yargs";
import { hideBin } from "yargs/helpers";
import { startExplorerServer } from "./server/ExplorerServer.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const defaultWebDist = path.resolve(__dirname, "../../web/dist");

async function main(): Promise<void> {
    const argv = await yargs(hideBin(process.argv))
        .scriptName("onnx-flow-explorer")
        .option("port", {
            alias: "p",
            type: "number",
            default: 3000,
            description: "Port for the Explorer HTTP server",
        })
        .option("models", {
            alias: "m",
            type: "string",
            default: path.resolve(process.cwd(), "models"),
            description: "Directory containing .onnx / .json models",
        })
        .option("file", {
            alias: "f",
            type: "string",
            description: "Optional initial .onnx or .json model file to preload",
        })
        .help()
        .parse();

    await startExplorerServer({
        port: argv.port,
        modelsDir: path.resolve(argv.models),
        webDistDir: defaultWebDist,
        ...(argv.file !== undefined ? { initialFile: path.resolve(argv.file) } : {}),
    });
}

void main();
