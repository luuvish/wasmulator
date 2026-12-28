// SPDX-License-Identifier: MIT
// Entry point for wasmulator pure Vanilla TypeScript web frontend.

import { WasmulatorApp } from "./ui/app-shell.js";

const root = document.getElementById("app");
if (!root) {
  throw new Error("Missing #app mount container");
}

const app = new WasmulatorApp(root);
app.mount().catch((err: unknown) => {
  console.error("wasmulator boot error:", err);
});
