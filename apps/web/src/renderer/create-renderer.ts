// SPDX-License-Identifier: MIT
// Auto-detecting renderer factory: WebGPU primary -> WebGL2 fallback.

import type { RenderBackend } from "./types.js";
import { WebGl2Backend } from "./webgl2-backend.js";
import { WebGpuBackend } from "./webgpu-backend.js";

export async function createHostRenderer(
  canvas: HTMLCanvasElement | OffscreenCanvas,
  preferred: "auto" | "webgpu" | "webgl2" = "auto",
): Promise<RenderBackend> {
  if (preferred === "auto" || preferred === "webgpu") {
    try {
      const gpu = await WebGpuBackend.create(canvas);
      if (gpu) {
        return gpu;
      }
    } catch {
      // Fall through to WebGL2
    }
    if (preferred === "webgpu") {
      throw new Error("WebGPU requested explicitly but is unavailable on this browser/device.");
    }
  }

  const gl2 = WebGl2Backend.create(canvas);
  if (gl2) {
    return gl2;
  }

  throw new Error("Neither WebGPU nor WebGL2 context could be initialized on the target canvas.");
}
