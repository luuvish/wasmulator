// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  BUILT_IN_SHADERS,
  buildCustomGlslFragSource,
  buildCustomWgslSource,
  parseCustomShaderPreset,
  PRESENT_2D_GLSL_FRAG,
  PRESENT_2D_WGSL,
} from "../src/renderer/post-shaders.js";
import { WebGl2Backend } from "../src/renderer/webgl2-backend.js";
import { WebGpuBackend } from "../src/renderer/webgpu-backend.js";

test("Built-in post shader registry includes all 4 required MIT shaders", () => {
  const ids = BUILT_IN_SHADERS.map((s) => s.id);
  assert.deepEqual(ids, [
    "nearest-integer",
    "sharp-bilinear",
    "lightweight-crt",
    "lcd-dot-grid",
  ]);
});

test("Standalone .wgsl and .glsl shader files match embedded runtime sources and have SPDX headers", () => {
  const wgslPath = resolve(process.cwd(), "src/renderer/shaders/present_2d.wgsl");
  const glslPath = resolve(process.cwd(), "src/renderer/shaders/present_2d.glsl");
  const ndsPath = resolve(process.cwd(), "src/renderer/shaders/nds_3d.wgsl");
  const pspPath = resolve(process.cwd(), "src/renderer/shaders/psp_gu.wgsl");

  const wgslDisk = readFileSync(wgslPath, "utf8");
  const glslDisk = readFileSync(glslPath, "utf8");
  assert.equal(wgslDisk, PRESENT_2D_WGSL);
  assert.equal(glslDisk, PRESENT_2D_GLSL_FRAG);

  // Verify GLSL ES 3.00 starts with #version 300 es on line 1 and SPDX within first 5 lines
  assert.equal(glslDisk.split("\n")[0], "#version 300 es");
  for (const path of [wgslPath, glslPath, ndsPath, pspPath]) {
    const head5 = readFileSync(path, "utf8").split("\n").slice(0, 5).join("\n");
    assert.ok(head5.includes("SPDX-License-Identifier: MIT"), `Missing SPDX header in ${path}`);
  }
});

test("parseCustomShaderPreset validates valid .wshader.json and rejects malformed presets cleanly", () => {
  const valid = parseCustomShaderPreset(
    JSON.stringify({
      name: "Scanline Lite",
      version: 1,
      wgsl: "@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
      glsl300: "void main() { fragColor = vec4(1.0); }",
      params: [0.5, 0.25],
    }),
  );
  assert.equal(valid.ok, true);
  assert.equal(valid.preset?.name, "Scanline Lite");
  assert.deepEqual(valid.preset?.params, [0.5, 0.25, 0, 0]);

  // Helper wrappers bind standard uniforms (u_resolution, u_source_size, u_frame, u_params)
  const wrappedWgsl = buildCustomWgslSource(valid.preset!.wgsl!);
  assert.ok(wrappedWgsl.includes("u_resolution"));
  assert.ok(wrappedWgsl.includes("u_source_size"));
  assert.ok(wrappedWgsl.includes("u_frame"));
  assert.ok(wrappedWgsl.includes("u_params"));

  const wrappedGlsl = buildCustomGlslFragSource(valid.preset!.glsl300!);
  assert.ok(wrappedGlsl.startsWith("#version 300 es"));
  assert.ok(wrappedGlsl.includes("uniform vec2 u_resolution;"));
  assert.ok(wrappedGlsl.includes("uniform vec2 u_source_size;"));
  assert.ok(wrappedGlsl.includes("uniform uint u_frame;"));
  assert.ok(wrappedGlsl.includes("uniform vec4 u_params;"));

  // Invalid cases
  assert.equal(parseCustomShaderPreset("{broken").ok, false);
  assert.equal(parseCustomShaderPreset(JSON.stringify({ name: "BadVer", version: 2, wgsl: "x" })).ok, false);
  assert.equal(parseCustomShaderPreset(JSON.stringify({ name: "NoSrc", version: 1 })).ok, false);
  assert.equal(
    parseCustomShaderPreset(JSON.stringify({ name: "TooManyParams", version: 1, wgsl: "x", params: [1, 2, 3, 4, 5] }))
      .ok,
    false,
  );
});

test("WebGl2Backend custom shader compile error automatically falls back to Nearest Integer", async () => {
  let failNextFrag = false;
  let shaderTypeMap = new WeakMap<object, number>();
  const fakeGl = {
    TEXTURE_2D: 0x0de1,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    CLAMP_TO_EDGE: 0x812f,
    NEAREST: 0x2600,
    LINEAR: 0x2601,
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    createVertexArray: () => ({}),
    createTexture: () => ({}),
    bindTexture: () => {},
    texParameteri: () => {},
    createShader: (type: number) => {
      const s = { type };
      shaderTypeMap.set(s, type);
      return s;
    },
    shaderSource: () => {},
    compileShader: () => {},
    getShaderParameter: (s: object) => {
      if (failNextFrag && shaderTypeMap.get(s) === 0x8b30) return false;
      return true;
    },
    getShaderInfoLog: () => "ERROR: 0:1: syntax error in custom shader",
    deleteShader: () => {},
    createProgram: () => ({}),
    attachShader: () => {},
    linkProgram: () => {},
    getProgramParameter: () => true,
    getProgramInfoLog: () => "",
    deleteProgram: () => {},
    getUniformLocation: () => ({}),
    deleteTexture: () => {},
    deleteVertexArray: () => {},
  };
  const fakeCanvas = {
    width: 640,
    height: 480,
    getContext: (kind: string) => (kind === "webgl2" ? fakeGl : null),
  } as unknown as HTMLCanvasElement;

  const backend = WebGl2Backend.create(fakeCanvas);
  if (!backend) {
    throw new Error("WebGl2Backend should initialize on mock context");
  }

  // Missing glsl300 source -> fallback to Nearest Integer with warning
  const missingRes = await backend.setCustomShader({
    name: "WgslOnly",
    version: 1,
    wgsl: "@fragment fn fs_main() {}",
    params: [0, 0, 0, 0],
  });
  assert.equal(missingRes.ok, false);
  assert.equal(missingRes.fellBackToNearest, true);
  assert.equal(missingRes.activeShaderName, "Nearest Integer");
  assert.ok(missingRes.warning?.includes("Nearest Integer"));

  // Syntax error during GLSL compile -> fallback to Nearest Integer with warning
  failNextFrag = true;
  const errRes = await backend.setCustomShader({
    name: "BrokenGlsl",
    version: 1,
    glsl300: "void main() { INVALID SYNTAX }",
    params: [0, 0, 0, 0],
  });
  assert.equal(errRes.ok, false);
  assert.equal(errRes.fellBackToNearest, true);
  assert.equal(errRes.activeShaderName, "Nearest Integer");
  assert.equal(backend.activeShaderName, "Nearest Integer");
  assert.ok(errRes.warning?.includes("syntax error"));
  backend.dispose();
});

test("WebGpuBackend custom shader compilation/validation error automatically falls back to Nearest Integer", async () => {
  let compileHasError = false;
  let validationError: { message: string } | null = null;

  const fakeDevice = {
    queue: { writeBuffer: () => {}, writeTexture: () => {}, submit: () => {} },
    lost: new Promise(() => {}),
    createShaderModule: () => ({
      getCompilationInfo: async () => ({
        messages: compileHasError
          ? [{ message: "invalid WGSL token", type: "error" as const, lineNum: 4, linePos: 2 }]
          : [],
      }),
    }),
    createBuffer: () => ({ destroy: () => {} }),
    createTexture: () => ({ createView: () => ({}), destroy: () => {} }),
    createSampler: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createBindGroup: () => ({}),
    createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createCommandEncoder: () => ({}),
    pushErrorScope: () => {},
    popErrorScope: async () => validationError,
    destroy: () => {},
  };

  const fakeGpu = {
    requestAdapter: async () => ({ requestDevice: async () => fakeDevice }),
    getPreferredCanvasFormat: () => "bgra8unorm",
  };

  const g = globalThis as unknown as Record<string, unknown>;
  const prevNavDesc = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const prevBuf = g.GPUBufferUsage;
  const prevTex = g.GPUTextureUsage;
  const prevStage = g.GPUShaderStage;

  Object.defineProperty(globalThis, "navigator", {
    value: { gpu: fakeGpu },
    configurable: true,
    writable: true,
  });
  g.GPUBufferUsage = { COPY_DST: 8, UNIFORM: 64 };
  g.GPUTextureUsage = { COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 };
  g.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2 };

  try {
    const fakeCanvas = {
      width: 640,
      height: 480,
      getContext: (kind: string) =>
        kind === "webgpu"
          ? { configure: () => {}, unconfigure: () => {}, getCurrentTexture: () => ({ createView: () => ({}) }) }
          : null,
    } as unknown as HTMLCanvasElement;

    const backend = await WebGpuBackend.create(fakeCanvas);
    if (!backend) throw new Error("WebGpuBackend should initialize on mock WebGPU");

    // 1. Missing WGSL source -> fallback to Nearest Integer
    const missing = await backend.setCustomShader({
      name: "GlslOnly",
      version: 1,
      glsl300: "void main() {}",
      params: [0, 0, 0, 0],
    });
    assert.equal(missing.ok, false);
    assert.equal(missing.fellBackToNearest, true);
    assert.equal(missing.activeShaderName, "Nearest Integer");

    // 2. WGSL compile error -> fallback to Nearest Integer
    compileHasError = true;
    const compErr = await backend.setCustomShader({
      name: "BadWgsl",
      version: 1,
      wgsl: "@fragment fn fs_main() { BAD }",
      params: [0, 0, 0, 0],
    });
    assert.equal(compErr.ok, false);
    assert.equal(compErr.fellBackToNearest, true);
    assert.equal(backend.activeShaderName, "Nearest Integer");
    assert.ok(compErr.warning?.includes("invalid WGSL token"));

    // 3. GPU validation error scope -> fallback to Nearest Integer
    compileHasError = false;
    validationError = { message: "pipeline binding layout mismatch" };
    const valErr = await backend.setCustomShader({
      name: "BadLayout",
      version: 1,
      wgsl: "@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
      params: [0, 0, 0, 0],
    });
    assert.equal(valErr.ok, false);
    assert.equal(valErr.fellBackToNearest, true);
    assert.equal(backend.activeShaderName, "Nearest Integer");
    assert.ok(valErr.warning?.includes("pipeline binding layout mismatch"));

    backend.dispose();
  } finally {
    if (prevNavDesc) {
      Object.defineProperty(globalThis, "navigator", prevNavDesc);
    }
    g.GPUBufferUsage = prevBuf;
    g.GPUTextureUsage = prevTex;
    g.GPUShaderStage = prevStage;
  }
});
