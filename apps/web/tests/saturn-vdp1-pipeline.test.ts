// SPDX-License-Identifier: MIT
// Phase 16 Sega Saturn VDP1/VDP2 (`SHADER_SATURN_VDP1`, ShaderPipelineId = 6) pipeline unit tests:
// - Locked WGP1 wire contract: ShaderPipelineId.SaturnVdp1 = 6, 48-byte vertex stride (12 x f32 LE),
//   64-byte Uniform Slot 0, BindPipeline flags, 4-slot Virtual RTT pool
// - Byte-exact sync of saturn_vdp1.wgsl & saturn_vdp1.glsl with saturn-vdp1-shaders.ts
// - Deterministic CPU reference execution:
//   * Distorted-quad projective UV recovery (`uv = uv_q / max(q_persp, 1e-6)`)
//   * Gouraud signed additive tint (`[-0.516, +0.484]`), half-luminance, half-transparent, color offset
//   * Mesh transparency: hardware checkerboard discard vs smooth 50% alpha toggle
//   * Clipping windows (`clip_inside` & `clip_outside`) at 1x and 2x scale
//   * All 5 blend modes (opaque, half-trans, additive, ratio_alpha, shadow)
//   * 2-pass Virtual RTT (`rt=1` VDP1_RTT -> `CaptureVirtualRtt` -> `rt=0` VDP2_COMPOSITE `BindVirtualRtt`) at 1x-4x
// - Full WebGpuBackend & WebGl2Backend parity tests (48B layout, 64B Slot 0, blend modes, Virtual RTT, present2D, dispose).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  buildSaturnVdp1GlslFragmentSource,
  buildSaturnVdp1GlslVertexSource,
  SATURN_VDP1_COMPOSITE_GLSL_FRAG,
  SATURN_VDP1_COMPOSITE_WGSL,
  SATURN_VDP1_GLSL,
  SATURN_VDP1_WGSL,
} from "../src/renderer/saturn-vdp1-shaders.js";
import {
  CAPTURE_RTT_FLAG,
  createDefaultSaturnVdp1Slot0,
  detectGpuStreamPipeline,
  detectSaturnDisplayDimensions,
  executeSaturnVdp1CpuReference,
  GpuCommandStreamBuilder,
  GpuIndexFormat,
  GpuPrimitiveTopology,
  packSaturnVdp1BindFlags,
  packSaturnVdp1UniformSlot0,
  resolveSaturnRttSlotIndex,
  SATURN_BLEND_MODE,
  SATURN_MESH_FLAG,
  SATURN_PASS_KIND,
  SATURN_TEX_MODE,
  SATURN_UNIFORM_FLAG,
  SATURN_VDP1_BASE_HEIGHT,
  SATURN_VDP1_BASE_WIDTH,
  SATURN_VDP1_UNIFORM_SLOT0_BYTES,
  SATURN_VDP1_VERTEX_STRIDE_BYTES,
  SATURN_VIRTUAL_RTT_POOL_SIZE,
  unpackSaturnVdp1BindFlags,
  unpackSaturnVdp1UniformSlot0,
} from "../src/renderer/gpu-command-decoder.js";
import { ShaderPipelineId } from "../src/renderer/types.js";
import { flipRgbaRowsVertically, WebGl2Backend } from "../src/renderer/webgl2-backend.js";
import { WebGpuBackend } from "../src/renderer/webgpu-backend.js";

interface SaturnQuadCorner {
  readonly x: number;
  readonly y: number;
  readonly z?: number;
  readonly q?: number;
  readonly u: number;
  readonly v: number;
  readonly r?: number;
  readonly g?: number;
  readonly b?: number;
  readonly a?: number;
}

function makeSaturnQuadVertices(
  corners: readonly [SaturnQuadCorner, SaturnQuadCorner, SaturnQuadCorner, SaturnQuadCorner],
  texMode: number,
  meshFlags: number,
): Uint8Array {
  const order = [0, 1, 2, 0, 2, 3];
  const bytes = new Uint8Array(order.length * SATURN_VDP1_VERTEX_STRIDE_BYTES);
  const f = new Float32Array(bytes.buffer);
  for (let i = 0; i < order.length; i++) {
    const c = corners[order[i]!]!;
    const q = c.q ?? 1.0;
    const o = i * 12;
    f[o] = c.x;
    f[o + 1] = c.y;
    f[o + 2] = c.z ?? 0.5;
    f[o + 3] = q;
    f[o + 4] = c.u * q;
    f[o + 5] = c.v * q;
    f[o + 6] = texMode;
    f[o + 7] = meshFlags;
    f[o + 8] = c.r ?? 1.0;
    f[o + 9] = c.g ?? 1.0;
    f[o + 10] = c.b ?? 1.0;
    f[o + 11] = c.a ?? 1.0;
  }
  return bytes;
}

function makeAxisAlignedQuad(opts: {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  z?: number;
  texMode?: number;
  meshFlags?: number;
  color?: readonly [number, number, number, number];
  qTop?: number;
  qBottom?: number;
}): Uint8Array {
  const [r, g, b, a] = opts.color ?? [1, 1, 1, 1];
  const qt = opts.qTop ?? 1.0;
  const qb = opts.qBottom ?? 1.0;
  return makeSaturnQuadVertices(
    [
      { x: opts.x0, y: opts.y1, z: opts.z, q: qt, u: 0, v: 0, r, g, b, a },
      { x: opts.x1, y: opts.y1, z: opts.z, q: qt, u: 1, v: 0, r, g, b, a },
      { x: opts.x1, y: opts.y0, z: opts.z, q: qb, u: 1, v: 1, r, g, b, a },
      { x: opts.x0, y: opts.y0, z: opts.z, q: qb, u: 0, v: 1, r, g, b, a },
    ],
    opts.texMode ?? SATURN_TEX_MODE.UNTEXTURED,
    opts.meshFlags ?? 0,
  );
}

function readRgba(
  pixels: Uint8Array,
  width: number,
  px: number,
  py: number,
): [number, number, number, number] {
  const off = (py * width + px) * 4;
  return [pixels[off]!, pixels[off + 1]!, pixels[off + 2]!, pixels[off + 3]!];
}

function makeTwoToneTexture(): Uint8Array {
  // 4x4 texture: top 2 rows = bright red (240, 32, 32, 255), bottom 2 rows = bright blue (32, 64, 240, 255)
  const tex = new Uint8Array(4 * 4 * 4);
  for (let y = 0; y < 4; y++) {
    for (let x = 0; x < 4; x++) {
      const off = (y * 4 + x) * 4;
      if (y < 2) {
        tex[off] = 240;
        tex[off + 1] = 32;
        tex[off + 2] = 32;
        tex[off + 3] = 255;
      } else {
        tex[off] = 32;
        tex[off + 1] = 64;
        tex[off + 2] = 240;
        tex[off + 3] = 255;
      }
    }
  }
  return tex;
}

function makeFullSaturnTestStream(opts: {
  fbW?: number;
  fbH?: number;
  smoothMesh?: boolean;
  includeAsyncReadback?: boolean;
  indexed?: boolean;
}): Uint8Array {
  const fbW = opts.fbW ?? 320;
  const fbH = opts.fbH ?? 224;
  const smooth = Boolean(opts.smoothMesh);
  const b = new GpuCommandStreamBuilder(16384);
  const texHash = 0x53415455524e3031n;
  const tex = makeTwoToneTexture();

  // Pass 0: VDP1 Virtual RTT (rt=1)
  const slot0Rtt = createDefaultSaturnVdp1Slot0(1, fbW, fbH);
  slot0Rtt.viewportParams = [fbW, fbH, 1, smooth ? 1.0 : 0.0];
  slot0Rtt.clipRect = [16, 16, fbW - 16, fbH - 16];
  slot0Rtt.colorOffset = [0, 0, 0, 1.0];
  const uFlags =
    SATURN_UNIFORM_FLAG.CLIP_INSIDE | (smooth ? SATURN_UNIFORM_FLAG.VDP1_MESH_SMOOTH : 0);
  slot0Rtt.flagsExt = [SATURN_PASS_KIND.VDP1_RTT, SATURN_BLEND_MODE.OPAQUE, uFlags, 4];

  const bindRtt = packSaturnVdp1BindFlags({
    blendMode: SATURN_BLEND_MODE.OPAQUE,
    passKind: SATURN_PASS_KIND.VDP1_RTT,
    uniformFlags: uFlags,
  });

  b.pushBeginPass(1, 3, 0x00000000, 1.0);
  b.pushBindPipeline(ShaderPipelineId.SaturnVdp1, bindRtt);
  b.pushSetViewport(0, 0, fbW, fbH, 0, 1);
  b.pushSetScissor(0, 0, fbW, fbH);
  b.pushUploadTexture(texHash, 4, 4, 0, 0, tex);
  b.pushBindTexture(0, texHash);
  b.pushSetUniforms(0, packSaturnVdp1UniformSlot0(slot0Rtt));

  const quadVerts = makeAxisAlignedQuad({
    x0: -0.6,
    y0: -0.6,
    x1: 0.6,
    y1: 0.6,
    texMode: SATURN_TEX_MODE.VDP1_TEXTURED,
    meshFlags: SATURN_MESH_FLAG.GOURAUD | SATURN_MESH_FLAG.MESH_DITHER | (smooth ? SATURN_MESH_FLAG.MESH_SMOOTH : 0),
    color: [0.1, 0.05, -0.05, 1.0],
    qTop: 0.7,
    qBottom: 1.3,
  });
  b.pushUploadVertices(SATURN_VDP1_VERTEX_STRIDE_BYTES, 6, quadVerts);
  if (opts.indexed) {
    const idxs = new Uint16Array([0, 1, 2, 3, 4, 5]);
    b.pushUploadIndices(GpuIndexFormat.Uint16, 6, new Uint8Array(idxs.buffer));
    b.pushDrawIndexed(GpuPrimitiveTopology.TriangleList, 6, 0, 0);
  } else {
    b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
  }
  b.pushCaptureVirtualRtt(
    1,
    0,
    opts.includeAsyncReadback ? CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK : 0,
    fbW,
    fbH,
  );
  b.pushEndPass();

  // Pass 1: VDP2 Composite (rt=0) across multiple blend modes (opaque, half-trans, additive, ratio_alpha, shadow)
  b.pushBeginPass(0, 3, 0xff101828, 1.0);
  b.pushSetViewport(0, 0, fbW, fbH, 0, 1);
  b.pushSetScissor(0, 0, fbW, fbH);

  const modes = [
    SATURN_BLEND_MODE.OPAQUE,
    SATURN_BLEND_MODE.HALF_TRANS,
    SATURN_BLEND_MODE.ADDITIVE,
    SATURN_BLEND_MODE.RATIO_ALPHA,
    SATURN_BLEND_MODE.SHADOW,
  ] as const;

  for (const mode of modes) {
    const s = createDefaultSaturnVdp1Slot0(1, fbW, fbH);
    s.viewportParams = [fbW, fbH, 1, smooth ? 1.0 : 0.0];
    s.clipRect = [0, 0, fbW, fbH];
    s.colorOffset = [0.02, 0.0, 0.0, 0.75];
    s.flagsExt = [SATURN_PASS_KIND.VDP2_COMPOSITE, mode, 0, 2];
    b.pushBindPipeline(
      ShaderPipelineId.SaturnVdp1,
      packSaturnVdp1BindFlags({
        blendMode: mode,
        passKind: SATURN_PASS_KIND.VDP2_COMPOSITE,
      }),
    );
    b.pushSetUniforms(0, packSaturnVdp1UniformSlot0(s));
    if (mode === SATURN_BLEND_MODE.RATIO_ALPHA) {
      b.pushBindVirtualRtt(0, 1);
      b.pushUploadVertices(
        SATURN_VDP1_VERTEX_STRIDE_BYTES,
        6,
        makeAxisAlignedQuad({
          x0: -1,
          y0: -1,
          x1: 1,
          y1: 1,
          texMode: SATURN_TEX_MODE.VDP1_RTT_BLIT,
          color: [0, 0, 0, 1],
        }),
      );
    } else {
      b.pushUploadVertices(
        SATURN_VDP1_VERTEX_STRIDE_BYTES,
        6,
        makeAxisAlignedQuad({
          x0: -0.5,
          y0: -0.5,
          x1: 0.5,
          y1: 0.5,
          texMode: SATURN_TEX_MODE.UNTEXTURED,
          meshFlags: mode === SATURN_BLEND_MODE.SHADOW ? SATURN_MESH_FLAG.SHADOW : 0,
          color: [0.3, 0.4, 0.5, 0.6],
        }),
      );
    }
    b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
  }
  b.pushEndPass();
  return b.toOwnedBytes();
}

test("Locked SHADER_SATURN_VDP1 WGP1 wire contract: ShaderPipelineId=6, 48B vertex, 64B Slot 0, 4-slot RTT pool", () => {
  assert.equal(ShaderPipelineId.SaturnVdp1, 6);
  assert.equal(SATURN_VDP1_BASE_WIDTH, 320);
  assert.equal(SATURN_VDP1_BASE_HEIGHT, 224);
  assert.equal(SATURN_VDP1_VERTEX_STRIDE_BYTES, 48);
  assert.equal(SATURN_VDP1_UNIFORM_SLOT0_BYTES, 64);
  assert.equal(SATURN_VIRTUAL_RTT_POOL_SIZE, 4);

  const uFlags =
    SATURN_UNIFORM_FLAG.CLIP_INSIDE |
    SATURN_UNIFORM_FLAG.VDP1_MESH_SMOOTH |
    SATURN_UNIFORM_FLAG.CRAM_SHADOW;
  const packed = packSaturnVdp1BindFlags({
    blendMode: SATURN_BLEND_MODE.RATIO_ALPHA,
    passKind: SATURN_PASS_KIND.VDP2_COMPOSITE,
    uniformFlags: uFlags,
  });
  const unpacked = unpackSaturnVdp1BindFlags(packed);
  assert.deepEqual(unpacked, {
    blendMode: SATURN_BLEND_MODE.RATIO_ALPHA,
    passKind: SATURN_PASS_KIND.VDP2_COMPOSITE,
    uniformFlags: uFlags,
  });

  const slot0In = createDefaultSaturnVdp1Slot0(3, 352, 240);
  slot0In.viewportParams = [352, 240, 3, 1.0];
  slot0In.clipRect = [10, 20, 340, 220];
  slot0In.colorOffset = [0.25, -0.15, 0.05, 0.5];
  slot0In.flagsExt = [
    SATURN_PASS_KIND.VDP2_COMPOSITE,
    SATURN_BLEND_MODE.ADDITIVE,
    uFlags,
    7,
  ];
  const slot0Bytes = packSaturnVdp1UniformSlot0(slot0In);
  assert.equal(slot0Bytes.byteLength, 64);
  const slot0Out = unpackSaturnVdp1UniformSlot0(slot0Bytes);
  assert.deepEqual(slot0Out.flagsExt, slot0In.flagsExt);
  assert.ok(Math.abs(slot0Out.viewportParams[0] - 352) < 1e-5);
  assert.ok(Math.abs(slot0Out.viewportParams[2] - 3) < 1e-5);
  assert.ok(Math.abs(slot0Out.clipRect[1] - 20) < 1e-5);
  assert.ok(Math.abs(slot0Out.colorOffset[1] - -0.15) < 1e-5);
  assert.ok(Math.abs(slot0Out.colorOffset[3] - 0.5) < 1e-5);

  assert.equal(resolveSaturnRttSlotIndex(1), 0);
  assert.equal(resolveSaturnRttSlotIndex(4), 3);
  assert.equal(resolveSaturnRttSlotIndex(5), 1);

  const stream = makeFullSaturnTestStream({ fbW: 352, fbH: 240 });
  assert.equal(detectGpuStreamPipeline(stream), ShaderPipelineId.SaturnVdp1);
  assert.deepEqual(detectSaturnDisplayDimensions(stream), { width: 352, height: 240 });
});

test("Saturn VDP1 WGSL & GLSL shader files stay byte-exact with saturn-vdp1-shaders.ts and satisfy structural contract", () => {
  const shaderDir = resolve(process.cwd(), "src/renderer/shaders");
  const wgslFile = readFileSync(resolve(shaderDir, "saturn_vdp1.wgsl"), "utf8");
  const glslFile = readFileSync(resolve(shaderDir, "saturn_vdp1.glsl"), "utf8");

  assert.equal(wgslFile, SATURN_VDP1_WGSL);
  assert.equal(glslFile, SATURN_VDP1_GLSL);

  assert.ok(wgslFile.startsWith("// SPDX-License-Identifier: MIT"));
  assert.ok(glslFile.startsWith("#version 300 es\n// SPDX-License-Identifier: MIT"));

  // WGSL contract checks
  assert.ok(SATURN_VDP1_WGSL.includes("struct SaturnVdp1UniformSlot0"));
  assert.ok(SATURN_VDP1_WGSL.includes("fn vs_saturn_vdp1("));
  assert.ok(SATURN_VDP1_WGSL.includes("fn fs_saturn_vdp1("));
  assert.ok(SATURN_VDP1_WGSL.includes("in.uv_q / max(in.q_persp, 0.000001)"));
  assert.ok(SATURN_VDP1_WGSL.includes("let depth_z = clamp(in.pos.z, 0.0, 1.0);"));
  assert.ok(SATURN_VDP1_WGSL.includes("out.pos = vec4<f32>(in.pos.x, in.pos.y, depth_z, 1.0);"));
  assert.ok(SATURN_VDP1_WGSL.includes("SATURN_VDP1") || SATURN_VDP1_WGSL.includes("vdp1"));
  assert.ok(SATURN_VDP1_COMPOSITE_WGSL.includes("fn fs_main("));

  // GLSL ES 3.00 vertex & fragment splits + top-left Y & RTT V-flip
  const glslVert = buildSaturnVdp1GlslVertexSource();
  const glslFrag = buildSaturnVdp1GlslFragmentSource();
  assert.ok(glslVert.startsWith("#version 300 es\n#define VERTEX_SHADER\n"));
  assert.ok(glslFrag.startsWith("#version 300 es\n"));
  assert.ok(!glslFrag.includes("#define VERTEX_SHADER"));
  assert.ok(glslFrag.includes("v_uv_q / max(v_q_persp, 0.000001)"));
  assert.ok(glslFrag.includes("tex_mode == 3u"), "GLSL fragment must V-flip VDP1 Virtual RTT tex_mode == 3");
  assert.ok(glslFrag.includes("top_y = max(0.0, target_h - gl_FragCoord.y)"));
  assert.ok(SATURN_VDP1_COMPOSITE_GLSL_FRAG.startsWith("#version 300 es\n"));
});

test("executeSaturnVdp1CpuReference: distorted-quad projective UV, Gouraud, half-lum, half-trans & color offset", () => {
  const fbW = 64;
  const fbH = 64;
  const texHash = 0x5341545445583031n;
  const tex = makeTwoToneTexture();

  // Compare uniform q=(1,1) vs distorted projective q=(0.25 top, 4.0 bottom) at vertical midpoint y=32:
  // With q_top=0.25, q_bot=4.0, linear interp at t=0.5 gives:
  //   v*q = 0.5*(0*0.25 + 1*4.0) = 2.0, q = 0.5*(0.25 + 4.0) = 2.125 -> v = 2.0 / 2.125 = 0.941 (blue bottom half!)
  // Whereas at y=16 (t=0.25): v*q = 0.25*4 = 1.0, q = 0.75*0.25 + 0.25*4 = 1.1875 -> v = 0.842 (still blue!)
  // Whereas uniform q=1 at y=16 (t=0.25): v = 0.25 (red top half!).
  const runCase = (qTop: number, qBottom: number, meshFlags: number, gouraud: readonly [number, number, number, number], offset: readonly [number, number, number, number]) => {
    const b = new GpuCommandStreamBuilder(4096);
    const s0 = createDefaultSaturnVdp1Slot0(1, fbW, fbH);
    s0.colorOffset = [offset[0], offset[1], offset[2], offset[3]];
    s0.flagsExt = [SATURN_PASS_KIND.DIRECT_PRESENT, SATURN_BLEND_MODE.OPAQUE, 0, 0];
    b.pushBeginPass(0, 3, 0xff000000, 1.0);
    b.pushBindPipeline(ShaderPipelineId.SaturnVdp1, packSaturnVdp1BindFlags({ passKind: SATURN_PASS_KIND.DIRECT_PRESENT }));
    b.pushSetViewport(0, 0, fbW, fbH, 0, 1);
    b.pushSetScissor(0, 0, fbW, fbH);
    b.pushUploadTexture(texHash, 4, 4, 0, 0, tex);
    b.pushBindTexture(0, texHash);
    b.pushSetUniforms(0, packSaturnVdp1UniformSlot0(s0));
    b.pushUploadVertices(
      SATURN_VDP1_VERTEX_STRIDE_BYTES,
      6,
      makeAxisAlignedQuad({
        x0: -1,
        y0: -1,
        x1: 1,
        y1: 1,
        texMode: SATURN_TEX_MODE.VDP1_TEXTURED,
        meshFlags,
        color: gouraud,
        qTop,
        qBottom,
      }),
    );
    b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    b.pushEndPass();
    return executeSaturnVdp1CpuReference(b.toOwnedBytes(), 1);
  };

  const affineRes = runCase(1.0, 1.0, 0, [0, 0, 0, 1], [0, 0, 0, 1]);
  const projRes = runCase(0.25, 4.0, 0, [0, 0, 0, 1], [0, 0, 0, 1]);
  const affineUpper = readRgba(affineRes.pixels, fbW, 32, 16);
  const projUpper = readRgba(projRes.pixels, fbW, 32, 16);
  assert.ok(affineUpper[0] > 200 && affineUpper[2] < 60, `Uniform q at y=16 should sample red top half, got ${affineUpper}`);
  assert.ok(projUpper[2] > 200 && projUpper[0] < 60, `Distorted q=(0.25,4.0) at y=16 should projectively sample blue bottom half, got ${projUpper}`);

  // Gouraud signed additive tint (+0.25 G) + Half-Luminance (*0.5) + Color Offset (+0.1 R)
  const gRes = runCase(
    1.0,
    1.0,
    SATURN_MESH_FLAG.GOURAUD | SATURN_MESH_FLAG.HALF_LUM,
    [0.0, 0.25, 0.0, 1.0],
    [0.1, 0.0, 0.0, 1.0],
  );
  // Base top pixel (240/255 ≈ 0.941, 32/255 ≈ 0.125, 32/255) -> half-lum -> (0.471, 0.063, 0.063)
  // -> +Gouraud (0, +0.25, 0) -> (0.471, 0.313, 0.063) -> +ColorOffset (+0.1, 0, 0) -> (0.571, 0.313, 0.063) ≈ (146, 80, 16)
  const gPx = readRgba(gRes.pixels, fbW, 32, 16);
  assert.ok(Math.abs(gPx[0] - 146) <= 4, `Expected R~146, got ${gPx[0]}`);
  assert.ok(Math.abs(gPx[1] - 80) <= 4, `Expected G~80, got ${gPx[1]}`);
  assert.ok(Math.abs(gPx[2] - 16) <= 4, `Expected B~16, got ${gPx[2]}`);
});

test("executeSaturnVdp1CpuReference: mesh checkerboard dither vs smooth 50% alpha, clipping windows, shadow & Virtual RTT 1x-4x", () => {
  const fbW = 64;
  const fbH = 64;

  // 1. Checkerboard dither vs Smooth 50% alpha
  const runMesh = (smooth: boolean) => {
    const b = new GpuCommandStreamBuilder(4096);
    const s0 = createDefaultSaturnVdp1Slot0(1, fbW, fbH);
    s0.viewportParams = [fbW, fbH, 1, smooth ? 1.0 : 0.0];
    s0.flagsExt = [
      SATURN_PASS_KIND.DIRECT_PRESENT,
      smooth ? SATURN_BLEND_MODE.RATIO_ALPHA : SATURN_BLEND_MODE.OPAQUE,
      smooth ? SATURN_UNIFORM_FLAG.VDP1_MESH_SMOOTH : 0,
      0,
    ];
    b.pushBeginPass(0, 3, 0xff000000, 1.0); // Black background
    b.pushBindPipeline(
      ShaderPipelineId.SaturnVdp1,
      packSaturnVdp1BindFlags({
        blendMode: smooth ? SATURN_BLEND_MODE.RATIO_ALPHA : SATURN_BLEND_MODE.OPAQUE,
        passKind: SATURN_PASS_KIND.DIRECT_PRESENT,
        uniformFlags: smooth ? SATURN_UNIFORM_FLAG.VDP1_MESH_SMOOTH : 0,
      }),
    );
    b.pushSetViewport(0, 0, fbW, fbH, 0, 1);
    b.pushSetScissor(0, 0, fbW, fbH);
    b.pushSetUniforms(0, packSaturnVdp1UniformSlot0(s0));
    b.pushUploadVertices(
      SATURN_VDP1_VERTEX_STRIDE_BYTES,
      6,
      makeAxisAlignedQuad({
        x0: -1,
        y0: -1,
        x1: 1,
        y1: 1,
        texMode: SATURN_TEX_MODE.UNTEXTURED,
        meshFlags: SATURN_MESH_FLAG.MESH_DITHER,
        color: [0.0, 1.0, 0.0, 1.0],
      }),
    );
    b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    b.pushEndPass();
    return executeSaturnVdp1CpuReference(b.toOwnedBytes(), 1);
  };

  const ditherRes = runMesh(false);
  const evenPx = readRgba(ditherRes.pixels, fbW, 20, 20); // (20+20)&1 == 0 -> kept
  const oddPx = readRgba(ditherRes.pixels, fbW, 21, 20); // (21+20)&1 == 1 -> discarded (stays black)
  assert.equal(evenPx[1], 255, "Even checkerboard pixel must be kept");
  assert.equal(oddPx[1], 0, "Odd checkerboard pixel must be discarded");

  const smoothRes = runMesh(true);
  const sEven = readRgba(smoothRes.pixels, fbW, 20, 20);
  const sOdd = readRgba(smoothRes.pixels, fbW, 21, 20);
  assert.ok(sEven[1] >= 120 && sEven[1] <= 135, `Smooth mesh even pixel should be ~50% green, got ${sEven}`);
  assert.ok(sOdd[1] >= 120 && sOdd[1] <= 135, `Smooth mesh odd pixel should be ~50% green, got ${sOdd}`);

  // 2. Clipping windows: clip_inside & clip_outside at 2x scale
  const runClip = (clipFlag: number) => {
    const b = new GpuCommandStreamBuilder(4096);
    const s0 = createDefaultSaturnVdp1Slot0(2, fbW, fbH);
    s0.clipRect = [16, 16, 48, 48];
    s0.flagsExt = [SATURN_PASS_KIND.DIRECT_PRESENT, SATURN_BLEND_MODE.OPAQUE, clipFlag, 0];
    b.pushBeginPass(0, 3, 0xff000000, 1.0);
    b.pushBindPipeline(
      ShaderPipelineId.SaturnVdp1,
      packSaturnVdp1BindFlags({ passKind: SATURN_PASS_KIND.DIRECT_PRESENT, uniformFlags: clipFlag }),
    );
    b.pushSetViewport(0, 0, fbW, fbH, 0, 1);
    b.pushSetScissor(0, 0, fbW, fbH);
    b.pushSetUniforms(0, packSaturnVdp1UniformSlot0(s0));
    b.pushUploadVertices(
      SATURN_VDP1_VERTEX_STRIDE_BYTES,
      6,
      makeAxisAlignedQuad({ x0: -1, y0: -1, x1: 1, y1: 1, color: [1, 1, 0, 1] }),
    );
    b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    b.pushEndPass();
    return executeSaturnVdp1CpuReference(b.toOwnedBytes(), 2);
  };

  const clipIn = runClip(SATURN_UNIFORM_FLAG.CLIP_INSIDE);
  assert.equal(clipIn.width, 128);
  assert.equal(clipIn.height, 128);
  assert.equal(readRgba(clipIn.pixels, 128, 64, 64)[0], 255, "Inside clip_rect must draw");
  assert.equal(readRgba(clipIn.pixels, 128, 8, 8)[0], 0, "Outside clip_rect must be clipped");

  const clipOut = runClip(SATURN_UNIFORM_FLAG.CLIP_OUTSIDE);
  assert.equal(readRgba(clipOut.pixels, 128, 64, 64)[0], 0, "Inside clip_outside must be discarded");
  assert.equal(readRgba(clipOut.pixels, 128, 8, 8)[0], 255, "Outside clip_outside must draw");

  // 3. Shadow sprite darkening (0.5x destination) & Additive blend
  const bBlend = new GpuCommandStreamBuilder(4096);
  const sBg = createDefaultSaturnVdp1Slot0(1, fbW, fbH);
  sBg.flagsExt = [SATURN_PASS_KIND.DIRECT_PRESENT, SATURN_BLEND_MODE.OPAQUE, 0, 0];
  bBlend.pushBeginPass(0, 3, 0xff000000, 1.0);
  bBlend.pushBindPipeline(ShaderPipelineId.SaturnVdp1, packSaturnVdp1BindFlags({ blendMode: SATURN_BLEND_MODE.OPAQUE }));
  bBlend.pushSetViewport(0, 0, fbW, fbH, 0, 1);
  bBlend.pushSetScissor(0, 0, fbW, fbH);
  bBlend.pushSetUniforms(0, packSaturnVdp1UniformSlot0(sBg));
  bBlend.pushUploadVertices(
    SATURN_VDP1_VERTEX_STRIDE_BYTES,
    6,
    makeAxisAlignedQuad({ x0: -1, y0: -1, x1: 1, y1: 1, color: [0.8, 0.4, 0.2, 1.0] }),
  );
  bBlend.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);

  // Shadow sprite over left half (darkens 0.8 -> 0.4)
  const sShad = createDefaultSaturnVdp1Slot0(1, fbW, fbH);
  sShad.flagsExt = [SATURN_PASS_KIND.DIRECT_PRESENT, SATURN_BLEND_MODE.SHADOW, 0, 0];
  bBlend.pushBindPipeline(ShaderPipelineId.SaturnVdp1, packSaturnVdp1BindFlags({ blendMode: SATURN_BLEND_MODE.SHADOW }));
  bBlend.pushSetUniforms(0, packSaturnVdp1UniformSlot0(sShad));
  bBlend.pushUploadVertices(
    SATURN_VDP1_VERTEX_STRIDE_BYTES,
    6,
    makeAxisAlignedQuad({
      x0: -1,
      y0: -1,
      x1: 0,
      y1: 1,
      meshFlags: SATURN_MESH_FLAG.SHADOW,
      color: [0, 0, 0, 0.5],
    }),
  );
  bBlend.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);

  // Additive sprite over right half (+0.2 R, +0.3 G -> 1.0, 0.7)
  const sAdd = createDefaultSaturnVdp1Slot0(1, fbW, fbH);
  sAdd.flagsExt = [SATURN_PASS_KIND.DIRECT_PRESENT, SATURN_BLEND_MODE.ADDITIVE, 0, 0];
  bBlend.pushBindPipeline(ShaderPipelineId.SaturnVdp1, packSaturnVdp1BindFlags({ blendMode: SATURN_BLEND_MODE.ADDITIVE }));
  bBlend.pushSetUniforms(0, packSaturnVdp1UniformSlot0(sAdd));
  bBlend.pushUploadVertices(
    SATURN_VDP1_VERTEX_STRIDE_BYTES,
    6,
    makeAxisAlignedQuad({ x0: 0, y0: -1, x1: 1, y1: 1, color: [0.2, 0.3, 0.0, 1.0] }),
  );
  bBlend.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
  bBlend.pushEndPass();

  const blendRes = executeSaturnVdp1CpuReference(bBlend.toOwnedBytes(), 1);
  const shadowed = readRgba(blendRes.pixels, fbW, 16, 32);
  const added = readRgba(blendRes.pixels, fbW, 48, 32);
  assert.ok(Math.abs(shadowed[0] - 102) <= 3, `Shadowed R should be ~102, got ${shadowed}`);
  assert.ok(Math.abs(shadowed[1] - 51) <= 3, `Shadowed G should be ~51, got ${shadowed}`);
  assert.ok(added[0] >= 250 && Math.abs(added[1] - 179) <= 4, `Additive RGB should be ~(255,179,51), got ${added}`);

  // 4. Virtual RTT 2-pass (`rt=1 -> rt=0`) compositing at 2x scale
  const rttStream = makeFullSaturnTestStream({ fbW: 64, fbH: 64, smoothMesh: true });
  const rttRes = executeSaturnVdp1CpuReference(rttStream, 2);
  assert.equal(rttRes.width, 128);
  assert.equal(rttRes.height, 128);
  assert.equal(rttRes.metrics.rttCaptures, 1);
  assert.equal(rttRes.metrics.rttBinds, 1);
  assert.ok(rttRes.metrics.drawCalls >= 6);
  const center = readRgba(rttRes.pixels, 128, 64, 64);
  assert.ok(center[0] + center[1] + center[2] > 40, `Composited Virtual RTT center pixel should be non-black: ${center}`);
});

function createMockWebGpuEnv() {
  const g = globalThis as Record<string, unknown>;
  const saved = {
    GPUShaderStage: g.GPUShaderStage,
    GPUBufferUsage: g.GPUBufferUsage,
    GPUTextureUsage: g.GPUTextureUsage,
    GPUMapMode: g.GPUMapMode,
  };
  g.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  g.GPUBufferUsage = {
    MAP_READ: 1,
    COPY_SRC: 4,
    COPY_DST: 8,
    INDEX: 16,
    VERTEX: 32,
    UNIFORM: 64,
    STORAGE: 128,
  };
  g.GPUTextureUsage = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 };
  g.GPUMapMode = { READ: 1 };

  const createdPipelines: string[] = [];
  const createdShaders: string[] = [];
  const createdBuffers: Array<{ label: string; destroyed: boolean }> = [];
  const vertexStrides: number[] = [];
  let copyTexToBufCount = 0;

  const makeTex = (label: string) => ({
    createView: () => ({ label: `${label}-view` }),
    destroy: () => {},
  });

  const device = {
    limits: { minUniformBufferOffsetAlignment: 256 },
    createBuffer: (desc: { label?: string; size: number }) => {
      const rec = { label: desc.label ?? "buf", destroyed: false };
      createdBuffers.push(rec);
      const backing = new ArrayBuffer(Math.min(desc.size, 4096));
      return {
        label: rec.label,
        destroy: () => {
          rec.destroyed = true;
        },
        mapAsync: async () => {},
        getMappedRange: () => backing,
        unmap: () => {},
      };
    },
    createTexture: (desc: { label?: string }) => makeTex(desc.label ?? "tex"),
    createSampler: (desc: { label?: string }) => ({ label: desc.label ?? "smp" }),
    createBindGroupLayout: (desc: { label?: string }) => ({ label: desc.label ?? "bgl" }),
    createBindGroup: (desc: { label?: string }) => ({ label: desc.label ?? "bg" }),
    createPipelineLayout: (desc: { label?: string }) => ({ label: desc.label ?? "pl-layout" }),
    createShaderModule: (desc: { label?: string }) => {
      createdShaders.push(desc.label ?? "mod");
      return { label: desc.label ?? "mod" };
    },
    createRenderPipeline: (desc: {
      label?: string;
      vertex?: { buffers?: Array<{ arrayStride?: number }> };
    }) => {
      const label = desc.label ?? "rp";
      createdPipelines.push(label);
      const stride = desc.vertex?.buffers?.[0]?.arrayStride;
      if (typeof stride === "number") vertexStrides.push(stride);
      return { label };
    },
    createCommandEncoder: () => ({
      clearBuffer: () => {},
      copyBufferToBuffer: () => {},
      beginRenderPass: () => ({
        setPipeline: () => {},
        setBindGroup: () => {},
        setVertexBuffer: () => {},
        setIndexBuffer: () => {},
        setViewport: () => {},
        setScissorRect: () => {},
        draw: () => {},
        drawIndexed: () => {},
        end: () => {},
      }),
      copyTextureToTexture: () => {},
      copyTextureToBuffer: () => {
        copyTexToBufCount++;
      },
      finish: () => ({}),
    }),
    queue: {
      writeBuffer: () => {},
      writeTexture: () => {},
      submit: () => {},
    },
    destroy: () => {},
  };

  const context = {
    configure: () => {},
    getCurrentTexture: () => makeTex("swapchain"),
  };
  const canvas = {
    width: 640,
    height: 448,
    getContext: (kind: string) => (kind === "webgpu" ? context : null),
  };

  const restore = () => {
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete g[k];
      else g[k] = v;
    }
  };

  return {
    device,
    canvas,
    createdPipelines,
    createdShaders,
    createdBuffers,
    vertexStrides,
    getCopyTexToBufCount: () => copyTexToBufCount,
    restore,
  };
}

test("WebGpuBackend & WebGl2Backend achieve full SHADER_SATURN_VDP1 parity (48B vertex, 64B Slot 0, 5 blend modes, Virtual RTT, dispose)", async () => {
  const stream = makeFullSaturnTestStream({
    fbW: 320,
    fbH: 224,
    smoothMesh: true,
    includeAsyncReadback: true,
    indexed: true,
  });

  // 1. WebGPU Backend
  const env = createMockWebGpuEnv();
  const nav = globalThis.navigator;
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      gpu: {
        requestAdapter: async () => ({ requestDevice: async () => env.device }),
        getPreferredCanvasFormat: () => "bgra8unorm",
      },
    },
  });

  try {
    const gpuBackend = await WebGpuBackend.create(env.canvas as unknown as HTMLCanvasElement);
    assert.ok(gpuBackend !== null);
    const gm = gpuBackend.executeGpuCommands(stream, 2, 1);
    assert.equal(gm.backend, "webgpu");
    assert.equal(gm.internalScale, 2);
    assert.equal(gm.targetWidth, 640);
    assert.equal(gm.targetHeight, 448);
    assert.equal(gm.rttCaptures, 1);
    assert.equal(gm.rttBinds, 1);
    assert.ok(gm.drawCalls >= 6);
    assert.ok(env.createdShaders.includes("wmul-saturn-vdp1-wgsl"));
    assert.ok(env.createdShaders.includes("wmul-saturn-vdp1-composite"));
    assert.ok(env.vertexStrides.includes(48), "WebGPU Saturn VDP1 pipeline must declare 48B vertex stride");
    assert.ok(env.createdPipelines.some((p) => p.startsWith("wmul-saturn-vdp1-triangle-list:")));
    assert.ok(env.getCopyTexToBufCount() >= 1, "Async Virtual RTT readback copy must be scheduled");

    const gp = gpuBackend.present2D(
      {
        displayId: 0,
        width: 320,
        height: 224,
        strideBytes: 320 * 4,
        format: "rgba8888",
        pixels: new Uint8Array(320 * 224 * 4),
        interlacedField: "progressive",
      },
      1,
    );
    assert.equal(gp.backend, "webgpu");

    gpuBackend.dispose();
    const satBufs = env.createdBuffers.filter((b) => b.label.startsWith("wmul-saturn-"));
    assert.ok(satBufs.length > 0 && satBufs.every((b) => b.destroyed), "All Saturn WebGPU buffers must be destroyed on dispose");
  } finally {
    Object.defineProperty(globalThis, "navigator", { configurable: true, value: nav });
    env.restore();
  }

  // 2. WebGL2 Backend
  const boundUboBlocks: string[] = [];
  const attribStrides: number[] = [];
  const boundFbos: unknown[] = [];
  let glDrawCalls = 0;
  let glBlitCalls = 0;
  let glBlendFuncs = 0;
  let glDeletedBuffers = 0;
  let glDeletedFbos = 0;

  const glStub: Record<string, unknown> = {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    TEXTURE_2D: 0x0de1,
    TEXTURE0: 0x84c0,
    RGBA8: 0x8058,
    RGBA: 0x1908,
    UNSIGNED_BYTE: 0x1401,
    UNSIGNED_SHORT: 0x1403,
    UNSIGNED_INT: 0x1405,
    FLOAT: 0x1406,
    CLAMP_TO_EDGE: 0x812f,
    NEAREST: 0x2600,
    LINEAR: 0x2601,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    UNPACK_ALIGNMENT: 0x0cf5,
    COLOR_BUFFER_BIT: 0x4000,
    DEPTH_BUFFER_BIT: 0x0100,
    DEPTH_TEST: 0x0b71,
    SCISSOR_TEST: 0x0c11,
    BLEND: 0x0be2,
    CULL_FACE: 0x0b44,
    ZERO: 0,
    ONE: 1,
    SRC_ALPHA: 0x0302,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    CONSTANT_COLOR: 0x8001,
    FUNC_ADD: 0x8006,
    TRIANGLES: 0x0004,
    TRIANGLE_STRIP: 0x0005,
    FRAMEBUFFER: 0x8d40,
    READ_FRAMEBUFFER: 0x8ca8,
    DRAW_FRAMEBUFFER: 0x8ca9,
    RENDERBUFFER: 0x8d41,
    DEPTH_COMPONENT24: 0x81a6,
    COLOR_ATTACHMENT0: 0x8ce0,
    DEPTH_ATTACHMENT: 0x8d00,
    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER: 0x8893,
    UNIFORM_BUFFER: 0x8a11,
    DYNAMIC_DRAW: 0x88e8,
    LEQUAL: 0x0203,
    createShader: () => ({}),
    shaderSource: () => {},
    compileShader: () => {},
    getShaderParameter: () => true,
    getShaderInfoLog: () => "",
    deleteShader: () => {},
    createProgram: () => ({}),
    attachShader: () => {},
    linkProgram: () => {},
    getProgramParameter: () => true,
    getProgramInfoLog: () => "",
    deleteProgram: () => {},
    getUniformLocation: () => ({}),
    getUniformBlockIndex: (_p: unknown, name: string) => {
      boundUboBlocks.push(name);
      return 0;
    },
    uniformBlockBinding: () => {},
    createVertexArray: () => ({}),
    bindVertexArray: () => {},
    deleteVertexArray: () => {},
    createBuffer: () => ({}),
    bindBuffer: () => {},
    bindBufferBase: () => {},
    bufferData: () => {},
    bufferSubData: () => {},
    deleteBuffer: () => {
      glDeletedBuffers++;
    },
    enableVertexAttribArray: () => {},
    vertexAttribPointer: (
      _idx: number,
      _size: number,
      _type: number,
      _norm: boolean,
      stride: number,
    ) => {
      attribStrides.push(stride);
    },
    createTexture: () => ({}),
    bindTexture: () => {},
    deleteTexture: () => {},
    activeTexture: () => {},
    texParameteri: () => {},
    pixelStorei: () => {},
    texImage2D: () => {},
    texSubImage2D: () => {},
    createFramebuffer: () => ({}),
    bindFramebuffer: (_target: number, fbo: unknown) => {
      boundFbos.push(fbo);
    },
    framebufferTexture2D: () => {},
    framebufferRenderbuffer: () => {},
    deleteFramebuffer: () => {
      glDeletedFbos++;
    },
    createRenderbuffer: () => ({}),
    bindRenderbuffer: () => {},
    renderbufferStorage: () => {},
    deleteRenderbuffer: () => {},
    blitFramebuffer: () => {
      glBlitCalls++;
    },
    viewport: () => {},
    scissor: () => {},
    depthRange: () => {},
    depthFunc: () => {},
    depthMask: () => {},
    cullFace: () => {},
    clearColor: () => {},
    clearDepth: () => {},
    clear: () => {},
    enable: () => {},
    disable: () => {},
    blendColor: () => {},
    blendFunc: () => {
      glBlendFuncs++;
    },
    blendFuncSeparate: () => {
      glBlendFuncs++;
    },
    blendEquationSeparate: () => {},
    useProgram: () => {},
    uniform1i: () => {},
    uniform1ui: () => {},
    uniform2f: () => {},
    uniform4f: () => {},
    drawArrays: () => {
      glDrawCalls++;
    },
    drawElements: () => {
      glDrawCalls++;
    },
    readPixels: () => {},
  };

  const glCanvas = {
    width: 640,
    height: 448,
    getContext: (kind: string) => (kind === "webgl2" ? glStub : null),
  };

  const glBackend = WebGl2Backend.create(glCanvas as unknown as HTMLCanvasElement);
  assert.ok(glBackend !== null);
  const lm = glBackend.executeGpuCommands(stream, 2, 1);
  assert.equal(lm.backend, "webgl2");
  assert.equal(lm.internalScale, 2);
  assert.equal(lm.targetWidth, 640);
  assert.equal(lm.targetHeight, 448);
  assert.equal(lm.rttCaptures, 1);
  assert.equal(lm.rttBinds, 1);
  assert.ok(lm.drawCalls >= 6);
  assert.ok(boundUboBlocks.includes("SaturnVdp1UniformSlot0"));
  assert.ok(attribStrides.includes(48), "WebGL2 Saturn VDP1 VAO must use 48B vertex stride");
  assert.ok(glDrawCalls >= 6);
  assert.ok(glBlendFuncs >= 4);
  assert.ok(new Set(boundFbos.filter((f) => f !== null)).size >= 2, "WebGL2 must bind distinct RTT and main FBOs");

  // Also test cross-target CaptureVirtualRtt (rt=0 -> rttId=2) to exercise blitFramebuffer
  const bBlit = new GpuCommandStreamBuilder(1024);
  bBlit.pushBeginPass(0, 3, 0xff000000, 1.0);
  bBlit.pushBindPipeline(ShaderPipelineId.SaturnVdp1, packSaturnVdp1BindFlags({}));
  bBlit.pushSetViewport(0, 0, 320, 224, 0, 1);
  bBlit.pushCaptureVirtualRtt(2, 0, 0, 320, 224);
  bBlit.pushEndPass();
  glBackend.executeGpuCommands(bBlit.toOwnedBytes(), 2, 2);
  assert.ok(glBlitCalls >= 1, "Cross-target CaptureVirtualRtt must invoke blitFramebuffer");

  const lp = glBackend.present2D(
    {
      displayId: 0,
      width: 320,
      height: 224,
      strideBytes: 320 * 4,
      format: "rgba8888",
      pixels: new Uint8Array(320 * 224 * 4),
      interlacedField: "progressive",
    },
    1,
  );
  assert.equal(lp.backend, "webgl2");
  glBackend.dispose();
  assert.ok(glDeletedBuffers >= 3 && glDeletedFbos >= 5, "WebGL2 dispose must free Saturn buffers and FBOs");
});

test("Phase 16 QA P3-2: WebGL2 Saturn async Virtual RTT gl.readPixels flips rows vertically to match WebGPU top-down orientation", async () => {
  // 1. Direct helper check (3 rows x 2 px)
  const sample = new Uint8Array([
    10, 11, 12, 255, 20, 21, 22, 255, // bottom row (y=0 in OpenGL)
    30, 31, 32, 255, 40, 41, 42, 255, // middle row
    50, 51, 52, 255, 60, 61, 62, 255, // top row (y=2 in OpenGL)
  ]);
  flipRgbaRowsVertically(sample, 2, 3);
  assert.deepEqual(Array.from(sample), [
    50, 51, 52, 255, 60, 61, 62, 255,
    30, 31, 32, 255, 40, 41, 42, 255,
    10, 11, 12, 255, 20, 21, 22, 255,
  ]);

  // 2. End-to-end WebGl2Backend Saturn CaptureVirtualRtt(ASYNC_CPU_READBACK) readback orientation check
  let readPixelsCount = 0;
  const glStub: Record<string, unknown> = {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    TEXTURE_2D: 0x0de1,
    TEXTURE0: 0x84c0,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    NEAREST: 0x2600,
    LINEAR: 0x2601,
    CLAMP_TO_EDGE: 0x812f,
    RGBA: 0x1908,
    RGBA8: 0x8058,
    UNSIGNED_BYTE: 0x1401,
    UNSIGNED_SHORT: 0x1403,
    UNSIGNED_INT: 0x1405,
    FLOAT: 0x1406,
    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER: 0x8893,
    UNIFORM_BUFFER: 0x8a11,
    DYNAMIC_DRAW: 0x88e8,
    FRAMEBUFFER: 0x8d40,
    READ_FRAMEBUFFER: 0x8ca8,
    DRAW_FRAMEBUFFER: 0x8ca9,
    COLOR_ATTACHMENT0: 0x8ce0,
    DEPTH_ATTACHMENT: 0x8d00,
    RENDERBUFFER: 0x8d41,
    DEPTH_COMPONENT24: 0x81a6,
    COLOR_BUFFER_BIT: 0x4000,
    DEPTH_BUFFER_BIT: 0x0100,
    TRIANGLES: 0x0004,
    TRIANGLE_STRIP: 0x0005,
    LINES: 0x0001,
    SCISSOR_TEST: 0x0c11,
    DEPTH_TEST: 0x0b71,
    CULL_FACE: 0x0b44,
    BLEND: 0x0be2,
    FUNC_ADD: 0x8006,
    ONE: 1,
    ZERO: 0,
    SRC_ALPHA: 0x0302,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    CONSTANT_COLOR: 0x8001,
    CONSTANT_ALPHA: 0x8003,
    ONE_MINUS_CONSTANT_ALPHA: 0x8004,
    LEQUAL: 0x0203,
    ALWAYS: 0x0207,
    BACK: 0x0405,
    FRONT: 0x0404,
    CCW: 0x0901,
    CW: 0x0900,
    createShader: () => ({}),
    shaderSource: () => {},
    compileShader: () => {},
    getShaderParameter: () => true,
    getShaderInfoLog: () => "",
    deleteShader: () => {},
    createProgram: () => ({}),
    attachShader: () => {},
    linkProgram: () => {},
    getProgramParameter: () => true,
    getProgramInfoLog: () => "",
    deleteProgram: () => {},
    getUniformLocation: () => ({}),
    getUniformBlockIndex: () => 0,
    uniformBlockBinding: () => {},
    createVertexArray: () => ({}),
    bindVertexArray: () => {},
    deleteVertexArray: () => {},
    enableVertexAttribArray: () => {},
    vertexAttribPointer: () => {},
    vertexAttribIPointer: () => {},
    createBuffer: () => ({}),
    bindBuffer: () => {},
    bindBufferBase: () => {},
    bufferData: () => {},
    bufferSubData: () => {},
    deleteBuffer: () => {},
    createTexture: () => ({}),
    activeTexture: () => {},
    bindTexture: () => {},
    deleteTexture: () => {},
    texParameteri: () => {},
    pixelStorei: () => {},
    texImage2D: () => {},
    texSubImage2D: () => {},
    createFramebuffer: () => ({}),
    bindFramebuffer: () => {},
    framebufferTexture2D: () => {},
    framebufferRenderbuffer: () => {},
    deleteFramebuffer: () => {},
    createRenderbuffer: () => ({}),
    bindRenderbuffer: () => {},
    renderbufferStorage: () => {},
    deleteRenderbuffer: () => {},
    blitFramebuffer: () => {},
    viewport: () => {},
    scissor: () => {},
    depthRange: () => {},
    depthFunc: () => {},
    depthMask: () => {},
    cullFace: () => {},
    clearColor: () => {},
    clearDepth: () => {},
    clear: () => {},
    enable: () => {},
    disable: () => {},
    blendColor: () => {},
    blendFunc: () => {},
    blendFuncSeparate: () => {},
    blendEquationSeparate: () => {},
    useProgram: () => {},
    uniform1i: () => {},
    uniform1ui: () => {},
    uniform2f: () => {},
    uniform4f: () => {},
    drawArrays: () => {},
    drawElements: () => {},
    readPixels: (
      _x: number,
      _y: number,
      w: number,
      h: number,
      _fmt: number,
      _type: number,
      out: Uint8Array,
    ) => {
      readPixelsCount++;
      // OpenGL bottom-up output: row 0 = bottom (red=0xAA), row h-1 = top (red=0x55)
      for (let y = 0; y < h; y++) {
        const tag = y === 0 ? 0xaa : y === h - 1 ? 0x55 : 0x22;
        const rowOff = y * w * 4;
        for (let x = 0; x < w; x++) {
          out[rowOff + x * 4] = tag;
          out[rowOff + x * 4 + 1] = y & 0xff;
          out[rowOff + x * 4 + 2] = 0x11;
          out[rowOff + x * 4 + 3] = 0xff;
        }
      }
    },
  };

  const glCanvas = {
    width: 320,
    height: 224,
    getContext: (kind: string) => (kind === "webgl2" ? glStub : null),
  };
  const glBackend = WebGl2Backend.create(glCanvas as unknown as HTMLCanvasElement);
  assert.ok(glBackend !== null);

  const b = new GpuCommandStreamBuilder(1024);
  b.pushBeginPass(0, 3, 0xff000000, 1.0);
  b.pushBindPipeline(ShaderPipelineId.SaturnVdp1, packSaturnVdp1BindFlags({}));
  b.pushSetViewport(0, 0, 320, 224, 0, 1);
  b.pushCaptureVirtualRtt(1, 0, CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK, 320, 224);
  b.pushEndPass();
  glBackend.executeGpuCommands(b.toOwnedBytes(), 1, 10);

  assert.equal(readPixelsCount, 0, "Async RTT readPixels must not block executeGpuCommands synchronously");
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(readPixelsCount, 1);

  const pixels = glBackend.getVirtualRttReadback(1);
  assert.ok(pixels !== null);
  assert.equal(pixels.byteLength, 320 * 224 * 4);
  // After vertical flip, top-down row 0 must be OpenGL's top row (0x55), and bottom row must be 0xAA!
  assert.equal(pixels[0], 0x55, "Top row (y=0) after flip must match top of OpenGL FBO");
  assert.equal(
    pixels[(224 - 1) * 320 * 4],
    0xaa,
    "Bottom row (y=h-1) after flip must match bottom of OpenGL FBO",
  );
  glBackend.dispose();
});
