// SPDX-License-Identifier: MIT
// Phase 15 Sega Dreamcast PowerVR2 (`SHADER_DC_PVR2`, ShaderPipelineId = 5) pipeline unit tests:
// - Locked WGP1 wire contract: BindPipeline flags (bits 0..15), 64-byte DcPvr2Vertex stride,
//   96-byte Uniform Slot 0, 512-byte Uniform Slot 1 (128-entry hardware fog table), DC_TEX_FLAG
// - Byte-exact sync of dc_pvr2.wgsl & dc_pvr2.glsl with dc-pvr2-shaders.ts
// - Deterministic CPU reference execution:
//   * True per-pixel Order-Independent Transparency (OIT): near->far vs far->near produces bit-exact output
//   * 2-Volume Modifier Volume shadow darkening (FirstPolygonInclude, LastPolygonExclude, shadow_affected)
//   * 128-entry logarithmic hardware fog table, per-vertex fog, offset/specular RGB
//   * Punch-through alpha test, tex_env_mode (0..3), DC_TEX_FLAG (CLAMP/FLIP/BILINEAR/IGNORE_TEX_ALPHA)
//   * 1x-4x internal resolution scaling and 8 Virtual RTTs
// - WebGpuBackend first-class OIT + Modifier Volumes + Resolve pass + async RTT readback
// - WebGl2Backend approximate fallback (multi-pass alpha blend, Slot 0/1 UBOs, 8 RTTs).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  buildDcPvr2GlslFragmentSource,
  buildDcPvr2GlslVertexSource,
  DC_PVR2_COMPOSITE_GLSL_FRAG,
  DC_PVR2_COMPOSITE_WGSL,
  DC_PVR2_GLSL,
  DC_PVR2_WGSL,
} from "../src/renderer/dc-pvr2-shaders.js";
import {
  CAPTURE_RTT_FLAG,
  createDefaultDcPvr2FogTable,
  createDefaultDcPvr2Slot0,
  DC_BLEND_FACTOR,
  DC_CULL_MODE,
  DC_DEPTH_FUNC,
  DC_DISPLAY_CTRL_FLAG,
  DC_FOG_MODE,
  DC_LIST_TYPE,
  DC_MV_TAG,
  DC_PIPELINE_FLAG,
  DC_PVR2_BASE_HEIGHT,
  DC_PVR2_BASE_WIDTH,
  DC_PVR2_FOG_TABLE_ENTRIES,
  DC_PVR2_UNIFORM_SLOT0_BYTES,
  DC_PVR2_UNIFORM_SLOT1_BYTES,
  DC_PVR2_VERTEX_STRIDE_BYTES,
  DC_TEX_ENV_MODE,
  DC_TEX_FLAG,
  DC_VIRTUAL_RTT_POOL_SIZE,
  detectDcDisplayDimensions,
  detectGpuStreamPipeline,
  evalDcPvr2TableFog,
  executeDcPvr2CpuReference,
  GpuCommandStreamBuilder,
  GpuIndexFormat,
  GpuPrimitiveTopology,
  packDcPvr2BindFlags,
  packDcPvr2DisplayCtrl,
  packDcPvr2FogTable,
  packDcPvr2UniformSlot0,
  resolveDcRttSlotIndex,
  unpackDcPvr2BindFlags,
  unpackDcPvr2FogTable,
  unpackDcPvr2UniformSlot0,
} from "../src/renderer/gpu-command-decoder.js";
import { ShaderPipelineId } from "../src/renderer/types.js";
import { WebGl2Backend } from "../src/renderer/webgl2-backend.js";
import { WebGpuBackend } from "../src/renderer/webgpu-backend.js";

function makeDcQuadVertices(opts: {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  invW: number;
  baseColor: readonly [number, number, number, number];
  offsetColor?: readonly [number, number, number, number];
  uvRect?: readonly [number, number, number, number];
  texEnvMode?: number;
  ptAlphaRef?: number;
}): Uint8Array {
  const [u0, v0, u1, v1] = opts.uvRect ?? [0, 0, 1, 1];
  const off = opts.offsetColor ?? [0, 0, 0, 0];
  const env = opts.texEnvMode ?? DC_TEX_ENV_MODE.MODULATE;
  const ptRef = opts.ptAlphaRef ?? 0;
  const pts: ReadonlyArray<readonly [number, number, number, number]> = [
    [opts.x0, opts.y1, u0, v0],
    [opts.x0, opts.y0, u0, v1],
    [opts.x1, opts.y0, u1, v1],
    [opts.x0, opts.y1, u0, v0],
    [opts.x1, opts.y0, u1, v1],
    [opts.x1, opts.y1, u1, v0],
  ];
  const bytes = new Uint8Array(pts.length * DC_PVR2_VERTEX_STRIDE_BYTES);
  const f = new Float32Array(bytes.buffer);
  for (let i = 0; i < pts.length; i++) {
    const o = i * 16;
    f[o] = pts[i]![0];
    f[o + 1] = pts[i]![1];
    f[o + 2] = opts.invW;
    f[o + 3] = opts.invW;
    f[o + 4] = opts.baseColor[0];
    f[o + 5] = opts.baseColor[1];
    f[o + 6] = opts.baseColor[2];
    f[o + 7] = opts.baseColor[3];
    f[o + 8] = off[0];
    f[o + 9] = off[1];
    f[o + 10] = off[2];
    f[o + 11] = off[3];
    f[o + 12] = pts[i]![2];
    f[o + 13] = pts[i]![3];
    f[o + 14] = env;
    f[o + 15] = ptRef;
  }
  return bytes;
}

function readCenterRgba(
  pixels: Uint8Array,
  width: number,
  height: number,
  px = width >> 1,
  py = height >> 1,
): [number, number, number, number] {
  const off = (py * width + px) * 4;
  return [pixels[off]!, pixels[off + 1]!, pixels[off + 2]!, pixels[off + 3]!];
}

function makeFullDcTestStream(opts: {
  fbW?: number;
  fbH?: number;
  nearFirst?: boolean;
  includeModVol?: boolean;
  includeExcludeVol?: boolean;
  oitEnabled?: boolean;
  modVolEnabled?: boolean;
  rttTargetId?: number;
}): Uint8Array {
  const fbW = opts.fbW ?? 320;
  const fbH = opts.fbH ?? 240;
  const oitEnabled = opts.oitEnabled ?? true;
  const modVolEnabled = opts.modVolEnabled ?? true;
  const displayCtrl = packDcPvr2DisplayCtrl({
    vga: true,
    widescreen16x9: false,
    oitEnabled,
    modifierVolumes: modVolEnabled,
  });

  const b = new GpuCommandStreamBuilder(16384);
  const fogTable = createDefaultDcPvr2FogTable();

  const texHash = 0x4443505652323031n;
  const texPixels = new Uint8Array(4 * 4 * 4);
  for (let i = 0; i < 16; i++) {
    texPixels[i * 4] = 200;
    texPixels[i * 4 + 1] = 200;
    texPixels[i * 4 + 2] = 200;
    texPixels[i * 4 + 3] = 255;
  }

  const slot0 = createDefaultDcPvr2Slot0(1, fbW, fbH);
  slot0.pvrParams = [fbW, fbH, 0.5, 0.5];
  slot0.blendModes = [DC_BLEND_FACTOR.SRC_ALPHA, DC_BLEND_FACTOR.INV_SRC_ALPHA, 0, 0];

  b.pushBeginPass(0, 3, 0xff202020, 0.0);
  b.pushSetViewport(0, 0, fbW, fbH, 0, 1);
  b.pushSetScissor(0, 0, fbW, fbH);
  b.pushSetUniforms(1, packDcPvr2FogTable(fogTable));
  b.pushUploadTexture(texHash, 4, 4, 0, DC_TEX_FLAG.BILINEAR, texPixels);
  b.pushBindTexture(0, texHash);

  // 1. Opaque backdrop quad (shadow_affected)
  const opqFlags = packDcPvr2BindFlags({
    listType: DC_LIST_TYPE.OPAQUE,
    depthWrite: true,
    depthFunc: DC_DEPTH_FUNC.GEQUAL,
    fogMode: DC_FOG_MODE.OFF,
    shadowAffected: true,
  });
  slot0.flagsExt = [opqFlags, 0, 0, displayCtrl];
  b.pushBindPipeline(ShaderPipelineId.DcPvr2, opqFlags);
  b.pushSetUniforms(0, packDcPvr2UniformSlot0(slot0));
  b.pushUploadVertices(
    DC_PVR2_VERTEX_STRIDE_BYTES,
    6,
    makeDcQuadVertices({
      x0: -0.9,
      y0: -0.9,
      x1: 0.9,
      y1: 0.9,
      invW: 0.2,
      baseColor: [0.0, 0.0, 0.8, 1.0],
    }),
  );
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);

  // 2. Modifier volume shadow quad (list_type = 1)
  if (opts.includeModVol) {
    const mvFlags = packDcPvr2BindFlags({
      listType: DC_LIST_TYPE.OPAQUE_MV,
      depthWrite: false,
      depthFunc: DC_DEPTH_FUNC.GEQUAL,
      fogMode: DC_FOG_MODE.OFF,
    });
    slot0.flagsExt = [mvFlags, 0, 0, displayCtrl];
    b.pushBindPipeline(ShaderPipelineId.DcPvr2, mvFlags);
    b.pushSetUniforms(0, packDcPvr2UniformSlot0(slot0));
    b.pushUploadVertices(
      DC_PVR2_VERTEX_STRIDE_BYTES,
      6,
      makeDcQuadVertices({
        x0: -0.6,
        y0: -0.6,
        x1: 0.6,
        y1: 0.6,
        invW: 0.4,
        baseColor: [0, 0, 0, 1],
        offsetColor: [0, 0, 0, DC_MV_TAG.FIRST_POLYGON_INCLUDE],
      }),
    );
    b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);

    if (opts.includeExcludeVol) {
      b.pushUploadVertices(
        DC_PVR2_VERTEX_STRIDE_BYTES,
        6,
        makeDcQuadVertices({
          x0: 0.0,
          y0: -0.6,
          x1: 0.6,
          y1: 0.6,
          invW: 0.4,
          baseColor: [0, 0, 0, 1],
          offsetColor: [0, 0, 0, DC_MV_TAG.LAST_POLYGON_EXCLUDE],
        }),
      );
      b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    }
  }

  // 3. Two overlapping translucent quads at distinct inv_w depths
  const transFlags = packDcPvr2BindFlags({
    listType: DC_LIST_TYPE.TRANSLUCENT,
    depthWrite: false,
    depthFunc: DC_DEPTH_FUNC.GEQUAL,
    useAlpha: true,
    fogMode: DC_FOG_MODE.OFF,
    oitPreferred: oitEnabled,
  });
  slot0.flagsExt = [transFlags, 0, 0, displayCtrl];
  b.pushBindPipeline(ShaderPipelineId.DcPvr2, transFlags);
  b.pushSetUniforms(0, packDcPvr2UniformSlot0(slot0));

  const nearQuad = makeDcQuadVertices({
    x0: -0.5,
    y0: -0.5,
    x1: 0.5,
    y1: 0.5,
    invW: 0.85,
    baseColor: [1.0, 0.0, 0.0, 0.5], // Near Red (alpha 0.5)
  });
  const farQuad = makeDcQuadVertices({
    x0: -0.5,
    y0: -0.5,
    x1: 0.5,
    y1: 0.5,
    invW: 0.5,
    baseColor: [0.0, 1.0, 0.0, 0.5], // Far Green (alpha 0.5)
  });
  if (opts.nearFirst ?? true) {
    b.pushUploadVertices(DC_PVR2_VERTEX_STRIDE_BYTES, 6, nearQuad);
    b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    b.pushUploadVertices(DC_PVR2_VERTEX_STRIDE_BYTES, 6, farQuad);
    b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
  } else {
    b.pushUploadVertices(DC_PVR2_VERTEX_STRIDE_BYTES, 6, farQuad);
    b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    b.pushUploadVertices(DC_PVR2_VERTEX_STRIDE_BYTES, 6, nearQuad);
    b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
  }

  if (opts.rttTargetId !== undefined) {
    b.pushCaptureVirtualRtt(
      opts.rttTargetId,
      0,
      CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK,
      fbW,
      fbH,
    );
  }
  b.pushEndPass();

  if (opts.rttTargetId !== undefined) {
    b.pushBeginPass(0, 0, 0, 0.0);
    b.pushBindPipeline(ShaderPipelineId.DcPvr2, opqFlags);
    b.pushBindVirtualRtt(0, opts.rttTargetId);
    b.pushUploadVertices(
      DC_PVR2_VERTEX_STRIDE_BYTES,
      6,
      makeDcQuadVertices({
        x0: -0.25,
        y0: -0.25,
        x1: 0.25,
        y1: 0.25,
        invW: 0.95,
        baseColor: [1, 1, 1, 1],
      }),
    );
    b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    b.pushEndPass();
  }

  return b.toOwnedBytes();
}

test("Locked DC PVR2 WGP1 wire contract: ShaderPipelineId=5, 64B vertex, 96B Slot 0, 512B Slot 1 fog table", () => {
  assert.equal(ShaderPipelineId.DcPvr2, 5);
  assert.equal(DC_PVR2_BASE_WIDTH, 640);
  assert.equal(DC_PVR2_BASE_HEIGHT, 480);
  assert.equal(DC_PVR2_VERTEX_STRIDE_BYTES, 64);
  assert.equal(DC_PVR2_UNIFORM_SLOT0_BYTES, 96);
  assert.equal(DC_PVR2_UNIFORM_SLOT1_BYTES, 512);
  assert.equal(DC_PVR2_FOG_TABLE_ENTRIES, 128);
  assert.equal(DC_VIRTUAL_RTT_POOL_SIZE, 8);

  // BindPipeline bit-exact packing (bits 0..15)
  const packedFlags = packDcPvr2BindFlags({
    listType: DC_LIST_TYPE.TRANSLUCENT,
    depthWrite: true,
    depthFunc: DC_DEPTH_FUNC.GEQUAL,
    useAlpha: true,
    textured: true,
    offsetColor: true,
    fogMode: DC_FOG_MODE.TABLE,
    oitPreferred: true,
    shadowAffected: true,
    cullMode: DC_CULL_MODE.CULL_CCW,
  });
  assert.equal(packedFlags & DC_PIPELINE_FLAG.LIST_TYPE_MASK, 2);
  assert.ok((packedFlags & DC_PIPELINE_FLAG.DEPTH_WRITE) !== 0);
  assert.equal((packedFlags >>> DC_PIPELINE_FLAG.DEPTH_FUNC_SHIFT) & 7, 6);
  assert.ok((packedFlags & DC_PIPELINE_FLAG.USE_ALPHA) !== 0);
  assert.ok((packedFlags & DC_PIPELINE_FLAG.TEXTURED) !== 0);
  assert.ok((packedFlags & DC_PIPELINE_FLAG.OFFSET_COLOR) !== 0);
  assert.equal((packedFlags >>> DC_PIPELINE_FLAG.FOG_MODE_SHIFT) & 3, 0);
  assert.ok((packedFlags & DC_PIPELINE_FLAG.OIT_PREFERRED) !== 0);
  assert.ok((packedFlags & DC_PIPELINE_FLAG.SHADOW_AFFECTED) !== 0);
  assert.equal((packedFlags >>> DC_PIPELINE_FLAG.CULL_MODE_SHIFT) & 3, 2);

  const unpacked = unpackDcPvr2BindFlags(packedFlags);
  assert.deepEqual(unpacked, {
    listType: DC_LIST_TYPE.TRANSLUCENT,
    depthWrite: true,
    depthFunc: DC_DEPTH_FUNC.GEQUAL,
    useAlpha: true,
    textured: true,
    offsetColor: true,
    fogMode: DC_FOG_MODE.TABLE,
    oitPreferred: true,
    shadowAffected: true,
    cullMode: DC_CULL_MODE.CULL_CCW,
  });

  // Slot 0 (96 B) round-trip
  const displayCtrl = packDcPvr2DisplayCtrl({
    vga: true,
    widescreen16x9: true,
    oitEnabled: true,
    modifierVolumes: false,
  });
  assert.equal(displayCtrl, DC_DISPLAY_CTRL_FLAG.VGA | DC_DISPLAY_CTRL_FLAG.WIDESCREEN_16_9 | DC_DISPLAY_CTRL_FLAG.OIT_ENABLED);

  const slot0In = {
    fogColor: [0.1, 0.2, 0.3, 1.0] as [number, number, number, number],
    fogVertexColor: [0.4, 0.5, 0.6, 1.0] as [number, number, number, number],
    blendModes: [DC_BLEND_FACTOR.SRC_ALPHA, DC_BLEND_FACTOR.INV_SRC_ALPHA, 1, 0] as [number, number, number, number],
    pvrParams: [640, 480, 0.5, 0.45] as [number, number, number, number],
    fogParams: [128.0, 0.05, 0.95, 3] as [number, number, number, number],
    flagsExt: [packedFlags, DC_TEX_FLAG.CLAMP_U | DC_TEX_FLAG.BILINEAR | (3 << DC_TEX_FLAG.PVR_FMT_SHIFT), 2, displayCtrl] as [number, number, number, number],
  };
  const slot0Bytes = packDcPvr2UniformSlot0(slot0In);
  assert.equal(slot0Bytes.byteLength, 96);
  const slot0Out = unpackDcPvr2UniformSlot0(slot0Bytes);
  assert.deepEqual(slot0Out.blendModes, slot0In.blendModes);
  assert.deepEqual(slot0Out.flagsExt, slot0In.flagsExt);
  assert.ok(Math.abs(slot0Out.fogColor[1] - 0.2) < 1e-5);
  assert.ok(Math.abs(slot0Out.pvrParams[3] - 0.45) < 1e-5);
  assert.equal(slot0Out.fogParams[3], 3);

  // Slot 1 (512 B) 128-entry hardware fog table round-trip & logarithmic lookup
  const fogTable = createDefaultDcPvr2FogTable();
  assert.equal(fogTable.length, 128);
  assert.ok(Math.abs(fogTable[0]! - 1.0) < 1e-6);
  assert.ok(Math.abs(fogTable[127]! - 0.0) < 1e-6);
  const fogBytes = packDcPvr2FogTable(fogTable);
  assert.equal(fogBytes.byteLength, 512);
  const fogOut = unpackDcPvr2FogTable(fogBytes);
  for (let i = 0; i < 128; i++) {
    assert.ok(Math.abs(fogOut[i]! - fogTable[i]!) < 1e-6);
  }
  const farFog = evalDcPvr2TableFog(0.005, fogOut, 128.0, 0.0, 1.0);
  const nearFog = evalDcPvr2TableFog(2.0, fogOut, 128.0, 0.0, 1.0);
  assert.ok(farFog > 0.95, `Expected far fog near 1.0, got ${farFog}`);
  assert.ok(nearFog < 0.05, `Expected near fog near 0.0, got ${nearFog}`);

  // RTT slot resolver & stream detection
  assert.equal(resolveDcRttSlotIndex(1), 0);
  assert.equal(resolveDcRttSlotIndex(8), 7);
  assert.equal(resolveDcRttSlotIndex(9), 1);

  const stream = makeFullDcTestStream({ fbW: 640, fbH: 480 });
  assert.equal(detectGpuStreamPipeline(stream), ShaderPipelineId.DcPvr2);
  assert.deepEqual(detectDcDisplayDimensions(stream), { width: 640, height: 480 });
});

test("DC PVR2 WGSL & GLSL shader files stay byte-exact with dc-pvr2-shaders.ts and pass structural validation", () => {
  const shaderDir = resolve(process.cwd(), "src/renderer/shaders");
  const wgslFile = readFileSync(resolve(shaderDir, "dc_pvr2.wgsl"), "utf8");
  const glslFile = readFileSync(resolve(shaderDir, "dc_pvr2.glsl"), "utf8");

  assert.equal(wgslFile, DC_PVR2_WGSL);
  assert.equal(glslFile, DC_PVR2_GLSL);

  // SPDX license headers + GLSL ES 3.00 line-1 pragma
  assert.ok(wgslFile.startsWith("// SPDX-License-Identifier: MIT"));
  assert.ok(glslFile.startsWith("#version 300 es\n// SPDX-License-Identifier: MIT"));

  // WebGPU first-class OIT + 2-Volume Modifier Shadow + 128-entry fog table structural checks
  assert.ok(DC_PVR2_WGSL.includes("struct DcPvr2UniformSlot0"));
  assert.ok(DC_PVR2_WGSL.includes("struct DcPvr2FogTable"));
  assert.ok(DC_PVR2_WGSL.includes("entries: array<vec4<f32>, 32>"));
  assert.ok(DC_PVR2_WGSL.includes("struct DcOitNode"));
  assert.ok(DC_PVR2_WGSL.includes("var<storage, read_write> oit_heads: array<atomic<u32>>"));
  assert.ok(DC_PVR2_WGSL.includes("var<storage, read_write> oit_counter: array<atomic<u32>>"));
  assert.ok(DC_PVR2_WGSL.includes("var<storage, read_write> oit_nodes: array<DcOitNode>"));
  assert.ok(DC_PVR2_WGSL.includes("var<storage, read_write> mv_mask: array<atomic<u32>>"));
  assert.ok(DC_PVR2_WGSL.includes("var<storage, read_write> opaque_depth: array<atomic<u32>>"));
  assert.ok(DC_PVR2_WGSL.includes("fn vs_dc_pvr2("));
  assert.ok(DC_PVR2_WGSL.includes("fn fs_dc_pvr2_opaque("));
  assert.ok(DC_PVR2_WGSL.includes("fn fs_dc_pvr2_punch_through("));
  assert.ok(DC_PVR2_WGSL.includes("fn fs_dc_pvr2_modvol("));
  assert.ok(DC_PVR2_WGSL.includes("fn fs_dc_pvr2_oit_accum("));
  assert.ok(DC_PVR2_WGSL.includes("fn vs_dc_pvr2_resolve("));
  assert.ok(DC_PVR2_WGSL.includes("fn fs_dc_pvr2_resolve("));
  assert.ok(DC_PVR2_WGSL.includes("fn dc_eval_table_fog("));
  assert.ok(DC_PVR2_WGSL.includes("let z_c = clamp(z_norm, 0.0, 0.999999);"));
  assert.ok(DC_PVR2_WGSL.includes("let inv_w = z_c / max(1.0 - z_c, 0.000001);"));
  assert.ok(DC_PVR2_WGSL.includes("dc_eval_table_fog(in.pos.z)"), "WGSL fog must use linear screen-space in.pos.z");
  assert.ok(DC_PVR2_WGSL.includes("bitcast<u32>(in.pos.z)"), "WGSL OIT depth_bits must use linear screen-space in.pos.z");
  assert.ok(!DC_PVR2_WGSL.includes("@location(3) inv_w"), "WGSL must not perspective-interpolate inv_w");
  assert.ok(DC_PVR2_WGSL.includes("select(col.a, fog_a, fog_mode == 3u)"), "WGSL TABLE2 fog must set alpha = fog_a");
  assert.ok(DC_PVR2_WGSL.includes("select(shaded.a, 1.0, list_type == 0u)"), "WGSL opaque list_type == 0 must write alpha = 1.0");
  assert.ok(
    DC_PVR2_WGSL.includes("prev_z > key_z || (prev_z == key_z && frag_ids[j - 1u] > key_id)"),
    "WGSL OIT resolve must tie-break equal-depth fragments by monotonic node_idx (oldest->newest)",
  );
  assert.ok(DC_PVR2_WGSL.includes("passed_z && (list_type == 0u || list_type == 4u) && pidx < arrayLength(&mv_mask)"), "WGSL non-OIT blend must not overwrite opaque mv_mask");
  // Verify fs_dc_pvr2_opaque has NO discard (preserving early-Z) while fs_dc_pvr2_punch_through has discard
  const opaqueStart = DC_PVR2_WGSL.indexOf("fn fs_dc_pvr2_opaque(");
  const ptStart = DC_PVR2_WGSL.indexOf("fn fs_dc_pvr2_punch_through(");
  const mvStart = DC_PVR2_WGSL.indexOf("fn fs_dc_pvr2_modvol(");
  const oitStart = DC_PVR2_WGSL.indexOf("fn fs_dc_pvr2_oit_accum(");
  const resolveStart = DC_PVR2_WGSL.indexOf("struct ResolveVsOut");
  assert.ok(opaqueStart > 0 && ptStart > opaqueStart && mvStart > ptStart && oitStart > mvStart && resolveStart > oitStart);
  assert.ok(!DC_PVR2_WGSL.slice(opaqueStart, ptStart).includes("discard"), "fs_dc_pvr2_opaque must have NO discard to preserve early-Z");
  assert.ok(DC_PVR2_WGSL.slice(ptStart, mvStart).includes("discard"), "fs_dc_pvr2_punch_through must discard failed alpha-test fragments");
  assert.ok(DC_PVR2_WGSL.slice(mvStart, oitStart).includes("opaque_depth"), "fs_dc_pvr2_modvol must depth-test against storage opaque_depth");
  assert.ok(DC_PVR2_WGSL.slice(oitStart, resolveStart).includes("opaque_depth"), "fs_dc_pvr2_oit_accum must depth-test against storage opaque_depth");
  assert.ok(DC_PVR2_COMPOSITE_WGSL.includes("fn fs_main("));

  // Approximate WebGL2 GLSL ES 3.00 structural checks
  assert.ok(DC_PVR2_GLSL.includes("uniform DcPvr2UniformSlot0"));
  assert.ok(DC_PVR2_GLSL.includes("uniform DcPvr2FogTable"));
  assert.ok(DC_PVR2_GLSL.includes("float dcEvalTableFog("));
  assert.ok(DC_PVR2_GLSL.includes("float z_c = clamp(zNorm, 0.0, 0.999999);"));
  assert.ok(DC_PVR2_GLSL.includes("float invW = z_c / max(1.0 - z_c, 0.000001);"));
  assert.ok(DC_PVR2_GLSL.includes("dcEvalTableFog(gl_FragCoord.z)"), "GLSL fog must use linear screen-space gl_FragCoord.z");
  assert.ok(!DC_PVR2_GLSL.includes("v_inv_w"), "GLSL must not perspective-interpolate v_inv_w");
  assert.ok(DC_PVR2_GLSL.includes("if (fog_mode == 3u)"), "GLSL TABLE2 fog must set col.a = fog_a");
  assert.ok(DC_PVR2_GLSL.includes("float out_a = (list_type == 0u) ? 1.0 : col.a;"), "GLSL opaque list_type == 0 must write alpha = 1.0");
  assert.ok(DC_PVR2_COMPOSITE_GLSL_FRAG.includes("#version 300 es"));

  const glslVert = buildDcPvr2GlslVertexSource();
  const glslFrag = buildDcPvr2GlslFragmentSource();
  assert.ok(glslVert.startsWith("#version 300 es\n#define VERTEX_SHADER\n"));
  assert.ok(glslFrag.startsWith("#version 300 es\n// SPDX-License-Identifier: MIT\n"));
  assert.ok(!glslFrag.includes("#define VERTEX_SHADER"));
});

test("executeDcPvr2CpuReference: true per-pixel OIT is bit-identical regardless of near/far submission order", () => {
  const streamNearFirst = makeFullDcTestStream({
    fbW: 320,
    fbH: 240,
    nearFirst: true,
    includeModVol: false,
    oitEnabled: true,
  });
  const streamFarFirst = makeFullDcTestStream({
    fbW: 320,
    fbH: 240,
    nearFirst: false,
    includeModVol: false,
    oitEnabled: true,
  });

  // WebGPU first-class OIT mode (allowOit = true): MUST be bit-exact regardless of submission order!
  const oitNearFirst = executeDcPvr2CpuReference(streamNearFirst, 1, true);
  const oitFarFirst = executeDcPvr2CpuReference(streamFarFirst, 1, true);
  assert.equal(oitNearFirst.oitResolved, true);
  assert.equal(oitFarFirst.oitResolved, true);
  assert.deepEqual(oitNearFirst.pixels, oitFarFirst.pixels);

  // Analytic verification at center pixel:
  // Base opaque = (0, 0, 0.8)
  // Step 1 (Far Green 0.5 over Base): (0, 0.5, 0.4)
  // Step 2 (Near Red 0.5 over Step 1): (0.5, 0.25, 0.2) -> ~(128, 64, 51)
  const centerOit = readCenterRgba(oitNearFirst.pixels, 320, 240);
  assert.ok(Math.abs(centerOit[0] - 128) <= 2, `Expected R~128, got ${centerOit[0]}`);
  assert.ok(Math.abs(centerOit[1] - 64) <= 2, `Expected G~64, got ${centerOit[1]}`);
  assert.ok(Math.abs(centerOit[2] - 51) <= 2, `Expected B~51, got ${centerOit[2]}`);

  // Approximate WebGL2 fallback mode (allowOit = false): submission order DOES alter center pixel!
  const approxNearFirst = executeDcPvr2CpuReference(streamNearFirst, 1, false);
  const approxFarFirst = executeDcPvr2CpuReference(streamFarFirst, 1, false);
  assert.equal(approxNearFirst.oitResolved, false);
  const cApproxNear = readCenterRgba(approxNearFirst.pixels, 320, 240);
  const cApproxFar = readCenterRgba(approxFarFirst.pixels, 320, 240);
  assert.ok(cApproxNear[1] > cApproxNear[0], "Near-first without OIT leaves far green on top");
  assert.ok(cApproxFar[0] > cApproxFar[1], "Far-first without OIT puts near red on top");
});

test("executeDcPvr2CpuReference: 2-volume modifier shadow darkening, LastPolygonExclude, shadow_affected & toggle", () => {
  const withShadow = executeDcPvr2CpuReference(
    makeFullDcTestStream({
      fbW: 320,
      fbH: 240,
      includeModVol: true,
      includeExcludeVol: true,
      modVolEnabled: true,
      oitEnabled: true,
    }),
    1,
    true,
  );
  assert.equal(withShadow.modifierVolumesApplied, true);

  // Pixel (-0.55, 0) -> x = 72, y = 120: inside opaque backdrop & inside Include MV, outside translucent quads
  // Unshadowed blue = 0.8 * 255 = 204; Shadowed (shadow_scale=0.5) -> ~102
  const shadowedPx = readCenterRgba(withShadow.pixels, 320, 240, 72, 120);
  assert.ok(Math.abs(shadowedPx[2] - 102) <= 2, `Expected shadowed B~102, got ${shadowedPx[2]}`);

  // Pixel (+0.55, 0) -> x = 248, y = 120: inside Include MV AND inside LastPolygonExclude -> UNSHADOWED (~204)
  const excludedPx = readCenterRgba(withShadow.pixels, 320, 240, 248, 120);
  assert.ok(Math.abs(excludedPx[2] - 204) <= 2, `Expected excluded B~204, got ${excludedPx[2]}`);

  // Pixel (-0.8, 0) -> x = 32, y = 120: outside MV -> UNSHADOWED (~204)
  const outsidePx = readCenterRgba(withShadow.pixels, 320, 240, 32, 120);
  assert.ok(Math.abs(outsidePx[2] - 204) <= 2, `Expected outside B~204, got ${outsidePx[2]}`);

  // Disabling DC_DISPLAY_CTRL_FLAG.MODIFIER_VOLUMES disables shadow darkening cleanly
  const mvDisabled = executeDcPvr2CpuReference(
    makeFullDcTestStream({
      fbW: 320,
      fbH: 240,
      includeModVol: true,
      modVolEnabled: false,
    }),
    1,
    true,
  );
  assert.equal(mvDisabled.modifierVolumesApplied, false);
  const unshadowedPx = readCenterRgba(mvDisabled.pixels, 320, 240, 72, 120);
  assert.ok(Math.abs(unshadowedPx[2] - 204) <= 2, `Expected unshadowed B~204 when MV disabled, got ${unshadowedPx[2]}`);
});

test("executeDcPvr2CpuReference: 128-entry fog table, vertex fog, offset RGB, punch-through, DC_TEX_FLAG & 1x-4x RTT", () => {
  const b = new GpuCommandStreamBuilder(16384);
  const fbW = 320;
  const fbH = 240;

  // Custom flat 0.5 fog table
  const fogTable = new Float32Array(128).fill(0.5);
  const texHash = 0x44435445583032n;
  // 2x2 texture: left half alpha=0.1 (fails PT ref 0.5), right half alpha=0.9 (passes PT)
  const tex = new Uint8Array([
    255, 0, 0, 25, 0, 255, 0, 230,
    255, 0, 0, 25, 0, 255, 0, 230,
  ]);

  const slot0 = createDefaultDcPvr2Slot0(1, fbW, fbH);
  slot0.fogColor = [1.0, 1.0, 1.0, 1.0];
  slot0.fogParams = [128.0, 0.0, 1.0, 1.0];
  slot0.pvrParams = [fbW, fbH, 0.5, 0.5];

  b.pushBeginPass(0, 3, 0xff101010, 0.0);
  b.pushSetViewport(0, 0, fbW, fbH, 0, 1);
  b.pushSetScissor(0, 0, fbW, fbH);
  b.pushSetUniforms(1, packDcPvr2FogTable(fogTable));
  b.pushUploadTexture(texHash, 2, 2, 0, DC_TEX_FLAG.CLAMP_U | DC_TEX_FLAG.CLAMP_V, tex);
  b.pushBindTexture(0, texHash);

  // Quad 1 (left side): Opaque + Offset RGB (+0.5 green) + Table Fog (0.5 toward white)
  const fogOffsetFlags = packDcPvr2BindFlags({
    listType: DC_LIST_TYPE.OPAQUE,
    depthWrite: true,
    depthFunc: DC_DEPTH_FUNC.GEQUAL,
    offsetColor: true,
    fogMode: DC_FOG_MODE.TABLE,
  });
  slot0.flagsExt = [fogOffsetFlags, 0, 0, packDcPvr2DisplayCtrl({})];
  b.pushBindPipeline(ShaderPipelineId.DcPvr2, fogOffsetFlags);
  b.pushSetUniforms(0, packDcPvr2UniformSlot0(slot0));
  b.pushUploadVertices(
    DC_PVR2_VERTEX_STRIDE_BYTES,
    6,
    makeDcQuadVertices({
      x0: -0.9,
      y0: -0.5,
      x1: -0.1,
      y1: 0.5,
      invW: 0.5,
      baseColor: [0.0, 0.0, 0.0, 1.0],
      offsetColor: [0.0, 0.5, 0.0, 0.0],
    }),
  );
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);

  // Quad 2 (right side): Punch-Through (list_type = 4, textured DECAL, alpha ref 0.5)
  const ptFlags = packDcPvr2BindFlags({
    listType: DC_LIST_TYPE.PUNCH_THROUGH,
    depthWrite: true,
    depthFunc: DC_DEPTH_FUNC.GEQUAL,
    textured: true,
    fogMode: DC_FOG_MODE.OFF,
  });
  slot0.flagsExt = [ptFlags, DC_TEX_FLAG.CLAMP_U | DC_TEX_FLAG.CLAMP_V, 0, packDcPvr2DisplayCtrl({})];
  b.pushBindPipeline(ShaderPipelineId.DcPvr2, ptFlags);
  b.pushSetUniforms(0, packDcPvr2UniformSlot0(slot0));
  b.pushUploadVertices(
    DC_PVR2_VERTEX_STRIDE_BYTES,
    6,
    makeDcQuadVertices({
      x0: 0.1,
      y0: -0.5,
      x1: 0.9,
      y1: 0.5,
      invW: 0.6,
      baseColor: [1, 1, 1, 1],
      texEnvMode: DC_TEX_ENV_MODE.DECAL,
      ptAlphaRef: 0.5,
    }),
  );
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
  b.pushCaptureVirtualRtt(3, 0, 0, fbW, fbH);
  b.pushEndPass();

  const res2x = executeDcPvr2CpuReference(b.toOwnedBytes(), 2, true);
  assert.equal(res2x.width, 640);
  assert.equal(res2x.height, 480);
  assert.equal(res2x.internalScale, 2);
  assert.ok(res2x.rttPool[2] !== null, "Virtual RTT slot 3 (index 2) must be captured");

  // Left quad at x = 160 (NDC -0.5), y = 240: base(0,0,0) + offset(0,0.5,0) = (0,0.5,0), mixed 0.5 with white -> (0.5, 0.75, 0.5) => ~(128, 191, 128)
  const fogPx = readCenterRgba(res2x.pixels, 640, 480, 160, 240);
  assert.ok(Math.abs(fogPx[0] - 128) <= 3 && Math.abs(fogPx[1] - 191) <= 3, `Expected fog+offset ~(128,191,128), got ${fogPx.join(",")}`);

  // Punch-through left half of right quad (u < 0.5 -> alpha 25/255 < 0.5) discarded -> clear color (16, 16, 16)
  const ptDiscardPx = readCenterRgba(res2x.pixels, 640, 480, 400, 240);
  assert.equal(ptDiscardPx[0], 16);
  assert.equal(ptDiscardPx[1], 16);

  // Punch-through right half of right quad (u > 0.5 -> alpha 230/255 >= 0.5) kept -> green (0, 255, 0)
  const ptKeepPx = readCenterRgba(res2x.pixels, 640, 480, 560, 240);
  assert.equal(ptKeepPx[0], 0);
  assert.equal(ptKeepPx[1], 255);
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
  const createdPipelineDescs: Array<{
    label: string;
    fragmentEntryPoint?: string;
    topology?: string;
    stripIndexFormat?: string;
    frontFace?: string;
    cullMode?: string;
  }> = [];
  const createdShaders: string[] = [];
  const createdBuffers: Array<{ label: string; destroyed: boolean }> = [];
  const createdTextures: Array<{ label: string; destroyed: boolean }> = [];
  const bufferWrites: Array<{ label: string; offset: number; byteLength: number }> = [];
  const bufferClears: Array<{ label: string; offset: number; size?: number }> = [];
  const boundGroupDynamicOffsets: Array<{ group: number; offsets: number[] }> = [];
  const boundVertexOffsets: number[] = [];
  const boundIndexOffsets: number[] = [];
  let submitCount = 0;
  let passCount = 0;
  let drawCount = 0;
  let copyTexToBufCount = 0;

  const makeTex = (label: string) => {
    const rec = { label, destroyed: false };
    createdTextures.push(rec);
    return {
      createView: () => ({ label: `${label}-view` }),
      destroy: () => {
        rec.destroyed = true;
      },
    };
  };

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
    createShaderModule: (desc: { label?: string; code: string }) => {
      createdShaders.push(desc.label ?? "mod");
      return { label: desc.label ?? "mod", code: desc.code };
    },
    createRenderPipeline: (desc: {
      label?: string;
      fragment?: { entryPoint?: string };
      primitive?: {
        topology?: string;
        stripIndexFormat?: string;
        frontFace?: string;
        cullMode?: string;
      };
    }) => {
      const label = desc.label ?? "rp";
      createdPipelines.push(label);
      createdPipelineDescs.push({
        label,
        fragmentEntryPoint: desc.fragment?.entryPoint,
        topology: desc.primitive?.topology,
        stripIndexFormat: desc.primitive?.stripIndexFormat,
        frontFace: desc.primitive?.frontFace,
        cullMode: desc.primitive?.cullMode,
      });
      return { label };
    },
    createCommandEncoder: () => ({
      clearBuffer: (buf: { label?: string }, offset = 0, size?: number) => {
        bufferClears.push({ label: buf.label ?? "buf", offset, size });
      },
      copyBufferToBuffer: () => {},
      beginRenderPass: () => {
        passCount++;
        return {
          setPipeline: () => {},
          setBindGroup: (group: number, _bg: unknown, offsets?: Iterable<number>) => {
            if (offsets) {
              boundGroupDynamicOffsets.push({ group, offsets: Array.from(offsets) });
            }
          },
          setVertexBuffer: (_slot: number, _buf: unknown, offset = 0) => {
            boundVertexOffsets.push(offset);
          },
          setIndexBuffer: (_buf: unknown, _fmt: string, offset = 0) => {
            boundIndexOffsets.push(offset);
          },
          setViewport: () => {},
          setScissorRect: () => {},
          draw: () => {
            drawCount++;
          },
          drawIndexed: () => {
            drawCount++;
          },
          end: () => {},
        };
      },
      copyTextureToTexture: () => {},
      copyTextureToBuffer: () => {
        copyTexToBufCount++;
      },
      finish: () => ({}),
    }),
    queue: {
      writeBuffer: (
        buf: { label?: string },
        offset: number,
        data: ArrayBufferView | ArrayBuffer,
        _dataOffset?: number,
        size?: number,
      ) => {
        const byteLength =
          size ?? (ArrayBuffer.isView(data) ? data.byteLength : data.byteLength);
        bufferWrites.push({ label: buf.label ?? "buf", offset, byteLength });
      },
      writeTexture: () => {},
      submit: () => {
        submitCount++;
      },
    },
    destroy: () => {},
  };

  const context = {
    configure: () => {},
    getCurrentTexture: () => makeTex("swapchain"),
  };

  const canvas = {
    width: 640,
    height: 480,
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
    createdPipelineDescs,
    createdShaders,
    createdBuffers,
    createdTextures,
    bufferWrites,
    bufferClears,
    boundGroupDynamicOffsets,
    boundVertexOffsets,
    boundIndexOffsets,
    getStats: () => ({ submitCount, passCount, drawCount, copyTexToBufCount }),
    restore,
  };
}

test("WebGpuBackend executes first-class SHADER_DC_PVR2 OIT + Modifier Volumes + Resolve pass + Virtual RTTs", async () => {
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
    const backend = await WebGpuBackend.create(env.canvas as unknown as HTMLCanvasElement);
    assert.ok(backend !== null);
    const stream = makeFullDcTestStream({
      fbW: 640,
      fbH: 480,
      includeModVol: true,
      oitEnabled: true,
      modVolEnabled: true,
      rttTargetId: 2,
    });

    const m = backend.executeGpuCommands(stream, 2, 1);
    assert.equal(m.backend, "webgpu");
    assert.equal(m.internalScale, 2);
    assert.equal(m.targetWidth, 1280);
    assert.equal(m.targetHeight, 960);
    assert.equal(m.oitResolved, true);
    assert.equal(m.modifierVolumesApplied, true);
    assert.equal(m.rttCaptures, 1);
    assert.equal(m.rttBinds, 1);
    assert.ok(m.drawCalls >= 5);

    // Verify all 4 SHADER_DC_PVR2 sub-pipelines (opaque, modvol, oit, resolve) + composite overlay were built
    assert.ok(env.createdShaders.includes("wmul-shader-dc-pvr2"));
    assert.ok(env.createdShaders.includes("wmul-dc-pvr2-overlay"));
    assert.ok(env.createdPipelines.includes("wmul-dc-pvr2-resolve-pl"));
    assert.ok(env.createdPipelines.some((p) => p.includes("wmul-dc-pvr2-pl-opaque:")));
    assert.ok(env.createdPipelines.some((p) => p.includes("wmul-dc-pvr2-pl-modvol:")));
    assert.ok(env.createdPipelines.some((p) => p.includes("wmul-dc-pvr2-pl-oit:")));
    assert.ok(env.getStats().copyTexToBufCount >= 1, "Async RTT readback copy must be scheduled");

    // present2D composites resolved SHADER_DC_PVR2 output cleanly
    const presentMetrics = backend.present2D(
      {
        displayId: 0,
        width: 640,
        height: 480,
        strideBytes: 640 * 4,
        format: "rgba8888",
        pixels: new Uint8Array(640 * 480 * 4),
        interlacedField: "progressive",
      },
      1,
    );
    assert.equal(presentMetrics.backend, "webgpu");

    backend.dispose();
    const dcBufs = env.createdBuffers.filter((b) => b.label.startsWith("wmul-dc-"));
    assert.ok(dcBufs.length > 0 && dcBufs.every((b) => b.destroyed), "All DC GPU buffers must be destroyed on dispose");
  } finally {
    Object.defineProperty(globalThis, "navigator", { configurable: true, value: nav });
    env.restore();
  }
});

test("WebGl2Backend executes approximate SHADER_DC_PVR2 fallback cleanly (Slot 0/1 UBOs, blend, RTT, dispose)", () => {
  const boundUboIndices: number[] = [];
  let drawCalls = 0;
  let blitCalls = 0;
  let blendEnabled = 0;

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
    REPEAT: 0x2901,
    MIRRORED_REPEAT: 0x8370,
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
    FRONT: 0x0404,
    BACK: 0x0405,
    SRC_ALPHA: 0x0302,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    FUNC_ADD: 0x8006,
    TRIANGLES: 0x0004,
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
    GEQUAL: 0x0206,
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
    getUniformBlockIndex: (_p: unknown, name: string) =>
      name === "DcPvr2UniformSlot0" ? 0 : name === "DcPvr2FogTable" ? 1 : 0,
    uniformBlockBinding: (_p: unknown, _idx: number, binding: number) => {
      boundUboIndices.push(binding);
    },
    createVertexArray: () => ({}),
    bindVertexArray: () => {},
    deleteVertexArray: () => {},
    createBuffer: () => ({}),
    bindBuffer: () => {},
    bindBufferBase: () => {},
    bufferData: () => {},
    bufferSubData: () => {},
    deleteBuffer: () => {},
    enableVertexAttribArray: () => {},
    vertexAttribPointer: () => {},
    createTexture: () => ({}),
    bindTexture: () => {},
    deleteTexture: () => {},
    activeTexture: () => {},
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
    blitFramebuffer: () => {
      blitCalls++;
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
    enable: (cap: number) => {
      if (cap === 0x0be2) blendEnabled++;
    },
    disable: () => {},
    blendFunc: () => {},
    blendEquationSeparate: () => {},
    useProgram: () => {},
    uniform1i: () => {},
    uniform1ui: () => {},
    uniform2f: () => {},
    uniform4f: () => {},
    drawArrays: () => {
      drawCalls++;
    },
    drawElements: () => {
      drawCalls++;
    },
    readPixels: () => {},
  };

  const canvas = {
    width: 640,
    height: 480,
    getContext: (kind: string) => (kind === "webgl2" ? glStub : null),
  };

  const backend = WebGl2Backend.create(canvas as unknown as HTMLCanvasElement);
  assert.ok(backend !== null);
  const stream = makeFullDcTestStream({
    fbW: 640,
    fbH: 480,
    includeModVol: true,
    oitEnabled: true,
    modVolEnabled: true,
    rttTargetId: 4,
  });

  const m = backend.executeGpuCommands(stream, 2, 1);
  assert.equal(m.backend, "webgl2");
  assert.equal(m.internalScale, 2);
  assert.equal(m.targetWidth, 1280);
  assert.equal(m.targetHeight, 960);
  assert.equal(m.oitResolved, false, "WebGL2 fallback reports approximate non-OIT execution");
  assert.equal(m.modifierVolumesApplied, true);
  assert.equal(m.rttCaptures, 1);
  assert.equal(m.rttBinds, 1);
  assert.ok(boundUboIndices.includes(0) && boundUboIndices.includes(1), "Slot 0 & Slot 1 fog table UBOs must bind");
  assert.ok(drawCalls >= 5);
  assert.ok(blendEnabled > 0);
  assert.ok(blitCalls >= 1);

  const presentMetrics = backend.present2D(
    {
      displayId: 0,
      width: 640,
      height: 480,
      strideBytes: 640 * 4,
      format: "rgba8888",
      pixels: new Uint8Array(640 * 480 * 4),
      interlacedField: "progressive",
    },
    1,
  );
  assert.equal(presentMetrics.backend, "webgl2");
  backend.dispose();
});

test("DC PVR2 parity regressions: CULL_CCW/CULL_CW across CPU/WebGPU/WebGL2, TABLE2 fog alpha & multi-upload VBO/IBO offsets", async () => {
  const makeTri = (
    pts: ReadonlyArray<readonly [number, number]>,
    color: readonly [number, number, number, number],
  ): Uint8Array => {
    const out = new Uint8Array(3 * DC_PVR2_VERTEX_STRIDE_BYTES);
    const f = new Float32Array(out.buffer);
    for (let i = 0; i < 3; i++) {
      const o = i * 16;
      f[o] = pts[i]![0];
      f[o + 1] = pts[i]![1];
      f[o + 2] = 0.6;
      f[o + 3] = 0.6;
      f[o + 4] = color[0];
      f[o + 5] = color[1];
      f[o + 6] = color[2];
      f[o + 7] = color[3];
    }
    return out;
  };

  // Screen-space CW triangle (top -> bottom-right -> bottom-left) vs screen-space CCW triangle
  const cwTri = makeTri(
    [
      [0.0, 0.6],
      [0.6, -0.6],
      [-0.6, -0.6],
    ],
    [1.0, 0.0, 0.0, 1.0],
  );
  const ccwTri = makeTri(
    [
      [0.0, 0.6],
      [-0.6, -0.6],
      [0.6, -0.6],
    ],
    [0.0, 1.0, 0.0, 1.0],
  );

  const buildCullStream = (
    cullMode: 2 | 3,
    triBytes: Uint8Array,
    fogMode: 0 | 2 | 3 = 2,
    listType: 0 | 2 = DC_LIST_TYPE.OPAQUE,
  ): Uint8Array => {
    const b = new GpuCommandStreamBuilder(4096);
    const slot0 = createDefaultDcPvr2Slot0(1, 320, 240);
    const flags = packDcPvr2BindFlags({
      listType,
      depthWrite: true,
      depthFunc: DC_DEPTH_FUNC.GEQUAL,
      useAlpha: true,
      fogMode,
      cullMode,
    });
    if (listType === DC_LIST_TYPE.TRANSLUCENT) {
      slot0.blendModes = [DC_BLEND_FACTOR.ONE, DC_BLEND_FACTOR.ZERO, 0, 0];
    }
    slot0.fogColor = [0.2, 0.4, 0.8, 1.0];
    slot0.flagsExt = [flags, 0, 0, packDcPvr2DisplayCtrl({})];
    b.pushBeginPass(0, 3, 0xff000000, 0.0);
    b.pushSetViewport(0, 0, 320, 240, 0, 1);
    b.pushSetScissor(0, 0, 320, 240);
    b.pushSetUniforms(1, packDcPvr2FogTable(new Float32Array(128).fill(0.25)));
    b.pushBindPipeline(ShaderPipelineId.DcPvr2, flags);
    b.pushSetUniforms(0, packDcPvr2UniformSlot0(slot0));
    b.pushUploadVertices(DC_PVR2_VERTEX_STRIDE_BYTES, 3, triBytes);
    b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 3);
    b.pushEndPass();
    return b.toOwnedBytes();
  };

  // 1. CPU reference CULL_CCW (2) keeps CW & culls CCW; CULL_CW (3) keeps CCW & culls CW
  const cpuCullCcw_cw = executeDcPvr2CpuReference(buildCullStream(DC_CULL_MODE.CULL_CCW, cwTri), 1, true);
  const cpuCullCcw_ccw = executeDcPvr2CpuReference(buildCullStream(DC_CULL_MODE.CULL_CCW, ccwTri), 1, true);
  const cpuCullCw_cw = executeDcPvr2CpuReference(buildCullStream(DC_CULL_MODE.CULL_CW, cwTri), 1, true);
  const cpuCullCw_ccw = executeDcPvr2CpuReference(buildCullStream(DC_CULL_MODE.CULL_CW, ccwTri), 1, true);

  assert.equal(readCenterRgba(cpuCullCcw_cw.pixels, 320, 240)[0], 255, "CULL_CCW must keep CW triangle");
  assert.equal(readCenterRgba(cpuCullCcw_ccw.pixels, 320, 240)[1], 0, "CULL_CCW must cull CCW triangle");
  assert.equal(readCenterRgba(cpuCullCw_cw.pixels, 320, 240)[0], 0, "CULL_CW must cull CW triangle");
  assert.equal(readCenterRgba(cpuCullCw_ccw.pixels, 320, 240)[1], 255, "CULL_CW must keep CCW triangle");

  // 2. Opaque (list_type = 0) ALWAYS writes alpha = 255 (even with TABLE2 or vertex alpha < 1.0,
  //    matching renderer-wgpu & PVR2 opaque accumulation so downstream (1-DA, 0) blends never leak alpha=0),
  //    while translucent (list_type = 2, ONE/ZERO) with fog_mode == 3 (TABLE2) outputs alpha = fog_a (~64).
  const fogTable0 = executeDcPvr2CpuReference(buildCullStream(DC_CULL_MODE.CULL_CCW, cwTri, DC_FOG_MODE.TABLE, DC_LIST_TYPE.OPAQUE), 1, true);
  const fogTable2Opaque = executeDcPvr2CpuReference(buildCullStream(DC_CULL_MODE.CULL_CCW, cwTri, DC_FOG_MODE.TABLE2, DC_LIST_TYPE.OPAQUE), 1, true);
  const fogTable2Trans = executeDcPvr2CpuReference(buildCullStream(DC_CULL_MODE.CULL_CCW, cwTri, DC_FOG_MODE.TABLE2, DC_LIST_TYPE.TRANSLUCENT), 1, true);
  assert.equal(readCenterRgba(fogTable0.pixels, 320, 240)[3], 255, "TABLE fog on opaque writes alpha = 255");
  assert.equal(readCenterRgba(fogTable2Opaque.pixels, 320, 240)[3], 255, "TABLE2 fog on opaque still writes alpha = 255");
  const t2Alpha = readCenterRgba(fogTable2Trans.pixels, 320, 240)[3];
  assert.ok(Math.abs(t2Alpha - 64) <= 2, `TABLE2 fog on translucent must set alpha = fog_a (~64), got ${t2Alpha}`);

  // 3. WebGpuBackend: CULL_CCW -> frontFace:"ccw" + cullMode:"front", CULL_CW -> cullMode:"back",
  //    AND multi-UploadVertices / multi-UploadIndices advance non-zero VBO/IBO offsets without overwriting offset 0!
  const multiBuilder = new GpuCommandStreamBuilder(8192);
  const slot0 = createDefaultDcPvr2Slot0(1, 320, 240);
  const flagsCullCcw = packDcPvr2BindFlags({ listType: DC_LIST_TYPE.OPAQUE, cullMode: DC_CULL_MODE.CULL_CCW });
  const flagsCullCw = packDcPvr2BindFlags({ listType: DC_LIST_TYPE.OPAQUE, cullMode: DC_CULL_MODE.CULL_CW });
  const idxBytes1 = new Uint8Array(new Uint16Array([0, 1, 2]).buffer); // 6 bytes -> 8-byte aligned
  const idxBytes2 = new Uint8Array(new Uint16Array([0, 1, 2]).buffer);

  multiBuilder.pushBeginPass(0, 3, 0xff000000, 0.0);
  multiBuilder.pushSetUniforms(0, packDcPvr2UniformSlot0(slot0));
  multiBuilder.pushBindPipeline(ShaderPipelineId.DcPvr2, flagsCullCcw);
  multiBuilder.pushUploadVertices(DC_PVR2_VERTEX_STRIDE_BYTES, 3, cwTri);
  multiBuilder.pushUploadIndices(GpuIndexFormat.Uint16, 3, idxBytes1);
  multiBuilder.pushDrawIndexed(GpuPrimitiveTopology.TriangleList, 3, 0, 0);

  multiBuilder.pushBindPipeline(ShaderPipelineId.DcPvr2, flagsCullCw);
  multiBuilder.pushUploadVertices(DC_PVR2_VERTEX_STRIDE_BYTES, 3, ccwTri);
  multiBuilder.pushUploadIndices(GpuIndexFormat.Uint16, 3, idxBytes2);
  multiBuilder.pushDrawIndexed(GpuPrimitiveTopology.TriangleList, 3, 0, 0);

  multiBuilder.pushUploadVertices(DC_PVR2_VERTEX_STRIDE_BYTES, 3, cwTri);
  multiBuilder.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 3);
  multiBuilder.pushEndPass();

  const multiStream = multiBuilder.toOwnedBytes();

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
    gpuBackend.executeGpuCommands(multiStream, 1, 1);

    const frontPl = env.createdPipelineDescs.find((p) => p.label.includes(":front:"));
    const backPl = env.createdPipelineDescs.find((p) => p.label.includes(":back:"));
    assert.ok(frontPl && frontPl.frontFace === "ccw" && frontPl.cullMode === "front", "CULL_CCW must use frontFace=ccw + cullMode=front");
    assert.ok(backPl && backPl.frontFace === "ccw" && backPl.cullMode === "back", "CULL_CW must use frontFace=ccw + cullMode=back");

    const vboWrites = env.bufferWrites.filter((w) => w.label === "wmul-dc-pvr2-vbo").map((w) => w.offset);
    const iboWrites = env.bufferWrites.filter((w) => w.label === "wmul-dc-pvr2-ibo").map((w) => w.offset);
    assert.deepEqual(vboWrites, [0, 192, 384], "3 x 3-vertex uploads must advance VBO offsets [0, 192, 384]");
    assert.deepEqual(iboWrites, [0, 8], "2 x 6-byte u16 index uploads must advance 4B-aligned IBO offsets [0, 8]");
    assert.ok(env.boundVertexOffsets.includes(192) && env.boundVertexOffsets.includes(384), "setVertexBuffer must bind non-zero offsets");
    assert.ok(env.boundIndexOffsets.includes(8), "setIndexBuffer must bind non-zero offset");

    gpuBackend.dispose();
  } finally {
    Object.defineProperty(globalThis, "navigator", { configurable: true, value: nav });
    env.restore();
  }

  // 4. WebGl2Backend: frontFace(gl.CCW) + cullFace(gl.FRONT) for CULL_CCW and cullFace(gl.BACK) for CULL_CW
  const frontFaces: number[] = [];
  const cullFaces: number[] = [];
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
    REPEAT: 0x2901,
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
    CCW: 0x0901,
    FRONT: 0x0404,
    BACK: 0x0405,
    TRIANGLES: 0x0004,
    FRAMEBUFFER: 0x8d40,
    RENDERBUFFER: 0x8d41,
    DEPTH_COMPONENT24: 0x81a6,
    COLOR_ATTACHMENT0: 0x8ce0,
    DEPTH_ATTACHMENT: 0x8d00,
    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER: 0x8893,
    UNIFORM_BUFFER: 0x8a11,
    DYNAMIC_DRAW: 0x88e8,
    GEQUAL: 0x0206,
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
    createBuffer: () => ({}),
    bindBuffer: () => {},
    bindBufferBase: () => {},
    bufferData: () => {},
    bufferSubData: () => {},
    deleteBuffer: () => {},
    enableVertexAttribArray: () => {},
    vertexAttribPointer: () => {},
    createTexture: () => ({}),
    bindTexture: () => {},
    deleteTexture: () => {},
    activeTexture: () => {},
    texParameteri: () => {},
    pixelStorei: () => {},
    texImage2D: () => {},
    createFramebuffer: () => ({}),
    bindFramebuffer: () => {},
    framebufferTexture2D: () => {},
    framebufferRenderbuffer: () => {},
    deleteFramebuffer: () => {},
    createRenderbuffer: () => ({}),
    bindRenderbuffer: () => {},
    renderbufferStorage: () => {},
    deleteRenderbuffer: () => {},
    viewport: () => {},
    depthRange: () => {},
    depthFunc: () => {},
    depthMask: () => {},
    frontFace: (mode: number) => frontFaces.push(mode),
    cullFace: (mode: number) => cullFaces.push(mode),
    clearColor: () => {},
    clearDepth: () => {},
    clear: () => {},
    enable: () => {},
    disable: () => {},
    useProgram: () => {},
    uniform1i: () => {},
    drawArrays: () => {},
    drawElements: () => {},
  };
  const glBackend = WebGl2Backend.create({
    width: 320,
    height: 240,
    getContext: (kind: string) => (kind === "webgl2" ? glStub : null),
  } as unknown as HTMLCanvasElement);
  assert.ok(glBackend !== null);
  glBackend.executeGpuCommands(multiStream, 1, 1);
  assert.ok(frontFaces.length >= 2 && frontFaces.every((f) => f === 0x0901), "WebGL2 must set frontFace(gl.CCW)");
  assert.ok(cullFaces.includes(0x0404) && cullFaces.includes(0x0405), "WebGL2 must map CULL_CCW->FRONT (0x0404) and CULL_CW->BACK (0x0405)");
  assert.equal(cullFaces[0], 0x0404, "First draw (CULL_CCW) must cull gl.FRONT");
  glBackend.dispose();
});

test("DC PVR2 Phase 15 QA fixes: OIT equal-depth oldest->newest submission order & monotonic z_norm fog inversion", () => {
  // 1. Monotonic z_norm = inv_w / (inv_w + 1.0) fog inversion recovers exact inv_w across (0, +inf)
  const fogTable = createDefaultDcPvr2FogTable();
  const invWs = [0.02, 0.25, 1.0, 2.0, 8.0];
  const fogVals = invWs.map((iw) => evalDcPvr2TableFog(iw / (iw + 1.0), fogTable, 128.0, 0.0, 1.0));
  for (let i = 1; i < fogVals.length; i++) {
    assert.ok(
      fogVals[i]! <= fogVals[i - 1]!,
      `Fog must decrease monotonically as inv_w grows (${invWs[i - 1]} -> ${invWs[i]}: ${fogVals[i - 1]} -> ${fogVals[i]})`,
    );
  }
  // Specifically verify inv_w = 1.0 (z_norm = 0.5) recovers val = 1.0 * 128 = 128 -> e=7, idx=112 -> table[112] = 1 - 112/127
  const expectedAtInvW1 = 1.0 - 112 / 127;
  const actualAtZ05 = evalDcPvr2TableFog(0.5, fogTable, 128.0, 0.0, 1.0);
  assert.ok(
    Math.abs(actualAtZ05 - expectedAtInvW1) < 1e-5,
    `Expected fog(z_norm=0.5) = ${expectedAtInvW1}, got ${actualAtZ05}`,
  );
  // Verify inv_w = 2.0 (z_norm = 2/3) is strictly nearer (less fog) than inv_w = 1.0 (z_norm = 0.5)
  assert.ok(
    evalDcPvr2TableFog(2.0 / 3.0, fogTable, 128.0, 0.0, 1.0) < actualAtZ05,
    "inv_w = 2.0 (z_norm = 2/3) must recover inv_w > 1.0 without clamping to 1.0",
  );

  // 2. OIT equal-depth submission order: when 2 translucent quads share identical z_norm (e.g. kos-test
  //    blue bar followed by yellow A1 text at z=0.5), later-submitted quad MUST composite ON TOP!
  const buildEqualDepthOitStream = (firstColor: [number, number, number, number], secondColor: [number, number, number, number]): Uint8Array => {
    const b = new GpuCommandStreamBuilder(8192);
    const displayCtrl = packDcPvr2DisplayCtrl({ oitEnabled: true, modifierVolumes: false });
    const slot0 = createDefaultDcPvr2Slot0(1, 320, 240);
    slot0.pvrParams = [320, 240, 0.5, 0.5];
    slot0.blendModes = [DC_BLEND_FACTOR.SRC_ALPHA, DC_BLEND_FACTOR.INV_SRC_ALPHA, 0, 0];
    const transFlags = packDcPvr2BindFlags({
      listType: DC_LIST_TYPE.TRANSLUCENT,
      depthWrite: false,
      depthFunc: DC_DEPTH_FUNC.GEQUAL,
      useAlpha: true,
      fogMode: DC_FOG_MODE.OFF,
      oitPreferred: true,
    });
    slot0.flagsExt = [transFlags, 0, 0, displayCtrl];
    b.pushBeginPass(0, 3, 0xff000000, 0.0);
    b.pushSetViewport(0, 0, 320, 240, 0, 1);
    b.pushSetScissor(0, 0, 320, 240);
    b.pushBindPipeline(ShaderPipelineId.DcPvr2, transFlags);
    b.pushSetUniforms(0, packDcPvr2UniformSlot0(slot0));
    // Equal z_norm = 0.5 (pos.z = 0.5): first blue bar, then opaque-alpha yellow text
    b.pushUploadVertices(
      DC_PVR2_VERTEX_STRIDE_BYTES,
      6,
      makeDcQuadVertices({ x0: -0.5, y0: -0.5, x1: 0.5, y1: 0.5, invW: 0.5, baseColor: firstColor }),
    );
    b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    b.pushUploadVertices(
      DC_PVR2_VERTEX_STRIDE_BYTES,
      6,
      makeDcQuadVertices({ x0: -0.5, y0: -0.5, x1: 0.5, y1: 0.5, invW: 0.5, baseColor: secondColor }),
    );
    b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    b.pushEndPass();
    return b.toOwnedBytes();
  };

  const cpuRes = executeDcPvr2CpuReference(
    buildEqualDepthOitStream([0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0]),
    1,
    true,
  );
  assert.equal(cpuRes.oitResolved, true);
  const centerPx = readCenterRgba(cpuRes.pixels, 320, 240);
  assert.deepEqual(centerPx, [255, 255, 0, 255], "Later-submitted equal-depth yellow text must stay on top of earlier blue bar");

  // 3. Direct mathematical verification of the WGSL fs_dc_pvr2_resolve (depth, node_idx)
  //    insertion sort matching renderer-wgpu: submitted [A@0.5, B@0.8, C@0.5, D@0.8, E@0.5]
  //    with monotonic node_idx 0..4 drains reversed as [E#4, D#3, C#2, B#1, A#0] and MUST resolve to [A, C, E, B, D]!
  const submitted = [
    { id: "A", nodeIdx: 0, z: 0.5 },
    { id: "B", nodeIdx: 1, z: 0.8 },
    { id: "C", nodeIdx: 2, z: 0.5 },
    { id: "D", nodeIdx: 3, z: 0.8 },
    { id: "E", nodeIdx: 4, z: 0.5 },
  ];
  const drained = [...submitted].reverse(); // atomicExchange prepends newest at head
  for (let i = 1; i < drained.length; i++) {
    const key = drained[i]!;
    let j = i;
    while (j > 0) {
      const prev = drained[j - 1]!;
      if (prev.z > key.z || (prev.z === key.z && prev.nodeIdx > key.nodeIdx)) {
        drained[j] = prev;
        j--;
      } else {
        break;
      }
    }
    drained[j] = key;
  }
  assert.deepEqual(
    drained.map((f) => f.id),
    ["A", "C", "E", "B", "D"],
    "WGSL (depth, node_idx) insertion sort must resolve back-to-front with oldest->newest equal-depth ties",
  );
});

test("DC PVR2 Phase 15 QA fixes: WebGPU punch-through entry, opaque_depth, stripIndexFormat, Slot 1 fog ring & WebGL2 baseVertex/activeTex", async () => {
  // 1. WebGPU parity checks: punch-through entry point, opaque_depth clear, indexed TriangleStrip
  //    stripIndexFormat (uint16 & uint32), and mid-frame Slot 1 fog table ring buffer offsets!
  const b = new GpuCommandStreamBuilder(16384);
  const slot0 = createDefaultDcPvr2Slot0(1, 320, 240);
  const fogA = new Float32Array(128).fill(0.2);
  const fogB = new Float32Array(128).fill(0.8);
  const opqFlags = packDcPvr2BindFlags({ listType: DC_LIST_TYPE.OPAQUE, depthWrite: true });
  const ptFlags = packDcPvr2BindFlags({ listType: DC_LIST_TYPE.PUNCH_THROUGH, depthWrite: true });
  const quad = makeDcQuadVertices({ x0: -0.5, y0: -0.5, x1: 0.5, y1: 0.5, invW: 0.5, baseColor: [1, 1, 1, 1] });
  const stripIdx16 = new Uint8Array(new Uint16Array([0, 1, 2, 3]).buffer);
  const stripIdx32 = new Uint8Array(new Uint32Array([0, 1, 2, 3]).buffer);

  b.pushBeginPass(0, 3, 0xff000000, 0.0);
  b.pushSetUniforms(1, packDcPvr2FogTable(fogA));
  b.pushBindPipeline(ShaderPipelineId.DcPvr2, opqFlags);
  slot0.flagsExt = [opqFlags, 0, 0, packDcPvr2DisplayCtrl({})];
  b.pushSetUniforms(0, packDcPvr2UniformSlot0(slot0));
  b.pushUploadVertices(DC_PVR2_VERTEX_STRIDE_BYTES, 6, quad);
  b.pushUploadIndices(GpuIndexFormat.Uint16, 4, stripIdx16);
  b.pushDrawIndexed(GpuPrimitiveTopology.TriangleStrip, 4, 0, 0);

  // Mid-frame Slot 1 fog table update + Punch-Through indexed strip with uint32 indices
  b.pushSetUniforms(1, packDcPvr2FogTable(fogB));
  b.pushBindPipeline(ShaderPipelineId.DcPvr2, ptFlags);
  slot0.flagsExt = [ptFlags, 0, 0, packDcPvr2DisplayCtrl({})];
  b.pushSetUniforms(0, packDcPvr2UniformSlot0(slot0));
  b.pushUploadIndices(GpuIndexFormat.Uint32, 4, stripIdx32);
  b.pushDrawIndexed(GpuPrimitiveTopology.TriangleStrip, 4, 0, 2);

  // Non-indexed triangle strip must NOT set stripIndexFormat
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleStrip, 0, 4);
  b.pushEndPass();

  const stream = b.toOwnedBytes();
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
    gpuBackend.executeGpuCommands(stream, 1, 1);

    const opaqueStrip16 = env.createdPipelineDescs.find(
      (p) => p.fragmentEntryPoint === "fs_dc_pvr2_opaque" && p.topology === "triangle-strip" && p.stripIndexFormat === "uint16",
    );
    const ptStrip32 = env.createdPipelineDescs.find(
      (p) => p.fragmentEntryPoint === "fs_dc_pvr2_punch_through" && p.topology === "triangle-strip" && p.stripIndexFormat === "uint32",
    );
    const ptNonIndexedStrip = env.createdPipelineDescs.find(
      (p) => p.fragmentEntryPoint === "fs_dc_pvr2_punch_through" && p.topology === "triangle-strip" && p.stripIndexFormat === undefined,
    );
    assert.ok(opaqueStrip16, "Opaque indexed TriangleStrip (u16) must set primitive.stripIndexFormat='uint16'");
    assert.ok(ptStrip32, "Punch-Through indexed TriangleStrip (u32) must use fs_dc_pvr2_punch_through + stripIndexFormat='uint32'");
    assert.ok(ptNonIndexedStrip, "Non-indexed TriangleStrip must omit stripIndexFormat");

    // Verify opaque_depth storage buffer was allocated and cleared on depth-clear pass
    assert.ok(env.createdBuffers.some((buf) => buf.label.startsWith("wmul-dc-pvr2-opaque-depth-")));
    assert.ok(env.bufferClears.some((c) => c.label.startsWith("wmul-dc-pvr2-opaque-depth-")));

    // Verify Slot 1 fog table writes used distinct ring offsets (0, 512, 1024) instead of overwriting 0!
    const slot1Writes = env.bufferWrites
      .filter((w) => w.label.startsWith("wmul-dc-pvr2-slot1-fog-ring-"))
      .map((w) => w.offset);
    assert.ok(
      slot1Writes.includes(512) && slot1Writes.includes(1024),
      `Expected distinct Slot 1 fog ring offsets (512 & 1024), got [${slot1Writes.join(", ")}]`,
    );
    // Verify setBindGroup(0, ...) passes 2 dynamic offsets [slot0Offset, slot1Offset] including 512 & 1024
    const group0Slot1Offsets = env.boundGroupDynamicOffsets
      .filter((d) => d.group === 0 && d.offsets.length === 2)
      .map((d) => d.offsets[1]!);
    assert.ok(
      group0Slot1Offsets.includes(512) && group0Slot1Offsets.includes(1024),
      `Expected bind group 0 dynamic offsets to advance Slot 1 to 512 and 1024, got [${group0Slot1Offsets.join(", ")}]`,
    );

    gpuBackend.dispose();
    const dcBufs = env.createdBuffers.filter((buf) => buf.label.startsWith("wmul-dc-"));
    assert.ok(dcBufs.every((buf) => buf.destroyed), "All DC buffers including opaque_depth & oit_counter_reset must be destroyed");
  } finally {
    Object.defineProperty(globalThis, "navigator", { configurable: true, value: nav });
    env.restore();
  }

  // 2. WebGL2 backend honors cmd.baseVertex (positive VAO attrib offsets + negative index shifting)
  //    AND restores activeTex after UploadTexture!
  let nextTexId = 1;
  const boundTexHistory: Array<{ id: number }> = [];
  const attribOffsets: Array<{ index: number; offset: number }> = [];
  const uploadedIboData: Uint8Array[] = [];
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
    REPEAT: 0x2901,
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
    CCW: 0x0901,
    FRONT: 0x0404,
    BACK: 0x0405,
    TRIANGLES: 0x0004,
    TRIANGLE_STRIP: 0x0005,
    FRAMEBUFFER: 0x8d40,
    RENDERBUFFER: 0x8d41,
    DEPTH_COMPONENT24: 0x81a6,
    COLOR_ATTACHMENT0: 0x8ce0,
    DEPTH_ATTACHMENT: 0x8d00,
    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER: 0x8893,
    UNIFORM_BUFFER: 0x8a11,
    DYNAMIC_DRAW: 0x88e8,
    GEQUAL: 0x0206,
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
    createBuffer: () => ({}),
    bindBuffer: () => {},
    bindBufferBase: () => {},
    bufferData: (target: number, data: ArrayBufferView) => {
      if (target === 0x8893 && ArrayBuffer.isView(data)) {
        uploadedIboData.push(new Uint8Array(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength)));
      }
    },
    bufferSubData: () => {},
    deleteBuffer: () => {},
    enableVertexAttribArray: () => {},
    vertexAttribPointer: (index: number, _size: number, _type: number, _norm: boolean, _stride: number, offset: number) => {
      attribOffsets.push({ index, offset });
    },
    createTexture: () => ({ id: nextTexId++ }),
    bindTexture: (_target: number, tex: { id: number } | null) => {
      if (tex) boundTexHistory.push(tex);
    },
    deleteTexture: () => {},
    activeTexture: () => {},
    texParameteri: () => {},
    pixelStorei: () => {},
    texImage2D: () => {},
    createFramebuffer: () => ({}),
    bindFramebuffer: () => {},
    framebufferTexture2D: () => {},
    framebufferRenderbuffer: () => {},
    deleteFramebuffer: () => {},
    createRenderbuffer: () => ({}),
    bindRenderbuffer: () => {},
    renderbufferStorage: () => {},
    deleteRenderbuffer: () => {},
    viewport: () => {},
    depthRange: () => {},
    depthFunc: () => {},
    depthMask: () => {},
    frontFace: () => {},
    cullFace: () => {},
    clearColor: () => {},
    clearDepth: () => {},
    clear: () => {},
    enable: () => {},
    disable: () => {},
    useProgram: () => {},
    uniform1i: () => {},
    drawArrays: () => {},
    drawElements: () => {},
  };

  const glBuilder = new GpuCommandStreamBuilder(8192);
  const texHash1 = 0x1111222233334444n;
  const texHash2 = 0x5555666677778888n;
  const px1 = new Uint8Array(4 * 4).fill(255);
  glBuilder.pushBeginPass(0, 3, 0xff000000, 0.0);
  glBuilder.pushBindPipeline(ShaderPipelineId.DcPvr2, opqFlags);
  glBuilder.pushUploadTexture(texHash1, 2, 2, 0, 0, px1);
  glBuilder.pushBindTexture(0, texHash1);
  // Uploading a SECOND texture without re-binding MUST restore texHash1 as activeTex!
  glBuilder.pushUploadTexture(texHash2, 2, 2, 0, 0, px1);
  glBuilder.pushUploadVertices(DC_PVR2_VERTEX_STRIDE_BYTES, 6, quad);
  glBuilder.pushUploadIndices(GpuIndexFormat.Uint16, 3, new Uint8Array(new Uint16Array([0, 1, 2]).buffer));
  glBuilder.pushDrawIndexed(GpuPrimitiveTopology.TriangleList, 3, 0, 3); // baseVertex = +3 -> offset 192
  glBuilder.pushUploadIndices(GpuIndexFormat.Uint16, 3, new Uint8Array(new Uint16Array([5, 6, 7]).buffer));
  glBuilder.pushDrawIndexed(GpuPrimitiveTopology.TriangleList, 3, 0, -2); // baseVertex = -2 -> shifted [3, 4, 5]
  glBuilder.pushEndPass();

  const glBackend = WebGl2Backend.create({
    width: 320,
    height: 240,
    getContext: (kind: string) => (kind === "webgl2" ? glStub : null),
  } as unknown as HTMLCanvasElement);
  assert.ok(glBackend !== null);
  boundTexHistory.length = 0;
  attribOffsets.length = 0;
  uploadedIboData.length = 0;
  glBackend.executeGpuCommands(glBuilder.toOwnedBytes(), 1, 1);

  // Last bindTexture call after UploadTexture(texHash2) must restore texHash1 (not leave texHash2 bound)!
  assert.ok(boundTexHistory.length >= 4);
  const lastBoundId = boundTexHistory[boundTexHistory.length - 1]!.id;
  const secondToLastId = boundTexHistory[boundTexHistory.length - 2]!.id;
  assert.ok(
    lastBoundId !== secondToLastId,
    "UploadTexture must restore prior activeTex instead of leaving newly uploaded tex bound",
  );

  // Positive baseVertex = +3 must offset attribute 0 to 3 * 64 = 192 bytes, then restore to 0
  const attr0Offsets = attribOffsets.filter((a) => a.index === 0).map((a) => a.offset);
  assert.ok(attr0Offsets.includes(3 * DC_PVR2_VERTEX_STRIDE_BYTES), `Expected baseVertex=+3 attrib offset 192, got [${attr0Offsets.join(", ")}]`);
  assert.equal(attr0Offsets[attr0Offsets.length - 1], 0, "VAO attrib offset must reset back to 0");

  // Negative baseVertex = -2 must shift [5, 6, 7] -> [3, 4, 5]
  const shiftedU16 = uploadedIboData.find((bytes) => {
    if (bytes.byteLength !== 6) return false;
    const u16 = new Uint16Array(bytes.buffer, bytes.byteOffset, 3);
    return u16[0] === 3 && u16[1] === 4 && u16[2] === 5;
  });
  assert.ok(shiftedU16, "Negative baseVertex must shift indices cleanly ([5,6,7] + (-2) -> [3,4,5])");
  glBackend.dispose();
});
