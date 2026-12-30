// SPDX-License-Identifier: MIT
// Phase 14 Nintendo 64 RDP pipeline unit tests:
// - Locked WGP1 ShaderPipelineId.N64Rdp = 4 binary wire contract (BindPipeline flags,
//   48-byte HLE vertices, 96-byte Slot 0 uniforms, Slot 4 "RDP1" header + 64-bit commands,
//   Slot 5 4096-byte TMEM snapshot + all TMEM texel formats RGBA16/32/CI4/8+TLUT/IA/I)
// - Byte-exact sync of n64_rdp_lle.compute.wgsl, n64_rdp.wgsl, n64_rdp.glsl with n64-rdp-shaders.ts
// - Deterministic CPU reference execution for both Compute LLE "RDP1" and HLE paths (1x-4x)
// - WebGpuBackend Compute Parallel LLE RDP dispatch vs HLE fallback + VI AA/divot/gamma composite
// - WebGl2Backend approximate HLE fallback cleanly ignoring Compute LLE slots 4/5 + async RTT readback.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  CAPTURE_RTT_FLAG,
  createDefaultN64RdpSlot0,
  decodeN64TmemTexel,
  detectGpuStreamPipeline,
  detectN64DisplayDimensions,
  executeN64RdpCpuReference,
  GpuCommandStreamBuilder,
  GpuPrimitiveTopology,
  isValidN64Rdp1Payload,
  N64_PIPELINE_FLAG,
  N64_RDP1_FLAG,
  N64_RDP1_HEADER_BYTES,
  N64_RDP1_MAGIC,
  N64_RDP_BASE_HEIGHT,
  N64_RDP_BASE_WIDTH,
  N64_RDP_CMD,
  N64_RDP_LLE_SLOT,
  N64_RDP_TMEM_BYTES,
  N64_RDP_TMEM_MARKER_HI_PREFIX,
  N64_RDP_TMEM_MARKER_LO,
  N64_RDP_TMEM_SLOT,
  N64_RDP_UNIFORM_SLOT0_BYTES,
  N64_RDP_VERTEX_STRIDE_BYTES,
  N64_TEX_FLAG,
  N64_VI_CTRL_FLAG,
  packN64Rdp1Payload,
  packN64RdpUniformSlot0,
  packN64ViCtrl,
  resolveN64RttSlotIndex,
  unpackN64Rdp1Payload,
  unpackN64RdpUniformSlot0,
  type N64Rdp1Command64,
} from "../src/renderer/gpu-command-decoder.js";
import {
  buildN64RdpGlslFragmentSource,
  buildN64RdpGlslVertexSource,
  N64_RDP_COMPOSITE_GLSL_FRAG,
  N64_RDP_COMPOSITE_WGSL,
  N64_RDP_GLSL,
  N64_RDP_LLE_COMPUTE_WGSL,
  N64_RDP_WGSL,
} from "../src/renderer/n64-rdp-shaders.js";
import { ShaderPipelineId } from "../src/renderer/types.js";
import { WebGl2Backend } from "../src/renderer/webgl2-backend.js";
import { WebGpuBackend } from "../src/renderer/webgpu-backend.js";
import { presentMainThreadFrame } from "../src/worker/worker-client.js";

function makeN64HleQuadVertices(
  color: readonly [number, number, number, number],
  fogFactor = 0.0,
  primLodFrac = 0.5,
): Uint8Array {
  const verts: ReadonlyArray<readonly [number, number, number, number]> = [
    [-0.8, 0.8, 0.0, 0.0],
    [-0.8, -0.8, 0.0, 1.0],
    [0.8, -0.8, 1.0, 1.0],
    [-0.8, 0.8, 0.0, 0.0],
    [0.8, -0.8, 1.0, 1.0],
    [0.8, 0.8, 1.0, 0.0],
  ];
  const bytes = new Uint8Array(verts.length * N64_RDP_VERTEX_STRIDE_BYTES);
  const f32 = new Float32Array(bytes.buffer);
  for (let i = 0; i < verts.length; i++) {
    const o = i * 12;
    f32[o] = verts[i]![0];
    f32[o + 1] = verts[i]![1];
    f32[o + 2] = 0.0; // OpenGL clip Z in [-w, w]
    f32[o + 3] = 1.0;
    f32[o + 4] = color[0];
    f32[o + 5] = color[1];
    f32[o + 6] = color[2];
    f32[o + 7] = color[3];
    f32[o + 8] = verts[i]![2];
    f32[o + 9] = verts[i]![3];
    f32[o + 10] = fogFactor;
    f32[o + 11] = primLodFrac;
  }
  return bytes;
}

function makeTestRdp1Stream(opts: {
  includeComputePayload: boolean;
  computePreferred: boolean;
  fbWidth?: number;
  fbHeight?: number;
  viAaDivot?: boolean;
  viGamma?: boolean;
  widescreen?: boolean;
  rttTargetId?: number;
}): Uint8Array {
  const fbW = opts.fbWidth ?? N64_RDP_BASE_WIDTH;
  const fbH = opts.fbHeight ?? N64_RDP_BASE_HEIGHT;
  const b = new GpuCommandStreamBuilder(16384);

  let pipelineFlags = 0;
  if (opts.computePreferred) pipelineFlags |= N64_PIPELINE_FLAG.COMPUTE_LLE;
  if (opts.viAaDivot ?? true) pipelineFlags |= N64_PIPELINE_FLAG.VI_AA_DIVOT;
  if (opts.viGamma ?? true) pipelineFlags |= N64_PIPELINE_FLAG.VI_GAMMA;
  if (opts.widescreen) pipelineFlags |= N64_PIPELINE_FLAG.WIDESCREEN_16_9;

  const texHash = 0x4e36345445583031n;
  const texPixels = new Uint8Array(4 * 4 * 4);
  for (let i = 0; i < 16; i++) {
    texPixels[i * 4] = (i & 1) !== 0 ? 240 : 40;
    texPixels[i * 4 + 1] = 180;
    texPixels[i * 4 + 2] = (i & 2) !== 0 ? 220 : 60;
    texPixels[i * 4 + 3] = 255;
  }

  b.pushBeginPass(0, 1, 0xff102030, 1.0);
  b.pushBindPipeline(ShaderPipelineId.N64Rdp, pipelineFlags);
  b.pushSetViewport(0, 0, fbW, fbH, 0.0, 1.0);
  b.pushSetScissor(0, 0, fbW, fbH);

  const slot0 = createDefaultN64RdpSlot0(1, fbW, fbH);
  slot0.primColor = [0.95, 0.45, 0.25, 1.0];
  slot0.envColor = [0.2, 0.4, 0.9, 1.0];
  slot0.fogColor = [0.1, 0.12, 0.18, 1.0];
  slot0.blendColor = [1.0, 1.0, 1.0, 0.5];
  slot0.viFlags = [
    fbW,
    fbH,
    N64_TEX_FLAG.TEXTURED | N64_TEX_FLAG.BILINEAR | N64_TEX_FLAG.FOG_ENABLE,
    packN64ViCtrl({
      aaDivot: opts.viAaDivot ?? true,
      gamma: opts.viGamma ?? true,
      widescreen16x9: Boolean(opts.widescreen),
      internalScale: 1,
    }),
  ];
  b.pushSetUniforms(0, packN64RdpUniformSlot0(slot0));

  if (opts.includeComputePayload) {
    const cmds: N64Rdp1Command64[] = [
      // SetColorImage RGBA16, width = fbW - 1
      {
        hi: ((N64_RDP_CMD.SET_COLOR_IMAGE & 0x3f) << 24) | (2 << 19) | ((fbW - 1) & 0x3ff),
        lo: 0,
      },
      // SetScissor (0, 0) -> (fbW, fbH) in 10.2 fixed point
      {
        hi: (N64_RDP_CMD.SET_SCISSOR & 0x3f) << 24,
        lo: (((fbW << 2) & 0xfff) << 12) | ((fbH << 2) & 0xfff),
      },
      // SetOtherModes: Fill cycle type (3 << 20 in hi)
      {
        hi: ((N64_RDP_CMD.SET_OTHER_MODES & 0x3f) << 24) | (3 << 20),
        lo: 0,
      },
      // SetFillColor: bright RGBA5551 cyan (0x07FF repeated)
      {
        hi: (N64_RDP_CMD.SET_FILL_COLOR & 0x3f) << 24,
        lo: 0x07ff07ff,
      },
      // FillRectangle (16, 16) -> (144, 112) in 10.2 fixed point
      {
        hi:
          ((N64_RDP_CMD.FILL_RECTANGLE & 0x3f) << 24) |
          (((144 << 2) & 0xfff) << 12) |
          ((112 << 2) & 0xfff),
        lo: (((16 << 2) & 0xfff) << 12) | ((16 << 2) & 0xfff),
      },
      // SetOtherModes: 1-cycle mode (0 << 20)
      {
        hi: (N64_RDP_CMD.SET_OTHER_MODES & 0x3f) << 24,
        lo: 0,
      },
      // SetCombine: prim color pass-through (a=15, b=15, c=31, d=3 -> prim)
      {
        hi: ((N64_RDP_CMD.SET_COMBINE & 0x3f) << 24) | 0x00ffffff,
        lo: 0xfffdf6fb,
      },
      // SetPrimColor: warm orange RGBA (240, 112, 48, 255)
      {
        hi: (N64_RDP_CMD.SET_PRIM_COLOR & 0x3f) << 24,
        lo: 0xf07030ff,
      },
      // FillRectangle in 1-cycle mode (80, 60) -> (220, 170)
      {
        hi:
          ((N64_RDP_CMD.FILL_RECTANGLE & 0x3f) << 24) |
          (((220 << 2) & 0xfff) << 12) |
          ((170 << 2) & 0xfff),
        lo: (((80 << 2) & 0xfff) << 12) | ((60 << 2) & 0xfff),
      },
      {
        hi: (N64_RDP_CMD.SYNC_FULL & 0x3f) << 24,
        lo: 0,
      },
    ];
    const rdp1 = packN64Rdp1Payload(
      {
        fbWidth: fbW,
        fbHeight: fbH,
        fbOrigin: 0x00100000,
        fbFormatSize: 2, // RGBA16
        zbOrigin: 0x00200000,
        flags: (1 & 0xf) | N64_RDP1_FLAG.TMEM_DIRTY | N64_RDP1_FLAG.ZBUF_ENABLE,
      },
      cmds,
    );
    const tmem = new Uint8Array(N64_RDP_TMEM_BYTES);
    for (let i = 0; i < N64_RDP_TMEM_BYTES; i += 2) {
      tmem[i] = 0xf8;
      tmem[i + 1] = 0x01; // opaque red in RGBA5551 BE
    }
    b.pushSetUniforms(N64_RDP_LLE_SLOT, rdp1);
    b.pushSetUniforms(N64_RDP_TMEM_SLOT, tmem);
  }

  b.pushUploadTexture(texHash, 4, 4, 0, 0, texPixels);
  b.pushBindTexture(0, texHash);
  b.pushUploadVertices(
    N64_RDP_VERTEX_STRIDE_BYTES,
    6,
    makeN64HleQuadVertices([0.9, 0.5, 0.2, 1.0], 0.1),
  );
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
  if (opts.rttTargetId !== undefined) {
    b.pushCaptureVirtualRtt(opts.rttTargetId, 0, 0, fbW, fbH);
  }
  b.pushEndPass();

  if (opts.rttTargetId !== undefined) {
    b.pushBeginPass(0, 0, 0, 1.0);
    b.pushBindPipeline(ShaderPipelineId.N64Rdp, pipelineFlags);
    b.pushBindVirtualRtt(0, opts.rttTargetId);
    b.pushUploadVertices(
      N64_RDP_VERTEX_STRIDE_BYTES,
      6,
      makeN64HleQuadVertices([1, 1, 1, 1], 0),
    );
    b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    b.pushEndPass();
  }

  return b.toOwnedBytes();
}

test("Locked N64 RDP WGP1 wire contract: ShaderPipelineId=4, Slot 0 (96B), Slot 4 RDP1 & Slot 5 4KiB TMEM", () => {
  assert.equal(ShaderPipelineId.N64Rdp, 4);
  assert.equal(N64_RDP_VERTEX_STRIDE_BYTES, 48);
  assert.equal(N64_RDP_UNIFORM_SLOT0_BYTES, 96);
  assert.equal(N64_RDP_LLE_SLOT, 4);
  assert.equal(N64_RDP_TMEM_SLOT, 5);
  assert.equal(N64_RDP_TMEM_BYTES, 4096);
  assert.equal(N64_RDP1_MAGIC, 0x31504452);
  assert.equal(N64_RDP1_HEADER_BYTES, 32);

  // Slot 0 pack/unpack round-trip
  const viCtrl = packN64ViCtrl({
    aaDivot: true,
    gamma: false,
    widescreen16x9: true,
    internalScale: 3,
  });
  assert.equal(viCtrl & N64_VI_CTRL_FLAG.AA_DIVOT, N64_VI_CTRL_FLAG.AA_DIVOT);
  assert.equal(viCtrl & N64_VI_CTRL_FLAG.GAMMA, 0);
  assert.equal(viCtrl & N64_VI_CTRL_FLAG.WIDESCREEN_16_9, N64_VI_CTRL_FLAG.WIDESCREEN_16_9);
  assert.equal((viCtrl >>> N64_VI_CTRL_FLAG.INTERNAL_SCALE_SHIFT) & 0xf, 3);

  const texFlags =
    N64_TEX_FLAG.TEXTURED |
    N64_TEX_FLAG.CLAMP_S |
    N64_TEX_FLAG.MIRROR_T |
    N64_TEX_FLAG.BILINEAR;
  const slot0In = {
    primColor: [0.25, 0.5, 0.75, 1.0] as [number, number, number, number],
    envColor: [0.1, 0.2, 0.3, 0.4] as [number, number, number, number],
    fogColor: [0.8, 0.7, 0.6, 0.5] as [number, number, number, number],
    blendColor: [0.9, 0.8, 0.7, 0.6] as [number, number, number, number],
    combineRegs: [0x00123456, 0x789abcde, 0x00102030, 0x40506070] as [
      number,
      number,
      number,
      number,
    ],
    viFlags: [640, 480, texFlags, viCtrl] as [number, number, number, number],
  };
  const slot0Bytes = packN64RdpUniformSlot0(slot0In);
  assert.equal(slot0Bytes.byteLength, 96);
  const slot0Out = unpackN64RdpUniformSlot0(slot0Bytes);
  assert.deepEqual(slot0Out.combineRegs, slot0In.combineRegs);
  assert.equal(slot0Out.viFlags[0], 640);
  assert.equal(slot0Out.viFlags[1], 480);
  assert.equal(slot0Out.viFlags[2], texFlags);
  assert.equal(slot0Out.viFlags[3], viCtrl);
  assert.ok(Math.abs(slot0Out.primColor[1] - 0.5) < 1e-5);
  assert.ok(Math.abs(slot0Out.fogColor[0] - 0.8) < 1e-5);

  // Slot 4 "RDP1" pack/unpack & strict validation
  const rdp1Bytes = packN64Rdp1Payload(
    {
      fbWidth: 320,
      fbHeight: 240,
      fbOrigin: 0x00120000,
      fbFormatSize: 3, // RGBA32
      zbOrigin: 0x00240000,
      flags: 2 | N64_RDP1_FLAG.TMEM_DIRTY | N64_RDP1_FLAG.ZBUF_ENABLE,
    },
    [
      { hi: 0x3f000000, lo: 0x00120000 },
      { hi: 0x36000000, lo: 0x00000000 },
    ],
  );
  assert.equal(rdp1Bytes.byteLength, 32 + 2 * 8);
  assert.equal(isValidN64Rdp1Payload(rdp1Bytes), true);
  const rdp1 = unpackN64Rdp1Payload(rdp1Bytes);
  assert.ok(rdp1 !== null);
  assert.equal(rdp1.header.magic, N64_RDP1_MAGIC);
  assert.equal(rdp1.header.cmdCount, 2);
  assert.equal(rdp1.header.fbWidth, 320);
  assert.equal(rdp1.header.fbHeight, 240);
  assert.equal(rdp1.header.fbOrigin, 0x00120000);
  assert.equal(rdp1.header.fbFormatSize, 3);
  assert.equal(rdp1.header.zbOrigin, 0x00240000);
  assert.deepEqual(rdp1.commands[0], { hi: 0x3f000000, lo: 0x00120000 });
  assert.deepEqual(rdp1.commands[1], { hi: 0x36000000, lo: 0x00000000 });

  // Reject bad magic / truncated Slot 4 payloads
  assert.equal(isValidN64Rdp1Payload(new Uint8Array(16)), false);
  const badMagic = new Uint8Array(rdp1Bytes);
  badMagic[0] = 0x00;
  assert.equal(isValidN64Rdp1Payload(badMagic), false);
  assert.equal(unpackN64Rdp1Payload(rdp1Bytes.subarray(0, 40)), null);

  // Virtual RTT slot mapping
  assert.equal(resolveN64RttSlotIndex(1), 0);
  assert.equal(resolveN64RttSlotIndex(8), 7);
  assert.equal(resolveN64RttSlotIndex(9), 1);

  // Stream pipeline & dimension detection
  const stream = makeTestRdp1Stream({
    includeComputePayload: true,
    computePreferred: true,
    fbWidth: 640,
    fbHeight: 480,
  });
  assert.equal(detectGpuStreamPipeline(stream), ShaderPipelineId.N64Rdp);
  assert.deepEqual(detectN64DisplayDimensions(stream), { width: 640, height: 480 });
});

test("TMEM texel decoder covers RGBA16, RGBA32, CI4/CI8 + upper-TMEM TLUT, IA4/IA8/IA16, and I4/I8", () => {
  const tmem = new Uint8Array(N64_RDP_TMEM_BYTES);
  const tlutBase = 0x800;
  const toU8 = (c: [number, number, number, number]): [number, number, number, number] => [
    Math.round(c[0] * 255),
    Math.round(c[1] * 255),
    Math.round(c[2] * 255),
    Math.round(c[3] * 255),
  ];

  // RGBA16 (fmt=0, size=2): 5-5-5-1 pure red (0xF801)
  tmem[0] = 0xf8;
  tmem[1] = 0x01;
  assert.deepEqual(toU8(decodeN64TmemTexel(tmem, 0, 2, 0, 1, 0, 0, 0)), [255, 0, 0, 255]);

  // RGBA32 (fmt=0, size=3): low-bank RG at 0x008, high-bank BA at 0x808
  tmem[8] = 0x12;
  tmem[9] = 0x34;
  tmem[0x800 + 8] = 0x56;
  tmem[0x800 + 9] = 0x78;
  assert.deepEqual(toU8(decodeN64TmemTexel(tmem, 0, 3, 1, 1, 0, 0, 0)), [0x12, 0x34, 0x56, 0x78]);

  // CI4 (fmt=2, size=0) + RGBA16 TLUT at upper TMEM (index 3 -> green 0x07C1)
  tmem[16] = 0x35; // s=0 -> nibble 3, s=1 -> nibble 5
  tmem[tlutBase + 3 * 8] = 0x07;
  tmem[tlutBase + 3 * 8 + 1] = 0xc1;
  assert.deepEqual(toU8(decodeN64TmemTexel(tmem, 2, 0, 2, 1, 0, 0, 0, false)), [0, 255, 0, 255]);

  // CI8 (fmt=2, size=1) + IA16 TLUT (tlutIa=true) at index 2
  tmem[24] = 2;
  tmem[tlutBase + 2 * 8] = 0xab;
  tmem[tlutBase + 2 * 8 + 1] = 0xcd;
  assert.deepEqual(
    toU8(decodeN64TmemTexel(tmem, 2, 1, 3, 1, 0, 0, 0, true)),
    [0xab, 0xab, 0xab, 0xcd],
  );

  // IA4 (fmt=3, size=0): 0xF0 -> s=0 => intensity=7 (255), alpha=1 (255); s=1 => 0, 0
  tmem[32] = 0xf0;
  assert.deepEqual(toU8(decodeN64TmemTexel(tmem, 3, 0, 4, 1, 0, 0, 0)), [255, 255, 255, 255]);
  assert.deepEqual(toU8(decodeN64TmemTexel(tmem, 3, 0, 4, 1, 0, 1, 0)), [0, 0, 0, 0]);

  // IA8 (fmt=3, size=1): 0x8F -> intensity 0x88, alpha 0xFF
  tmem[40] = 0x8f;
  assert.deepEqual(toU8(decodeN64TmemTexel(tmem, 3, 1, 5, 1, 0, 0, 0)), [0x88, 0x88, 0x88, 0xff]);

  // IA16 (fmt=3, size=2): 0x44, 0x99
  tmem[48] = 0x44;
  tmem[49] = 0x99;
  assert.deepEqual(toU8(decodeN64TmemTexel(tmem, 3, 2, 6, 1, 0, 0, 0)), [0x44, 0x44, 0x44, 0x99]);

  // I4 (fmt=4, size=0): 0xA2 -> s=0 => 0xAA, s=1 => 0x22
  tmem[56] = 0xa2;
  assert.deepEqual(toU8(decodeN64TmemTexel(tmem, 4, 0, 7, 1, 0, 0, 0)), [0xaa, 0xaa, 0xaa, 0xaa]);
  assert.deepEqual(toU8(decodeN64TmemTexel(tmem, 4, 0, 7, 1, 0, 1, 0)), [0x22, 0x22, 0x22, 0x22]);

  // I8 (fmt=4, size=1): 0x7E
  tmem[64] = 0x7e;
  assert.deepEqual(toU8(decodeN64TmemTexel(tmem, 4, 1, 8, 1, 0, 0, 0)), [0x7e, 0x7e, 0x7e, 0x7e]);

  // Multi-row odd-scanline (t = 1) 32-bit word-pair swap (^ 4) matching n64-rcp/src/rdp/tmem.rs:
  // Row 0 at word 16 (byte 128), row 1 at word 17 (byte 136); s=0 on odd row reads byte (136 ^ 4) = 140
  // and s=2 (offset +4) on odd row reads byte (140 ^ 4) = 136.
  tmem[128] = 0xf8;
  tmem[129] = 0x01; // even row s=0 -> red
  tmem[136] = 0x00;
  tmem[137] = 0x3f; // odd row stored at bytes 136..137 -> sampled at s=2 (blue)
  tmem[140] = 0x07;
  tmem[141] = 0xc1; // odd row stored at bytes 140..141 -> sampled at s=0 (green)
  assert.deepEqual(toU8(decodeN64TmemTexel(tmem, 0, 2, 16, 1, 0, 0, 0)), [255, 0, 0, 255]);
  assert.deepEqual(toU8(decodeN64TmemTexel(tmem, 0, 2, 16, 1, 0, 0, 1)), [0, 255, 0, 255]);
  assert.deepEqual(toU8(decodeN64TmemTexel(tmem, 0, 2, 16, 1, 0, 2, 1)), [0, 0, 255, 255]);

  // Odd-row RGBA32 splits RG (lower bank ^ 4) and BA (upper bank ^ 4)
  tmem[152 + 4] = 0x22;
  tmem[153 + 4] = 0x44;
  tmem[0x800 + 152 + 4] = 0x66;
  tmem[0x800 + 153 + 4] = 0x88;
  assert.deepEqual(
    toU8(decodeN64TmemTexel(tmem, 0, 3, 18, 1, 0, 0, 1)),
    [0x22, 0x44, 0x66, 0x88],
  );

  // Odd-row CI8 swaps index lookup (^ 4) while upper-TMEM TLUT stays unswapped
  tmem[168 + 4] = 3; // row 1 of word 20 (byte 160 + 8 = 168), ^ 4 -> byte 172 -> TLUT index 3 (green)
  assert.deepEqual(toU8(decodeN64TmemTexel(tmem, 2, 1, 20, 1, 0, 0, 1, false)), [0, 255, 0, 255]);

  // Odd-row IA8 & I8 swap (^ 4)
  tmem[184 + 4] = 0xcf; // row 1 of word 22 (byte 176 + 8 = 184) ^ 4 -> byte 188
  assert.deepEqual(toU8(decodeN64TmemTexel(tmem, 3, 1, 22, 1, 0, 0, 1)), [0xcc, 0xcc, 0xcc, 0xff]);
  tmem[200 + 4] = 0x5a; // row 1 of word 24 (byte 192 + 8 = 200) ^ 4 -> byte 204
  assert.deepEqual(toU8(decodeN64TmemTexel(tmem, 4, 1, 24, 1, 0, 0, 1)), [0x5a, 0x5a, 0x5a, 0x5a]);
});

test("N64 RDP WGSL & GLSL shader files stay byte-exact with n64-rdp-shaders.ts and pass structural validation", () => {
  const shaderDir = resolve(process.cwd(), "src/renderer/shaders");
  const computeFile = readFileSync(resolve(shaderDir, "n64_rdp_lle.compute.wgsl"), "utf8");
  const wgslFile = readFileSync(resolve(shaderDir, "n64_rdp.wgsl"), "utf8");
  const glslFile = readFileSync(resolve(shaderDir, "n64_rdp.glsl"), "utf8");

  assert.equal(computeFile, N64_RDP_LLE_COMPUTE_WGSL);
  assert.equal(wgslFile, N64_RDP_WGSL);
  assert.equal(glslFile, N64_RDP_GLSL);

  // SPDX license headers + GLSL ES 3.00 line-1 version pragma
  assert.ok(computeFile.startsWith("// SPDX-License-Identifier: MIT"));
  assert.ok(wgslFile.startsWith("// SPDX-License-Identifier: MIT"));
  assert.ok(glslFile.startsWith("#version 300 es\n// SPDX-License-Identifier: MIT"));

  // Compute LLE WGSL structural checks
  assert.ok(N64_RDP_LLE_COMPUTE_WGSL.includes("@compute @workgroup_size(8, 8, 1)"));
  assert.ok(N64_RDP_LLE_COMPUTE_WGSL.includes("0x31504452u")); // "RDP1" magic
  assert.ok(N64_RDP_LLE_COMPUTE_WGSL.includes("fn sample_tmem_tile("));
  assert.ok(N64_RDP_LLE_COMPUTE_WGSL.includes("let odd_xor = select(0u, 4u, (ti & 1u) != 0u);"));
  assert.ok(N64_RDP_LLE_COMPUTE_WGSL.includes("z_val * 8.0"));
  assert.ok(N64_RDP_LLE_COMPUTE_WGSL.includes("fn eval_combiner_2cycle("));
  assert.ok(N64_RDP_LLE_COMPUTE_WGSL.includes("fn eval_blender_cycle("));
  assert.ok(N64_RDP_LLE_COMPUTE_WGSL.includes("fn apply_rdp_blender("));
  assert.ok(N64_RDP_LLE_COMPUTE_WGSL.includes("fn select_blend_p("));
  assert.ok(N64_RDP_LLE_COMPUTE_WGSL.includes("fn decode_z_word("));
  assert.ok(N64_RDP_LLE_COMPUTE_WGSL.includes("active_tmem_word_offset"));
  assert.ok(N64_RDP_LLE_COMPUTE_WGSL.includes("0x544d454du"));
  assert.ok(N64_RDP_LLE_COMPUTE_WGSL.includes("op == 0x32u || op == 0x34u"));
  assert.ok(N64_RDP_LLE_COMPUTE_WGSL.includes("color_is_zbuf"));
  assert.ok(N64_RDP_LLE_COMPUTE_WGSL.includes("var blend_color = vec4<f32>(0.0, 0.0, 0.0, 1.0);"));
  assert.ok(N64_RDP_LLE_COMPUTE_WGSL.includes("rdram_color"));
  assert.ok(N64_RDP_LLE_COMPUTE_WGSL.includes("rdram_z"));

  // HLE WGSL + GLSL structural checks (OpenGL clip Z mapping in WGSL, Cycle-1 combiner, lod_frac, m1a_0)
  assert.ok(N64_RDP_WGSL.includes("(pos.z + safe_w) * 0.5"));
  assert.ok(N64_RDP_WGSL.includes("fn cc_rgb_a("));
  assert.ok(N64_RDP_WGSL.includes("lod_frac"));
  assert.ok(N64_RDP_WGSL.includes("(other_lo >> 30u) & 3u"));
  assert.ok(N64_RDP_GLSL.includes("lod_frac"));
  assert.ok(N64_RDP_GLSL.includes("(other_lo >> 30u) & 3u"));
  assert.ok(N64_RDP_COMPOSITE_WGSL.includes("median3"));
  assert.ok(N64_RDP_COMPOSITE_WGSL.includes("apply_vi_gamma"));

  const glslVert = buildN64RdpGlslVertexSource();
  const glslFrag = buildN64RdpGlslFragmentSource();
  assert.ok(glslVert.startsWith("#version 300 es\n#define VERTEX_SHADER\n"));
  assert.ok(glslFrag.startsWith("#version 300 es\n// SPDX-License-Identifier: MIT\n"));
  assert.ok(!glslFrag.includes("#define VERTEX_SHADER"));
  assert.ok(!glslVert.slice("#version 300 es".length).includes("#version 300 es"));
  assert.ok(!glslFrag.slice("#version 300 es".length).includes("#version 300 es"));
  assert.ok(N64_RDP_COMPOSITE_GLSL_FRAG.startsWith("#version 300 es"));
  assert.ok(N64_RDP_COMPOSITE_GLSL_FRAG.includes("applyViGamma"));
});

test("CPU reference executeN64RdpCpuReference handles both Compute LLE RDP1 and HLE SHADER_N64_RDP at 1x-2x", () => {
  const computeStream = makeTestRdp1Stream({
    includeComputePayload: true,
    computePreferred: true,
    fbWidth: 320,
    fbHeight: 240,
  });
  const ref1x = executeN64RdpCpuReference(computeStream, 1);
  const ref2x = executeN64RdpCpuReference(computeStream, 2);

  assert.equal(ref1x.computeLleExecuted, true);
  assert.equal(ref1x.width, 320);
  assert.equal(ref1x.height, 240);
  assert.equal(ref1x.tmemLoaded, true);
  assert.equal(ref2x.computeLleExecuted, true);
  assert.equal(ref2x.width, 640);
  assert.equal(ref2x.height, 480);

  // Pixel inside cyan FillRect (30, 30) should be cyan (R=0, G=255, B=255, A=255)
  const cyanIdx = (30 * 320 + 30) * 4;
  assert.equal(ref1x.pixels[cyanIdx], 0);
  assert.equal(ref1x.pixels[cyanIdx + 1], 255);
  assert.equal(ref1x.pixels[cyanIdx + 2], 255);
  assert.equal(ref1x.pixels[cyanIdx + 3], 255);

  // Pixel inside 1-cycle PrimColor FillRect (100, 100) should be warm orange (240, 112, 48, 255)
  const orangeIdx = (100 * 320 + 100) * 4;
  assert.equal(ref1x.pixels[orangeIdx], 240);
  assert.equal(ref1x.pixels[orangeIdx + 1], 112);
  assert.equal(ref1x.pixels[orangeIdx + 2], 48);
  assert.equal(ref1x.pixels[orangeIdx + 3], 255);

  // 2x supersampling scales coordinates identically
  const orange2xIdx = (200 * 640 + 200) * 4;
  assert.equal(ref2x.pixels[orange2xIdx], 240);
  assert.equal(ref2x.pixels[orange2xIdx + 1], 112);
  assert.equal(ref2x.pixels[orange2xIdx + 2], 48);

  // HLE fallback path when Compute LLE bit is cleared
  const hleStream = makeTestRdp1Stream({
    includeComputePayload: false,
    computePreferred: false,
    fbWidth: 320,
    fbHeight: 240,
    rttTargetId: 1,
  });
  const hleRef = executeN64RdpCpuReference(hleStream, 1);
  assert.equal(hleRef.computeLleExecuted, false);
  assert.equal(hleRef.metrics.drawCalls, 2);
  assert.equal(hleRef.metrics.trianglesSubmitted, 4);
  assert.equal(hleRef.metrics.rttCaptures, 1);
  assert.equal(hleRef.metrics.rttBinds, 1);
  const centerIdx = (120 * 320 + 160) * 4;
  assert.equal(hleRef.pixels[centerIdx + 3], 255);
});

test("WebGpuBackend dispatches Compute Parallel LLE RDP when Slot 4 RDP1 + bit 0 present, else HLE fallback; WebGl2Backend cleanly ignores slots 4/5", async () => {
  const computeStream = makeTestRdp1Stream({
    includeComputePayload: true,
    computePreferred: true,
    fbWidth: 320,
    fbHeight: 240,
    viAaDivot: true,
    viGamma: true,
  });
  const hleStream = makeTestRdp1Stream({
    includeComputePayload: true, // even with slots 4/5 present, bit 0 = 0 forces HLE!
    computePreferred: false,
    fbWidth: 320,
    fbHeight: 240,
    rttTargetId: 2,
  });

  const n64Surf = {
    displayId: 0,
    width: 320,
    height: 240,
    strideBytes: 320 * 4,
    format: "rgba8888" as const,
    pixels: new Uint8Array(320 * 240 * 4).fill(0x20),
    interlacedField: "progressive" as const,
  };

  // 1. WebGL2 approximate HLE fallback cleanly ignores Slot 4 & Slot 5
  let glReadPixelsCalls = 0;
  let glDrawArraysCalls = 0;
  const glShaderSrc = new WeakMap<object, string>();
  const glProgTag = new WeakMap<object, string>();
  let glActiveProg: object | null = null;
  let glPresentTags: string[] = [];

  const fakeGl = {
    TEXTURE_2D: 0x0de1,
    RGBA: 0x1908,
    UNSIGNED_BYTE: 0x1401,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    NEAREST: 0x2600,
    LINEAR: 0x2601,
    CLAMP_TO_EDGE: 0x812f,
    REPEAT: 0x2901,
    MIRRORED_REPEAT: 0x8370,
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    TRIANGLES: 0x0004,
    TRIANGLE_STRIP: 0x0005,
    LINES: 0x0001,
    TEXTURE0: 0x84c0,
    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER: 0x8893,
    UNIFORM_BUFFER: 0x8a11,
    DYNAMIC_DRAW: 0x88e8,
    FLOAT: 0x1406,
    UNSIGNED_SHORT: 0x1403,
    UNSIGNED_INT: 0x1405,
    FRAMEBUFFER: 0x8d40,
    READ_FRAMEBUFFER: 0x8ca8,
    DRAW_FRAMEBUFFER: 0x8ca9,
    COLOR_ATTACHMENT0: 0x8ce0,
    DEPTH_STENCIL_ATTACHMENT: 0x821a,
    DEPTH_ATTACHMENT: 0x8d00,
    RENDERBUFFER: 0x8d41,
    DEPTH24_STENCIL8: 0x88f0,
    DEPTH_COMPONENT16: 0x81a5,
    COLOR_BUFFER_BIT: 0x4000,
    DEPTH_BUFFER_BIT: 0x0100,
    STENCIL_BUFFER_BIT: 0x0400,
    SCISSOR_TEST: 0x0c11,
    DEPTH_TEST: 0x0b71,
    BLEND: 0x0be2,
    CULL_FACE: 0x0b44,
    STENCIL_TEST: 0x0b90,
    SRC_ALPHA: 0x0302,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    ONE: 1,
    ZERO: 0,
    FUNC_ADD: 0x8006,
    LEQUAL: 0x0203,
    LESS: 0x0201,
    ALWAYS: 0x0207,
    FRONT: 0x0404,
    BACK: 0x0405,
    UNPACK_ALIGNMENT: 0x0cf5,
    pixelStorei: () => {},
    createTexture: () => ({}),
    bindTexture: () => {},
    texParameteri: () => {},
    texImage2D: () => {},
    texSubImage2D: () => {},
    activeTexture: () => {},
    createFramebuffer: () => ({}),
    bindFramebuffer: () => {},
    framebufferTexture2D: () => {},
    framebufferRenderbuffer: () => {},
    blitFramebuffer: () => {},
    createRenderbuffer: () => ({}),
    bindRenderbuffer: () => {},
    renderbufferStorage: () => {},
    createVertexArray: () => ({}),
    bindVertexArray: () => {},
    createBuffer: () => ({}),
    bindBuffer: () => {},
    bindBufferBase: () => {},
    bufferData: () => {},
    bufferSubData: () => {},
    enableVertexAttribArray: () => {},
    vertexAttribPointer: () => {},
    getUniformBlockIndex: () => 0,
    uniformBlockBinding: () => {},
    viewport: () => {},
    scissor: () => {},
    enable: () => {},
    disable: () => {},
    depthMask: () => {},
    depthFunc: () => {},
    blendFunc: () => {},
    blendFuncSeparate: () => {},
    blendEquation: () => {},
    cullFace: () => {},
    clearColor: () => {},
    clearDepth: () => {},
    clear: () => {},
    useProgram: (prog: object | null) => {
      glActiveProg = prog;
    },
    uniform1i: () => {},
    uniform1ui: () => {},
    uniform1f: () => {},
    uniform2f: () => {},
    uniform2fv: () => {},
    uniform4f: () => {},
    uniform4fv: () => {},
    drawArrays: () => {
      glDrawArraysCalls++;
      const tag = glActiveProg ? glProgTag.get(glActiveProg) : undefined;
      if (tag === "present2d" || tag === "n64-composite") {
        glPresentTags.push(tag);
      }
    },
    drawElements: () => {},
    readPixels: (
      _x: number,
      _y: number,
      _w: number,
      _h: number,
      _f: number,
      _t: number,
      out: Uint8Array,
    ) => {
      glReadPixelsCalls++;
      out.fill(0xab);
    },
    createShader: () => ({}),
    shaderSource: (sh: object, src: string) => {
      glShaderSrc.set(sh, src);
    },
    compileShader: () => {},
    getShaderParameter: () => true,
    getShaderInfoLog: () => "",
    deleteShader: () => {},
    createProgram: () => ({}),
    attachShader: (prog: object, sh: object) => {
      const src = glShaderSrc.get(sh) ?? "";
      if (src.includes("applyViGamma")) glProgTag.set(prog, "n64-composite");
      else if (src.includes("N64RdpUniformSlot0")) glProgTag.set(prog, "n64-rdp");
      else if (!glProgTag.has(prog)) glProgTag.set(prog, "present2d");
    },
    linkProgram: () => {},
    getProgramParameter: () => true,
    getProgramInfoLog: () => "",
    deleteProgram: () => {},
    getUniformLocation: () => ({}),
    deleteTexture: () => {},
    deleteBuffer: () => {},
    deleteFramebuffer: () => {},
    deleteRenderbuffer: () => {},
    deleteVertexArray: () => {},
  };

  const glCanvas = {
    width: 640,
    height: 480,
    getContext: (kind: string) => (kind === "webgl2" ? fakeGl : null),
  } as unknown as HTMLCanvasElement;
  const glBackend = WebGl2Backend.create(glCanvas);
  assert.ok(glBackend !== null);

  // Even when given a Compute LLE stream with Slot 4/5, WebGL2 ignores them and executes approximate HLE
  glDrawArraysCalls = 0;
  const glM1 = glBackend.executeGpuCommands(computeStream, 1, 1);
  const glM2 = glBackend.executeGpuCommands(computeStream, 2, 2);
  const glM4 = glBackend.executeGpuCommands(computeStream, 4, 3);
  assert.equal(glM1.computeLleDispatched, false);
  assert.equal(glM1.targetWidth, 320);
  assert.equal(glM1.targetHeight, 240);
  assert.equal(glM2.targetWidth, 640);
  assert.equal(glM2.targetHeight, 480);
  assert.equal(glM4.targetWidth, 1280);
  assert.equal(glM4.targetHeight, 960);
  assert.ok(glDrawArraysCalls >= 3);

  // present2D composites N64 VI AA/divot/gamma overlay, and empty stream clears stale overlay
  glPresentTags = [];
  glBackend.present2D(n64Surf, 4);
  assert.deepEqual(glPresentTags, ["present2d", "n64-composite"]);
  glPresentTags = [];
  presentMainThreadFrame(glBackend, {
    frameIndex: 5,
    framePixels: n64Surf.pixels,
    frameWidth: 320,
    frameHeight: 240,
    gpuCmdBytes: new Uint8Array(0),
    n643dScale: 2,
  });
  assert.deepEqual(glPresentTags, ["present2d"]);

  // WebGL2 async Virtual RTT readback does not block synchronously
  const rbStream = new GpuCommandStreamBuilder(512);
  rbStream.pushBeginPass(1, 1, 0xff112233, 1.0);
  rbStream.pushBindPipeline(ShaderPipelineId.N64Rdp, 0);
  rbStream.pushCaptureVirtualRtt(1, 0, CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK, 320, 240);
  rbStream.pushEndPass();
  glBackend.executeGpuCommands(rbStream.toOwnedBytes(), 1, 6);
  assert.equal(glReadPixelsCalls, 0);
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(glReadPixelsCalls, 1);
  assert.equal(glBackend.getVirtualRttReadback(1)?.[0], 0xab);
  glBackend.dispose();

  // 2. WebGpuBackend Compute Parallel LLE RDP + HLE Fallback + VI Composite
  const computeDispatches: Array<readonly [number, number, number]> = [];
  const tmemWriteSizes: number[] = [];
  const tmemBufferSizes: number[] = [];
  let computePipelinesCreated = 0;
  let copyBufToTexCalls = 0;
  let gpuPresentPipelines: string[] = [];

  const fakeDevice = {
    queue: {
      writeBuffer: (
        buf: { label?: string },
        _off: number,
        data: BufferSource,
        _dOff?: number,
        size?: number,
      ) => {
        const bytes = size ?? data.byteLength;
        assert.equal(bytes & 3, 0, "WebGPU writeBuffer size must be 4-byte aligned");
        if (buf?.label === "wmul-n64-rdp-tmem") {
          tmemWriteSizes.push(bytes);
        }
      },
      writeTexture: () => {},
      submit: () => {},
    },
    lost: new Promise(() => {}),
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createBuffer: (desc?: { label?: string; size?: number }) => {
      if (desc?.label === "wmul-n64-rdp-tmem" && typeof desc.size === "number") {
        tmemBufferSizes.push(desc.size);
      }
      return {
        label: desc?.label ?? "buf",
        mapAsync: async () => {},
        getMappedRange: () => new ArrayBuffer(320 * 240 * 4),
        unmap: () => {},
        destroy: () => {},
      };
    },
    createTexture: (desc?: { label?: string }) => ({
      label: desc?.label ?? "tex",
      createView: () => ({}),
      destroy: () => {},
    }),
    createSampler: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createBindGroup: () => ({}),
    createComputePipeline: (desc?: { label?: string }) => {
      computePipelinesCreated++;
      return {
        label: desc?.label ?? "compute-pl",
        getBindGroupLayout: () => ({}),
      };
    },
    createRenderPipeline: (desc?: { label?: string }) => ({
      label: desc?.label ?? "render-pl",
      getBindGroupLayout: () => ({}),
    }),
    createCommandEncoder: (encDesc?: { label?: string }) => ({
      beginComputePass: () => ({
        setPipeline: () => {},
        setBindGroup: () => {},
        dispatchWorkgroups: (x: number, y?: number, z?: number) => {
          computeDispatches.push([x, y ?? 1, z ?? 1]);
        },
        end: () => {},
      }),
      beginRenderPass: () => {
        let curPl = "";
        const isPresent = encDesc?.label === "wmul-frame";
        return {
          setPipeline: (pl: { label?: string }) => {
            curPl = pl.label ?? "";
          },
          setBindGroup: () => {},
          setVertexBuffer: () => {},
          setIndexBuffer: () => {},
          setViewport: () => {},
          setScissorRect: () => {},
          setStencilReference: () => {},
          draw: () => {
            if (isPresent) gpuPresentPipelines.push(curPl);
          },
          drawIndexed: () => {},
          end: () => {},
        };
      },
      copyBufferToTexture: () => {
        copyBufToTexCalls++;
      },
      copyTextureToTexture: () => {},
      copyTextureToBuffer: () => {},
      finish: () => ({}),
    }),
    pushErrorScope: () => {},
    popErrorScope: async () => null,
    destroy: () => {},
  };

  const g = globalThis as unknown as Record<string, unknown>;
  const prevNavDesc = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const prevBuf = g.GPUBufferUsage;
  const prevTex = g.GPUTextureUsage;
  const prevStage = g.GPUShaderStage;

  Object.defineProperty(globalThis, "navigator", {
    value: {
      gpu: {
        requestAdapter: async () => ({ requestDevice: async () => fakeDevice }),
        getPreferredCanvasFormat: () => "bgra8unorm",
      },
    },
    configurable: true,
    writable: true,
  });
  g.GPUBufferUsage = {
    MAP_READ: 1,
    COPY_SRC: 4,
    COPY_DST: 8,
    INDEX: 16,
    VERTEX: 32,
    UNIFORM: 64,
    STORAGE: 128,
  };
  g.GPUTextureUsage = {
    COPY_SRC: 1,
    COPY_DST: 2,
    TEXTURE_BINDING: 4,
    STORAGE_BINDING: 8,
    RENDER_ATTACHMENT: 16,
  };
  g.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

  try {
    const gpuCanvas = {
      width: 640,
      height: 480,
      getContext: (kind: string) =>
        kind === "webgpu"
          ? { configure: () => {}, getCurrentTexture: () => ({ createView: () => ({}) }) }
          : null,
    } as unknown as HTMLCanvasElement;
    const gpuBackend = await WebGpuBackend.create(gpuCanvas);
    assert.ok(gpuBackend !== null);

    // Compute LLE dispatch at 1x (320x240 -> 40x30 workgroups) and 2x (640x480 -> 80x60 workgroups)
    const c1x = gpuBackend.executeGpuCommands(computeStream, 1, 1);
    const c2x = gpuBackend.executeGpuCommands(computeStream, 2, 2);
    assert.equal(c1x.computeLleDispatched, true);
    assert.equal(c1x.targetWidth, 320);
    assert.equal(c1x.targetHeight, 240);
    assert.equal(c2x.computeLleDispatched, true);
    assert.equal(c2x.targetWidth, 640);
    assert.equal(c2x.targetHeight, 480);
    assert.equal(computePipelinesCreated, 1);
    assert.deepEqual(computeDispatches[0], [40, 30, 1]);
    assert.deepEqual(computeDispatches[1], [80, 60, 1]);
    assert.equal(copyBufToTexCalls, 2);

    // present2D composites N64 VI AA/divot/gamma overlay cleanly
    gpuPresentPipelines = [];
    gpuBackend.present2D(n64Surf, 2);
    assert.deepEqual(gpuPresentPipelines, ["wmul-present-builtin", "wmul-n64-rdp-overlay-pl"]);

    // When BindPipeline bit 0 is clear, WebGpuBackend switches cleanly to HLE vertex/fragment path
    const prevDispatches = computeDispatches.length;
    const hleM = gpuBackend.executeGpuCommands(hleStream, 1, 3);
    assert.equal(hleM.computeLleDispatched, false);
    assert.equal(computeDispatches.length, prevDispatches);
    assert.equal(hleM.drawCalls, 2);
    assert.equal(hleM.rttCaptures, 1);
    assert.equal(hleM.rttBinds, 1);

    // Multi-snapshot Slot 5 TMEM (3 × 4096 = 12288 B) grows tmemBuffer & uploads full slice
    const multiTmemBuilder = new GpuCommandStreamBuilder(16384);
    multiTmemBuilder.pushBeginPass(0, 0, 0, 1.0);
    multiTmemBuilder.pushBindPipeline(ShaderPipelineId.N64Rdp, N64_PIPELINE_FLAG.COMPUTE_LLE);
    const multiRdp1 = packN64Rdp1Payload(
      {
        fbWidth: 320,
        fbHeight: 240,
        fbOrigin: 0x00100000,
        fbFormatSize: 2,
        zbOrigin: 0x00200000,
        flags: 1 | N64_RDP1_FLAG.TMEM_DIRTY,
      },
      [
        { hi: (N64_RDP_TMEM_MARKER_HI_PREFIX << 16) | 2, lo: N64_RDP_TMEM_MARKER_LO },
        { hi: (N64_RDP_CMD.SYNC_FULL << 24), lo: 0 },
      ],
    );
    multiTmemBuilder.pushSetUniforms(N64_RDP_LLE_SLOT, multiRdp1);
    multiTmemBuilder.pushSetUniforms(N64_RDP_TMEM_SLOT, new Uint8Array(N64_RDP_TMEM_BYTES * 3));
    multiTmemBuilder.pushEndPass();
    const multiMetrics = gpuBackend.executeGpuCommands(multiTmemBuilder.toOwnedBytes(), 1, 4);
    assert.equal(multiMetrics.computeLleDispatched, true);
    assert.equal(tmemWriteSizes[tmemWriteSizes.length - 1], N64_RDP_TMEM_BYTES * 3);
    assert.ok(
      tmemBufferSizes[tmemBufferSizes.length - 1]! >= N64_RDP_TMEM_BYTES * 3,
      `Expected resized TMEM buffer >= 12288 B, got ${tmemBufferSizes[tmemBufferSizes.length - 1]}`,
    );

    gpuBackend.dispose();
  } finally {
    if (prevNavDesc) {
      Object.defineProperty(globalThis, "navigator", prevNavDesc);
    }
    g.GPUBufferUsage = prevBuf;
    g.GPUTextureUsage = prevTex;
    g.GPUShaderStage = prevStage;
  }
});

function buildComputeLleOnlyStream(
  cmds: readonly N64Rdp1Command64[],
  tmem: Uint8Array,
  opts: { fbWidth?: number; fbHeight?: number; fbOrigin?: number; zbOrigin?: number; fbFormatSize?: number } = {},
): Uint8Array {
  const fbW = opts.fbWidth ?? 160;
  const fbH = opts.fbHeight ?? 120;
  const b = new GpuCommandStreamBuilder(Math.max(16384, tmem.byteLength + cmds.length * 8 + 1024));
  b.pushBeginPass(0, 0, 0xff000000, 1.0);
  b.pushBindPipeline(ShaderPipelineId.N64Rdp, N64_PIPELINE_FLAG.COMPUTE_LLE);
  b.pushSetUniforms(0, packN64RdpUniformSlot0(createDefaultN64RdpSlot0(1, fbW, fbH)));
  const rdp1 = packN64Rdp1Payload(
    {
      fbWidth: fbW,
      fbHeight: fbH,
      fbOrigin: opts.fbOrigin ?? 0x00100000,
      fbFormatSize: opts.fbFormatSize ?? 2,
      zbOrigin: opts.zbOrigin ?? 0x00200000,
      flags: 1 | N64_RDP1_FLAG.TMEM_DIRTY | N64_RDP1_FLAG.ZBUF_ENABLE,
    },
    cmds,
  );
  b.pushSetUniforms(N64_RDP_LLE_SLOT, rdp1);
  b.pushSetUniforms(N64_RDP_TMEM_SLOT, tmem);
  b.pushEndPass();
  return b.toOwnedBytes();
}

function cmdFillRect(xl: number, yl: number, xh: number, yh: number): N64Rdp1Command64 {
  return {
    hi:
      ((N64_RDP_CMD.FILL_RECTANGLE & 0x3f) << 24) |
      (((xh << 2) & 0xfff) << 12) |
      ((yh << 2) & 0xfff),
    lo: (((xl << 2) & 0xfff) << 12) | ((yl << 2) & 0xfff),
  };
}

function cmdTexRect(
  op: number,
  tid: number,
  xl: number,
  yl: number,
  xh: number,
  yh: number,
  s0: number,
  t0: number,
  dsdx: number,
  dtdy: number,
): [N64Rdp1Command64, N64Rdp1Command64] {
  const s16 = (v: number) => Math.round(v) & 0xffff;
  return [
    {
      hi: ((op & 0x3f) << 24) | (((xh << 2) & 0xfff) << 12) | ((yh << 2) & 0xfff),
      lo: ((tid & 7) << 24) | (((xl << 2) & 0xfff) << 12) | ((yl << 2) & 0xfff),
    },
    {
      hi: (s16(s0 * 32) << 16) | s16(t0 * 32),
      lo: (s16(dsdx * 1024) << 16) | s16(dtdy * 1024),
    },
  ];
}

function cmdTriEdge(
  op: number,
  lft: number,
  tid: number,
  yh: number,
  ym: number,
  yl: number,
  xl: number,
  dxldy: number,
  xh: number,
  dxhdy: number,
  xm: number,
  dxmdy: number,
): N64Rdp1Command64[] {
  const fx16 = (v: number) => Math.round(v * 65536) >>> 0;
  return [
    {
      hi: ((op & 0x3f) << 24) | ((lft & 1) << 23) | ((tid & 7) << 16) | ((yl << 2) & 0x3fff),
      lo: (((ym << 2) & 0x3fff) << 16) | ((yh << 2) & 0x3fff),
    },
    { hi: fx16(xl), lo: fx16(dxldy) },
    { hi: fx16(xh), lo: fx16(dxhdy) },
    { hi: fx16(xm), lo: fx16(dxmdy) },
  ];
}

test("Phase 14 QA fixes: Cycle-1 combiner, LOD_FRACTION=1.0, blender m1a_0, and FillTriangle striped fill", () => {
  // 1. Cycle-1 combiner (SET_COMBINE = 3C0000C1_0F2001FF: Cycle 0 all zero, Cycle 1 = TEXEL0, Alpha = TEXEL0_A * LOD_FRAC)
  //    with tex_lod_en = 0 -> LOD_FRACTION defaults to 1.0 even though prim_lod_frac = 0.0!
  const tmem = new Uint8Array(N64_RDP_TMEM_BYTES);
  // Texel (0,0) = opaque blue RGBA5551 (0x003F), Texel (1,0) = transparent black (0x0000)
  tmem[0] = 0x00;
  tmem[1] = 0x3f;
  tmem[2] = 0x00;
  tmem[3] = 0x00;

  const makeCycle1TexStream = (texLodEn: boolean): Uint8Array => {
    const otherHi = texLodEn ? (0x002830 | (1 << 16)) : 0x002830;
    const cmds: N64Rdp1Command64[] = [
      { hi: (N64_RDP_CMD.SET_COLOR_IMAGE << 24) | (2 << 19) | 159, lo: 0x00100000 },
      { hi: (N64_RDP_CMD.SET_SCISSOR << 24), lo: ((160 << 2) << 12) | (120 << 2) },
      // Fill yellow background (RGBA5551 0xFFC1)
      { hi: (N64_RDP_CMD.SET_OTHER_MODES << 24) | (3 << 20), lo: 0 },
      { hi: (N64_RDP_CMD.SET_FILL_COLOR << 24), lo: 0xffc1ffc1 },
      cmdFillRect(0, 0, 159, 119),
      // SetTile RGBA16 line=1 tmem=0, SetTileSize (0,0)-(3,3)
      { hi: (N64_RDP_CMD.SET_TILE << 24) | (2 << 19) | (1 << 9), lo: 0 },
      { hi: (N64_RDP_CMD.SET_TILE_SIZE << 24), lo: ((3 << 2) << 12) | (3 << 2) },
      // 1-Cycle mode + force_blend = 1 (CLR_IN*A_IN + CLR_MEM*(1-A_IN)) + non-zero prim_lod_frac (0x80)
      { hi: (N64_RDP_CMD.SET_OTHER_MODES << 24) | otherHi, lo: 0x00404040 },
      { hi: (N64_RDP_CMD.SET_PRIM_COLOR << 24) | 0x80, lo: 0x00000000 },
      { hi: (N64_RDP_CMD.SET_COMBINE << 24) | 0x0000c1, lo: 0x0f2001ff },
      ...cmdTexRect(N64_RDP_CMD.TEXTURE_RECTANGLE, 0, 8, 8, 12, 12, 0, 0, 1, 1),
    ];
    return buildComputeLleOnlyStream(cmds, tmem);
  };

  const resLodDefault = executeN64RdpCpuReference(makeCycle1TexStream(false), 1);
  assert.equal(resLodDefault.width, 160);
  const pxBlue = (8 * resLodDefault.width + 8) * 4;
  const pxTrans = (8 * resLodDefault.width + 9) * 4;
  assert.deepEqual(
    Array.from(resLodDefault.pixels.subarray(pxBlue, pxBlue + 4)),
    [0, 0, 255, 255],
    "1-Cycle combiner must evaluate Cycle 1 with lod_frac=1.0 when tex_lod_en=0",
  );
  assert.deepEqual(
    Array.from(resLodDefault.pixels.subarray(pxTrans, pxTrans + 4)),
    [255, 255, 0, 255],
    "Transparent texel (a=0) with force_blend=1 must preserve yellow background",
  );

  const resLodEnabledZero = executeN64RdpCpuReference(makeCycle1TexStream(true), 1);
  assert.deepEqual(
    Array.from(resLodEnabledZero.pixels.subarray(pxBlue, pxBlue + 4)),
    [255, 255, 0, 255],
    "When tex_lod_en=1, lod_frac=0.0 (distinct from prim_lod_frac) blends 100% background",
  );

  // 2. 1-Cycle Blender (force_blend == 0) selects Operand P via blend_m1a_0()
  const blendCmds: N64Rdp1Command64[] = [
    { hi: (N64_RDP_CMD.SET_COLOR_IMAGE << 24) | (2 << 19) | 159, lo: 0x00100000 },
    { hi: (N64_RDP_CMD.SET_SCISSOR << 24), lo: ((160 << 2) << 12) | (120 << 2) },
    { hi: (N64_RDP_CMD.SET_COMBINE << 24), lo: 0 }, // CC outputs black
    // m1a_0 = 2 (BLEND_COLOR), force_blend = 0
    { hi: (N64_RDP_CMD.SET_OTHER_MODES << 24) | 0x002830, lo: 0x80000000 },
    { hi: (N64_RDP_CMD.SET_BLEND_COLOR << 24), lo: 0xffff00ff }, // yellow
    cmdFillRect(4, 4, 20, 20),
    // m1a_0 = 3 (FOG_COLOR), force_blend = 0
    { hi: (N64_RDP_CMD.SET_OTHER_MODES << 24) | 0x002830, lo: 0xc0000000 },
    { hi: (N64_RDP_CMD.SET_FOG_COLOR << 24), lo: 0x00ff00ff }, // green
    cmdFillRect(24, 4, 40, 20),
    // 2-Cycle opaque (IM_RD=1, FORCE_BL=0, p0=0/a0=3[0]/b0=3[0] zero-denom -> clamp(p), p1=2[BLEND_COLOR])
    // Exercises BOTH zero-denominator guard (returns p instead of 0) AND TwoCycle force_blend==0 (ignores IM_RD)
    { hi: (N64_RDP_CMD.SET_OTHER_MODES << 24) | (1 << 20), lo: (2 << 28) | (3 << 26) | (3 << 18) | 0x0040 },
    { hi: (N64_RDP_CMD.SET_BLEND_COLOR << 24), lo: 0x00ffffff }, // cyan
    cmdFillRect(44, 4, 60, 20),
    // 1-Cycle force_blend=1 with a0=3 (0.0), b0=3 (0.0) -> denom=0 -> must return clamp(p0=BLEND_COLOR) instead of black
    { hi: (N64_RDP_CMD.SET_OTHER_MODES << 24) | 0x002830, lo: (2 << 30) | (3 << 26) | (3 << 18) | 0x4000 },
    { hi: (N64_RDP_CMD.SET_BLEND_COLOR << 24), lo: 0xff00ffff }, // magenta
    cmdFillRect(64, 4, 80, 20),
  ];
  const blendRes = executeN64RdpCpuReference(buildComputeLleOnlyStream(blendCmds, tmem), 1);
  assert.deepEqual(
    Array.from(blendRes.pixels.subarray((10 * blendRes.width + 10) * 4, (10 * blendRes.width + 10) * 4 + 4)),
    [255, 255, 0, 255],
  );
  assert.deepEqual(
    Array.from(blendRes.pixels.subarray((10 * blendRes.width + 30) * 4, (10 * blendRes.width + 30) * 4 + 4)),
    [0, 255, 0, 255],
  );
  assert.deepEqual(
    Array.from(blendRes.pixels.subarray((10 * blendRes.width + 50) * 4, (10 * blendRes.width + 50) * 4 + 4)),
    [0, 255, 255, 255],
    "TwoCycle IM_RD=1 FORCE_BL=0 must select Operand P1 without blending",
  );
  assert.deepEqual(
    Array.from(blendRes.pixels.subarray((10 * blendRes.width + 70) * 4, (10 * blendRes.width + 70) * 4 + 4)),
    [255, 0, 255, 255],
    "Zero-denominator blender (a+b <= 0.0001) must return clamp(p, 0, 1)",
  );

  // 3. HLE CPU reference also evaluates Cycle 1, lod_frac=1.0, and blend_m1a_0=BLEND_COLOR
  const hleB = new GpuCommandStreamBuilder(4096);
  hleB.pushBeginPass(0, 1, 0xff000000, 1.0);
  hleB.pushBindPipeline(ShaderPipelineId.N64Rdp, 0);
  hleB.pushSetViewport(0, 0, 160, 120, 0, 1);
  hleB.pushSetScissor(0, 0, 160, 120);
  const hleSlot0 = createDefaultN64RdpSlot0(1, 160, 120);
  hleSlot0.blendColor = [1.0, 0.0, 1.0, 1.0];
  hleSlot0.combineRegs = [0x0000c1, 0x0f2001ff, 0x002830, 0x80000000];
  hleB.pushSetUniforms(0, packN64RdpUniformSlot0(hleSlot0));
  hleB.pushUploadVertices(N64_RDP_VERTEX_STRIDE_BYTES, 6, makeN64HleQuadVertices([0, 0, 0, 0], 0, 0));
  hleB.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
  hleB.pushEndPass();
  const hleRes = executeN64RdpCpuReference(hleB.toOwnedBytes(), 1);
  const hleMid = (60 * hleRes.width + 80) * 4;
  assert.deepEqual(
    Array.from(hleRes.pixels.subarray(hleMid, hleMid + 4)),
    [255, 0, 255, 255],
    "HLE 1-Cycle force_blend=0 with m1a_0=2 must output blend_color opaquely",
  );

  // 4. FillTriangle in CycleType::Fill with 16-bit even/odd striped fill_color (white / red)
  const fillTriCmds: N64Rdp1Command64[] = [
    { hi: (N64_RDP_CMD.SET_COLOR_IMAGE << 24) | (2 << 19) | 159, lo: 0x00100000 },
    { hi: (N64_RDP_CMD.SET_SCISSOR << 24), lo: ((160 << 2) << 12) | (120 << 2) },
    { hi: (N64_RDP_CMD.SET_OTHER_MODES << 24) | (3 << 20), lo: 0 }, // CycleType::Fill
    { hi: (N64_RDP_CMD.SET_FILL_COLOR << 24), lo: 0xfffff801 }, // even=white, odd=red
    // Left-major triangle covering y=[10, 40), x=[10, 10 + (y - 10)]
    ...cmdTriEdge(N64_RDP_CMD.FILL_TRIANGLE, 1, 0, 10, 40, 40, 10, 0, 10, 0, 10, 1.0),
  ];
  const fillTriRes = executeN64RdpCpuReference(buildComputeLleOnlyStream(fillTriCmds, tmem), 1);
  const triEven = (30 * fillTriRes.width + 14) * 4;
  const triOdd = (30 * fillTriRes.width + 15) * 4;
  const triOut = (30 * fillTriRes.width + 45) * 4;
  assert.deepEqual(Array.from(fillTriRes.pixels.subarray(triEven, triEven + 4)), [255, 255, 255, 255]);
  assert.deepEqual(Array.from(fillTriRes.pixels.subarray(triOdd, triOdd + 4)), [255, 0, 0, 255]);
  assert.deepEqual(Array.from(fillTriRes.pixels.subarray(triOut, triOut + 4)), [0, 0, 0, 0]);
});

test("Phase 14 QA fixes: multi-snapshot TMEM switching, LoadTile, TexRectFlip, and Z-buffer routing + depth test", () => {
  // 2 TMEM snapshots (8192 B):
  // - Snapshot 0: row 0 = red (0xF801), row 1 (odd ^ 4 -> offset 8^4=12) = green (0x07C1)
  // - Snapshot 1: row 0 = blue (0x003F)
  const tmem = new Uint8Array(N64_RDP_TMEM_BYTES * 2);
  tmem[0] = 0xf8;
  tmem[1] = 0x01; // snap 0, row 0, s=0 -> red
  tmem[12] = 0x07;
  tmem[13] = 0xc1; // snap 0, row 1 (base=8, ^4=12), s=0 -> green
  tmem[N64_RDP_TMEM_BYTES + 0] = 0x00;
  tmem[N64_RDP_TMEM_BYTES + 1] = 0x3f; // snap 1, row 0, s=0 -> blue

  const cmds: N64Rdp1Command64[] = [
    { hi: (N64_RDP_CMD.SET_Z_IMAGE << 24), lo: 0x00200000 },
    { hi: (N64_RDP_CMD.SET_COLOR_IMAGE << 24) | (2 << 19) | 159, lo: 0x00100000 },
    { hi: (N64_RDP_CMD.SET_SCISSOR << 24), lo: ((160 << 2) << 12) | (120 << 2) },
    // 1. Clear color framebuffer to yellow (0xFFC1)
    { hi: (N64_RDP_CMD.SET_OTHER_MODES << 24) | (3 << 20), lo: 0 },
    { hi: (N64_RDP_CMD.SET_FILL_COLOR << 24), lo: 0xffc1ffc1 },
    cmdFillRect(0, 0, 159, 119),
    // 2. Switch ColorImage to zb_origin (0x00200000) and clear Z-buffer to 0xFFFC (max Z = 0x3FFFF)
    //    Must route to mem_z WITHOUT overwriting yellow mem_color!
    { hi: (N64_RDP_CMD.SET_COLOR_IMAGE << 24) | (2 << 19) | 159, lo: 0x00200000 },
    { hi: (N64_RDP_CMD.SET_FILL_COLOR << 24), lo: 0xfffcfffc },
    cmdFillRect(0, 0, 159, 119),
    // 3. Switch ColorImage back to fb_origin (0x00100000)
    { hi: (N64_RDP_CMD.SET_COLOR_IMAGE << 24) | (2 << 19) | 159, lo: 0x00100000 },
    // 4. SetTile RGBA16 line=1, LoadTile (0x34!) sets sl=0, tl=0, sh=3, th=3
    { hi: (N64_RDP_CMD.SET_TILE << 24) | (2 << 19) | (1 << 9), lo: 0 },
    { hi: (N64_RDP_CMD.LOAD_TILE << 24), lo: ((3 << 2) << 12) | (3 << 2) },
    // Copy mode: draw TexRect using TMEM snapshot 0
    { hi: (N64_RDP_CMD.SET_OTHER_MODES << 24) | (2 << 20), lo: 0 },
    { hi: (N64_RDP_TMEM_MARKER_HI_PREFIX << 16) | 0, lo: N64_RDP_TMEM_MARKER_LO },
    ...cmdTexRect(N64_RDP_CMD.TEXTURE_RECTANGLE, 0, 4, 4, 7, 7, 0, 0, 4, 1),
    // Switch to TMEM snapshot 1 via locked "TMEM" Nop marker and draw TextureRectangleFlip (0x25)
    { hi: (N64_RDP_TMEM_MARKER_HI_PREFIX << 16) | 1, lo: N64_RDP_TMEM_MARKER_LO },
    ...cmdTexRect(N64_RDP_CMD.TEXTURE_RECTANGLE_FLIP, 0, 16, 4, 19, 7, 0, 0, 4, 1),
    // 5. Z-buffered triangles (0x09 FILL_ZBUF_TRIANGLE) using Cycle-1 BLEND_COLOR (m1a_0 = 2, z_cmp + z_upd)
    { hi: (N64_RDP_CMD.SET_COMBINE << 24), lo: 0 },
    { hi: (N64_RDP_CMD.SET_OTHER_MODES << 24) | 0x002830, lo: 0x80000070 },
    // Near triangle (RED, z = 4096 -> z_val * 8 = 32768) covering y=[30, 50), x=[10..30]
    { hi: (N64_RDP_CMD.SET_BLEND_COLOR << 24), lo: 0xff0000ff },
    ...cmdTriEdge(N64_RDP_CMD.FILL_ZBUF_TRIANGLE, 1, 0, 30, 50, 50, 10, 0, 10, 0, 30, 0),
    { hi: (4096 * 65536) >>> 0, lo: 0 }, // z0, dzdx=0
    { hi: 0, lo: 0 }, // dzde=0, dzdy=0
    // Far overlapping triangle (GREEN, z = 16384 -> z_val * 8 = 131072) covering y=[30, 50), x=[20..45]
    { hi: (N64_RDP_CMD.SET_BLEND_COLOR << 24), lo: 0x00ff00ff },
    ...cmdTriEdge(N64_RDP_CMD.FILL_ZBUF_TRIANGLE, 1, 0, 30, 50, 50, 20, 0, 20, 0, 45, 0),
    { hi: (16384 * 65536) >>> 0, lo: 0 },
    { hi: 0, lo: 0 },
    // 6. Textured 1-Cycle triangle (0x0A TEXTURE_TRIANGLE) sampling TMEM snapshot 1 (BLUE) via Cycle-1 combiner
    { hi: (N64_RDP_CMD.SET_OTHER_MODES << 24) | 0x002830, lo: 0x00404040 },
    { hi: (N64_RDP_CMD.SET_COMBINE << 24) | 0x0000c1, lo: 0x0f2001ff },
    ...cmdTriEdge(N64_RDP_CMD.TEXTURE_TRIANGLE, 1, 0, 60, 80, 80, 10, 0, 10, 0, 30, 0),
    // 8 texture coefficient words (s=0, t=0, w=32768 -> sTex=0, tTex=0 -> snap 1 blue!)
    { hi: 0, lo: 0 },
    { hi: 0, lo: 0 },
    { hi: 0, lo: 0 },
    { hi: 0, lo: 0 },
    { hi: 0, lo: 0 },
    { hi: 0, lo: 0 },
    { hi: 0, lo: 0 },
    { hi: 0, lo: 0 },
  ];

  const res = executeN64RdpCpuReference(buildComputeLleOnlyStream(cmds, tmem), 1);
  assert.equal(res.width, 160);
  const pxAt = (x: number, y: number) =>
    Array.from(res.pixels.subarray((y * res.width + x) * 4, (y * res.width + x) * 4 + 4));

  // Uncovered background pixel must stay yellow (proving Z-buffer clear routed to mem_z, NOT mem_color!)
  assert.deepEqual(pxAt(120, 100), [255, 255, 0, 255]);
  // Snapshot 0 TexRect row 0 -> red, row 1 -> green (odd-row ^ 4 swap + LoadTile bounds)
  assert.deepEqual(pxAt(4, 4), [255, 0, 0, 255]);
  assert.deepEqual(pxAt(4, 5), [0, 255, 0, 255]);
  // Snapshot 1 TexRectFlip -> blue (proving multi-snapshot "TMEM" switch!)
  assert.deepEqual(pxAt(16, 4), [0, 0, 255, 255]);
  // Z-buffer depth test: overlap (x=25, y=40) keeps NEAR RED; non-overlap (x=40, y=40) draws FAR GREEN
  assert.deepEqual(pxAt(25, 40), [255, 0, 0, 255]);
  assert.deepEqual(pxAt(40, 40), [0, 255, 0, 255]);
  // 1-Cycle Textured Triangle sampling Snapshot 1 -> BLUE
  assert.deepEqual(pxAt(20, 70), [0, 0, 255, 255]);
  assert.equal(res.metrics.trianglesSubmitted, 3);
  assert.ok(res.metrics.drawCalls >= 7);
});

test("Compute LLE Copy mode + ALPHA_COMPARE_EN=1 with unset SET_BLEND_COLOR discards alpha==0 texels", () => {
  // Regression for HelloWorldRDP16BPP Line 5 (`OTHER_MODES = 0x2F208000_00000001`):
  // Default `blend_color` is `(0, 0, 0, 1)` matching hardware `RdpColors::default()`,
  // so `alpha == 0` background texels are discarded while `alpha == 1` glyph texels render cleanly.
  const tmem = new Uint8Array(N64_RDP_TMEM_BYTES);
  // Row 0 RGBA16 texels: [0x0000 transparent, 0xF801 red, 0x0000 transparent, 0x07C1 green]
  tmem[0] = 0x00;
  tmem[1] = 0x00;
  tmem[2] = 0xf8;
  tmem[3] = 0x01;
  tmem[4] = 0x00;
  tmem[5] = 0x00;
  tmem[6] = 0x07;
  tmem[7] = 0xc1;

  const cmds: N64Rdp1Command64[] = [
    { hi: (N64_RDP_CMD.SET_COLOR_IMAGE << 24) | (2 << 19) | 159, lo: 0x00100000 },
    { hi: (N64_RDP_CMD.SET_SCISSOR << 24), lo: ((160 << 2) << 12) | (120 << 2) },
    // Fill yellow background (RGBA5551 0xFFC1)
    { hi: (N64_RDP_CMD.SET_OTHER_MODES << 24) | (3 << 20), lo: 0 },
    { hi: (N64_RDP_CMD.SET_FILL_COLOR << 24), lo: 0xffc1ffc1 },
    cmdFillRect(0, 0, 159, 119),
    // SetTile RGBA16 line=1 tmem=0, SetTileSize (0,0)-(3,3)
    { hi: (N64_RDP_CMD.SET_TILE << 24) | (2 << 19) | (1 << 9), lo: 0 },
    { hi: (N64_RDP_CMD.SET_TILE_SIZE << 24), lo: ((3 << 2) << 12) | (3 << 2) },
    // Copy mode + ALPHA_COMPARE_EN = 1 with NO prior SET_BLEND_COLOR
    { hi: 0x2f208000, lo: 0x00000001 },
    ...cmdTexRect(N64_RDP_CMD.TEXTURE_RECTANGLE, 0, 8, 8, 11, 11, 0, 0, 4, 1),
  ];

  const res = executeN64RdpCpuReference(buildComputeLleOnlyStream(cmds, tmem), 1);
  assert.equal(res.computeLleExecuted, true);
  const pxAt = (x: number, y: number) =>
    Array.from(res.pixels.subarray((y * res.width + x) * 4, (y * res.width + x) * 4 + 4));

  // Transparent texels (x=8, x=10) discarded -> yellow background preserved
  assert.deepEqual(pxAt(8, 8), [255, 255, 0, 255]);
  assert.deepEqual(pxAt(10, 8), [255, 255, 0, 255]);
  // Opaque texels (x=9 red, x=11 green) pass alpha compare cleanly
  assert.deepEqual(pxAt(9, 8), [255, 0, 0, 255]);
  assert.deepEqual(pxAt(11, 8), [0, 255, 0, 255]);
});
