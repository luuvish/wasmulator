// SPDX-License-Identifier: MIT
// Comprehensive Phase 8 PS1 / PSX Web Runtime unit test suite:
// - SystemId.Psx = 8, SYSTEM_SLUGS, SystemDescriptor (dynamic 256x240..640x480 4:3, NTSC/PAL, 4P DualShock + Rumble,
//   hot-swappable Disc, dual 128 KiB Memory Cards mc0/mc1, optional 512 KiB psx-bios HLE/BYO) & clean media auto-detect
// - Locked SHADER_PSX_3D (ShaderPipelineId.Psx3d = 3) WGP1 binary layout (48 B vertices, 64 B Uniform Slot 0, GP0(E2) tex window,
//   15-bit STP texel alpha encoding, 8-slot Virtual VRAM RTT pool) & WGSL/GLSL ES 3.00 byte-exact sync
// - CPU reference rasterizer parity: flat/Gouraud, tex*color*2.0 modulation, raw texture, tex window, 0x0000 discard,
//   all 4 PSX semi-transparency blend modes + STP=0 opaque preservation, mask bit check/set, PGXP vs affine w, 4x4 Bayer dithering,
//   RGB555 vs 24-bit True Color, dynamic 256x240..640x480 at 1x-4x & Virtual VRAM RTT capture/bind
// - WebGPU & WebGL2 SHADER_PSX_3D execution, multi-batch flush, PSNR/draw-state parity (1x/2x/4x), present2D composite & async RTT readback
// - WasmHybridCore("psx"), >64 MiB FileReaderSync streaming, disc hot-swap without reset, Pin to OPFS, psx-bios validation & mc0/mc1 OPFS flush
// - 4P DualShock input (LX/LY/RX/RY, L1..R3), 4P Rumble & neutral MIT SVG DualShock virtual touch pad
// - PsxGameSharkDecoder 100% parity with Rust (30/80/10/11/20/21/D0..D3/E0..E3/50 + exact error cases)
// - psx-control.ts Worker RPC, MockCore("psx") end-to-end lifecycle & package.json build:wasm:psx invariants.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  getCheatFormatHint,
  getCheatPlaceholder,
  parseCheatCode,
  PSX_MAIN_RAM_MASK,
  PsxGameSharkDecoder,
} from "../src/abi/cheats.js";
import {
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  packInputFrame,
  PAD_BIT,
  padButtonBit,
  unpackInputFrame,
} from "../src/abi/input-frame.js";
import { createSystemDescriptor, MockCore } from "../src/abi/mock-core.js";
import {
  DEFAULT_PSX_RUNTIME_CONFIG,
  DEFAULT_PSX_VIDEO_OPTIONS,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  detectSystemFromMedia,
  PSX_BIOS_SIZE_BYTES,
  PSX_FIRMWARE_KEYS,
  PSX_MEDIA_SLOT,
  PSX_MEMORY_CARD_SIZE_BYTES,
  PSX_NTSC_FPS,
  PSX_PAL_FPS,
  SYSTEM_SLUGS,
  SystemId,
  systemIdFromSlug,
  systemSlugFromId,
  type PsxRuntimeConfig,
  type PsxVideoOptions,
} from "../src/abi/types.js";
import {
  normalizeRustDescriptor,
  registerGlobalHostBlockCallbacks,
  WasmHybridCore,
  type GlobalHostBlockBindings,
  type WasmBridgeMachineInstance,
} from "../src/abi/wasm-loader.js";
import { GamepadRumbleController, InputManager } from "../src/input/input-manager.js";
import {
  computeVirtualStickVector,
  deriveVirtualPadLayout,
  renderVirtualPadSvgMarkup,
} from "../src/input/virtual-pad-svg.js";
import { createCalibrationForSystem } from "../src/renderer/calibration.js";
import {
  CAPTURE_RTT_FLAG,
  computePsnrDb,
  createDefaultPsx3dSlot0,
  decodeGpuCommandStream,
  detectGpuStreamPipeline,
  detectPsxDisplayDimensions,
  downsampleRgbaTo1x,
  encodePsxTexel15ToRgba8,
  executePsx3dCpuReference,
  GpuCommandOpcode,
  GpuCommandStreamBuilder,
  GpuIndexFormat,
  GpuPrimitiveTopology,
  packPsx3dUniformSlot0,
  packPsx3dVertexAttr,
  packPsxTexWindow,
  PSX_3D_ATTR_BIT,
  PSX_3D_BASE_HEIGHT,
  PSX_3D_BASE_WIDTH,
  PSX_3D_FLAG_BIT,
  PSX_3D_UNIFORM_SLOT0_BYTES,
  PSX_3D_VERTEX_STRIDE_BYTES,
  PSX_BAYER_4X4_TABLE,
  PSX_BLEND_MODE,
  PSX_PIPELINE_FLAG,
  PSX_TEX_DEPTH,
  PSX_TEX_FLAG,
  PSX_VIRTUAL_RTT_POOL_SIZE,
  PSX_VRAM_BYTES,
  unpackPsx3dUniformSlot0,
  unpackPsx3dVertexAttr,
  unpackPsxTexWindow,
  verifyWebGpuWebGl2Parity,
} from "../src/renderer/gpu-command-decoder.js";
import {
  buildPsx3dGlslFragmentSource,
  buildPsx3dGlslVertexSource,
  PSX_3D_COMPOSITE_GLSL_FRAG,
  PSX_3D_COMPOSITE_WGSL,
  PSX_3D_GLSL,
  PSX_3D_WGSL,
} from "../src/renderer/psx-3d-shaders.js";
import { ShaderPipelineId } from "../src/renderer/types.js";
import { WebGl2Backend } from "../src/renderer/webgl2-backend.js";
import { WebGpuBackend } from "../src/renderer/webgpu-backend.js";
import {
  FileReaderSyncBlockDevice,
  selectMediaBackingStrategy,
  SMALL_MEDIA_MEMORY_LIMIT_BYTES,
  WorkerBlockStorageBridge,
  type BlobSliceLike,
} from "../src/storage/block-storage.js";
import { DebouncedFlushController } from "../src/storage/debounced-flush.js";
import {
  classifyFirmwareSlotStatus,
  createBlankPsxMemoryCard,
  inspectPsxMediaHeader,
  OpfsStore,
  validatePsxBiosBytes,
} from "../src/storage/opfs-store.js";
import {
  formatPsxFirmwareStatus,
  PSX_CONFIG_STORAGE_KEY,
  PSX_HLE_DEFAULT_BADGE,
  psxMemoryCardFilename,
  resolvePsxRuntimeConfig,
} from "../src/ui/shell-policy.js";
import { mountLargeMediaDevice } from "../src/worker/nds-control.js";
import {
  dispatchPsxControlMessage,
  getPsxRuntimeConfig,
  normalizePsxVideoOptions,
  swapPsxDiscBytes,
  swapPsxDiscDevice,
} from "../src/worker/psx-control.js";
import { presentMainThreadFrame } from "../src/worker/worker-client.js";

function makeBasePsxBridge(
  overrides: Partial<WasmBridgeMachineInstance> = {},
): WasmBridgeMachineInstance {
  return {
    descriptor_json: () => JSON.stringify({ display_name: "PlayStation (PSX)" }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 16384,
    video_buffer_len: () => PSX_3D_BASE_WIDTH * PSX_3D_BASE_HEIGHT * 4,
    video_width: () => PSX_3D_BASE_WIDTH,
    video_height: () => PSX_3D_BASE_HEIGHT,
    video_format: () => 0,
    video_field: () => 0,
    audio_buffer_ptr: () => 4096,
    audio_buffer_capacity_samples: () => 256,
    audio_samples_written: () => 0,
    gpu_cmd_buffer_ptr: () => 16384 + PSX_3D_BASE_WIDTH * PSX_3D_BASE_HEIGHT * 4,
    gpu_cmd_buffer_len: () => 0,
    block_io_buffer_ptr: () => 0,
    block_io_buffer_len: () => 0,
    set_audio_sample_rate_hz: () => {},
    frame_number: () => BigInt(0),
    persistent_dirty: () => false,
    run_frame: () => 0,
    reset: () => {},
    mount_media: () => {},
    eject_media: () => {},
    mount_firmware: () => {},
    flush_persistent_storage: () => {},
    save_state: () => new Uint8Array(64),
    load_state: () => {},
    add_cheat: () => 1,
    remove_cheat: () => true,
    set_cheat_enabled: () => true,
    clear_cheats: () => {},
    cheats_json: () => "{}",
    set_rewind_config: () => {},
    rewind_frames: () => BigInt(0),
    rewind_memory_bytes: () => 0,
    start_movie_recording: () => {},
    stop_movie_recording: () => new Uint8Array(0),
    load_movie: () => BigInt(0),
    stop_movie_playback: () => {},
    debug_memory_regions_json: () => "[]",
    debug_read_memory: () => new Uint8Array(0),
    debug_write_memory: () => 0,
    ...overrides,
  };
}

function makeFullscreenPsxQuadVertices(opts: {
  color: readonly [number, number, number, number];
  uv?: readonly [number, number];
  attrFlags: number;
  z?: number;
}): Uint8Array {
  const uv = opts.uv ?? [0.5, 0.5];
  const z = opts.z ?? 0.0;
  const positions: ReadonlyArray<readonly [number, number]> = [
    [-1, 1],
    [-1, -1],
    [1, -1],
    [-1, 1],
    [1, -1],
    [1, 1],
  ];
  const bytes = new Uint8Array(positions.length * PSX_3D_VERTEX_STRIDE_BYTES);
  const f32 = new Float32Array(bytes.buffer);
  for (let i = 0; i < positions.length; i++) {
    const o = i * 12;
    f32[o] = positions[i]![0];
    f32[o + 1] = positions[i]![1];
    f32[o + 2] = z;
    f32[o + 3] = 1.0;
    f32[o + 4] = opts.color[0];
    f32[o + 5] = opts.color[1];
    f32[o + 6] = opts.color[2];
    f32[o + 7] = opts.color[3];
    f32[o + 8] = uv[0];
    f32[o + 9] = uv[1];
    f32[o + 10] = opts.attrFlags;
    f32[o + 11] = z;
  }
  return bytes;
}

function buildTestPsx3dStream(
  rttTargetId = 8,
  dispWidth = PSX_3D_BASE_WIDTH,
  dispHeight = PSX_3D_BASE_HEIGHT,
): Uint8Array {
  const b = new GpuCommandStreamBuilder(4096);
  const texHash = 0x5053583132333435n;
  const texPixels = new Uint8Array(4 * 4 * 4);
  for (let i = 0; i < 16; i++) {
    const texel = (i & 1) !== 0 ? 0x8000 | 0x7c1f : 0x03e0; // alternating STP=1 magenta & STP=0 green
    const [r, g, bl, a] = encodePsxTexel15ToRgba8(texel);
    texPixels[i * 4] = r;
    texPixels[i * 4 + 1] = g;
    texPixels[i * 4 + 2] = bl;
    texPixels[i * 4 + 3] = a;
  }

  const slot0 = createDefaultPsx3dSlot0(1, dispWidth, dispHeight);
  slot0.psxFlags = PSX_3D_FLAG_BIT.PGXP_ENABLED | PSX_3D_FLAG_BIT.DITHER_ENABLED;
  slot0.blendMode = PSX_BLEND_MODE.OPAQUE;

  const opaqueAttr = packPsx3dVertexAttr({
    textured: true,
    gouraud: true,
    dither: true,
    texDepth: PSX_TEX_DEPTH.DIRECT15,
    alphaTestDiscard: true,
  });

  const semiAttr = packPsx3dVertexAttr({
    textured: true,
    semiTransparent: true,
    semiMode: 0,
    dither: true,
    texDepth: PSX_TEX_DEPTH.VIRTUAL_RTT,
    alphaTestDiscard: true,
  });

  const vBuf1 = new Uint8Array(3 * PSX_3D_VERTEX_STRIDE_BYTES);
  const vf1 = new Float32Array(vBuf1.buffer);
  const tri1: ReadonlyArray<readonly [number, number, number, number, number, number, number, number, number]> = [
    [0.0, 0.7, 0.1, 1.0, 0.9, 0.3, 0.3, 0.5, 0.0],
    [-0.65, -0.55, 0.1, 1.0, 0.3, 0.9, 0.4, 0.0, 1.0],
    [0.65, -0.55, 0.1, 1.0, 0.3, 0.5, 0.9, 1.0, 1.0],
  ];
  for (let i = 0; i < 3; i++) {
    const v = tri1[i]!;
    const o = i * 12;
    vf1[o] = v[0];
    vf1[o + 1] = v[1];
    vf1[o + 2] = v[2];
    vf1[o + 3] = v[3];
    vf1[o + 4] = v[4];
    vf1[o + 5] = v[5];
    vf1[o + 6] = v[6];
    vf1[o + 7] = 1.0;
    vf1[o + 8] = v[7];
    vf1[o + 9] = v[8];
    vf1[o + 10] = opaqueAttr;
    vf1[o + 11] = v[2];
  }

  const vBuf2 = new Uint8Array(3 * PSX_3D_VERTEX_STRIDE_BYTES);
  const vf2 = new Float32Array(vBuf2.buffer);
  const tri2: ReadonlyArray<readonly [number, number, number, number, number, number, number, number, number]> = [
    [-0.5, 0.5, 0.2, 1.0, 0.5, 0.5, 0.5, 0.0, 0.0],
    [-0.5, -0.5, 0.2, 1.0, 0.5, 0.5, 0.5, 0.0, 1.0],
    [0.5, -0.5, 0.2, 1.0, 0.5, 0.5, 0.5, 1.0, 1.0],
  ];
  for (let i = 0; i < 3; i++) {
    const v = tri2[i]!;
    const o = i * 12;
    vf2[o] = v[0];
    vf2[o + 1] = v[1];
    vf2[o + 2] = v[2];
    vf2[o + 3] = v[3];
    vf2[o + 4] = v[4];
    vf2[o + 5] = v[5];
    vf2[o + 6] = v[6];
    vf2[o + 7] = 1.0;
    vf2[o + 8] = v[7];
    vf2[o + 9] = v[8];
    vf2[o + 10] = semiAttr;
    vf2[o + 11] = v[2];
  }

  const indices = new Uint16Array([0, 1, 2]);
  const indexBytes = new Uint8Array(indices.buffer);

  // Pass 1: Render into Virtual VRAM RTT slot `rttTargetId` (1..=8) with stencil mask set
  b.pushBeginPass(rttTargetId, 3, 0xff1c1420, 1.0);
  b.pushSetUniforms(0, packPsx3dUniformSlot0(slot0));
  b.pushBindPipeline(
    ShaderPipelineId.Psx3d,
    PSX_BLEND_MODE.OPAQUE | PSX_PIPELINE_FLAG.FORCE_MASK,
  );
  b.pushSetViewport(0, 0, dispWidth, dispHeight, 0, 1);
  b.pushSetScissor(8, 8, dispWidth - 16, dispHeight - 16);
  // Upload the same texture twice to verify 64-bit TextureHashCache deduplication
  b.pushUploadTexture(texHash, 4, 4, 0, PSX_TEX_FLAG.REPEAT_U | PSX_TEX_FLAG.REPEAT_V, texPixels);
  b.pushUploadTexture(texHash, 4, 4, 0, PSX_TEX_FLAG.REPEAT_U | PSX_TEX_FLAG.REPEAT_V, texPixels);
  b.pushBindTexture(0, texHash);
  b.pushUploadVertices(PSX_3D_VERTEX_STRIDE_BYTES, 3, vBuf1);
  b.pushUploadIndices(GpuIndexFormat.Uint16, 3, indexBytes);
  b.pushDrawIndexed(GpuPrimitiveTopology.TriangleList, 3, 0, 0);
  b.pushCaptureVirtualRtt(rttTargetId, 0, 0, dispWidth, dispHeight);
  b.pushEndPass();

  // Pass 2: Primary display sampling Virtual VRAM RTT `rttTargetId` with two batches & blend switch
  b.pushBeginPass(0, 3, 0xff0d121a, 1.0);
  b.pushSetUniforms(0, packPsx3dUniformSlot0(slot0));
  b.pushBindPipeline(ShaderPipelineId.Psx3d, PSX_BLEND_MODE.OPAQUE);
  b.pushSetViewport(0, 0, dispWidth, dispHeight, 0, 1);
  b.pushSetScissor(0, 0, dispWidth, dispHeight);
  b.pushBindVirtualRtt(0, rttTargetId);
  b.pushUploadVertices(PSX_3D_VERTEX_STRIDE_BYTES, 3, vBuf1);
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 3);
  // Second batch in same pass: switch blend mode to 0.5B + 0.5F & upload new vertices
  b.pushBindPipeline(ShaderPipelineId.Psx3d, PSX_BLEND_MODE.HALF_ADD);
  b.pushUploadVertices(PSX_3D_VERTEX_STRIDE_BYTES, 3, vBuf2);
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 3);
  b.pushEndPass();

  return b.toOwnedBytes();
}

test("PSX SystemId (= 8), Descriptor, Display Calibration, clean auto-detect (zero PSP .iso/.cso collision) & package.json invariants", () => {
  assert.equal(SystemId.Psx, 8);
  assert.ok(SYSTEM_SLUGS.includes("psx"));
  assert.equal(systemSlugFromId(SystemId.Psx), "psx");
  assert.equal(systemIdFromSlug("psx"), SystemId.Psx);

  const desc = createSystemDescriptor("psx");
  assert.equal(desc.id, SystemId.Psx);
  assert.equal(desc.slug, "psx");
  assert.equal(desc.nativeFpsNum, PSX_NTSC_FPS.num);
  assert.equal(desc.nativeFpsDen, PSX_NTSC_FPS.den);
  assert.equal(PSX_PAL_FPS.num, 50);
  assert.equal(PSX_PAL_FPS.den, 1);
  assert.equal(desc.supportsGpu3d, true);
  assert.equal(desc.supportsSaveState, true);
  assert.equal(desc.defaultRewindStride, 6);

  // Dynamic 256x240..640x480 4:3 display
  assert.equal(desc.displays.length, 1);
  assert.deepEqual(desc.displays[0], {
    id: 0,
    label: "CRT Display",
    maxWidth: 640,
    maxHeight: 480,
    parNum: 1,
    parDen: 1,
    aspectNum: 4,
    aspectDen: 3,
    touchCapable: false,
  });

  const cal = createCalibrationForSystem("psx");
  assert.equal(cal.parMode, "4:3");
  assert.equal(cal.overscanCrop, false);
  assert.equal(cal.deinterlace, "weave");

  // 4P DualShock input ports (LX/LY/RX/RY + L1/L2/L3 + R1/R2/R3 + N/S/E/W)
  assert.equal(desc.inputPorts.length, 4);
  for (let p = 0; p < 4; p++) {
    assert.equal(desc.inputPorts[p]!.portId, p);
    assert.deepEqual(desc.inputPorts[p]!.device, {
      kind: "gamepad",
      buttons: [
        "UP",
        "DOWN",
        "LEFT",
        "RIGHT",
        "N",
        "S",
        "E",
        "W",
        "L1",
        "R1",
        "L2",
        "R2",
        "L3",
        "R3",
        "SELECT",
        "START",
      ],
      axes: ["LX", "LY", "RX", "RY"],
    });
  }

  // Hot-swappable Disc slot + dual 128 KiB writable Memory Cards mc0/mc1
  assert.equal(desc.mediaSlots.length, 3);
  assert.equal(desc.mediaSlots[0]!.slotId, PSX_MEDIA_SLOT.DISC);
  assert.equal(desc.mediaSlots[0]!.hotSwappable, true);
  assert.equal(desc.mediaSlots[0]!.writable, false);
  assert.equal(desc.mediaSlots[1]!.slotId, PSX_MEDIA_SLOT.MC0);
  assert.equal(desc.mediaSlots[1]!.writable, true);
  assert.ok(desc.mediaSlots[1]!.extensions.includes(".mcr"));
  assert.equal(desc.mediaSlots[2]!.slotId, PSX_MEDIA_SLOT.MC1);
  assert.equal(desc.mediaSlots[2]!.writable, true);
  assert.ok(desc.mediaSlots[2]!.extensions.includes(".mcr"));

  // Optional 512 KiB psx-bios with HLE fallback
  assert.equal(desc.firmwareSlots.length, 1);
  assert.equal(desc.firmwareSlots[0]!.key, PSX_FIRMWARE_KEYS[0]);
  assert.equal(desc.firmwareSlots[0]!.required, false);
  assert.equal(desc.firmwareSlots[0]!.hleAvailable, true);
  assert.equal(desc.firmwareSlots[0]!.expectedSizeBytes, PSX_BIOS_SIZE_BYTES);

  // Filename detection: PSX extensions vs PSP .iso/.cso (zero collision!)
  for (const name of ["demo.cue", "GAME.CHD", "homebrew.psexe", "test.psx", "disc.m3u"]) {
    assert.equal(detectSystemFromFilename(name), "psx", `Expected psx for ${name}`);
  }
  assert.equal(detectSystemFromFilename("umd.iso"), "psp", ".iso defaults cleanly to PSP without header");
  assert.equal(detectSystemFromFilename("umd.cso"), "psp", ".cso stays PSP");

  // Header-aware auto-detection (PS-X EXE, CHD, raw 2352B sync, ISO9660 PSX vs PSP PVD)
  const psxExeHeader = new Uint8Array(64);
  psxExeHeader.set(new TextEncoder().encode("PS-X EXE"), 0);
  assert.equal(detectSystemFromMedia("homebrew.bin", psxExeHeader), "psx");
  assert.equal(inspectPsxMediaHeader("homebrew.psexe", psxExeHeader).format, "psexe");

  const chdHeader = new Uint8Array(32);
  chdHeader.set(new TextEncoder().encode("MComprHD"), 0);
  assert.equal(detectSystemFromMedia("disc.chd", chdHeader), "psx");
  assert.equal(inspectPsxMediaHeader("disc.chd", chdHeader).format, "chd");

  const rawCdSync = new Uint8Array(32);
  rawCdSync.set([0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00], 0);
  assert.equal(detectSystemFromMedia("track01.bin", rawCdSync), "psx");

  // ISO9660 PVD at LBA 16 (offset 0x8000): PLAYSTATION -> psx; PSP GAME -> psp
  const isoPsx = new Uint8Array(0x8800);
  isoPsx[0x8000] = 0x01;
  isoPsx.set(new TextEncoder().encode("CD001"), 0x8001);
  isoPsx.set(new TextEncoder().encode("PLAYSTATION"), 0x8008);
  assert.equal(detectSystemFromMedia("disc.iso", isoPsx), "psx");

  const isoPsp = new Uint8Array(0x8800);
  isoPsp[0x8000] = 0x01;
  isoPsp.set(new TextEncoder().encode("CD001"), 0x8001);
  isoPsp.set(new TextEncoder().encode("PSP GAME"), 0x8008);
  assert.equal(detectSystemFromMedia("disc.iso", isoPsp), "psp");

  assert.equal(detectSystemFromMedia("game.cso", new Uint8Array([0x43, 0x49, 0x53, 0x4f])), "psp");

  // Media slot routing for PSX disc & memory cards
  assert.equal(detectMediaSlotForFilename("psx", "disc1.cue"), PSX_MEDIA_SLOT.DISC);
  assert.equal(detectMediaSlotForFilename("psx", "psx-mc0.mcr"), PSX_MEDIA_SLOT.MC0);
  assert.equal(detectMediaSlotForFilename("psx", "slot-mc1.mcd"), PSX_MEDIA_SLOT.MC1);
  assert.equal(detectMediaSlotForFilename("psx", "save-card2.mcr"), PSX_MEDIA_SLOT.MC1);
  assert.equal(
    detectMediaSlotForFilename("psx", "backup.mcr", new Set([PSX_MEDIA_SLOT.MC0])),
    PSX_MEDIA_SLOT.MC1,
  );

  // Rust descriptor JSON normalization
  const norm = normalizeRustDescriptor(
    "psx",
    JSON.stringify({
      display_name: "PlayStation (PSX)",
      native_fps_num: 60000,
      native_fps_den: 1001,
      supports_gpu_3d: true,
      default_rewind_stride: 6,
    }),
  );
  assert.equal(norm.id, SystemId.Psx);
  assert.equal(norm.supportsGpu3d, true);
  assert.equal(norm.defaultRewindStride, 6);

  // package.json zero runtime deps & build:wasm:psx
  const pkg = JSON.parse(readFileSync(resolve(process.cwd(), "package.json"), "utf8")) as {
    dependencies?: Record<string, string>;
    scripts?: Record<string, string>;
  };
  assert.deepEqual(pkg.dependencies, {});
  const psxScript = pkg.scripts?.["build:wasm:psx"] ?? "";
  assert.ok(psxScript.includes("-p wasmulator-psx"));
  assert.ok(psxScript.includes("target-feature=+simd128"));
  assert.ok(psxScript.includes("--target wasm32-unknown-unknown"));
  assert.ok(psxScript.includes("--out-name wasmulator-psx"));
  assert.ok(psxScript.includes("wasmulator-psx.wasm"));
});

test("Locked SHADER_PSX_3D (ShaderPipelineId = 3) WGP1 binary layout, GP0(E2) tex window, STP texel encoding & WGSL/GLSL sync", () => {
  assert.equal(ShaderPipelineId.Psx3d, 3);
  assert.equal(PSX_3D_BASE_WIDTH, 320);
  assert.equal(PSX_3D_BASE_HEIGHT, 240);
  assert.equal(PSX_VRAM_BYTES, 1024 * 1024);
  assert.equal(PSX_3D_VERTEX_STRIDE_BYTES, 48);
  assert.equal(PSX_3D_UNIFORM_SLOT0_BYTES, 64);
  assert.equal(PSX_VIRTUAL_RTT_POOL_SIZE, 8);
  assert.equal(PSX_BAYER_4X4_TABLE.length, 16);

  // Vertex attr.x bitfield round-trip (bits 0..11)
  const packedAttr = packPsx3dVertexAttr({
    textured: true,
    rawTexture: true,
    semiTransparent: true,
    semiMode: 3,
    dither: true,
    gouraud: true,
    checkMask: true,
    setMask: true,
    texDepth: PSX_TEX_DEPTH.VIRTUAL_RTT,
    alphaTestDiscard: true,
  });
  assert.equal(
    packedAttr,
    PSX_3D_ATTR_BIT.TEXTURED |
      PSX_3D_ATTR_BIT.RAW_TEXTURE |
      PSX_3D_ATTR_BIT.SEMI_TRANSPARENT |
      (3 << PSX_3D_ATTR_BIT.SEMI_MODE_SHIFT) |
      PSX_3D_ATTR_BIT.DITHER |
      PSX_3D_ATTR_BIT.GOURAUD |
      PSX_3D_ATTR_BIT.CHECK_MASK |
      PSX_3D_ATTR_BIT.SET_MASK |
      (3 << PSX_3D_ATTR_BIT.TEX_DEPTH_SHIFT) |
      PSX_3D_ATTR_BIT.ALPHA_TEST_DISCARD,
  );
  assert.deepEqual(unpackPsx3dVertexAttr(Math.fround(packedAttr)), {
    textured: true,
    rawTexture: true,
    semiTransparent: true,
    semiMode: 3,
    dither: true,
    gouraud: true,
    checkMask: true,
    setMask: true,
    texDepth: 3,
    alphaTestDiscard: true,
  });

  // GP0(E2) texture window round-trip
  const win = { maskX: 31, maskY: 15, offsetX: 9, offsetY: 22 };
  const packedWin = packPsxTexWindow(win);
  assert.equal(packedWin, (31 | (15 << 5) | (9 << 10) | (22 << 15)) >>> 0);
  assert.deepEqual(unpackPsxTexWindow(packedWin), win);

  // 15-bit PSX ABGR1555 -> RGBA8888 STP alpha encoding
  assert.deepEqual(encodePsxTexel15ToRgba8(0x0000), [0, 0, 0, 0]); // transparent black -> discard
  assert.deepEqual(encodePsxTexel15ToRgba8(0x001f), [255, 0, 0, 128]); // red, STP=0 -> opaque
  assert.deepEqual(encodePsxTexel15ToRgba8(0x8000), [0, 0, 0, 255]); // black, STP=1 -> non-discarded semi
  assert.deepEqual(encodePsxTexel15ToRgba8(0xffff), [255, 255, 255, 255]); // white, STP=1

  // 64-byte Uniform Slot 0 LE byte offsets
  const slot0 = createDefaultPsx3dSlot0(3, 512, 480);
  slot0.psxFlags =
    PSX_3D_FLAG_BIT.PGXP_ENABLED |
    PSX_3D_FLAG_BIT.DITHER_ENABLED |
    PSX_3D_FLAG_BIT.TRUE_COLOR_24 |
    PSX_3D_FLAG_BIT.INTERLACED_BOB;
  slot0.texWindow = packedWin;
  slot0.blendMode = PSX_BLEND_MODE.SUBTRACT;
  slot0.drawArea = [16, 8, 480, 464];
  slot0.displayArea = [0, 0, 512, 480];
  slot0.clearColor = [0.1, 0.2, 0.3, 1.0];

  const packed = packPsx3dUniformSlot0(slot0);
  assert.equal(packed.byteLength, 64);
  const dv = new DataView(packed.buffer, packed.byteOffset, 64);
  assert.equal(dv.getUint32(0, true), slot0.psxFlags);
  assert.equal(dv.getUint32(4, true), packedWin);
  assert.equal(dv.getUint32(8, true), 3);
  assert.equal(dv.getUint32(12, true), PSX_BLEND_MODE.SUBTRACT);
  assert.equal(dv.getFloat32(16, true), 16);
  assert.equal(dv.getFloat32(32 + 8, true), 512);
  assert.equal(dv.getFloat32(32 + 12, true), 480);
  assert.ok(Math.abs(dv.getFloat32(48, true) - 0.1) < 1e-6);

  const rt = unpackPsx3dUniformSlot0(packed);
  assert.equal(rt.psxFlags, slot0.psxFlags);
  assert.equal(rt.texWindow, packedWin);
  assert.equal(rt.internalScale, 3);
  assert.equal(rt.blendMode, PSX_BLEND_MODE.SUBTRACT);
  assert.deepEqual(rt.displayArea, [0, 0, 512, 480]);

  // Zero-copy WGP1 stream detection & decoding
  const stream = buildTestPsx3dStream(8, 320, 240);
  assert.equal(detectGpuStreamPipeline(stream), ShaderPipelineId.Psx3d);
  assert.deepEqual(detectPsxDisplayDimensions(stream), { width: 320, height: 240 });
  let sawStride = 0;
  let sawUniformLen = 0;
  let sawRttTarget = -1;
  const decoded = decodeGpuCommandStream(stream, (cmd) => {
    if (cmd.opcode === GpuCommandOpcode.UploadVertices) {
      sawStride = cmd.strideBytes;
      assert.equal(cmd.data.buffer, stream.buffer, "UploadVertices must be zero-copy");
    } else if (cmd.opcode === GpuCommandOpcode.SetUniforms && cmd.slot === 0) {
      sawUniformLen = cmd.data.byteLength;
      assert.equal(cmd.data.buffer, stream.buffer, "SetUniforms must be zero-copy");
    } else if (cmd.opcode === GpuCommandOpcode.BeginPass && cmd.renderTargetId > 0) {
      sawRttTarget = cmd.renderTargetId;
    }
  });
  assert.equal(decoded.valid, true);
  assert.equal(decoded.decodedCommands, decoded.declaredCommands);
  assert.equal(sawStride, 48);
  assert.equal(sawUniformLen, 64);
  assert.equal(sawRttTarget, 8);

  // WGSL & GLSL ES 3.00 standalone files match embedded sources byte-for-byte + SPDX + uniform control flow
  const wgslPath = resolve(process.cwd(), "src/renderer/shaders/psx_3d.wgsl");
  const glslPath = resolve(process.cwd(), "src/renderer/shaders/psx_3d.glsl");
  const wgslDisk = readFileSync(wgslPath, "utf8");
  const glslDisk = readFileSync(glslPath, "utf8");

  assert.equal(wgslDisk, PSX_3D_WGSL, "psx_3d.wgsl must match embedded PSX_3D_WGSL byte-for-byte");
  assert.equal(glslDisk, PSX_3D_GLSL, "psx_3d.glsl must match embedded PSX_3D_GLSL byte-for-byte");
  assert.ok(wgslDisk.split("\n").slice(0, 5).join("\n").includes("SPDX-License-Identifier: MIT"));
  assert.equal(glslDisk.split("\n")[0], "#version 300 es");
  assert.ok(glslDisk.split("\n").slice(0, 5).join("\n").includes("SPDX-License-Identifier: MIT"));

  for (const token of [
    "struct Psx3dUniformSlot0",
    "psx_flags: u32",
    "tex_window: u32",
    "internal_scale: u32",
    "blend_mode: u32",
    "draw_area: vec4<f32>",
    "display_area: vec4<f32>",
    "clear_color: vec4<f32>",
    "@location(0) clip_pos: vec4<f32>",
    "@location(1) color: vec4<f32>",
    "@location(2) uv: vec2<f32>",
    "@location(3) attr: vec2<f32>",
    "pos.z = (pos.z + safe_w) * 0.5;",
    "psx_bayer_4x4",
  ]) {
    assert.ok(wgslDisk.includes(token), `psx_3d.wgsl missing token: ${token}`);
  }
  const fsStart = wgslDisk.indexOf("fn fs_psx_3d");
  const sampleIdx = wgslDisk.indexOf("textureSample(", fsStart);
  const firstDiscard = wgslDisk.indexOf("discard;", fsStart);
  assert.ok(
    sampleIdx > fsStart && sampleIdx < firstDiscard,
    "WGSL textureSample must execute in uniform control flow prior to discard",
  );

  const glslVert = buildPsx3dGlslVertexSource();
  const glslFrag = buildPsx3dGlslFragmentSource();
  assert.ok(glslVert.startsWith("#version 300 es\n#define VERTEX_SHADER\n"));
  assert.ok(glslFrag.startsWith("#version 300 es\n"));
  for (const token of [
    "layout(std140) uniform Psx3dUniformSlot0",
    "layout(location = 0) in vec4 a_clip_pos;",
    "layout(location = 1) in vec4 a_color;",
    "layout(location = 2) in vec2 a_uv;",
    "layout(location = 3) in vec2 a_attr;",
    "flat out uint v_poly_flags;",
    "flat in uint v_poly_flags;",
    "psxBayer4x4",
    "target_h - gl_FragCoord.y",
  ]) {
    assert.ok(glslDisk.includes(token), `psx_3d.glsl missing token: ${token}`);
  }
  assert.ok(PSX_3D_COMPOSITE_WGSL.includes("SPDX-License-Identifier: MIT"));
  assert.ok(PSX_3D_COMPOSITE_GLSL_FRAG.includes("SPDX-License-Identifier: MIT"));
});

test("SHADER_PSX_3D CPU reference validates modulation (tex*color*2), tex window, 0x0000 discard, 4 semi-transparency modes, mask bit, PGXP vs affine & Bayer dithering", () => {
  const centerOffset = (120 * 320 + 160) * 4;
  const readCenter = (pixels: Uint8Array) =>
    [pixels[centerOffset]!, pixels[centerOffset + 1]!, pixels[centerOffset + 2]!, pixels[centerOffset + 3]!] as const;

  const renderQuad = (opts: {
    slot0: ReturnType<typeof createDefaultPsx3dSlot0>;
    pipeFlags?: number;
    color: readonly [number, number, number, number];
    attrFlags: number;
    tex?: { w: number; h: number; rgba: Uint8Array };
    uv?: readonly [number, number];
    clearRgba?: number;
  }) => {
    const b = new GpuCommandStreamBuilder(2048);
    b.pushBeginPass(0, 3, opts.clearRgba ?? 0xff000000, 1.0);
    b.pushSetUniforms(0, packPsx3dUniformSlot0(opts.slot0));
    b.pushBindPipeline(ShaderPipelineId.Psx3d, opts.pipeFlags ?? opts.slot0.blendMode);
    b.pushSetViewport(0, 0, 320, 240, 0, 1);
    b.pushSetScissor(0, 0, 320, 240);
    if (opts.tex) {
      const h = 0x1122334455667788n;
      b.pushUploadTexture(h, opts.tex.w, opts.tex.h, 0, 0, opts.tex.rgba);
      b.pushBindTexture(0, h);
    }
    b.pushUploadVertices(
      PSX_3D_VERTEX_STRIDE_BYTES,
      6,
      makeFullscreenPsxQuadVertices({
        color: opts.color,
        uv: opts.uv,
        attrFlags: opts.attrFlags,
      }),
    );
    b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    b.pushEndPass();
    return executePsx3dCpuReference(b.toOwnedBytes(), 1);
  };

  // 1. Color modulation tex * color * 2.0 (neutral 0.5 keeps texture color; 1.0 doubles brightness)
  const s24 = createDefaultPsx3dSlot0(1);
  s24.psxFlags = PSX_3D_FLAG_BIT.TRUE_COLOR_24;
  const texMod = { w: 1, h: 1, rgba: new Uint8Array([100, 80, 60, 255]) };
  const pxNeutral = readCenter(
    renderQuad({
      slot0: s24,
      color: [0.5, 0.5, 0.5, 1.0],
      tex: texMod,
      attrFlags: packPsx3dVertexAttr({ textured: true }),
    }).pixels,
  );
  assert.deepEqual(pxNeutral, [100, 80, 60, 255]);

  const pxDouble = readCenter(
    renderQuad({
      slot0: s24,
      color: [1.0, 1.0, 1.0, 1.0],
      tex: texMod,
      attrFlags: packPsx3dVertexAttr({ textured: true }),
    }).pixels,
  );
  assert.deepEqual(pxDouble, [200, 160, 120, 255]);

  // 2. Raw texture bypasses vertex color modulation
  const pxRaw = readCenter(
    renderQuad({
      slot0: s24,
      color: [0.1, 0.1, 0.1, 1.0],
      tex: texMod,
      attrFlags: packPsx3dVertexAttr({ textured: true, rawTexture: true }),
    }).pixels,
  );
  assert.deepEqual(pxRaw, [100, 80, 60, 255]);

  // 3. Transparent black (0x0000 -> a = 0) alpha-test discard leaves clear color intact
  const pxDiscard = readCenter(
    renderQuad({
      slot0: s24,
      color: [0.5, 0.5, 0.5, 1.0],
      tex: { w: 1, h: 1, rgba: new Uint8Array(encodePsxTexel15ToRgba8(0x0000)) },
      attrFlags: packPsx3dVertexAttr({ textured: true, alphaTestDiscard: true }),
      clearRgba: 0xff332211, // R=0x11, G=0x22, B=0x33
    }).pixels,
  );
  assert.deepEqual(pxDiscard, [0x11, 0x22, 0x33, 0xff]);

  // 4. GP0(E2) texture window mask & offset forces sampling from offset block (8..15)
  const tex16 = new Uint8Array(16 * 16 * 4);
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      const off = (y * 16 + x) * 4;
      tex16[off] = x >= 8 ? 220 : 20;
      tex16[off + 1] = 40;
      tex16[off + 2] = 60;
      tex16[off + 3] = 255;
    }
  }
  const sWin = createDefaultPsx3dSlot0(1);
  sWin.psxFlags = PSX_3D_FLAG_BIT.TRUE_COLOR_24;
  // maskX=1 (bits 3..7 masked out), offsetX=1 (forces x bit 3 = 8)
  sWin.texWindow = packPsxTexWindow({ maskX: 1, maskY: 0, offsetX: 1, offsetY: 0 });
  const pxWin = readCenter(
    renderQuad({
      slot0: sWin,
      color: [0.5, 0.5, 0.5, 1.0],
      uv: [0.1, 0.1], // raw u=1.6 -> without window R=20; with window uWin=8..9 -> R=220
      tex: { w: 16, h: 16, rgba: tex16 },
      attrFlags: packPsx3dVertexAttr({ textured: true, rawTexture: true }),
    }).pixels,
  );
  assert.equal(pxWin[0], 220, "GP0(E2) texture window must remap U into offset window");

  // 5. All 4 PSX semi-transparency blend modes: background B=(100,100,100), foreground F=(80,40,200)
  const bgClear = 0xff646464; // R=100, G=100, B=100
  const fgColor: readonly [number, number, number, number] = [80 / 255, 40 / 255, 200 / 255, 1.0];
  const semiFlatAttr = packPsx3dVertexAttr({ semiTransparent: true });

  const sBlend = createDefaultPsx3dSlot0(1);
  sBlend.psxFlags = PSX_3D_FLAG_BIT.TRUE_COLOR_24;

  // Mode 0: 0.5B + 0.5F = (90, 70, 150)
  sBlend.blendMode = PSX_BLEND_MODE.HALF_ADD;
  const pxHalf = readCenter(renderQuad({ slot0: sBlend, color: fgColor, attrFlags: semiFlatAttr, clearRgba: bgClear }).pixels);
  assert.ok(Math.abs(pxHalf[0] - 90) <= 1 && Math.abs(pxHalf[1] - 70) <= 1 && Math.abs(pxHalf[2] - 150) <= 1);

  // Mode 1: B + F = (180, 140, 255)
  sBlend.blendMode = PSX_BLEND_MODE.ADD;
  const pxAdd = readCenter(renderQuad({ slot0: sBlend, color: fgColor, attrFlags: semiFlatAttr, clearRgba: bgClear }).pixels);
  assert.ok(Math.abs(pxAdd[0] - 180) <= 1 && Math.abs(pxAdd[1] - 140) <= 1 && pxAdd[2] === 255);

  // Mode 2: B - F = (20, 60, 0)
  sBlend.blendMode = PSX_BLEND_MODE.SUBTRACT;
  const pxSub = readCenter(renderQuad({ slot0: sBlend, color: fgColor, attrFlags: semiFlatAttr, clearRgba: bgClear }).pixels);
  assert.ok(Math.abs(pxSub[0] - 20) <= 1 && Math.abs(pxSub[1] - 60) <= 1 && pxSub[2] === 0);

  // Mode 3: B + 0.25F = (120, 110, 150)
  sBlend.blendMode = PSX_BLEND_MODE.ADD_QUARTER;
  const pxQtr = readCenter(renderQuad({ slot0: sBlend, color: fgColor, attrFlags: semiFlatAttr, clearRgba: bgClear }).pixels);
  assert.ok(Math.abs(pxQtr[0] - 120) <= 1 && Math.abs(pxQtr[1] - 110) <= 1 && Math.abs(pxQtr[2] - 150) <= 1);

  // STP=0 texel (a=128) stays opaque even when SEMI_TRANSPARENT=1 & blend=HALF_ADD
  sBlend.blendMode = PSX_BLEND_MODE.HALF_ADD;
  const pxStp0Opaque = readCenter(
    renderQuad({
      slot0: sBlend,
      color: [0.5, 0.5, 0.5, 1.0],
      tex: { w: 1, h: 1, rgba: new Uint8Array([200, 10, 10, 128]) }, // STP=0
      attrFlags: packPsx3dVertexAttr({ textured: true, semiTransparent: true }),
      clearRgba: bgClear,
    }).pixels,
  );
  assert.deepEqual(pxStp0Opaque, [200, 10, 10, 255], "STP=0 texel must stay opaque on semi-transparent textured poly");

  // 6. Mask bit (GP0(E6)): first quad sets mask bit, second quad with MASK_CHECK is rejected
  const mb = new GpuCommandStreamBuilder(2048);
  mb.pushBeginPass(0, 3, 0xff000000, 1.0);
  mb.pushSetUniforms(0, packPsx3dUniformSlot0(s24));
  mb.pushBindPipeline(ShaderPipelineId.Psx3d, PSX_PIPELINE_FLAG.FORCE_MASK);
  mb.pushSetViewport(0, 0, 320, 240, 0, 1);
  mb.pushSetScissor(0, 0, 320, 240);
  mb.pushUploadVertices(
    PSX_3D_VERTEX_STRIDE_BYTES,
    6,
    makeFullscreenPsxQuadVertices({ color: [0.0, 1.0, 0.0, 1.0], attrFlags: packPsx3dVertexAttr({ setMask: true }) }),
  );
  mb.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
  mb.pushBindPipeline(ShaderPipelineId.Psx3d, PSX_PIPELINE_FLAG.MASK_CHECK);
  mb.pushUploadVertices(
    PSX_3D_VERTEX_STRIDE_BYTES,
    6,
    makeFullscreenPsxQuadVertices({ color: [1.0, 0.0, 0.0, 1.0], attrFlags: packPsx3dVertexAttr({ checkMask: true }) }),
  );
  mb.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
  mb.pushEndPass();
  const maskRes = executePsx3dCpuReference(mb.toOwnedBytes(), 1);
  assert.deepEqual(readCenter(maskRes.pixels), [0, 255, 0, 255], "Mask-checked draw must not overwrite masked pixels");

  // 7. PGXP perspective-correct w interpolation vs authentic PS1 affine projection
  const buildPerspQuad = (pgxpEnabled: boolean) => {
    const pb = new GpuCommandStreamBuilder(2048);
    const s = createDefaultPsx3dSlot0(1);
    s.psxFlags = PSX_3D_FLAG_BIT.TRUE_COLOR_24 | (pgxpEnabled ? PSX_3D_FLAG_BIT.PGXP_ENABLED : 0);
    pb.pushBeginPass(0, 3, 0xff000000, 1.0);
    pb.pushSetUniforms(0, packPsx3dUniformSlot0(s));
    pb.pushBindPipeline(ShaderPipelineId.Psx3d, 0);
    pb.pushSetViewport(0, 0, 320, 240, 0, 1);
    pb.pushSetScissor(0, 0, 320, 240);
    // Left edge near (w=1, red=1.0), right edge far (w=5, red=0.0); pre-multiplied clip coords
    const vData = new Uint8Array(6 * PSX_3D_VERTEX_STRIDE_BYTES);
    const f = new Float32Array(vData.buffer);
    const pts: ReadonlyArray<readonly [number, number, number, number]> = [
      [-1, 1, 1.0, 1.0],
      [-1, -1, 1.0, 1.0],
      [1, -1, 5.0, 0.0],
      [-1, 1, 1.0, 1.0],
      [1, -1, 5.0, 0.0],
      [1, 1, 5.0, 0.0],
    ];
    for (let i = 0; i < 6; i++) {
      const [nx, ny, w, red] = pts[i]!;
      const o = i * 12;
      f[o] = nx * w;
      f[o + 1] = ny * w;
      f[o + 2] = 0.0;
      f[o + 3] = w;
      f[o + 4] = red;
      f[o + 5] = 0.0;
      f[o + 6] = 1.0 - red;
      f[o + 7] = 1.0;
      f[o + 10] = packPsx3dVertexAttr({ gouraud: true });
    }
    pb.pushUploadVertices(PSX_3D_VERTEX_STRIDE_BYTES, 6, vData);
    pb.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    pb.pushEndPass();
    return executePsx3dCpuReference(pb.toOwnedBytes(), 1);
  };
  const affineCenter = readCenter(buildPerspQuad(false).pixels);
  const pgxpCenter = readCenter(buildPerspQuad(true).pixels);
  // At screen center (x=0.5): affine gives R ~ 128; PGXP (w_near=1, w_far=5) gives R = (0.5/1) / (0.5/1 + 0.5/5) = 5/6 -> ~213!
  assert.ok(Math.abs(affineCenter[0] - 128) <= 3, `Expected affine R~128, got ${affineCenter[0]}`);
  assert.ok(Math.abs(pgxpCenter[0] - 213) <= 4, `Expected PGXP R~213, got ${pgxpCenter[0]}`);

  // 8. 4x4 PSX Bayer dithering vs RGB555 vs 24-bit True Color
  const midColor: readonly [number, number, number, number] = [103 / 255, 103 / 255, 103 / 255, 1.0];
  const sDither = createDefaultPsx3dSlot0(1);
  sDither.psxFlags = PSX_3D_FLAG_BIT.DITHER_ENABLED;
  const ditherRes = renderQuad({
    slot0: sDither,
    color: midColor,
    attrFlags: packPsx3dVertexAttr({ dither: true, gouraud: true }),
  });
  // Sample 4x4 block at (160..163, 120..123): 103 + [-4..+3] = [99..106] straddles 104 -> 2 distinct 5-bit levels
  const uniqueDitherValues = new Set<number>();
  for (let dy = 0; dy < 4; dy++) {
    for (let dx = 0; dx < 4; dx++) {
      uniqueDitherValues.add(ditherRes.pixels[((120 + dy) * 320 + (160 + dx)) * 4]!);
    }
  }
  assert.ok(uniqueDitherValues.size >= 2, "4x4 Bayer dithering must dither intermediate tones across adjacent pixels");

  // Without dithering & without True Color 24: uniform RGB555 quantization
  const sRgb555 = createDefaultPsx3dSlot0(1);
  sRgb555.psxFlags = 0;
  const rgb555Res = renderQuad({
    slot0: sRgb555,
    color: midColor,
    attrFlags: packPsx3dVertexAttr({ dither: false }),
  });
  const uniqueRgb555 = new Set<number>();
  for (let dy = 0; dy < 4; dy++) {
    for (let dx = 0; dx < 4; dx++) {
      uniqueRgb555.add(rgb555Res.pixels[((120 + dy) * 320 + (160 + dx)) * 4]!);
    }
  }
  assert.equal(uniqueRgb555.size, 1);
  // 24-bit True Color preserves exact 8-bit 103
  const tc24Center = readCenter(
    renderQuad({
      slot0: s24,
      color: midColor,
      attrFlags: packPsx3dVertexAttr({ dither: true }),
    }).pixels,
  );
  assert.equal(tc24Center[0], 103);
});

test("WebGPU & WebGL2 SHADER_PSX_3D 1x/2x/4x & dynamic 256x240..640x480 parity, present2D composite & async Virtual VRAM RTT #8 readback", async () => {
  const stream320 = buildTestPsx3dStream(8, 320, 240);
  const stream640 = buildTestPsx3dStream(4, 640, 480);

  // 1. Deterministic CPU reference across 1x, 2x, 4x and dynamic 640x480
  const ref1x = executePsx3dCpuReference(stream320, 1);
  const ref1xRepeat = executePsx3dCpuReference(stream320, 1);
  const ref2x = executePsx3dCpuReference(stream320, 2);
  const ref4x = executePsx3dCpuReference(stream320, 4);
  const ref640 = executePsx3dCpuReference(stream640, 1);

  assert.equal(ref1x.width, 320);
  assert.equal(ref1x.height, 240);
  assert.equal(ref2x.width, 640);
  assert.equal(ref2x.height, 480);
  assert.equal(ref4x.width, 1280);
  assert.equal(ref4x.height, 960);
  assert.equal(ref640.width, 640);
  assert.equal(ref640.height, 480);
  assert.equal(computePsnrDb(ref1x.pixels, ref1xRepeat.pixels), Number.POSITIVE_INFINITY);
  assert.ok(ref1x.rttPool[7] !== null, "Virtual VRAM RTT #8 populates pool index 7");

  const down2x = downsampleRgbaTo1x(ref2x.pixels, ref2x.width, ref2x.height, 2);
  const down4x = downsampleRgbaTo1x(ref4x.pixels, ref4x.width, ref4x.height, 4);
  assert.ok(computePsnrDb(ref1x.pixels, down2x) > 22, "2x downsampled vs 1x PSNR parity");
  assert.ok(computePsnrDb(ref1x.pixels, down4x) > 22, "4x downsampled vs 1x PSNR parity");

  const psxSurf = {
    displayId: 0,
    width: 320,
    height: 240,
    strideBytes: 320 * 4,
    format: "rgba8888" as const,
    pixels: new Uint8Array(320 * 240 * 4).fill(0x20),
    interlacedField: "progressive" as const,
  };

  // 2. WebGL2 SHADER_PSX_3D execution (1x, 2x, 4x, dynamic 640x480) + present2D composite + async RTT readback
  const glShaderSrc = new WeakMap<object, string>();
  const glProgTag = new WeakMap<object, string>();
  let glActiveProg: object | null = null;
  let glActiveFbo: object | null = null;
  let glPresentTags: string[] = [];
  let glReadPixelsCalls = 0;

  const fakeGl = {
    TEXTURE_2D: 0x0de1,
    TEXTURE0: 0x84c0,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    CLAMP_TO_EDGE: 0x812f,
    REPEAT: 0x2901,
    NEAREST: 0x2600,
    LINEAR: 0x2601,
    UNPACK_ALIGNMENT: 0x0cf5,
    UNPACK_ROW_LENGTH: 0x0cf2,
    RGBA8: 0x8058,
    RGBA: 0x1908,
    UNSIGNED_BYTE: 0x1401,
    UNSIGNED_SHORT: 0x1403,
    UNSIGNED_INT: 0x1405,
    FLOAT: 0x1406,
    COLOR_BUFFER_BIT: 0x4000,
    DEPTH_BUFFER_BIT: 0x0100,
    STENCIL_BUFFER_BIT: 0x0400,
    TRIANGLES: 0x0004,
    TRIANGLE_STRIP: 0x0005,
    POINTS: 0x0000,
    LINES: 0x0001,
    LINE_STRIP: 0x0003,
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    FRAMEBUFFER: 0x8d40,
    READ_FRAMEBUFFER: 0x8ca8,
    DRAW_FRAMEBUFFER: 0x8ca9,
    RENDERBUFFER: 0x8d41,
    COLOR_ATTACHMENT0: 0x8ce0,
    DEPTH_ATTACHMENT: 0x8d00,
    DEPTH_STENCIL_ATTACHMENT: 0x821a,
    DEPTH_COMPONENT24: 0x81a6,
    DEPTH24_STENCIL8: 0x88f0,
    DEPTH_TEST: 0x0b71,
    STENCIL_TEST: 0x0b90,
    SCISSOR_TEST: 0x0c11,
    BLEND: 0x0be2,
    ZERO: 0,
    ONE: 1,
    SRC_ALPHA: 0x0302,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    FUNC_ADD: 0x8006,
    FUNC_REVERSE_SUBTRACT: 0x800b,
    LEQUAL: 0x0203,
    EQUAL: 0x0202,
    ALWAYS: 0x0207,
    KEEP: 0x1e00,
    REPLACE: 0x1e01,
    INCR: 0x1e02,
    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER: 0x8893,
    UNIFORM_BUFFER: 0x8a11,
    DYNAMIC_DRAW: 0x88e8,
    createVertexArray: () => ({}),
    createTexture: () => ({}),
    createBuffer: () => ({}),
    createFramebuffer: () => ({}),
    createRenderbuffer: () => ({}),
    bindTexture: () => {},
    bindBuffer: () => {},
    bindBufferBase: () => {},
    bindFramebuffer: (_target: number, fbo: object | null) => {
      glActiveFbo = fbo;
    },
    bindRenderbuffer: () => {},
    bufferData: () => {},
    bufferSubData: () => {},
    renderbufferStorage: () => {},
    framebufferTexture2D: () => {},
    framebufferRenderbuffer: () => {},
    enableVertexAttribArray: () => {},
    vertexAttribPointer: () => {},
    getUniformBlockIndex: () => 0,
    uniformBlockBinding: () => {},
    texParameteri: () => {},
    pixelStorei: () => {},
    texImage2D: () => {},
    texSubImage2D: () => {},
    viewport: () => {},
    scissor: () => {},
    depthRange: () => {},
    depthFunc: () => {},
    depthMask: () => {},
    blendFunc: () => {},
    blendFuncSeparate: () => {},
    blendEquationSeparate: () => {},
    stencilFunc: () => {},
    stencilMask: () => {},
    stencilOp: () => {},
    clearStencil: () => {},
    enable: () => {},
    disable: () => {},
    clearColor: () => {},
    clearDepth: () => {},
    clear: () => {},
    useProgram: (prog: object | null) => {
      glActiveProg = prog;
    },
    bindVertexArray: () => {},
    activeTexture: () => {},
    uniform1i: () => {},
    uniform2f: () => {},
    uniform4f: () => {},
    uniform1ui: () => {},
    drawArrays: () => {
      if (glActiveFbo === null) {
        glPresentTags.push((glActiveProg && glProgTag.get(glActiveProg)) ?? "unknown");
      }
    },
    drawElements: () => {},
    blitFramebuffer: () => {},
    readPixels: (_x: number, _y: number, _w: number, _h: number, _fmt: number, _type: number, out: Uint8Array) => {
      glReadPixelsCalls++;
      out.fill(173);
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
      if (src.includes("float _keep = float(u_lcd_gamma) * 0.0;")) glProgTag.set(prog, "psx-composite");
      else if (src.includes("Psx3dUniformSlot0")) glProgTag.set(prog, "psx-3d");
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

  const gl1x = glBackend.executeGpuCommands(stream320, 1, 1);
  const gl2x = glBackend.executeGpuCommands(stream320, 2, 2);
  const gl4x = glBackend.executeGpuCommands(stream320, 4, 3);
  const gl640 = glBackend.executeGpuCommands(stream640, 1, 4);
  assert.equal(gl1x.targetWidth, 320);
  assert.equal(gl1x.targetHeight, 240);
  assert.equal(gl2x.targetWidth, 640);
  assert.equal(gl2x.targetHeight, 480);
  assert.equal(gl4x.targetWidth, 1280);
  assert.equal(gl4x.targetHeight, 960);
  assert.equal(gl640.targetWidth, 640);
  assert.equal(gl640.targetHeight, 480);

  // WebGL2 present2D composites PSX 3D, and empty gpuCmdBytes clears stale 3D
  glPresentTags = [];
  glBackend.present2D(psxSurf, 4);
  assert.deepEqual(glPresentTags, ["present2d", "psx-composite"]);
  glPresentTags = [];
  presentMainThreadFrame(glBackend, {
    frameIndex: 5,
    framePixels: psxSurf.pixels,
    frameWidth: 320,
    frameHeight: 240,
    gpuCmdBytes: new Uint8Array(0),
    psx3dScale: 2,
  });
  assert.deepEqual(glPresentTags, ["present2d"]);

  // WebGL2 async Virtual VRAM RTT #8 readback does NOT block synchronously
  const rbStream = new GpuCommandStreamBuilder(256);
  rbStream.pushBeginPass(8, 1, 0xff112233, 1.0);
  rbStream.pushBindPipeline(ShaderPipelineId.Psx3d, 0);
  rbStream.pushCaptureVirtualRtt(8, 0, CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK, 320, 240);
  rbStream.pushEndPass();
  glBackend.executeGpuCommands(rbStream.toOwnedBytes(), 1, 6);
  assert.equal(glReadPixelsCalls, 0, "WebGL2 readback must not stall executeGpuCommands synchronously");
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(glReadPixelsCalls, 1);
  assert.equal(glBackend.getVirtualRttReadback(8)?.[0], 173);
  glBackend.dispose();

  // 3. WebGPU SHADER_PSX_3D execution (1x, 2x, 4x, dynamic 640x480) + multi-batch submit + async RTT #8 readback
  let gpuCopyToBufCalls = 0;
  let gpuSubmitCalls = 0;
  let gpuPresentPipelines: string[] = [];
  let resolveStagingMap: (() => void) | null = null;
  const stagingPixels = new Uint8Array(Math.ceil((320 * 4) / 256) * 256 * 240).fill(197);

  const fakeDevice = {
    queue: {
      writeBuffer: (_buf: unknown, _off: number, data: BufferSource, _dOff?: number, size?: number) => {
        const bytes = size ?? data.byteLength;
        assert.equal(bytes & 3, 0, "WebGPU writeBuffer size must be 4-byte aligned");
      },
      writeTexture: () => {},
      submit: () => {
        gpuSubmitCalls++;
      },
    },
    lost: new Promise(() => {}),
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createBuffer: (desc?: { label?: string }) => ({
      label: desc?.label ?? "buf",
      mapAsync: () =>
        new Promise<void>((r) => {
          resolveStagingMap = r;
        }),
      getMappedRange: () => stagingPixels.buffer,
      unmap: () => {},
      destroy: () => {},
    }),
    createTexture: (desc?: { label?: string }) => ({
      label: desc?.label ?? "tex",
      createView: () => ({}),
      destroy: () => {},
    }),
    createSampler: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createBindGroup: () => ({}),
    createRenderPipeline: (desc?: { label?: string }) => ({
      label: desc?.label ?? "pl",
      getBindGroupLayout: () => ({}),
    }),
    createCommandEncoder: (encDesc?: { label?: string }) => ({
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
      copyTextureToTexture: () => {},
      copyTextureToBuffer: () => {
        gpuCopyToBufCalls++;
      },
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
  g.GPUBufferUsage = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64 };
  g.GPUTextureUsage = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 };
  g.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2 };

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

    gpuSubmitCalls = 0;
    const gpu1x = gpuBackend.executeGpuCommands(stream320, 1, 1);
    assert.ok(gpuSubmitCalls >= 2, "Multi-batch blend/vertex change flushes WebGPU encoder before overwriting uniforms/VBO");
    const gpu2x = gpuBackend.executeGpuCommands(stream320, 2, 2);
    const gpu4x = gpuBackend.executeGpuCommands(stream320, 4, 3);
    const gpu640 = gpuBackend.executeGpuCommands(stream640, 1, 4);

    assert.equal(gpu1x.texturesUploaded, 1);
    assert.equal(gpu1x.textureCacheHits, 1);
    assert.equal(gpu2x.texturesUploaded, 0);
    assert.equal(gpu2x.textureCacheHits, 2);

    for (const [gpuM, glM, ref] of [
      [gpu1x, gl1x, ref1x],
      [gpu2x, gl2x, ref2x],
      [gpu4x, gl4x, ref4x],
      [gpu640, gl640, ref640],
    ] as const) {
      const parity = verifyWebGpuWebGl2Parity(gpuM, glM, ref.pixels, ref.pixels, 40.0);
      assert.equal(parity.drawStateExactMatch, true, parity.mismatchReasons.join("; "));
      assert.equal(parity.passesPsnrThreshold, true);
      assert.equal(gpuM.passCount, 2);
      assert.equal(gpuM.drawCalls, 3);
      assert.equal(gpuM.trianglesSubmitted, 3);
      assert.equal(gpuM.texturesUploaded + gpuM.textureCacheHits, 2);
      assert.equal(gpuM.rttCaptures, 1);
      assert.equal(gpuM.rttBinds, 1);
    }

    // present2D composites PSX 3D overlay cleanly
    gpuPresentPipelines = [];
    gpuBackend.present2D(psxSurf, 4);
    assert.deepEqual(gpuPresentPipelines, ["wmul-present-builtin", "wmul-psx-3d-overlay-pl"]);

    // WebGPU async 1-frame-delayed RTT #8 readback
    gpuBackend.executeGpuCommands(rbStream.toOwnedBytes(), 1, 5);
    assert.equal(gpuCopyToBufCalls, 1);
    assert.equal(gpuBackend.getVirtualRttReadback(8), null);
    await new Promise((r) => setTimeout(r, 5));
    (resolveStagingMap as (() => void) | null)?.();
    await new Promise((r) => setTimeout(r, 5));
    const rb8 = gpuBackend.getVirtualRttReadback(8);
    assert.ok(rb8 !== null);
    assert.equal(rb8.byteLength, 320 * 240 * 4);
    assert.equal(rb8[0], 197);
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

test("WasmHybridCore('psx'), >64 MiB disc streaming, hot-swap without reset, psx-bios HLE/BYO & dual mc0/mc1 OPFS auto-flush", async () => {
  // 1. WasmHybridCore PSX bridge forwarding (video_options_json, set_video_options, set_controller_mode, swap_disc, export_media)
  const videoOptionCalls: Array<readonly unknown[]> = [];
  const controllerModeCalls: string[] = [];
  const regionCalls: string[] = [];
  const swapDiscCalls: number[] = [];
  const swapHostDiscCalls: Array<{ handle: number; byteLen: number }> = [];
  const hostMountCalls: Array<{ slotId: number; byteLen: number }> = [];
  const mc0Data = createBlankPsxMemoryCard();
  mc0Data[128] = 0x51; // simulate save slot write
  const mc1Data = createBlankPsxMemoryCard();
  mc1Data[128] = 0x52;

  const memory = new WebAssembly.Memory({ initial: 16, maximum: 24 });
  const hybrid = new WasmHybridCore(
    "psx",
    memory,
    makeBasePsxBridge({
      video_options_json: () =>
        JSON.stringify({
          resolution_scale: 2,
          pgxp_enabled: true,
          dithering: false,
          true_color_24: true,
          deinterlace_bob: true,
        }),
      set_video_options: (...args: unknown[]) => {
        videoOptionCalls.push(args);
      },
      set_controller_mode: (mode: string) => {
        controllerModeCalls.push(mode);
      },
      set_region: (region: string) => {
        regionCalls.push(region);
      },
      swap_disc: (bytes: Uint8Array) => {
        swapDiscCalls.push(bytes.byteLength);
      },
      swap_host_disc: (handle: number, byteLen: number) => {
        swapHostDiscCalls.push({ handle, byteLen });
      },
      mount_host_media: (slotId: number, _h: number, byteLen: number) => {
        hostMountCalls.push({ slotId, byteLen });
      },
      export_media: (slotId: number) => {
        if (slotId === PSX_MEDIA_SLOT.MC0) return mc0Data;
        if (slotId === PSX_MEDIA_SLOT.MC1) return mc1Data;
        return new Uint8Array(0);
      },
    }),
  );

  // Initial options hydrated from bridge video_options_json()
  assert.deepEqual(hybrid.getPsxVideoOptions(), {
    resolutionScale: 2,
    pgxpEnabled: true,
    dithering: false,
    trueColor24: true,
    deinterlace: "bob",
  });

  // Update options -> forwards 5 exact positional args to set_video_options(...)
  const nextOpts: PsxVideoOptions = {
    resolutionScale: 4,
    pgxpEnabled: true,
    dithering: true,
    trueColor24: false,
    deinterlace: "weave",
  };
  hybrid.setPsxVideoOptions(nextOpts);
  assert.deepEqual(videoOptionCalls, [[4, true, true, false, false]]);

  hybrid.setPsxControllerMode("digital");
  assert.deepEqual(controllerModeCalls, ["digital"]);
  assert.equal(hybrid.getPsxControllerMode(), "digital");

  hybrid.setPsxRegion("pal");
  assert.deepEqual(regionCalls, ["pal"]);
  assert.equal(hybrid.descriptor.nativeFpsNum, PSX_PAL_FPS.num);
  assert.equal(hybrid.descriptor.nativeFpsDen, PSX_PAL_FPS.den);

  hybrid.swapPsxDisc("disc2.cue", new Uint8Array(2048));
  assert.deepEqual(swapDiscCalls, [2048]);

  // Dual 128 KiB Memory Card export_media(1) & export_media(2)
  assert.equal(hybrid.getMediaBytes(PSX_MEDIA_SLOT.MC0)?.[128], 0x51);
  assert.equal(hybrid.getMediaBytes(PSX_MEDIA_SLOT.MC1)?.[128], 0x52);

  // 2. psx-bios 512 KiB validation & HLE/BYO status badges
  assert.equal(validatePsxBiosBytes("psx-bios", new Uint8Array(PSX_BIOS_SIZE_BYTES)).ok, true);
  assert.equal(validatePsxBiosBytes("psx-bios", new Uint8Array(16384)).ok, false);
  assert.throws(() => hybrid.mountFirmware("psx-bios", new Uint8Array(1024)), /524288/);
  hybrid.mountFirmware("psx-bios", new Uint8Array(PSX_BIOS_SIZE_BYTES));

  const biosSlot = hybrid.descriptor.firmwareSlots[0]!;
  assert.deepEqual(classifyFirmwareSlotStatus(biosSlot, false), { kind: "hle", label: "HLE" });
  assert.deepEqual(classifyFirmwareSlotStatus(biosSlot, true), { kind: "loaded", label: "Loaded" });
  assert.equal(formatPsxFirmwareStatus(new Set()).badgeText, PSX_HLE_DEFAULT_BADGE);
  assert.equal(formatPsxFirmwareStatus(new Set(["psx-bios"])).mode, "byo");

  // 3. >64 MiB (700 MiB) PSX CD-ROM FileReaderSync streaming & disc hot-swap
  const cdSize = 700 * 1024 * 1024;
  assert.equal(selectMediaBackingStrategy(SMALL_MEDIA_MEMORY_LIMIT_BYTES), "memory");
  assert.equal(selectMediaBackingStrategy(cdSize), "file-reader-sync");

  let slicesRead = 0;
  const makeVirtualDisc = (seed: number): BlobSliceLike => ({
    size: cdSize,
    slice(start = 0, end = cdSize) {
      slicesRead++;
      const len = Math.max(0, Math.min(cdSize, end) - start);
      const chunk = new Uint8Array(len);
      for (let i = 0; i < len; i++) {
        chunk[i] = ((start + i) * 7 + seed) & 0xff;
      }
      return { _bytes: chunk } as unknown as Blob;
    },
  });
  const fakeReader = {
    readAsArrayBuffer(blob: Blob): ArrayBuffer {
      return (blob as unknown as { _bytes: Uint8Array })._bytes.buffer as ArrayBuffer;
    },
  };

  const disc1 = new FileReaderSyncBlockDevice("disc1.bin", makeVirtualDisc(11), fakeReader, 8);
  const disc2 = new FileReaderSyncBlockDevice("disc2.bin", makeVirtualDisc(29), fakeReader, 8);
  const blockBridge = new WorkerBlockStorageBridge();

  const mounted = mountLargeMediaDevice(hybrid, blockBridge, PSX_MEDIA_SLOT.DISC, "disc1.bin", disc1, false);
  assert.equal(mounted.hostStreamed, true);
  assert.equal(mounted.backing, "file-reader-sync");
  assert.equal(slicesRead, 0, "Zero bytes copied into RAM during 700 MiB CD-ROM mount");

  const hostBindings: GlobalHostBlockBindings = {};
  const unbindHost = registerGlobalHostBlockCallbacks(() => memory, blockBridge, hostBindings);
  const highOff = 650 * 1024 * 1024 + 2352;
  const n1 = hostBindings.__wasmulator_host_block_read!(
    PSX_MEDIA_SLOT.DISC,
    highOff >>> 0,
    Math.floor(highOff / 0x100000000) >>> 0,
    2048,
    16,
  );
  assert.equal(n1, 16);
  assert.equal(new Uint8Array(memory.buffer, 2048, 16)[0], ((highOff * 7 + 11) & 0xff));

  // Hot-swap Disc 2 via swapPsxDiscDevice -> calls dedicated swap_host_disc (NOT mount_host_media) & streams Disc 2 at 650 MiB
  const swapped = swapPsxDiscDevice(hybrid, blockBridge, "disc2.bin", disc2);
  assert.equal(swapped.hostStreamed, true);
  assert.equal(swapped.backing, "file-reader-sync");
  assert.deepEqual(swapHostDiscCalls, [{ handle: PSX_MEDIA_SLOT.DISC, byteLen: cdSize }]);
  assert.equal(hostMountCalls.length, 1, "swap_host_disc must be called instead of initial mount_host_media");

  // Also verify graceful fallback to mount_host_media when bridge omits swap_host_disc
  const fallbackMounts: Array<{ slotId: number; byteLen: number }> = [];
  const fallbackHybrid = new WasmHybridCore(
    "psx",
    memory,
    makeBasePsxBridge({
      mount_host_media: (slotId: number, _h: number, byteLen: number) => {
        fallbackMounts.push({ slotId, byteLen });
      },
    }),
  );
  const fallbackSwap = swapPsxDiscDevice(fallbackHybrid, blockBridge, "disc2.bin", disc2);
  assert.equal(fallbackSwap.hostStreamed, true);
  assert.deepEqual(fallbackMounts, [{ slotId: PSX_MEDIA_SLOT.DISC, byteLen: cdSize }]);

  const n2 = hostBindings.__wasmulator_host_block_read!(
    PSX_MEDIA_SLOT.DISC,
    highOff >>> 0,
    Math.floor(highOff / 0x100000000) >>> 0,
    2048,
    16,
  );
  assert.equal(n2, 16);
  assert.equal(new Uint8Array(memory.buffer, 2048, 16)[0], ((highOff * 7 + 29) & 0xff));

  unbindHost();
  blockBridge.dispose();

  // 4. Clean-room 128 KiB Memory Card structure + dual mc0/mc1 OPFS debounced auto-flush
  const blankMc = createBlankPsxMemoryCard();
  assert.equal(blankMc.byteLength, PSX_MEMORY_CARD_SIZE_BYTES);
  assert.equal(blankMc[0], 0x4d); // 'M'
  assert.equal(blankMc[1], 0x43); // 'C'
  assert.equal(blankMc[127], 0x0e); // 0x4D ^ 0x43
  assert.equal(blankMc[128], 0xa0); // free directory frame 1
  assert.equal(blankMc[255], 0xa0);

  const opfs = new OpfsStore();
  await opfs.init();
  const mc0Key = psxMemoryCardFilename("mc0");
  const mc1Key = psxMemoryCardFilename("mc1");
  assert.equal(mc0Key, "psx-mc0.mcr");
  assert.equal(mc1Key, "psx-mc1.mcr");

  const flushed: string[] = [];
  const flusher = new DebouncedFlushController(async () => {
    await opfs.writeBytes("saves", mc0Key, mc0Data);
    await opfs.writeBytes("saves", mc1Key, mc1Data);
    flushed.push(mc0Key, mc1Key);
  }, 40);
  flusher.markDirty();
  await new Promise((r) => setTimeout(r, 70));
  assert.deepEqual(flushed, [mc0Key, mc1Key]);
  assert.equal((await opfs.readBytes("saves", mc0Key))?.[128], 0x51);
  assert.equal((await opfs.readBytes("saves", mc1Key))?.[128], 0x52);
  flusher.dispose();
});

test("4P DualShock input mapping (LX/LY/RX/RY + L1..R3), 4P Rumble & neutral MIT SVG DualShock virtual pad", () => {
  const desc = createSystemDescriptor("psx");
  const mgr = new InputManager(desc);
  assert.equal(mgr.hasAnalogStick(), true);

  // Poll 4 simultaneous Web Gamepads with dual analog sticks and extended L1/L2/L3/R1/R2/R3 buttons
  const makePad = (port: number) => ({
    buttons: Array.from({ length: 17 }, (_v, idx) => ({
      pressed:
        (port === 0 && (idx === 0 || idx === 4 || idx === 6 || idx === 10)) || // S, L1, L2, L3
        (port === 1 && (idx === 1 || idx === 5 || idx === 7 || idx === 11)) || // E, R1, R2, R3
        (port === 2 && idx === 9) || // START
        (port === 3 && idx === 8), // SELECT
      value: 1,
    })),
    axes: [
      port === 0 ? 0.9 : -0.75,
      port === 0 ? -0.8 : 0.6,
      port === 0 ? -0.95 : 0.85,
      port === 0 ? 0.85 : -0.7,
    ],
  });

  const packed = mgr.samplePacked([makePad(0), makePad(1), makePad(2), makePad(3)]);
  const frame = unpackInputFrame(packed);

  // Port 0: S (W3C btn 0 = South/Cross), L1, L2, L3 + LX/LY/RX/RY without bleeding into D-Pad
  assert.ok((frame.padButtons[0] & padButtonBit("S")) !== 0);
  assert.ok((frame.padButtons[0] & padButtonBit("L1")) !== 0);
  assert.ok((frame.padButtons[0] & PAD_BIT.L2) !== 0);
  assert.ok((frame.padButtons[0] & PAD_BIT.L3) !== 0);
  assert.equal(
    frame.padButtons[0] & (PAD_BIT.UP | PAD_BIT.DOWN | PAD_BIT.LEFT | PAD_BIT.RIGHT),
    0,
    "PSX DualShock analog stick must not bleed into digital D-Pad",
  );
  assert.ok(frame.padAxes[0][0] > 20000);
  assert.ok(frame.padAxes[0][1] < -18000);
  assert.ok(frame.padAxes[0][2] < -22000);
  assert.ok(frame.padAxes[0][3] > 20000);

  // Port 1..3 buttons & dual analog axes (W3C btn 1 = East/Circle = E)
  assert.ok((frame.padButtons[1] & padButtonBit("E")) !== 0);
  assert.ok((frame.padButtons[1] & (padButtonBit("R1") | PAD_BIT.R2 | PAD_BIT.R3)) !== 0);
  assert.ok((frame.padButtons[2] & PAD_BIT.START) !== 0);
  assert.ok((frame.padButtons[3] & PAD_BIT.SELECT) !== 0);
  assert.ok(frame.padAxes[3][2] > 18000 && frame.padAxes[3][3] < -15000);

  // Virtual DualShock Left + Right thumbstick clamping
  const stickRect = { left: 0, top: 0, width: 100, height: 100 };
  const [lx, ly] = computeVirtualStickVector(150, 50, stickRect);
  const [rx, ry] = computeVirtualStickVector(50, -50, stickRect);
  mgr.setVirtualAnalog(lx, ly);
  mgr.setVirtualRightAnalog(rx, ry);
  const vFrame = unpackInputFrame(mgr.samplePacked([]));
  assert.ok(vFrame.padAxes[0][0] > 28000);
  assert.ok(vFrame.padAxes[0][3] < -28000);

  // 4P Dual-Motor Rumble controller
  const rumbleCalls: Array<{ port: number; strong: number; weak: number }> = [];
  const rumbleCtrl = new GamepadRumbleController();
  const mockPads = [0, 1, 2, 3].map((port) => ({
    buttons: [],
    axes: [],
    vibrationActuator: {
      type: "dual-rumble",
      playEffect: async (_type: string, params: { strongMagnitude?: number; weakMagnitude?: number }) => {
        rumbleCalls.push({
          port,
          strong: params.strongMagnitude ?? 0,
          weak: params.weakMagnitude ?? 0,
        });
        return "complete";
      },
    },
  }));
  const dispatched = rumbleCtrl.applyRumble(
    [
      [255, 128],
      [0, 192],
      [64, 0],
      [128, 128],
    ],
    mockPads,
    100,
  );
  assert.equal(dispatched, 4);
  assert.equal(rumbleCalls.length, 4);
  assert.ok(Math.abs(rumbleCalls[0]!.strong - 1.0) < 0.01);
  assert.ok(Math.abs(rumbleCalls[1]!.weak - 192 / 255) < 0.01);
  assert.equal(rumbleCalls[3]!.port, 3);

  // Neutral MIT SVG DualShock Virtual Pad: dual sticks, L1/L2/R1/R2, N/S/E/W, Start/Select & zero vendor trademarks
  const layout = deriveVirtualPadLayout(desc);
  assert.equal(layout.hasShoulders, true);
  assert.equal(layout.hasL2R2, true);
  assert.equal(layout.hasAnalogStick, true);
  assert.equal(layout.hasRightAnalogStick, true);

  const svg = renderVirtualPadSvgMarkup(desc);
  assert.ok(svg.includes('data-el="vpad-stick"'));
  assert.ok(svg.includes('data-el="vpad-stick-knob"'));
  assert.ok(svg.includes('data-el="vpad-stick-right"'));
  assert.ok(svg.includes('data-el="vpad-stick-right-knob"'));
  for (const btn of [
    "UP",
    "DOWN",
    "LEFT",
    "RIGHT",
    "N",
    "S",
    "E",
    "W",
    "L1",
    "L2",
    "R1",
    "R2",
    "SELECT",
    "START",
  ]) {
    assert.ok(svg.includes(`data-btn="${btn}"`), `PSX DualShock SVG missing button ${btn}`);
  }
  assert.ok(!/sony|playstation|nintendo|dualshock/i.test(svg));
  const ariaLabels = Array.from(svg.matchAll(/aria-label="([^"]+)"/g), (m) => m[1] ?? "").join(" ");
  assert.ok(!/triangle|circle|cross|square/i.test(ariaLabels));
});

test("PsxGameSharkDecoder matches Rust 100% (30/80/10/11/20/21/D0..D3/E0..E3/50, syntax, masking & exact errors)", () => {
  assert.equal(PSX_MAIN_RAM_MASK, 0x001fffff);

  // 1. 30 (8-bit write) & 80 (16-bit LE write) + syntax variants (hyphen, contiguous, 0x, comments, odd addr preserved)
  const ram = new Uint8Array(0x200000);
  const pBasic = PsxGameSharkDecoder.decodeProgram(`
    # Infinite items & HP
    30012345 0063 ; // 8-bit write at odd addr 0x12345 (no bit-0 clearing)
    0x80012340-03E7
    80012342ABCD
  `);
  assert.equal(pBasic.steps.length, 3);
  assert.equal(pBasic.steps[0]!.action.addr, 0x012345);
  assert.equal(pBasic.steps[1]!.action.addr, 0x012340);
  PsxGameSharkDecoder.applyProgram(ram, pBasic);
  assert.equal(ram[0x012345], 0x63);
  assert.equal(ram[0x012340]! | (ram[0x012341]! << 8), 0x03e7);
  assert.equal(ram[0x012342]! | (ram[0x012343]! << 8), 0xabcd);

  // 2. 10/11 (16-bit wrapping inc/dec) & 20/21 (8-bit wrapping inc/dec)
  ram[0x0010] = 0xff;
  ram[0x0011] = 0xff;
  ram[0x0012] = 0x00;
  ram[0x0013] = 0x00;
  ram[0x0014] = 0xff;
  ram[0x0015] = 0x00;
  const pArith = PsxGameSharkDecoder.decodeProgram(
    "10000010 0002\n11000012 0003\n20000014 0005\n21000015 0004",
  );
  assert.equal(pArith.hasDynamicOps, true);
  PsxGameSharkDecoder.applyProgram(ram, pArith);
  assert.equal(ram[0x0010]! | (ram[0x0011]! << 8), 0x0001, "16-bit inc wraps modulo 65536");
  assert.equal(ram[0x0012]! | (ram[0x0013]! << 8), 0xfffd, "16-bit dec wraps modulo 65536");
  assert.equal(ram[0x0014], 0x04, "8-bit inc wraps modulo 256");
  assert.equal(ram[0x0015], 0xfc, "8-bit dec wraps modulo 256");

  // 3. D0..D3 (16-bit unsigned ==/!=/</>) & E0..E3 (8-bit unsigned ==/!=/</>) + chained AND conditionals
  ram[0x0020] = 0x00;
  ram[0x0021] = 0x80; // 0x8000 (tests unsigned > 0x7FFF)
  ram[0x0022] = 0x40;
  const pCond = PsxGameSharkDecoder.decodeProgram(`
    D0000020 8000
    D1000020 0000
    D2000020 9000
    D3000020 7FFF
    E0000022 0040
    E1000022 0000
    E2000022 0050
    E3000022 0030
    30000030 00AA
    D0000020 1234
    30000031 00BB
    30000032 00CC
  `);
  PsxGameSharkDecoder.applyProgram(ram, pCond);
  assert.equal(ram[0x0030], 0xaa, "All 8 chained unsigned conditionals pass -> writes 0xAA");
  assert.equal(ram[0x0031], 0x00, "Failing D0 skips guarded 30000031");
  assert.equal(ram[0x0032], 0xcc, "Subsequent unguarded op executes cleanly");

  // 4. 50 slide (`5000NNSS VVVV` + 80/30 base, address & value wrap, plus conditional guarding entire slide)
  const pSlide16 = PsxGameSharkDecoder.decodeProgram("50000302 0010\n80000100 0005");
  assert.equal(pSlide16.steps.length, 1, "50 slide stays a single atomic step in PsxGameSharkProgram");
  assert.equal(PsxGameSharkDecoder.decodeLines("50000302 0010\n80000100 0005").length, 3);
  PsxGameSharkDecoder.applyProgram(ram, pSlide16);
  assert.equal(ram[0x0100]! | (ram[0x0101]! << 8), 0x0005);
  assert.equal(ram[0x0102]! | (ram[0x0103]! << 8), 0x0015);
  assert.equal(ram[0x0104]! | (ram[0x0105]! << 8), 0x0025);

  // Self-overwriting D0 + 50 slide: condition evaluates ONCE for the entire SlideWrite (100% Rust parity)
  ram[0x010000] = 0x01;
  ram[0x010001] = 0x00;
  ram[0x010002] = 0x00;
  ram[0x010003] = 0x00;
  ram[0x010004] = 0x00;
  ram[0x010005] = 0x00;
  const pSelfOverwriteSlide = PsxGameSharkDecoder.decodeProgram(`
    D0010000 0001
    50000302 0001
    80010000 0002
  `);
  assert.equal(pSelfOverwriteSlide.steps.length, 1);
  assert.equal(PsxGameSharkDecoder.applyProgram(ram, pSelfOverwriteSlide), 3);
  assert.equal(ram[0x010000]! | (ram[0x010001]! << 8), 0x0002);
  assert.equal(ram[0x010002]! | (ram[0x010003]! << 8), 0x0003);
  assert.equal(ram[0x010004]! | (ram[0x010005]! << 8), 0x0004);

  const pSlide8Guarded = PsxGameSharkDecoder.decodeProgram(`
    E0000022 0040
    50000201 0002
    301FFFFF 00FE
  `);
  PsxGameSharkDecoder.applyProgram(ram, pSlide8Guarded);
  assert.equal(ram[0x1fffff], 0xfe);
  assert.equal(ram[0x000000], 0x00, "50 slide wraps address by 0x001FFFFF and 8-bit value by 0x100");

  // 5. parseCheatCode("...", name, "psx") routes Raw `:` first and PSX GameShark second
  const rawEntry = parseCheatCode("000120:2:03E7", "Raw HP", "psx");
  assert.equal(rawEntry.addr, 0x000120);
  assert.equal(rawEntry.size, 2);
  assert.equal(rawEntry.value, 0x03e7);

  const gsEntry = parseCheatCode("80012340 03E7", "GS HP", "psx");
  assert.equal(gsEntry.addr, 0x012340);
  assert.equal(gsEntry.size, 2);
  assert.equal(gsEntry.value, 0x03e7);
  assert.ok(getCheatFormatHint("psx").includes("PSX GameShark"));
  assert.ok(getCheatPlaceholder("psx").includes("80012340"));

  // 6. Exact rejection of invalid PSX GameShark inputs
  for (const [bad, pattern] of [
    ["", /empty/i],
    ["8001234Z 0001", /Invalid character/i],
    ["8001234 0001", /length/i],
    ["80012340 01", /value length/i],
    ["80012340", /missing 4-hex/i],
    ["50010202 0001\n80000000 0001", /byte 2 must be 00/i],
    ["50000002 0001\n80000000 0001", /count 0/i],
    ["50000202 0001", /missing base/i],
    ["50000202 0001\n10000000 0001", /expected 80 or 30/i],
    ["D0000010 0001", /trailing conditional/i],
    ["90000010 0001", /Unsupported PSX GameShark opcode/i],
  ] as const) {
    assert.throws(() => PsxGameSharkDecoder.decodeProgram(bad), pattern);
  }
});

test("psx-control.ts Worker RPC & MockCore('psx') end-to-end lifecycle (SHADER_PSX_3D, 4P DualShock, Rumble, GameShark, Disc Swap, SaveState)", () => {
  const mock = new MockCore("psx");

  // 1. psx-control.ts RPC dispatch
  const rRegion = dispatchPsxControlMessage(mock, { type: "set-psx-region", region: "pal" });
  assert.equal(rRegion.clearRewind, true);
  assert.deepEqual(rRegion.response, {
    type: "psx-region-updated",
    region: "pal",
    nativeFpsNum: 50,
    nativeFpsDen: 1,
  });

  const rVideo = dispatchPsxControlMessage(mock, {
    type: "set-psx-video-options",
    options: {
      resolutionScale: 3,
      pgxpEnabled: true,
      dithering: false,
      trueColor24: true,
      deinterlace: "bob",
    },
  });
  assert.deepEqual(rVideo.response, {
    type: "psx-video-options-updated",
    options: {
      resolutionScale: 3,
      pgxpEnabled: true,
      dithering: false,
      trueColor24: true,
      deinterlace: "bob",
    },
  });

  const rPad = dispatchPsxControlMessage(mock, { type: "set-psx-controller-mode", mode: "digital" });
  assert.deepEqual(rPad.response, { type: "psx-controller-mode-updated", mode: "digital" });

  assert.deepEqual(getPsxRuntimeConfig(mock), {
    region: "pal",
    videoOptions: {
      resolutionScale: 3,
      pgxpEnabled: true,
      dithering: false,
      trueColor24: true,
      deinterlace: "bob",
    },
    controllerMode: "digital",
  });

  // Config normalization clamping
  const cfg: PsxRuntimeConfig = resolvePsxRuntimeConfig({
    region: "ntsc",
    videoOptions: normalizePsxVideoOptions({ resolutionScale: 4, pgxpEnabled: false }),
    controllerMode: "dualshock",
  });
  assert.equal(cfg.region, "ntsc");
  assert.equal(cfg.videoOptions.resolutionScale, 4);
  assert.equal(cfg.videoOptions.pgxpEnabled, false);
  assert.deepEqual(resolvePsxRuntimeConfig(null), DEFAULT_PSX_RUNTIME_CONFIG);
  assert.deepEqual(normalizePsxVideoOptions(undefined), DEFAULT_PSX_VIDEO_OPTIONS);
  assert.equal(PSX_CONFIG_STORAGE_KEY, "psx-config");

  // Re-enable DualShock controller mode to verify DualShock analog + 4P rumble telemetry
  dispatchPsxControlMessage(mock, { type: "set-psx-controller-mode", mode: "dualshock" });

  // 2. Sync PSX GameShark multi-line slide & conditional cheats and run frames with DualShock + Rumble
  mock.syncCheats([
    parseCheatCode("80000010 1337", "HP", "psx"),
    parseCheatCode("50000202 0001\n80000020 00AA", "Slide", "psx"),
  ]);

  const input = createEmptyInputFrame();
  input.padButtons[0] = padButtonBit("S") | PAD_BIT.L2; // triggers mock rumble on P1
  input.padAxes[0][0] = 30000;
  const packed = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(input, packed);

  const stats = mock.runFrame(packed);
  assert.equal(stats.frameIndex, 1);
  assert.ok(stats.rumble[0][0] > 0 || stats.rumble[0][1] > 0, "PSX MockCore emits DualShock rumble metadata");

  // Verify GameShark RAM writes applied
  assert.deepEqual(Array.from(mock.readRam(0x10, 2)), [0x37, 0x13]);
  assert.deepEqual(Array.from(mock.readRam(0x20, 4)), [0xaa, 0x00, 0xab, 0x00]);

  // 3. Video surface is 320x240 RGBA8888 and emits valid SHADER_PSX_3D WGP1 command buffer with RTT + main pass
  const surf = mock.getVideoSurface(0);
  assert.equal(surf.width, 320);
  assert.equal(surf.height, 240);
  const cmdBytes = mock.getGpuCommandBuffer();
  assert.ok(cmdBytes !== null && cmdBytes.byteLength > 12);
  assert.equal(detectGpuStreamPipeline(cmdBytes), ShaderPipelineId.Psx3d);

  const cpuRef = executePsx3dCpuReference(cmdBytes, 1);
  assert.equal(cpuRef.metrics.passCount, 2);
  assert.equal(cpuRef.metrics.rttCaptures, 1);
  assert.equal(cpuRef.metrics.rttBinds, 1);
  assert.ok(cpuRef.rttPool[0] !== null);

  // 4. Disc hot-swap preserves RAM and frame counter without resetting the machine
  const blockBridge = new WorkerBlockStorageBridge();
  const swapRes = swapPsxDiscBytes(mock, blockBridge, "disc2.cue", new Uint8Array(4096));
  assert.equal(swapRes.name, "disc2.cue");
  assert.deepEqual(Array.from(mock.readRam(0x10, 2)), [0x37, 0x13], "Disc hot-swap must preserve RAM");
  const statsAfterSwap = mock.runFrame(packed);
  assert.equal(statsAfterSwap.frameIndex, 2, "Disc hot-swap must NOT reset frame count");
  blockBridge.dispose();

  // 5. Dual 128 KiB Memory Cards exist out of the box & SaveState WMLT round-trip
  assert.equal(mock.getMediaBytes(PSX_MEDIA_SLOT.MC0)?.byteLength, PSX_MEMORY_CARD_SIZE_BYTES);
  assert.equal(mock.getMediaBytes(PSX_MEDIA_SLOT.MC1)?.byteLength, PSX_MEMORY_CARD_SIZE_BYTES);

  const ramXBefore = mock.readRam(0, 1)[0]!;
  const stateBytes = mock.saveState();
  mock.runFrame(packed);
  mock.runFrame(packed);
  mock.loadState(stateBytes);
  assert.equal(mock.readRam(0, 1)[0], ramXBefore);
});
