// SPDX-License-Identifier: MIT
// Comprehensive Phase 5 PSP Web Runtime unit test suite:
// - Locked PSP SystemDescriptor (480x272 16:9, 59.94 Hz, 14 neutral buttons + 2 analog axes, UMD/homebrew media, BYO font HLE)
// - Locked SHADER_PSP_GU (ShaderPipelineId.PspGu = 2) 64-byte vertex layout, attr.x bits 0..18, 128-byte Uniform Slot 0, WGP1 zero-copy
// - psp_gu.wgsl + psp_gu.glsl SPDX headers, byte-exact sync with psp-gu-shaders.ts, uniform control flow & composite shaders
// - CPU reference rasterizer (TFX MODULATE/DECAL/BLEND/REPLACE/ADD, TEX_ALPHA, 2x color double, separate specular, fog vs Through-mode,
//   masked 8-bit alpha test, masked 24-bit color test, clear mode, 8 Virtual EDRAM RTTs)
// - WebGPU & WebGL2 SHADER_PSP_GU execution + PSNR parity across 1x/2x/4x + present2D 3D composite + 1-frame async RTT readback (IDs 1..8)
// - Analog stick radial deadzone & circularity clamping (Gamepad without D-Pad bleed, keyboard analog, neutral PSP virtual SVG thumbstick)
// - 1.8 GiB UMD ISO/CSO FileReaderSync streaming, encrypted ~PSP neutral notice, ms0:/ OPFS virtual Memory Stick (2s debounce + BroadcastChannel guard)
// - Async WebCodecs H.264 prefetch ring buffer (lead-time priming, synchronous pull, last-frame hold, graceful silent fallback)
// - sceUtility Vanilla TS modal controller (SaveData, MsgDialog, OSK) & psp-control.ts Worker RPC + MockCore PSP end-to-end + package.json invariants.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import { parseCheatCode } from "../src/abi/cheats.js";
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
  DEFAULT_PSP_RUNTIME_CONFIG,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  PSP_FIRMWARE_KEYS,
  PSP_FPS,
  PSP_MEDIA_SLOT,
  SystemId,
  type PspRuntimeConfig,
  type PspUtilityDialogRequest,
  type PspUtilityDialogResponse,
} from "../src/abi/types.js";
import {
  normalizeRustDescriptor,
  registerGlobalHostBlockCallbacks,
  WasmHybridCore,
  type GlobalHostBlockBindings,
  type WasmBridgeMachineInstance,
} from "../src/abi/wasm-loader.js";
import {
  analogAxisToPspU8,
  applyAnalogDeadzone,
  InputManager,
} from "../src/input/input-manager.js";
import {
  computeVirtualStickVector,
  deriveVirtualPadLayout,
  renderVirtualPadSvgMarkup,
} from "../src/input/virtual-pad-svg.js";
import {
  isWebCodecsH264Supported,
  WebCodecsMpegPrefetcher,
} from "../src/media/webcodecs-mpeg.js";
import {
  CAPTURE_RTT_FLAG,
  computePsnrDb,
  createDefaultPspGuSlot0,
  decodeGpuCommandStream,
  detectGpuStreamPipeline,
  downsampleRgbaTo1x,
  executePspGuCpuReference,
  GpuCommandOpcode,
  GpuCommandStreamBuilder,
  GpuIndexFormat,
  GpuPrimitiveTopology,
  packPspGuUniformSlot0,
  packPspGuVertexAttr,
  PSP_ALPHA_FUNC,
  PSP_BLEND_FACTOR,
  PSP_BLEND_OP,
  PSP_COLOR_FUNC,
  PSP_DEFAULT_BLEND_PACKED,
  PSP_GU_ATTR_BIT,
  PSP_GU_BASE_HEIGHT,
  PSP_GU_BASE_WIDTH,
  PSP_GU_FLAG_BIT,
  PSP_GU_UNIFORM_SLOT0_BYTES,
  PSP_GU_VERTEX_STRIDE_BYTES,
  PSP_TEX_FLAG,
  PSP_TEX_FUNC,
  PSP_VIRTUAL_RTT_POOL_SIZE,
  unpackPspGuUniformSlot0,
  unpackPspGuVertexAttr,
  verifyWebGpuWebGl2Parity,
  VIRTUAL_RTT_POOL_SIZE,
} from "../src/renderer/gpu-command-decoder.js";
import {
  buildPspGuGlslFragmentSource,
  buildPspGuGlslVertexSource,
  PSP_GU_COMPOSITE_GLSL_FRAG,
  PSP_GU_COMPOSITE_WGSL,
  PSP_GU_GLSL,
  PSP_GU_WGSL,
} from "../src/renderer/psp-gu-shaders.js";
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
import {
  OpfsLockManager,
  type OpfsLockChannelLike,
} from "../src/storage/opfs-lock.js";
import {
  classifyFirmwareSlotStatus,
  inspectPspMediaHeader,
  normalizeMs0Path,
  OpfsStore,
  VirtualMemoryStickStore,
} from "../src/storage/opfs-store.js";
import { PspUtilityModalController } from "../src/ui/components/wmul-utility-modal.js";
import {
  formatPspFirmwareStatus,
  PSP_CONFIG_STORAGE_KEY,
  PSP_HLE_DEFAULT_BADGE,
  resolvePspRuntimeConfig,
  shouldUpdatePrimaryMediaSession,
} from "../src/ui/shell-policy.js";
import { mountLargeMediaDevice } from "../src/worker/nds-control.js";
import {
  dispatchPspControlMessage,
  getPspRuntimeConfig,
  pollCorePspUtilityDialog,
} from "../src/worker/psp-control.js";
import { presentMainThreadFrame } from "../src/worker/worker-client.js";

function makeBasePspBridge(
  overrides: Partial<WasmBridgeMachineInstance> = {},
): WasmBridgeMachineInstance {
  return {
    descriptor_json: () => JSON.stringify({ display_name: "PSP" }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 16384,
    video_buffer_len: () => PSP_GU_BASE_WIDTH * PSP_GU_BASE_HEIGHT * 4,
    video_width: () => PSP_GU_BASE_WIDTH,
    video_height: () => PSP_GU_BASE_HEIGHT,
    video_format: () => 0,
    video_field: () => 0,
    audio_buffer_ptr: () => 4096,
    audio_buffer_capacity_samples: () => 256,
    audio_samples_written: () => 0,
    gpu_cmd_buffer_ptr: () => 16384 + PSP_GU_BASE_WIDTH * PSP_GU_BASE_HEIGHT * 4,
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

function makeFullscreenPspQuadVertices(opts: {
  color: readonly [number, number, number, number];
  specular?: readonly [number, number, number, number];
  uv?: readonly [number, number];
  attrFlags: number;
  z?: number;
}): Uint8Array {
  const spec = opts.specular ?? [0, 0, 0, 0];
  const uv = opts.uv ?? [0.5, 0.5];
  const z = opts.z ?? 0.0;
  // 2 triangles covering NDC [-1, 1] x [-1, 1] (6 vertices * 64 B = 384 B)
  const positions: ReadonlyArray<readonly [number, number]> = [
    [-1, 1],
    [-1, -1],
    [1, -1],
    [-1, 1],
    [1, -1],
    [1, 1],
  ];
  const bytes = new Uint8Array(positions.length * PSP_GU_VERTEX_STRIDE_BYTES);
  const f32 = new Float32Array(bytes.buffer);
  for (let i = 0; i < positions.length; i++) {
    const o = i * 16;
    f32[o] = positions[i]![0];
    f32[o + 1] = positions[i]![1];
    f32[o + 2] = z;
    f32[o + 3] = 1.0;
    f32[o + 4] = opts.color[0];
    f32[o + 5] = opts.color[1];
    f32[o + 6] = opts.color[2];
    f32[o + 7] = opts.color[3];
    f32[o + 8] = spec[0];
    f32[o + 9] = spec[1];
    f32[o + 10] = spec[2];
    f32[o + 11] = spec[3];
    f32[o + 12] = uv[0];
    f32[o + 13] = uv[1];
    f32[o + 14] = opts.attrFlags;
    f32[o + 15] = 0.0;
  }
  return bytes;
}

function buildTestPspGuStream(rttTargetId = 7): Uint8Array {
  const b = new GpuCommandStreamBuilder(4096);
  const texHash = 0x5053503132333435n;
  const texPixels = new Uint8Array(4 * 4 * 4);
  for (let i = 0; i < 16; i++) {
    texPixels[i * 4] = (i & 1) !== 0 ? 220 : 80;
    texPixels[i * 4 + 1] = 160;
    texPixels[i * 4 + 2] = 240;
    texPixels[i * 4 + 3] = 255;
  }

  const slot0 = createDefaultPspGuSlot0(1);
  slot0.guFlags =
    PSP_GU_FLAG_BIT.TEX |
    PSP_GU_FLAG_BIT.FOG |
    PSP_GU_FLAG_BIT.ALPHA_TEST |
    PSP_GU_FLAG_BIT.ALPHA_BLEND |
    PSP_GU_FLAG_BIT.DEPTH_TEST;
  slot0.alphaRef = 16;
  slot0.alphaMask = 0xff;
  slot0.alphaFunc = PSP_ALPHA_FUNC.GEQUAL;
  slot0.texEnvColor = [0.2, 0.8, 0.4, 1.0];
  slot0.fogColor = [0.1, 0.15, 0.25, 1.0];
  slot0.fogParams = [10.0, 0.2, 1.0, 0.0];

  const attr = packPspGuVertexAttr({
    textured: true,
    texFunc: PSP_TEX_FUNC.MODULATE,
    texAlpha: true,
    fogEnable: true,
    alphaTestEnable: true,
    alphaFunc: PSP_ALPHA_FUNC.GEQUAL,
    separateSpecular: true,
    clampU: true,
    clampV: true,
    nearestFilter: true,
  });

  // 3 vertices (64 bytes each = 192 bytes)
  const vBuf = new Uint8Array(3 * PSP_GU_VERTEX_STRIDE_BYTES);
  const vf = new Float32Array(vBuf.buffer);
  const verts: ReadonlyArray<readonly [number, number, number, number, number, number, number, number]> = [
    [0.0, 0.65, 0.1, 1.0, 0.95, 0.25, 0.25, 1.0],
    [-0.6, -0.55, 0.1, 1.0, 0.25, 0.95, 0.35, 1.0],
    [0.6, -0.55, 0.1, 1.0, 0.25, 0.45, 0.95, 1.0],
  ];
  const uvs: ReadonlyArray<readonly [number, number]> = [
    [0.5, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
  ];
  for (let i = 0; i < 3; i++) {
    const v = verts[i]!;
    const uv = uvs[i]!;
    const o = i * 16;
    vf[o] = v[0];
    vf[o + 1] = v[1];
    vf[o + 2] = v[2];
    vf[o + 3] = v[3];
    vf[o + 4] = v[4];
    vf[o + 5] = v[5];
    vf[o + 6] = v[6];
    vf[o + 7] = v[7];
    vf[o + 8] = 0.05;
    vf[o + 9] = 0.05;
    vf[o + 10] = 0.08;
    vf[o + 11] = 6.0; // fog_z
    vf[o + 12] = uv[0];
    vf[o + 13] = uv[1];
    vf[o + 14] = attr;
    vf[o + 15] = 0.0;
  }

  const indices = new Uint16Array([0, 1, 2]);
  const indexBytes = new Uint8Array(indices.buffer);

  // Pass 1: Render directly into Virtual EDRAM RTT slot `rttTargetId` (1..=8)
  b.pushBeginPass(rttTargetId, 3, 0xff201812, 1.0);
  b.pushBindPipeline(ShaderPipelineId.PspGu, 0);
  b.pushSetViewport(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT, 0, 1);
  b.pushSetScissor(16, 12, PSP_GU_BASE_WIDTH - 32, PSP_GU_BASE_HEIGHT - 24);
  // Upload the same texture twice to verify 64-bit TextureHashCache deduplication
  b.pushUploadTexture(
    texHash,
    4,
    4,
    0,
    PSP_TEX_FLAG.CLAMP_U | PSP_TEX_FLAG.CLAMP_V | PSP_TEX_FLAG.NEAREST,
    texPixels,
  );
  b.pushUploadTexture(
    texHash,
    4,
    4,
    0,
    PSP_TEX_FLAG.CLAMP_U | PSP_TEX_FLAG.CLAMP_V | PSP_TEX_FLAG.NEAREST,
    texPixels,
  );
  b.pushBindTexture(0, texHash);
  b.pushSetUniforms(0, packPspGuUniformSlot0(slot0));
  b.pushUploadVertices(PSP_GU_VERTEX_STRIDE_BYTES, 3, vBuf);
  b.pushUploadIndices(GpuIndexFormat.Uint16, 3, indexBytes);
  b.pushDrawIndexed(GpuPrimitiveTopology.TriangleList, 3, 0, 0);
  b.pushCaptureVirtualRtt(rttTargetId, 0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT);
  b.pushEndPass();

  // Pass 2: Primary 480x272 display sampling Virtual EDRAM RTT `rttTargetId`
  b.pushBeginPass(0, 3, 0xff0d121c, 1.0);
  b.pushBindPipeline(ShaderPipelineId.PspGu, 0);
  b.pushSetViewport(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT, 0, 1);
  b.pushSetScissor(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT);
  b.pushBindVirtualRtt(0, rttTargetId);
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 3);
  b.pushEndPass();
  return b.toOwnedBytes();
}

function createInMemoryBroadcastBus() {
  const endpoints: Array<{
    listeners: Set<(ev: MessageEvent) => void>;
    channel: OpfsLockChannelLike;
  }> = [];
  const createChannel = (): OpfsLockChannelLike => {
    const listeners = new Set<(ev: MessageEvent) => void>();
    const channel: OpfsLockChannelLike = {
      postMessage(message: unknown) {
        for (const ep of endpoints) {
          if (ep.channel === channel) continue;
          for (const fn of ep.listeners) {
            fn({ data: message } as MessageEvent);
          }
        }
      },
      addEventListener(_type, listener) {
        listeners.add(listener);
      },
      removeEventListener(_type, listener) {
        listeners.delete(listener);
      },
      close() {
        listeners.clear();
      },
    };
    endpoints.push({ listeners, channel });
    return channel;
  };
  return { createChannel };
}

test("PSP SystemDescriptor matches Phase 5 contract (480x272 16:9, 59.94 Hz, neutral buttons + analog, UMD media, HLE font & CWCheat)", () => {
  const desc = createSystemDescriptor("psp");
  assert.equal(desc.id, SystemId.Psp);
  assert.equal(desc.slug, "psp");
  assert.equal(desc.displayName, "PSP");
  assert.equal(desc.nativeFpsNum, PSP_FPS.num);
  assert.equal(desc.nativeFpsDen, PSP_FPS.den);
  assert.ok(Math.abs(desc.nativeFpsNum / desc.nativeFpsDen - 59.94006) < 0.001);
  assert.equal(desc.supportsGpu3d, true);
  assert.equal(desc.supportsSaveState, true);
  assert.equal(desc.defaultRewindStride, 8);

  // Single 480x272 (16:9) widescreen display
  assert.equal(desc.displays.length, 1);
  assert.deepEqual(desc.displays[0], {
    id: 0,
    maxWidth: 480,
    maxHeight: 272,
    parNum: 1,
    parDen: 1,
    aspectNum: 16,
    aspectDen: 9,
    touchCapable: false,
  });

  // Neutral handheld pad (14 buttons incl. N/S/E/W/L/R/Start/Select/Home/Hold + 2 analog axes)
  assert.equal(desc.inputPorts.length, 1);
  assert.deepEqual(desc.inputPorts[0]!.device, {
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
      "L",
      "R",
      "SELECT",
      "START",
      "HOME",
      "HOLD",
    ],
    axes: ["ANALOG_X", "ANALOG_Y"],
  });

  // Media slot accepts .iso/.cso/.pbp/.elf/.prx
  assert.equal(desc.mediaSlots.length, 1);
  assert.equal(desc.mediaSlots[0]!.slotId, PSP_MEDIA_SLOT.UMD_DISC);
  assert.deepEqual(desc.mediaSlots[0]!.extensions, [".iso", ".cso", ".pbp", ".elf", ".prx"]);
  for (const name of ["demo.iso", "GAME.CSO", "EBOOT.PBP", "hb.elf", "mod.prx"]) {
    assert.equal(detectSystemFromFilename(name), "psp");
    assert.equal(detectMediaSlotForFilename("psp", name), PSP_MEDIA_SLOT.UMD_DISC);
  }

  // Optional BYO font with Clean-Room HLE OS Kernel status badge
  assert.equal(desc.firmwareSlots.length, 1);
  assert.equal(desc.firmwareSlots[0]!.key, PSP_FIRMWARE_KEYS[0]);
  assert.equal(desc.firmwareSlots[0]!.hleAvailable, true);
  assert.deepEqual(classifyFirmwareSlotStatus(desc.firmwareSlots[0]!, false), {
    kind: "hle",
    label: "HLE",
  });
  assert.deepEqual(classifyFirmwareSlotStatus(desc.firmwareSlots[0]!, true), {
    kind: "loaded",
    label: "Loaded",
  });
  const hleStatus = formatPspFirmwareStatus(new Set());
  assert.equal(hleStatus.mode, "hle");
  assert.equal(hleStatus.badgeText, PSP_HLE_DEFAULT_BADGE);
  assert.equal(formatPspFirmwareStatus(new Set(["psp-font"])).mode, "byo-font");

  // Rust PSP descriptor JSON normalization
  const normalized = normalizeRustDescriptor(
    "psp",
    JSON.stringify({
      display_name: "PSP",
      native_fps_num: 60000,
      native_fps_den: 1001,
      supports_gpu_3d: true,
      default_rewind_stride: 8,
    }),
  );
  assert.equal(normalized.supportsGpu3d, true);
  assert.equal(normalized.defaultRewindStride, 8);

  // CWCheat 8-bit, 16-bit, and 32-bit parsing
  const cw8 = parseCheatCode("_L 0x00001234 0x000000AB", "HP Byte");
  assert.equal(cw8.kind, "ram-write");
  assert.equal(cw8.addr, 0x00001234);
  assert.equal(cw8.size, 1);
  assert.equal(cw8.value, 0xab);

  const cw16 = parseCheatCode("_L 0x10002000 0x00001234", "MP Half");
  assert.equal(cw16.size, 2);
  assert.equal(cw16.value, 0x1234);

  const cw32 = parseCheatCode("_L 0x20004000 0xDEADBEEF", "Gold Word");
  assert.equal(cw32.size, 4);
  assert.equal(cw32.value, 0xdeadbeef);
});

test("Locked SHADER_PSP_GU WGP1 binary layout: 64B vertices, attr.x bits 0..18, 128B Uniform Slot 0 & Virtual RTT pool >= 8", () => {
  assert.equal(ShaderPipelineId.PspGu, 2);
  assert.equal(PSP_GU_BASE_WIDTH, 480);
  assert.equal(PSP_GU_BASE_HEIGHT, 272);
  assert.equal(PSP_GU_VERTEX_STRIDE_BYTES, 64);
  assert.equal(PSP_GU_UNIFORM_SLOT0_BYTES, 128);
  assert.ok(VIRTUAL_RTT_POOL_SIZE >= 8);
  assert.equal(PSP_VIRTUAL_RTT_POOL_SIZE, 8);

  // Verify every single attr.x bit (bits 0..18) matches the locked wire contract
  const packedAll = packPspGuVertexAttr({
    textured: true,
    texFunc: PSP_TEX_FUNC.ADD, // 4 -> bits 1..3 = 0b100 << 1 = 8
    texAlpha: true, // bit 4 = 16
    texColorDouble: true, // bit 5 = 32
    fogEnable: true, // bit 6 = 64
    alphaTestEnable: true, // bit 7 = 128
    alphaFunc: PSP_ALPHA_FUNC.GEQUAL, // 7 -> bits 8..10 = 7 << 8 = 1792
    colorTestEnable: true, // bit 11 = 2048
    colorFunc: PSP_COLOR_FUNC.NOTEQUAL, // 3 -> bits 12..13 = 3 << 12 = 12288
    throughMode: true, // bit 14 = 16384
    separateSpecular: true, // bit 15 = 32768
    clampU: true, // bit 16 = 65536
    clampV: true, // bit 17 = 131072
    nearestFilter: true, // bit 18 = 262144
  });
  assert.equal(
    packedAll,
    PSP_GU_ATTR_BIT.TEXTURED |
      (4 << 1) |
      PSP_GU_ATTR_BIT.TEX_ALPHA |
      PSP_GU_ATTR_BIT.TEX_COLOR_DOUBLE |
      PSP_GU_ATTR_BIT.FOG_ENABLE |
      PSP_GU_ATTR_BIT.ALPHA_TEST_ENABLE |
      (7 << 8) |
      PSP_GU_ATTR_BIT.COLOR_TEST_ENABLE |
      (3 << 12) |
      PSP_GU_ATTR_BIT.THROUGH_MODE |
      PSP_GU_ATTR_BIT.SEPARATE_SPECULAR |
      PSP_GU_ATTR_BIT.CLAMP_U |
      PSP_GU_ATTR_BIT.CLAMP_V |
      PSP_GU_ATTR_BIT.NEAREST_FILTER,
  );
  assert.ok(packedAll < 1 << 22, "attr.x fits exactly in f32 mantissa (<= 2^22)");
  const unpackedAttr = unpackPspGuVertexAttr(Math.fround(packedAll));
  assert.deepEqual(unpackedAttr, {
    textured: true,
    texFunc: 4,
    texAlpha: true,
    texColorDouble: true,
    fogEnable: true,
    alphaTestEnable: true,
    alphaFunc: 7,
    colorTestEnable: true,
    colorFunc: 3,
    throughMode: true,
    separateSpecular: true,
    clampU: true,
    clampV: true,
    nearestFilter: true,
  });

  // Verify exact 128-byte Uniform Slot 0 little-endian byte offsets
  const slot0 = createDefaultPspGuSlot0(3);
  slot0.guFlags =
    PSP_GU_FLAG_BIT.TEX |
    PSP_GU_FLAG_BIT.LIGHT |
    PSP_GU_FLAG_BIT.FOG |
    PSP_GU_FLAG_BIT.ALPHA_TEST |
    PSP_GU_FLAG_BIT.ALPHA_BLEND |
    PSP_GU_FLAG_BIT.DEPTH_TEST |
    PSP_GU_FLAG_BIT.COLOR_TEST |
    PSP_GU_FLAG_BIT.STENCIL_TEST;
  slot0.alphaRef = 0x5a;
  slot0.alphaMask = 0xf0;
  slot0.alphaFunc = PSP_ALPHA_FUNC.GREATER;
  slot0.colorTestRef = 0x00112233;
  slot0.colorTestMask = 0x00ff00ff;
  slot0.texEnvColor = [0.1, 0.2, 0.3, 0.4];
  slot0.fogColor = [0.5, 0.6, 0.7, 0.8];
  slot0.fogParams = [100.0, 0.02, 1.0, 0.0];
  slot0.ambientColor = [0.25, 0.35, 0.45, 1.0];
  slot0.clearColor = [0.05, 0.1, 0.15, 1.0];
  slot0.blendFixA = [0.3, 0.4, 0.5, 2.0];
  slot0.blendFixB = [0.6, 0.7, 0.8, 128.0];

  const packed = packPspGuUniformSlot0(slot0);
  assert.equal(packed.byteLength, 128);
  const dv = new DataView(packed.buffer, packed.byteOffset, 128);
  assert.equal(dv.getUint32(0, true), 0xff);
  assert.equal(dv.getUint32(4, true), (0x5a | (0xf0 << 8) | (6 << 16) | (3 << 24)) >>> 0);
  assert.equal(dv.getUint32(8, true), 0x00112233);
  assert.equal(dv.getUint32(12, true), 0x00ff00ff);
  assert.ok(Math.abs(dv.getFloat32(16, true) - 0.1) < 1e-6);
  assert.ok(Math.abs(dv.getFloat32(32, true) - 0.5) < 1e-6);
  assert.ok(Math.abs(dv.getFloat32(48, true) - 100.0) < 1e-6);
  assert.ok(Math.abs(dv.getFloat32(64, true) - 0.25) < 1e-6);
  assert.ok(Math.abs(dv.getFloat32(80, true) - 0.05) < 1e-6);
  assert.ok(Math.abs(dv.getFloat32(96, true) - 0.3) < 1e-6);
  assert.ok(Math.abs(dv.getFloat32(112, true) - 0.6) < 1e-6);

  const rt = unpackPspGuUniformSlot0(packed);
  assert.equal(rt.guFlags, slot0.guFlags);
  assert.equal(rt.alphaRef, 0x5a);
  assert.equal(rt.alphaMask, 0xf0);
  assert.equal(rt.alphaFunc, PSP_ALPHA_FUNC.GREATER);
  assert.equal(rt.internalScale, 3);
  assert.equal(rt.colorTestRef, 0x00112233);
  assert.equal(rt.colorTestMask, 0x00ff00ff);

  // Zero-copy WGP1 stream detection & decoding
  const stream = buildTestPspGuStream(7);
  assert.equal(detectGpuStreamPipeline(stream), ShaderPipelineId.PspGu);
  let sawStride = 0;
  let sawUniformLen = 0;
  let sawRttTarget = -1;
  const summary = decodeGpuCommandStream(stream, (cmd) => {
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
  assert.equal(summary.valid, true);
  assert.equal(summary.decodedCommands, summary.declaredCommands);
  assert.equal(sawStride, 64);
  assert.equal(sawUniformLen, 128);
  assert.equal(sawRttTarget, 7);
});

test("SHADER_PSP_GU WGSL & GLSL ES 3.00 files have SPDX headers, byte-exact sync, uniform control flow & locked bindings", () => {
  const wgslPath = resolve(process.cwd(), "src/renderer/shaders/psp_gu.wgsl");
  const glslPath = resolve(process.cwd(), "src/renderer/shaders/psp_gu.glsl");
  const wgslDisk = readFileSync(wgslPath, "utf8");
  const glslDisk = readFileSync(glslPath, "utf8");

  assert.equal(wgslDisk, PSP_GU_WGSL, "psp_gu.wgsl must match embedded PSP_GU_WGSL byte-for-byte");
  assert.equal(glslDisk, PSP_GU_GLSL, "psp_gu.glsl must match embedded PSP_GU_GLSL byte-for-byte");

  assert.ok(wgslDisk.split("\n").slice(0, 5).join("\n").includes("SPDX-License-Identifier: MIT"));
  assert.equal(glslDisk.split("\n")[0], "#version 300 es");
  assert.ok(glslDisk.split("\n").slice(0, 5).join("\n").includes("SPDX-License-Identifier: MIT"));

  // Locked WGSL vertex inputs, Uniform Slot 0 fields & WebGPU depth remap `(pos.z + safe_w) * 0.5`
  for (const token of [
    "gu_flags: u32",
    "alpha_params: u32",
    "color_test_ref: u32",
    "color_test_mask: u32",
    "tex_env_color: vec4<f32>",
    "fog_color: vec4<f32>",
    "fog_params: vec4<f32>",
    "ambient_color: vec4<f32>",
    "clear_color: vec4<f32>",
    "blend_fix_a: vec4<f32>",
    "blend_fix_b: vec4<f32>",
    "@location(0) clip_pos: vec4<f32>",
    "@location(1) color: vec4<f32>",
    "@location(2) specular: vec4<f32>",
    "@location(3) uv: vec2<f32>",
    "@location(4) attr: vec2<f32>",
    "@interpolate(flat) attr_flags: u32",
    "pos.z = (pos.z + safe_w) * 0.5;",
  ]) {
    assert.ok(wgslDisk.includes(token), `psp_gu.wgsl missing locked token: ${token}`);
  }
  const fsStart = wgslDisk.indexOf("fn fs_psp_gu");
  const texSampleIdx = wgslDisk.indexOf("textureSample(", fsStart);
  const firstDiscardIdx = wgslDisk.indexOf("discard;", fsStart);
  assert.ok(
    texSampleIdx > fsStart && texSampleIdx < firstDiscardIdx,
    "WGSL textureSample must execute in uniform control flow before discard",
  );

  // Locked GLSL ES 3.00 std140 UBO & vertex inputs
  const glslVert = buildPspGuGlslVertexSource();
  const glslFrag = buildPspGuGlslFragmentSource();
  assert.ok(glslVert.startsWith("#version 300 es\n#define VERTEX_SHADER\n"));
  assert.ok(glslFrag.startsWith("#version 300 es\n"));
  for (const token of [
    "layout(std140) uniform PspGuUniformSlot0",
    "layout(location = 0) in vec4 a_clip_pos;",
    "layout(location = 1) in vec4 a_color;",
    "layout(location = 2) in vec4 a_specular;",
    "layout(location = 3) in vec2 a_uv;",
    "layout(location = 4) in vec2 a_attr;",
    "flat out uint v_attr_flags;",
    "flat in uint v_attr_flags;",
  ]) {
    assert.ok(glslDisk.includes(token), `psp_gu.glsl missing locked token: ${token}`);
  }

  // Composite shaders have SPDX headers, NO alpha discard, and opaque alpha=1.0 output
  assert.ok(PSP_GU_COMPOSITE_WGSL.includes("SPDX-License-Identifier: MIT"));
  assert.ok(PSP_GU_COMPOSITE_GLSL_FRAG.includes("SPDX-License-Identifier: MIT"));
  assert.ok(
    !PSP_GU_COMPOSITE_WGSL.includes("discard;"),
    "PSP_GU_COMPOSITE_WGSL must not discard alpha=0 clear backgrounds",
  );
  assert.ok(
    !PSP_GU_COMPOSITE_GLSL_FRAG.includes("discard;"),
    "PSP_GU_COMPOSITE_GLSL_FRAG must not discard alpha=0 clear backgrounds",
  );
  assert.ok(PSP_GU_COMPOSITE_WGSL.includes(", 1.0);"));
  assert.ok(PSP_GU_COMPOSITE_GLSL_FRAG.includes(", 1.0);"));
});

test("SHADER_PSP_GU CPU reference rasterizer validates TFX modes, specular, fog vs Through-mode, alpha test, color test & clear mode", () => {
  const texHash = 0x9988776655443322n;
  // 1x1 solid texture RGBA = (100, 150, 200, 128) -> approx (0.392, 0.588, 0.784, 0.502)
  const tex1x1 = new Uint8Array([100, 150, 200, 128]);
  const centerIdx = (Math.floor(PSP_GU_BASE_HEIGHT / 2) * PSP_GU_BASE_WIDTH + Math.floor(PSP_GU_BASE_WIDTH / 2)) * 4;

  const renderSingleQuad = (opts: {
    slot0: ReturnType<typeof createDefaultPspGuSlot0>;
    color: readonly [number, number, number, number];
    specular?: readonly [number, number, number, number];
    attrFlags: number;
    clearRgba?: number;
  }) => {
    const b = new GpuCommandStreamBuilder(1024);
    b.pushBeginPass(0, 3, opts.clearRgba ?? 0xff000000, 1.0);
    b.pushBindPipeline(ShaderPipelineId.PspGu, 0);
    b.pushSetViewport(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT, 0, 1);
    b.pushSetScissor(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT);
    b.pushUploadTexture(texHash, 1, 1, 0, PSP_TEX_FLAG.CLAMP_U | PSP_TEX_FLAG.CLAMP_V | PSP_TEX_FLAG.NEAREST, tex1x1);
    b.pushBindTexture(0, texHash);
    b.pushSetUniforms(0, packPspGuUniformSlot0(opts.slot0));
    const vBuf = makeFullscreenPspQuadVertices({
      color: opts.color,
      specular: opts.specular,
      attrFlags: opts.attrFlags,
    });
    b.pushUploadVertices(PSP_GU_VERTEX_STRIDE_BYTES, 6, vBuf);
    b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    b.pushEndPass();
    const res = executePspGuCpuReference(b.toOwnedBytes(), 1);
    return [
      res.pixels[centerIdx]!,
      res.pixels[centerIdx + 1]!,
      res.pixels[centerIdx + 2]!,
      res.pixels[centerIdx + 3]!,
    ] as const;
  };

  // 1. TFX MODULATE + TEX_COLOR_DOUBLE (2x) + SEPARATE_SPECULAR
  const sMod = createDefaultPspGuSlot0(1);
  sMod.guFlags = PSP_GU_FLAG_BIT.TEX | PSP_GU_FLAG_BIT.DEPTH_TEST;
  const pxMod = renderSingleQuad({
    slot0: sMod,
    color: [0.5, 0.5, 0.5, 1.0],
    specular: [0.1, 0.0, 0.0, 0.0],
    attrFlags: packPspGuVertexAttr({
      textured: true,
      texFunc: PSP_TEX_FUNC.MODULATE,
      texAlpha: true,
      texColorDouble: true,
      separateSpecular: true,
    }),
  });
  // R = (0.5 * (100/255) * 2) + 0.1 = 100/255 + 25.5/255 = ~126
  assert.ok(Math.abs(pxMod[0] - 126) <= 2, `Expected MODULATE+2x+Spec R~126, got ${pxMod[0]}`);
  assert.ok(Math.abs(pxMod[3] - 128) <= 2, `Expected TEX_ALPHA~128, got ${pxMod[3]}`);

  // 2. TFX REPLACE
  const pxRep = renderSingleQuad({
    slot0: sMod,
    color: [0.0, 0.0, 0.0, 1.0],
    attrFlags: packPspGuVertexAttr({
      textured: true,
      texFunc: PSP_TEX_FUNC.REPLACE,
      texAlpha: false,
    }),
  });
  assert.deepEqual(pxRep, [100, 150, 200, 255]);

  // 3. TFX BLEND using tex_env_color
  const sBlend = createDefaultPspGuSlot0(1);
  sBlend.guFlags = PSP_GU_FLAG_BIT.TEX;
  sBlend.texEnvColor = [1.0, 0.0, 0.0, 1.0];
  const pxBlend = renderSingleQuad({
    slot0: sBlend,
    color: [0.0, 1.0, 0.0, 1.0],
    attrFlags: packPspGuVertexAttr({ textured: true, texFunc: PSP_TEX_FUNC.BLEND }),
  });
  // R = mix(0, 1, 100/255) = 100; G = mix(1, 0, 150/255) = 105
  assert.ok(Math.abs(pxBlend[0] - 100) <= 2);
  assert.ok(Math.abs(pxBlend[1] - 105) <= 2);

  // 4. TFX ADD
  const pxAdd = renderSingleQuad({
    slot0: sMod,
    color: [0.2, 0.2, 0.5, 1.0],
    attrFlags: packPspGuVertexAttr({ textured: true, texFunc: PSP_TEX_FUNC.ADD }),
  });
  assert.ok(Math.abs(pxAdd[0] - 151) <= 2); // 51 + 100
  assert.equal(pxAdd[2], 255); // clamped 128 + 200 -> 255

  // 5. Fog active vs 2D THROUGH_MODE bypassing fog
  const sFog = createDefaultPspGuSlot0(1);
  sFog.guFlags = PSP_GU_FLAG_BIT.FOG;
  sFog.fogColor = [0.0, 0.0, 1.0, 1.0];
  sFog.fogParams = [10.0, 0.2, 1.0, 0.0]; // at fog_z=10.0 -> coef=0.0 -> 100% fogColor
  const pxFogged = renderSingleQuad({
    slot0: sFog,
    color: [1.0, 0.0, 0.0, 1.0],
    specular: [0, 0, 0, 10.0],
    attrFlags: packPspGuVertexAttr({ fogEnable: true, throughMode: false }),
  });
  assert.deepEqual(pxFogged, [0, 0, 255, 255], "Full fog replaces red with blue fogColor");

  const pxThrough = renderSingleQuad({
    slot0: sFog,
    color: [1.0, 0.0, 0.0, 1.0],
    specular: [0, 0, 0, 10.0],
    attrFlags: packPspGuVertexAttr({ fogEnable: true, throughMode: true }),
  });
  assert.deepEqual(pxThrough, [255, 0, 0, 255], "THROUGH_MODE must bypass fog cleanly");

  // 6. Masked 8-bit Alpha Test (discard vs pass)
  const sAlpha = createDefaultPspGuSlot0(1);
  sAlpha.guFlags = PSP_GU_FLAG_BIT.ALPHA_TEST;
  sAlpha.alphaRef = 200;
  sAlpha.alphaMask = 0xff;
  sAlpha.alphaFunc = PSP_ALPHA_FUNC.GREATER;
  const pxAlphaDiscard = renderSingleQuad({
    slot0: sAlpha,
    color: [0.0, 1.0, 0.0, 0.5], // a8=128 <= 200 -> discard -> keeps clear color
    attrFlags: packPspGuVertexAttr({ alphaTestEnable: true, alphaFunc: PSP_ALPHA_FUNC.GREATER }),
    clearRgba: 0xff332211,
  });
  assert.deepEqual(pxAlphaDiscard, [0x11, 0x22, 0x33, 0xff]);

  // 7. Masked 24-bit Color Test (0x00BBGGRR)
  const sColor = createDefaultPspGuSlot0(1);
  sColor.guFlags = PSP_GU_FLAG_BIT.COLOR_TEST;
  sColor.colorTestRef = 0x000000ff; // red = 255
  sColor.colorTestMask = 0x000000ff; // test R channel only
  const pxColorDiscard = renderSingleQuad({
    slot0: sColor,
    color: [1.0, 0.4, 0.2, 1.0], // R=255 == ref -> fails NOTEQUAL -> discard
    attrFlags: packPspGuVertexAttr({ colorTestEnable: true, colorFunc: PSP_COLOR_FUNC.NOTEQUAL }),
    clearRgba: 0xff445566,
  });
  assert.deepEqual(pxColorDiscard, [0x66, 0x55, 0x44, 0xff]);

  // 8. Clear mode bypasses alpha test & color test
  const sClear = createDefaultPspGuSlot0(1);
  sClear.guFlags = PSP_GU_FLAG_BIT.CLEAR_MODE | PSP_GU_FLAG_BIT.ALPHA_TEST | PSP_GU_FLAG_BIT.COLOR_TEST;
  sClear.alphaRef = 255;
  sClear.alphaFunc = PSP_ALPHA_FUNC.NEVER;
  const pxClear = renderSingleQuad({
    slot0: sClear,
    color: [0.2, 0.6, 0.8, 1.0],
    attrFlags: packPspGuVertexAttr({
      alphaTestEnable: true,
      alphaFunc: PSP_ALPHA_FUNC.NEVER,
      colorTestEnable: true,
      colorFunc: PSP_COLOR_FUNC.NEVER,
    }),
  });
  assert.deepEqual(pxClear, [51, 153, 204, 255]);
});

test("WebGPU & WebGL2 SHADER_PSP_GU 1x/2x/4x execution, CPU PSNR parity, present2D 3D composite & Virtual EDRAM RTT 1..8 async readback", async () => {
  const stream = buildTestPspGuStream(8); // Exercise highest Virtual EDRAM RTT slot #8!

  // 1. Deterministic CPU reference parity across 1x, 2x, 4x
  const ref1x = executePspGuCpuReference(stream, 1);
  const ref1xRepeat = executePspGuCpuReference(stream, 1);
  const ref2x = executePspGuCpuReference(stream, 2);
  const ref4x = executePspGuCpuReference(stream, 4);

  assert.equal(ref1x.width, 480);
  assert.equal(ref1x.height, 272);
  assert.equal(ref2x.width, 960);
  assert.equal(ref2x.height, 544);
  assert.equal(ref4x.width, 1920);
  assert.equal(ref4x.height, 1088);
  assert.equal(computePsnrDb(ref1x.pixels, ref1xRepeat.pixels), Number.POSITIVE_INFINITY);
  assert.ok(ref1x.rttPool[7] !== null, "Virtual EDRAM RTT #8 populates pool index 7");

  const down2x = downsampleRgbaTo1x(ref2x.pixels, ref2x.width, ref2x.height, 2);
  const down4x = downsampleRgbaTo1x(ref4x.pixels, ref4x.width, ref4x.height, 4);
  assert.equal(down2x.byteLength, 480 * 272 * 4);
  assert.equal(down4x.byteLength, 480 * 272 * 4);
  assert.ok(computePsnrDb(ref1x.pixels, down2x) > 25, "2x downsampled vs 1x PSNR parity");
  assert.ok(computePsnrDb(ref1x.pixels, down4x) > 25, "4x downsampled vs 1x PSNR parity");

  const pspSurf = {
    displayId: 0,
    width: 480,
    height: 272,
    strideBytes: 480 * 4,
    format: "rgba8888" as const,
    pixels: new Uint8Array(480 * 272 * 4).fill(0x20),
    interlacedField: "progressive" as const,
  };

  // 2. WebGL2 SHADER_PSP_GU execution (1x, 2x, 4x) + present2D 3D composite + async RTT readback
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
    DEPTH_COMPONENT24: 0x81a6,
    DEPTH_TEST: 0x0b71,
    SCISSOR_TEST: 0x0c11,
    BLEND: 0x0be2,
    SRC_ALPHA: 0x0302,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    LEQUAL: 0x0203,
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
    blendFunc: () => {},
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
      out.fill(142);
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
      if (src.includes("applyPspLcdGamma")) glProgTag.set(prog, "psp-composite");
      else if (src.includes("PspGuUniformSlot0")) glProgTag.set(prog, "psp-gu");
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
    width: 960,
    height: 544,
    getContext: (kind: string) => (kind === "webgl2" ? fakeGl : null),
  } as unknown as HTMLCanvasElement;
  const glBackend = WebGl2Backend.create(glCanvas);
  assert.ok(glBackend !== null);

  const gl1x = glBackend.executeGpuCommands(stream, 1, 1);
  const gl2x = glBackend.executeGpuCommands(stream, 2, 2);
  const gl4x = glBackend.executeGpuCommands(stream, 4, 3);
  assert.equal(gl1x.targetWidth, 480);
  assert.equal(gl1x.targetHeight, 272);
  assert.equal(gl2x.targetWidth, 960);
  assert.equal(gl2x.targetHeight, 544);
  assert.equal(gl4x.targetWidth, 1920);
  assert.equal(gl4x.targetHeight, 1088);

  // WebGL2 present2D composites PSP 3D over 480x272 display, then clears stale 3D on empty commands
  glPresentTags = [];
  glBackend.present2D(pspSurf, 3);
  assert.deepEqual(glPresentTags, ["present2d", "psp-composite"]);
  glPresentTags = [];
  presentMainThreadFrame(glBackend, {
    frameIndex: 4,
    framePixels: pspSurf.pixels,
    frameWidth: 480,
    frameHeight: 272,
    gpuCmdBytes: new Uint8Array(0),
    psp3dScale: 1,
  });
  assert.deepEqual(glPresentTags, ["present2d"]);

  // WebGL2 async RTT #8 readback (0x0100) does NOT block executeGpuCommands synchronously
  const rbStream = new GpuCommandStreamBuilder(256);
  rbStream.pushBeginPass(8, 1, 0xff112233, 1.0);
  rbStream.pushBindPipeline(ShaderPipelineId.PspGu, 0);
  rbStream.pushCaptureVirtualRtt(8, 0, CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK, 480, 272);
  rbStream.pushEndPass();
  glBackend.executeGpuCommands(rbStream.toOwnedBytes(), 1, 5);
  assert.equal(glReadPixelsCalls, 0, "WebGL2 readback must not block synchronously during executeGpuCommands");
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(glReadPixelsCalls, 1);
  assert.equal(glBackend.getVirtualRttReadback(8)?.[0], 142);
  assert.equal(glBackend.getVirtualRttReadback(0), null, "RTT #8 must not alias onto slot 0");
  glBackend.dispose();

  // 3. WebGPU SHADER_PSP_GU execution (1x, 2x, 4x) + present2D composite + async RTT #8 readback
  let gpuCopyToBufCalls = 0;
  let gpuPresentPipelines: string[] = [];
  let resolveStagingMap: (() => void) | null = null;
  const stagingPixels = new Uint8Array(Math.ceil((480 * 4) / 256) * 256 * 272).fill(211);

  const fakeDevice = {
    queue: {
      writeBuffer: (_buf: unknown, _off: number, data: BufferSource, _dOff?: number, size?: number) => {
        const bytes = size ?? data.byteLength;
        assert.equal(bytes & 3, 0, "WebGPU writeBuffer size must be 4-byte aligned");
      },
      writeTexture: () => {},
      submit: () => {},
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
      width: 960,
      height: 544,
      getContext: (kind: string) =>
        kind === "webgpu"
          ? { configure: () => {}, getCurrentTexture: () => ({ createView: () => ({}) }) }
          : null,
    } as unknown as HTMLCanvasElement;
    const gpuBackend = await WebGpuBackend.create(gpuCanvas);
    assert.ok(gpuBackend !== null);

    const gpu1x = gpuBackend.executeGpuCommands(stream, 1, 1);
    const gpu2x = gpuBackend.executeGpuCommands(stream, 2, 2);
    const gpu4x = gpuBackend.executeGpuCommands(stream, 4, 3);

    // Exact decoded draw-state & CPU PSNR parity between WebGPU and WebGL2 across 1x, 2x, 4x
    for (const [gpuM, glM, ref] of [
      [gpu1x, gl1x, ref1x],
      [gpu2x, gl2x, ref2x],
      [gpu4x, gl4x, ref4x],
    ] as const) {
      const parity = verifyWebGpuWebGl2Parity(gpuM, glM, ref.pixels, ref.pixels, 40.0);
      assert.equal(parity.drawStateExactMatch, true, parity.mismatchReasons.join("; "));
      assert.equal(parity.passesPsnrThreshold, true);
      assert.equal(gpuM.passCount, 2);
      assert.equal(gpuM.drawCalls, 2);
      assert.equal(gpuM.trianglesSubmitted, 2);
      assert.equal(gpuM.rttCaptures, 1);
      assert.equal(gpuM.rttBinds, 1);
    }

    // present2D composites PSP GU 3D overlay cleanly onto the 480x272 display
    gpuPresentPipelines = [];
    gpuBackend.present2D(pspSurf, 3);
    assert.deepEqual(gpuPresentPipelines, ["wmul-present-builtin", "wmul-psp-gu-overlay-pl"]);

    // WebGPU async 1-frame-delayed RTT #8 readback
    gpuBackend.executeGpuCommands(rbStream.toOwnedBytes(), 1, 4);
    assert.equal(gpuCopyToBufCalls, 1);
    assert.equal(gpuBackend.getVirtualRttReadback(8), null, "First frame returns immediately without blocking");
    await new Promise((r) => setTimeout(r, 5));
    (resolveStagingMap as (() => void) | null)?.();
    await new Promise((r) => setTimeout(r, 5));
    const rb8 = gpuBackend.getVirtualRttReadback(8);
    assert.ok(rb8 !== null);
    assert.equal(rb8.byteLength, 480 * 272 * 4);
    assert.equal(rb8[0], 211);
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

test("Analog stick radial deadzone & circularity clamping, keyboard analog, Gamepad isolation & neutral PSP SVG touch pad", () => {
  // 1. Radial deadzone & circularity clamping math
  assert.deepEqual(applyAnalogDeadzone(0.08, -0.08, 0.15, true), [0, 0]);
  const [diagClampedX, diagClampedY] = applyAnalogDeadzone(1.0, 1.0, 0.15, true);
  const diagMag = Math.hypot(diagClampedX, diagClampedY);
  assert.ok(diagMag <= 32768 && diagMag >= 32760, `Circular clamp keeps diagonal on unit circle (mag=${diagMag})`);
  assert.deepEqual(applyAnalogDeadzone(1.0, 1.0, 0.15, false), [32767, 32767]);
  assert.equal(analogAxisToPspU8(0), 128);
  assert.equal(analogAxisToPspU8(-32768), 0);
  assert.equal(analogAxisToPspU8(32767), 255);

  // 2. PSP InputManager: Gamepad left stick drives padAxes[0] WITHOUT bleeding into D-Pad
  const pspDesc = createSystemDescriptor("psp");
  const mgr = new InputManager(pspDesc);
  assert.equal(mgr.hasAnalogStick(), true);

  const gpPacked = mgr.samplePacked([
    {
      buttons: Array.from({ length: 17 }, () => ({ pressed: false, value: 0 })),
      axes: [0.9, -0.8],
    },
  ]);
  const gpState = unpackInputFrame(gpPacked);
  assert.ok(gpState.padAxes[0][0] > 20000);
  assert.ok(gpState.padAxes[0][1] < -18000);
  assert.equal(
    gpState.padButtons[0] & (PAD_BIT.UP | PAD_BIT.DOWN | PAD_BIT.LEFT | PAD_BIT.RIGHT),
    0,
    "PSP Gamepad left stick must NOT falsely trigger digital D-Pad bits",
  );

  // 3. Keyboard analog emulation (diagonal normalized onto unit circle) + HOLD button
  mgr.setKeyState("KeyI", true); // up
  mgr.setKeyState("KeyL", true); // right
  mgr.setKeyState("KeyO", true); // HOLD
  const kbState = unpackInputFrame(mgr.samplePacked([]));
  assert.ok(Math.abs(kbState.padAxes[0][0] - 23170) <= 2);
  assert.ok(Math.abs(kbState.padAxes[0][1] + 23170) <= 2);
  assert.ok((kbState.padButtons[0] & PAD_BIT.HOLD) !== 0);
  assert.equal(padButtonBit("HOLD"), PAD_BIT.HOLD);
  mgr.setKeyState("KeyI", false);
  mgr.setKeyState("KeyL", false);
  mgr.setKeyState("KeyO", false);

  // 4. Virtual touch analog thumbstick vector & circularity clamping
  const stickRect = { left: 100, top: 200, width: 100, height: 100 };
  const [sx, sy] = computeVirtualStickVector(250, 350, stickRect); // far bottom-right
  assert.ok(Math.abs(Math.hypot(sx, sy) - 1.0) < 1e-6);
  mgr.setVirtualAnalog(sx, sy);
  const vState = unpackInputFrame(mgr.samplePacked([]));
  assert.ok(vState.padAxes[0][0] > 20000 && vState.padAxes[0][1] > 20000);

  // 5. Neutral PSP SVG virtual touch pad includes thumbstick, N/S/E/W, L/R, Start/Select/Home/Hold & zero vendor marks
  const layout = deriveVirtualPadLayout(pspDesc);
  assert.equal(layout.hasShoulders, true);
  assert.equal(layout.hasAnalogStick, true);
  assert.deepEqual(layout.centerButtons, ["HOME", "SELECT", "START", "HOLD"]);
  const svg = renderVirtualPadSvgMarkup(pspDesc);
  assert.ok(svg.includes('data-el="vpad-stick"'));
  assert.ok(svg.includes('data-el="vpad-stick-knob"'));
  for (const btn of ["UP", "DOWN", "LEFT", "RIGHT", "N", "S", "E", "W", "L", "R", "SELECT", "START", "HOME", "HOLD"]) {
    assert.ok(svg.includes(`data-btn="${btn}"`), `PSP SVG missing button ${btn}`);
  }
  assert.ok(!/sony|playstation|nintendo|dualshock/i.test(svg));
  const ariaLabels = Array.from(svg.matchAll(/aria-label="([^"]+)"/g), (m) => m[1] ?? "").join(" ");
  assert.ok(!/triangle|circle|cross|square/i.test(ariaLabels));
});

test("1.8 GiB UMD ISO/CSO FileReaderSync streaming, encrypted ~PSP notice & ms0:/ OPFS Virtual Memory Stick (2s debounce + BroadcastChannel lock)", async () => {
  // 1. 1.8 GiB UMD ISO selects FileReaderSync and streams high offsets (> 1.5 GiB) with 0s copy
  const umdSize = 1800 * 1024 * 1024; // ~1.76 GiB
  assert.equal(selectMediaBackingStrategy(SMALL_MEDIA_MEMORY_LIMIT_BYTES), "memory");
  assert.equal(selectMediaBackingStrategy(umdSize), "file-reader-sync");

  let slicesRead = 0;
  const virtualIso: BlobSliceLike = {
    size: umdSize,
    slice(start = 0, end = umdSize) {
      slicesRead++;
      const len = Math.max(0, Math.min(umdSize, end) - start);
      const chunk = new Uint8Array(len);
      for (let i = 0; i < len; i++) {
        chunk[i] = ((start + i) * 3 + 5) & 0xff;
      }
      return { _bytes: chunk } as unknown as Blob;
    },
  };
  const fakeReader = {
    readAsArrayBuffer(blob: Blob): ArrayBuffer {
      return (blob as unknown as { _bytes: Uint8Array })._bytes.buffer as ArrayBuffer;
    },
  };

  const fsDev = new FileReaderSyncBlockDevice("homebrew-1.8g.iso", virtualIso, fakeReader, 8);
  const blockBridge = new WorkerBlockStorageBridge();
  const memory = new WebAssembly.Memory({ initial: 16, maximum: 24 });
  const hostMountCalls: Array<{ slotId: number; byteLen: number }> = [];
  const hybrid = new WasmHybridCore(
    "psp",
    memory,
    makeBasePspBridge({
      mount_host_media: (slotId: number, _h: number, byteLen: number) => {
        hostMountCalls.push({ slotId, byteLen });
      },
    }),
  );

  const mounted = mountLargeMediaDevice(hybrid, blockBridge, 0, "homebrew-1.8g.iso", fsDev, false);
  assert.equal(mounted.hostStreamed, true);
  assert.equal(mounted.backing, "file-reader-sync");
  assert.equal(slicesRead, 0, "Zero bytes copied into RAM during 1.8 GiB UMD mount");
  assert.deepEqual(hostMountCalls, [{ slotId: 0, byteLen: umdSize }]);

  const hostBindings: GlobalHostBlockBindings = {};
  const unbindHost = registerGlobalHostBlockCallbacks(() => memory, blockBridge, hostBindings);
  const highOffset = 1500 * 1024 * 1024 + 2048; // 1.5 GiB + 2 KiB
  const readBytes = hostBindings.__wasmulator_host_block_read!(
    0,
    highOffset >>> 0,
    Math.floor(highOffset / 0x100000000) >>> 0,
    1024,
    32,
  );
  assert.equal(readBytes, 32);
  assert.equal(slicesRead, 1);
  const buf = new Uint8Array(memory.buffer, 1024, 32);
  for (let i = 0; i < 32; i++) {
    assert.equal(buf[i], ((highOffset + i) * 3 + 5) & 0xff);
  }
  unbindHost();
  blockBridge.dispose();

  // 2. Clean-room PSP header inspection (CSO, PBP, ELF, encrypted ~PSP neutral notice)
  assert.equal(inspectPspMediaHeader("game.cso", new Uint8Array([0x43, 0x49, 0x53, 0x4f])).format, "cso");
  assert.equal(inspectPspMediaHeader("hb.elf", new Uint8Array([0x7f, 0x45, 0x4c, 0x46])).format, "elf");
  const enc = inspectPspMediaHeader("EBOOT.BIN", new Uint8Array([0x7e, 0x50, 0x53, 0x50]));
  assert.equal(enc.encrypted, true);
  assert.ok(enc.notice?.includes("zero proprietary decryption keys"));

  // 3. ms0:/ path normalization & traversal guard
  assert.equal(
    normalizeMs0Path("ms0:/PSP/SAVEDATA/ULUS00001/DATA.BIN"),
    "PSP/SAVEDATA/ULUS00001/DATA.BIN",
  );
  assert.throws(() => normalizeMs0Path("ms0:/PSP/../../secret.bin"), /Path traversal/);

  // 4. ms0:/ VirtualMemoryStickStore: 2s debounced auto-flush + BroadcastChannel multi-tab Read-Only lock guard
  const bus = createInMemoryBroadcastBus();
  const opfs = new OpfsStore();
  await opfs.init();
  const lockTab1 = new OpfsLockManager(() => bus.createChannel(), "tab-1");
  const lockTab2 = new OpfsLockManager(() => bus.createChannel(), "tab-2");
  const ms0Tab1 = new VirtualMemoryStickStore(opfs, lockTab1, 60);
  const ms0Tab2 = new VirtualMemoryStickStore(opfs, lockTab2, 60);

  const acq1 = await ms0Tab1.acquireLock(20);
  assert.equal(acq1.status, "owned");
  const acq2 = await ms0Tab2.acquireLock(25);
  assert.equal(acq2.status, "read-only-conflict");
  assert.equal(ms0Tab2.isReadOnly(), true);

  // Tab 2 writes are safely blocked in Read-Only mode
  const blocked = ms0Tab2.writeFile("ms0:/PSP/SAVEDATA/TEST/DATA.BIN", new Uint8Array([9, 9]));
  assert.equal(blocked.ok, false);
  assert.equal(blocked.readOnlyBlocked, true);

  // Tab 1 writes coalesce and auto-flush after debounce interval
  const wr = ms0Tab1.writeFile("ms0:/PSP/SAVEDATA/TEST/DATA.BIN", new Uint8Array([1, 2, 3, 4]));
  assert.equal(wr.ok, true);
  assert.equal(ms0Tab1.getFlushStatus().dirty, true);
  await new Promise((r) => setTimeout(r, 90));
  assert.equal(ms0Tab1.getFlushStatus().dirty, false);
  assert.ok(ms0Tab1.getFlushStatus().flushCount >= 1);

  const persisted = await opfs.readMs0File("PSP/SAVEDATA/TEST/DATA.BIN");
  assert.deepEqual(Array.from(persisted ?? []), [1, 2, 3, 4]);
  assert.equal((await ms0Tab1.listFiles("PSP/SAVEDATA")).length, 1);

  // Release Tab 1 lock -> Tab 2 can claim lock cleanly
  ms0Tab1.releaseLock();
  const acq2After = await ms0Tab2.acquireLock(20);
  assert.equal(acq2After.status, "owned");
  assert.equal(ms0Tab2.isReadOnly(), false);

  ms0Tab1.dispose();
  ms0Tab2.dispose();
  lockTab1.dispose();
  lockTab2.dispose();
});

test("Async WebCodecs H.264 prefetch ring buffer: lead-time priming, synchronous pull, last-frame hold & graceful silent fallback", async () => {
  // 1. Default Node environment (no VideoDecoder) gracefully falls back to silent mode
  assert.equal(await isWebCodecsH264Supported("avc1.42E01E", {}), false);
  const fallback = new WebCodecsMpegPrefetcher({ env: {} });
  assert.equal(await fallback.init(), false);
  assert.equal(fallback.submitAccessUnit(new Uint8Array([0, 0, 0, 1, 0x67]), 0, true), false);
  assert.equal(fallback.pullDecodedFrame(), null);
  assert.equal(fallback.getStats().mode, "fallback-silent");
  fallback.dispose();

  // 2. Active WebCodecs VideoDecoder mock: 2-frame lead time, synchronous pull, last-frame hold & VideoFrame.close() hygiene
  let closedFrames = 0;
  let outputCb!: (vf: WebCodecsVideoFrameLike) => void;
  class MockEncodedVideoChunk {
    readonly init: WebCodecsEncodedVideoChunkInit;
    constructor(init: WebCodecsEncodedVideoChunkInit) {
      this.init = init;
    }
  }
  class MockVideoDecoder implements WebCodecsVideoDecoderLike {
    state: "unconfigured" | "configured" | "closed" = "unconfigured";
    decodeQueueSize = 0;
    constructor(init: { output: (vf: WebCodecsVideoFrameLike) => void }) {
      outputCb = init.output;
    }
    static async isConfigSupported() {
      return { supported: true };
    }
    configure() {
      this.state = "configured";
    }
    decode(chunk: unknown) {
      const c = chunk as MockEncodedVideoChunk;
      const val = (c.init.timestamp / 1000) & 0xff;
      outputCb({
        codedWidth: 4,
        codedHeight: 2,
        displayWidth: 4,
        displayHeight: 2,
        timestamp: c.init.timestamp,
        async copyTo(dst: ArrayBufferView | ArrayBufferLike) {
          const u8 = dst instanceof Uint8Array ? dst : new Uint8Array(dst as ArrayBuffer);
          u8.fill(val);
        },
        close() {
          closedFrames++;
        },
      });
    }
    async flush() {}
    reset() {
      this.state = "unconfigured";
    }
    close() {
      this.state = "closed";
    }
  }

  const prefetcher = new WebCodecsMpegPrefetcher({
    codedWidth: 4,
    codedHeight: 2,
    ringCapacity: 4,
    targetLeadFrames: 2,
    env: {
      VideoDecoder: MockVideoDecoder as unknown as WebCodecsVideoDecoderCtor,
      EncodedVideoChunk: MockEncodedVideoChunk as unknown as WebCodecsEncodedVideoChunkCtor,
    },
  });
  assert.equal(await prefetcher.init(), true);

  // Frame 1 submitted -> only 1 queued (< 2 lead time) -> synchronous pull returns null without blocking
  assert.equal(prefetcher.submitAccessUnit(new Uint8Array([1, 2, 3]), 10000, true), true);
  await new Promise((r) => setTimeout(r, 5));
  assert.equal(prefetcher.pullDecodedFrame(), null, "Waits for 2-frame lead time before first release");

  // Frame 2 submitted -> 2 queued -> primed! Pulls frame 1, then frame 2, then holds frame 2 on underrun
  assert.equal(prefetcher.submitAccessUnit(new Uint8Array([4, 5, 6]), 20000, false), true);
  await new Promise((r) => setTimeout(r, 5));

  const f1 = prefetcher.pullDecodedFrame();
  assert.ok(f1 !== null);
  assert.equal(f1.timestampUs, 10000);
  assert.equal(f1.rgba[0], 10);

  const f2 = prefetcher.pullDecodedFrame();
  assert.ok(f2 !== null);
  assert.equal(f2.timestampUs, 20000);
  assert.equal(f2.rgba[0], 20);

  const held = prefetcher.pullDecodedFrame();
  assert.ok(held !== null);
  assert.equal(held.timestampUs, 20000, "Holds last frame cleanly on momentary decode underrun");
  assert.equal(closedFrames, 2, "Every decoded VideoFrame must be closed promptly");
  assert.equal(prefetcher.getStats().heldFrames, 1);
  assert.equal(prefetcher.getStats().mode, "webcodecs");
  prefetcher.dispose();
});

test("sceUtility modal state flow (SaveData, MsgDialog, OSK), psp-control.ts Worker RPC & WasmHybridCore PSP bindings", () => {
  const received: PspUtilityDialogResponse[] = [];
  const modal = new PspUtilityModalController((res) => received.push(res));

  const saveReq: PspUtilityDialogRequest = {
    kind: "savedata",
    requestId: 1,
    mode: "list-save",
    title: "Save Data",
    gameTitle: "Homebrew RPG",
    saveName: "SLOT0",
    detail: "Save progress to ms0:/PSP/SAVEDATA/",
    existingSlots: ["SLOT0", "SLOT1"],
  };
  const msgReq: PspUtilityDialogRequest = {
    kind: "msgdialog",
    requestId: 2,
    title: "Confirm",
    message: "Overwrite existing file?",
    options: "yes-no",
  };
  const oskReq: PspUtilityDialogRequest = {
    kind: "osk",
    requestId: 3,
    title: "Enter Hero Name",
    prompt: "Max 8 characters",
    initialText: "HERO",
    maxLength: 8,
  };

  modal.open(saveReq);
  modal.open(msgReq);
  modal.open(oskReq);
  assert.equal(modal.getPendingCount(), 3);

  // 1. SaveData slot selection + confirm
  modal.setSelectedSaveSlot("SLOT1");
  modal.confirm();
  assert.deepEqual(received[0], {
    requestId: 1,
    kind: "savedata",
    status: "confirmed",
    selectedSlot: "SLOT1",
  });

  // 2. MsgDialog Yes/No -> No
  assert.equal(modal.getActiveRequest()?.requestId, 2);
  modal.respondNo();
  assert.deepEqual(received[1], {
    requestId: 2,
    kind: "msgdialog",
    status: "no",
  });

  // 3. OSK maxLength clamping + confirm
  assert.equal(modal.getActiveRequest()?.requestId, 3);
  assert.equal(modal.setOskText("WASMULATOR_LONG"), "WASMULAT");
  modal.confirm();
  assert.deepEqual(received[2], {
    requestId: 3,
    kind: "osk",
    status: "confirmed",
    text: "WASMULAT",
  });
  assert.equal(modal.getActiveRequest(), null);

  // Worker psp-control.ts & WasmHybridCore forwarding
  const scaleCalls: number[] = [];
  const utilityResponses: string[] = [];
  const memory = new WebAssembly.Memory({ initial: 16, maximum: 24 });
  const hybrid = new WasmHybridCore(
    "psp",
    memory,
    makeBasePspBridge({
      set_psp_3d_scale: (s: number) => scaleCalls.push(s),
      poll_utility_dialog_json: () => JSON.stringify(msgReq),
      respond_utility_dialog_json: (j: string) => utilityResponses.push(j),
    }),
  );

  const scaleRes = dispatchPspControlMessage(hybrid, { type: "set-psp-3d-scale", scale: 3 });
  assert.deepEqual(scaleRes.response, { type: "psp-3d-scale-updated", scale: 3 });
  assert.deepEqual(scaleCalls, [3]);
  assert.equal(getPspRuntimeConfig(hybrid)?.internal3dScale, 3);

  const polled = pollCorePspUtilityDialog(hybrid);
  assert.deepEqual(polled, msgReq);

  const ack = dispatchPspControlMessage(hybrid, {
    type: "psp-utility-response",
    response: { requestId: 2, kind: "msgdialog", status: "yes" },
  });
  assert.deepEqual(ack.response, { type: "psp-utility-ack", requestId: 2, status: "yes" });
  assert.equal(utilityResponses.length, 1);
  assert.equal(JSON.parse(utilityResponses[0]!).status, "yes");

  // PSP runtime config persistence clamping
  const cfg: PspRuntimeConfig = resolvePspRuntimeConfig({
    internal3dScale: 4,
    lcdColorCorrection: false,
    analogDeadzone: 0.2,
    analogCircularityClamp: false,
  });
  assert.deepEqual(cfg, {
    internal3dScale: 4,
    lcdColorCorrection: false,
    analogDeadzone: 0.2,
    analogCircularityClamp: false,
  });
  assert.deepEqual(resolvePspRuntimeConfig(null), DEFAULT_PSP_RUNTIME_CONFIG);
  assert.equal(PSP_CONFIG_STORAGE_KEY, "psp-config");
});

test("MockCore PSP end-to-end (480x272, SHADER_PSP_GU WGP1 scene, analog stick, CWCheat, SaveState) & package.json invariants", () => {
  const mock = new MockCore("psp");
  mock.setPsp3dScale(2);
  assert.equal(mock.getPsp3dScale(), 2);

  // Sync CWCheat 16-bit write at WRAM offset 0x10 and drive analog stick right
  const cw = parseCheatCode("_L 0x10000010 0x0000BEEF", "Test CWCheat");
  mock.syncCheats([cw]);

  const input = createEmptyInputFrame();
  input.padAxes[0][0] = 32767;
  const packed = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(input, packed);

  const xBefore = mock.readRam(0, 1)[0]!;
  mock.runFrame(packed);
  const xAfter = mock.readRam(0, 1)[0]!;
  assert.ok(xAfter !== xBefore, "Analog stick X input moves PSP mock cursor");
  assert.deepEqual(Array.from(mock.readRam(0x10, 2)), [0xef, 0xbe], "CWCheat 16-bit LE write applied");

  // Video surface is 480x272 RGBA8888 and emits valid SHADER_PSP_GU WGP1 command buffer with RTT + main pass
  const surf = mock.getVideoSurface(0);
  assert.equal(surf.width, 480);
  assert.equal(surf.height, 272);
  const cmdBytes = mock.getGpuCommandBuffer();
  assert.ok(cmdBytes !== null && cmdBytes.byteLength > 12);
  assert.equal(detectGpuStreamPipeline(cmdBytes), ShaderPipelineId.PspGu);

  const cpuRef = executePspGuCpuReference(cmdBytes, 1);
  assert.equal(cpuRef.metrics.passCount, 2);
  assert.equal(cpuRef.metrics.rttCaptures, 1);
  assert.equal(cpuRef.metrics.rttBinds, 1);
  assert.ok(cpuRef.rttPool[0] !== null);

  // SaveState round-trip
  const stateBytes = mock.saveState();
  mock.runFrame(packed);
  mock.runFrame(packed);
  mock.loadState(stateBytes);
  assert.equal(mock.readRam(0, 1)[0], xAfter);

  // package.json preserves ZERO runtime dependencies and defines build:wasm:psp
  const pkg = JSON.parse(readFileSync(resolve(process.cwd(), "package.json"), "utf8")) as {
    dependencies?: Record<string, string>;
    scripts?: Record<string, string>;
  };
  assert.deepEqual(pkg.dependencies, {});
  const pspScript = pkg.scripts?.["build:wasm:psp"] ?? "";
  assert.ok(pspScript.includes("-p wasmulator-psp"));
  assert.ok(pspScript.includes("target-feature=+simd128"));
  assert.ok(pspScript.includes("--target wasm32-unknown-unknown"));
  assert.ok(pspScript.includes("--out-name wasmulator-psp"));
  assert.ok(pspScript.includes("wasmulator-psp.wasm"));
});

test("Phase 5 QA Regression: opaque color.a=0 meshes (ALPHA_BLEND=0), DEPTH_TEST=0 HUD over 3D, alpha=0 clear preservation & blend fix", () => {
  const centerIdx =
    (Math.floor(PSP_GU_BASE_HEIGHT / 2) * PSP_GU_BASE_WIDTH + Math.floor(PSP_GU_BASE_WIDTH / 2)) * 4;

  // 1. Opaque 3D mesh with vertex.color.a = 0.0 and ALPHA_BLEND = 0 (graphicsdemo Scenes 02/04/05/06/07/08/10)
  //    followed by a 2D HUD quad with DEPTH_TEST = 0 at ndcZ = 1.0 over the closer 3D mesh (ndcZ = -0.2),
  //    plus a clear background with alpha = 0x00 (Scenes 09/10/12/13).
  const b = new GpuCommandStreamBuilder(4096);
  // Clear with RGB=(0x10, 0x20, 0x40), A=0x00 (EDRAM stencil=0)
  b.pushBeginPass(0, 7, 0x00402010, 1.0);
  b.pushBindPipeline(ShaderPipelineId.PspGu, 0);
  b.pushSetViewport(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT, 0, 1);
  b.pushSetScissor(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT);

  // Batch 1: Opaque 3D quad covering left half, color=(200, 50, 25, a=0.0), z=-0.2 (depth=0.4), ALPHA_BLEND=0, DEPTH_TEST=1
  const slotOpaque = createDefaultPspGuSlot0(1);
  slotOpaque.guFlags = PSP_GU_FLAG_BIT.DEPTH_TEST; // ALPHA_BLEND OFF!
  b.pushSetUniforms(0, packPspGuUniformSlot0(slotOpaque));

  const vMesh = makeFullscreenPspQuadVertices({
    color: [200 / 255, 50 / 255, 25 / 255, 0.0], // alpha = 0.0!
    attrFlags: packPspGuVertexAttr({ textured: false }),
    z: -0.2,
  });
  // Shrink vMesh X to [-0.8, 0.8], Y to [-0.8, 0.8] so outer border shows alpha=0 clear color
  const vfMesh = new Float32Array(vMesh.buffer);
  for (let i = 0; i < 6; i++) {
    vfMesh[i * 16] = vfMesh[i * 16]! * 0.8;
    vfMesh[i * 16 + 1] = vfMesh[i * 16 + 1]! * 0.8;
  }

  // Batch 2: 2D Through HUD quad at center [-0.25, 0.25] x [-0.25, 0.25] with ndcZ=1.0 (far!) & DEPTH_TEST=0
  const vHud = makeFullscreenPspQuadVertices({
    color: [20 / 255, 220 / 255, 40 / 255, 1.0],
    attrFlags: packPspGuVertexAttr({ textured: false, throughMode: true }),
    z: 1.0, // ndcZ = 1.0 -> depth = 1.0 (farther than mesh depth 0.4!)
  });
  const vfHud = new Float32Array(vHud.buffer);
  for (let i = 0; i < 6; i++) {
    vfHud[i * 16] = vfHud[i * 16]! * 0.25;
    vfHud[i * 16 + 1] = vfHud[i * 16 + 1]! * 0.25;
  }

  // Batch 3: Behind-mesh 3D quad at center with z=0.2 (depth=0.6 > mesh depth 0.4) & DEPTH_TEST=1;
  // proves Batch 2 (DEPTH_TEST=0) did NOT overwrite depth buffer with 1.0!
  const vBehind = makeFullscreenPspQuadVertices({
    color: [0.0, 0.0, 1.0, 1.0],
    attrFlags: packPspGuVertexAttr({ textured: false }),
    z: 0.2,
  });
  const vfBehind = new Float32Array(vBehind.buffer);
  for (let i = 0; i < 6; i++) {
    vfBehind[i * 16] = vfBehind[i * 16]! * 0.25;
    vfBehind[i * 16 + 1] = vfBehind[i * 16 + 1]! * 0.25;
  }

  const combined = new Uint8Array(vMesh.byteLength + vHud.byteLength + vBehind.byteLength);
  combined.set(vMesh, 0);
  combined.set(vHud, vMesh.byteLength);
  combined.set(vBehind, vMesh.byteLength + vHud.byteLength);
  b.pushUploadVertices(PSP_GU_VERTEX_STRIDE_BYTES, 18, combined);

  // Draw Batch 1 (opaque color.a=0 mesh)
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);

  // Draw Batch 2 (DEPTH_TEST=0 HUD at ndcZ=1.0 over mesh)
  const slotHud = createDefaultPspGuSlot0(1);
  slotHud.guFlags = PSP_GU_FLAG_BIT.ALPHA_BLEND; // DEPTH_TEST OFF!
  b.pushSetUniforms(0, packPspGuUniformSlot0(slotHud));
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 6, 6);

  // Draw Batch 3 (DEPTH_TEST=1 farther quad must still be rejected by mesh's depth=0.4!)
  const slotBehind = createDefaultPspGuSlot0(1);
  slotBehind.guFlags = PSP_GU_FLAG_BIT.DEPTH_TEST;
  b.pushSetUniforms(0, packPspGuUniformSlot0(slotBehind));
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 12, 6);
  b.pushEndPass();

  const ref = executePspGuCpuReference(b.toOwnedBytes(), 1);
  // Corner (2, 2): preserved alpha=0 clear background RGB=(0x10, 0x20, 0x40), A=0
  const cornerIdx = (2 * PSP_GU_BASE_WIDTH + 2) * 4;
  assert.deepEqual(Array.from(ref.pixels.subarray(cornerIdx, cornerIdx + 4)), [0x10, 0x20, 0x40, 0]);
  // Outer mesh pixel (60% right, 50% down -> inside [-0.8, 0.8] but outside [-0.25, 0.25]): opaque RGB=(200, 50, 25) despite vertex a=0!
  const meshIdx = (Math.floor(PSP_GU_BASE_HEIGHT * 0.5) * PSP_GU_BASE_WIDTH + Math.floor(PSP_GU_BASE_WIDTH * 0.7)) * 4;
  assert.deepEqual(Array.from(ref.pixels.subarray(meshIdx, meshIdx + 4)), [200, 50, 25, 0]);
  // Center pixel: DEPTH_TEST=0 HUD green=(20, 220, 40) drew over closer mesh AND Batch 3 blue was depth-rejected!
  assert.deepEqual(Array.from(ref.pixels.subarray(centerIdx, centerIdx + 3)), [20, 220, 40]);

  // 2. PSP Blend Fix (`FIX` factor + `blend_fix_a` / `blend_fix_b`) over alpha=0 clear background
  const bf = new GpuCommandStreamBuilder(2048);
  bf.pushBeginPass(0, 7, 0x00646464, 1.0); // dst RGB = (100, 100, 100), A = 0!
  bf.pushBindPipeline(ShaderPipelineId.PspGu, 0);
  bf.pushSetViewport(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT, 0, 1);
  bf.pushSetScissor(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT);
  const slotFix = createDefaultPspGuSlot0(1);
  slotFix.guFlags = PSP_GU_FLAG_BIT.ALPHA_BLEND;
  const fixPacked =
    PSP_BLEND_FACTOR.FIX | (PSP_BLEND_FACTOR.FIX << 4) | (PSP_BLEND_OP.ADD << 8);
  slotFix.blendFixA = [0.5, 0.5, 0.5, fixPacked];
  slotFix.blendFixB = [0.5, 0.5, 0.5, 0];
  bf.pushSetUniforms(0, packPspGuUniformSlot0(slotFix));
  bf.pushUploadVertices(
    PSP_GU_VERTEX_STRIDE_BYTES,
    6,
    makeFullscreenPspQuadVertices({
      color: [200 / 255, 0, 100 / 255, 0.0],
      attrFlags: packPspGuVertexAttr({ textured: false }),
    }),
  );
  bf.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
  bf.pushEndPass();
  const refFix = executePspGuCpuReference(bf.toOwnedBytes(), 1);
  // 0.5 * (200, 0, 100) + 0.5 * (100, 100, 100) = (150, 50, 100), preserving dst A = 0!
  assert.ok(Math.abs(refFix.pixels[centerIdx]! - 150) <= 1);
  assert.ok(Math.abs(refFix.pixels[centerIdx + 1]! - 50) <= 1);
  assert.ok(Math.abs(refFix.pixels[centerIdx + 2]! - 100) <= 1);
  assert.equal(refFix.pixels[centerIdx + 3], 0);
});

test("Phase 5 QA Regression: WebGPU 4-variant pipeline cache, dynamic 256B Uniform Slot 0 ring, depth24plus-stencil8, opaque composite & 128x128 RTT", async () => {
  // Build a multi-batch PSP stream exercising:
  // - Pass 1 (RTT #1): 128x128 viewport + CaptureVirtualRtt(width=128, height=128)
  // - Pass 2 (Primary): 3 distinct SetUniforms(slot=0) batches with different (alphaBlend, depthTest) states + BindVirtualRtt(1)
  const b = new GpuCommandStreamBuilder(4096);
  b.pushBeginPass(1, 7, 0x00102030, 1.0);
  b.pushBindPipeline(ShaderPipelineId.PspGu, 0);
  b.pushSetViewport(0, 0, 128, 128, 0, 1);
  b.pushSetScissor(0, 0, 128, 128);
  const sRtt = createDefaultPspGuSlot0(1);
  sRtt.guFlags = PSP_GU_FLAG_BIT.DEPTH_TEST; // b0-d1
  b.pushSetUniforms(0, packPspGuUniformSlot0(sRtt));
  b.pushUploadVertices(
    PSP_GU_VERTEX_STRIDE_BYTES,
    6,
    makeFullscreenPspQuadVertices({
      color: [1, 0, 0, 0],
      attrFlags: packPspGuVertexAttr({ textured: false }),
    }),
  );
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
  b.pushEndPass();
  b.pushCaptureVirtualRtt(1, 0, 0, 128, 128);

  b.pushBeginPass(0, 7, 0x00000000, 1.0);
  b.pushBindPipeline(ShaderPipelineId.PspGu, 0);
  b.pushSetViewport(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT, 0, 1);
  b.pushSetScissor(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT);
  b.pushBindVirtualRtt(0, 1);

  // Batch 1: opaque + depth test (b0-d1)
  const s1 = createDefaultPspGuSlot0(1);
  s1.guFlags = PSP_GU_FLAG_BIT.TEX | PSP_GU_FLAG_BIT.DEPTH_TEST;
  b.pushSetUniforms(0, packPspGuUniformSlot0(s1));
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);

  // Batch 2: alpha blend + no depth test HUD (b1-d0)
  const s2 = createDefaultPspGuSlot0(1);
  s2.guFlags = PSP_GU_FLAG_BIT.ALPHA_BLEND;
  b.pushSetUniforms(0, packPspGuUniformSlot0(s2));
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);

  // Batch 3: opaque + no depth test (b0-d0)
  const s3 = createDefaultPspGuSlot0(1);
  s3.guFlags = 0;
  b.pushSetUniforms(0, packPspGuUniformSlot0(s3));
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);

  // Batch 4: custom FIX blend + stencil test
  const s4 = createDefaultPspGuSlot0(1);
  s4.guFlags = PSP_GU_FLAG_BIT.ALPHA_BLEND | PSP_GU_FLAG_BIT.DEPTH_TEST | PSP_GU_FLAG_BIT.STENCIL_TEST;
  s4.blendFixA = [
    0.4,
    0.5,
    0.6,
    PSP_BLEND_FACTOR.FIX | (PSP_BLEND_FACTOR.FIX << 4) | (PSP_BLEND_OP.ADD << 8),
  ];
  s4.blendFixB = [0.6, 0.5, 0.4, 0x05 | (0xff << 8) | (PSP_ALPHA_FUNC.EQUAL << 16)];
  b.pushSetUniforms(0, packPspGuUniformSlot0(s4));
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
  b.pushEndPass();
  const stream = b.toOwnedBytes();

  // Spy WebGPU device recording pipeline descriptors, uniform buffer writes, dynamic offsets & RTT copies
  const createdPipelines = new Map<string, GPURenderPipelineDescriptor>();
  const createdTextures: Array<{ label: string; size: unknown; format: string }> = [];
  const bglEntries: Array<{ label: string; entries: unknown[] }> = [];
  const slot0Writes: Array<{ offset: number; size: number; guFlags: number }> = [];
  const drawRecords: Array<{
    pipeline: string;
    dynamicOffsets: number[];
    blendConstant: unknown;
    stencilRef: number | null;
  }> = [];
  const rttCopies: Array<{ src: string; dst: string; size: unknown }> = [];
  const passDepthAttachments: Array<{ stencilLoadOp?: string; stencilClearValue?: number }> = [];

  const fakeDevice = {
    limits: { minUniformBufferOffsetAlignment: 256 },
    queue: {
      writeBuffer: (
        buf: { label?: string },
        bufferOffset: number,
        data: BufferSource,
        _dOff?: number,
        size?: number,
      ) => {
        const bytes = size ?? data.byteLength;
        assert.equal(bytes & 3, 0);
        if (buf.label?.startsWith("wmul-psp-gu-slot0")) {
          const u8 =
            data instanceof Uint8Array
              ? data
              : new Uint8Array(data as ArrayBuffer);
          const guFlags = new DataView(u8.buffer, u8.byteOffset, 4).getUint32(0, true);
          slot0Writes.push({ offset: bufferOffset, size: bytes, guFlags });
        }
      },
      writeTexture: () => {},
      submit: () => {},
    },
    lost: new Promise(() => {}),
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createBuffer: (desc?: { label?: string; size?: number }) => ({
      label: desc?.label ?? "buf",
      size: desc?.size ?? 0,
      destroy: () => {},
    }),
    createTexture: (desc?: { label?: string; size?: unknown; format?: string }) => {
      createdTextures.push({
        label: desc?.label ?? "tex",
        size: desc?.size,
        format: desc?.format ?? "",
      });
      return {
        label: desc?.label ?? "tex",
        createView: () => ({ label: desc?.label ?? "view" }),
        destroy: () => {},
      };
    },
    createSampler: () => ({}),
    createBindGroupLayout: (desc?: { label?: string; entries?: unknown[] }) => {
      bglEntries.push({ label: desc?.label ?? "", entries: desc?.entries ?? [] });
      return {};
    },
    createPipelineLayout: () => ({}),
    createBindGroup: (desc?: { label?: string }) => ({ label: desc?.label ?? "bg" }),
    createRenderPipeline: (desc: GPURenderPipelineDescriptor) => {
      const label = desc.label ?? "pl";
      createdPipelines.set(label, desc);
      return { label, getBindGroupLayout: () => ({}) };
    },
    createCommandEncoder: (encDesc?: { label?: string }) => ({
      beginRenderPass: (rpDesc?: {
        depthStencilAttachment?: { stencilLoadOp?: string; stencilClearValue?: number };
      }) => {
        if (encDesc?.label === "wmul-psp-gu" && rpDesc?.depthStencilAttachment) {
          passDepthAttachments.push({
            stencilLoadOp: rpDesc.depthStencilAttachment.stencilLoadOp,
            stencilClearValue: rpDesc.depthStencilAttachment.stencilClearValue,
          });
        }
        let curPl = "";
        let curDyn: number[] = [];
        let curBlendConst: unknown = null;
        let curStencilRef: number | null = null;
        return {
          setPipeline: (pl: { label?: string }) => {
            curPl = pl.label ?? "";
          },
          setBindGroup: (_idx: number, _bg: unknown, dyn?: Iterable<number>) => {
            curDyn = dyn ? Array.from(dyn) : [];
          },
          setBlendConstant: (c: unknown) => {
            curBlendConst = c;
          },
          setStencilReference: (r: number) => {
            curStencilRef = r;
          },
          setVertexBuffer: () => {},
          setIndexBuffer: () => {},
          setViewport: () => {},
          setScissorRect: () => {},
          draw: () => {
            if (encDesc?.label === "wmul-psp-gu") {
              drawRecords.push({
                pipeline: curPl,
                dynamicOffsets: [...curDyn],
                blendConstant: curBlendConst,
                stencilRef: curStencilRef,
              });
            }
          },
          drawIndexed: () => {},
          end: () => {},
        };
      },
      copyTextureToTexture: (
        src: { texture: { label?: string } },
        dst: { texture: { label?: string } },
        size: unknown,
      ) => {
        rttCopies.push({
          src: src.texture.label ?? "",
          dst: dst.texture.label ?? "",
          size,
        });
      },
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
  g.GPUBufferUsage = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64 };
  g.GPUTextureUsage = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 };
  g.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2 };

  try {
    const gpuBackend = await WebGpuBackend.create({
      width: 960,
      height: 544,
      getContext: (kind: string) =>
        kind === "webgpu"
          ? { configure: () => {}, getCurrentTexture: () => ({ createView: () => ({}) }) }
          : null,
    } as unknown as HTMLCanvasElement);
    assert.ok(gpuBackend !== null);

    // Clear initial constructor write so we inspect only executeGpuCommands writes cleanly
    gpuBackend.executeGpuCommands(stream, 1, 1);

    // 1. Dynamic Uniform Slot 0 BGL entry has `hasDynamicOffset: true`
    const pspBgl = bglEntries.find((e) => e.label === "wmul-psp-gu-bgl");
    assert.ok(pspBgl !== undefined);
    const binding0 = pspBgl.entries[0] as { buffer?: { hasDynamicOffset?: boolean } };
    assert.equal(binding0.buffer?.hasDynamicOffset, true);

    // 2. Depth attachment uses depth24plus-stencil8 + stencil loadOp "clear"
    const depthTex = createdTextures.find((t) => t.label.startsWith("wmul-psp-gu-depth-stencil"));
    assert.ok(depthTex !== undefined);
    assert.equal(depthTex.format, "depth24plus-stencil8");
    assert.equal(passDepthAttachments[0]?.stencilLoadOp, "clear");

    // 3. Opaque PSP_GU_COMPOSITE overlay pipeline has NO alpha blending
    const overlayDesc = createdPipelines.get("wmul-psp-gu-overlay-pl");
    assert.ok(overlayDesc !== undefined);
    assert.equal(overlayDesc.fragment.targets[0]?.blend, undefined);

    // 4. All 4 base pipeline variants exist with exact blend & depth-stencil settings
    const b0d0 = createdPipelines.get("wmul-psp-gu-trilist-b0-d0")!;
    const b1d0 = createdPipelines.get("wmul-psp-gu-trilist-b1-d0")!;
    const b0d1 = createdPipelines.get("wmul-psp-gu-trilist-b0-d1")!;
    const b1d1 = createdPipelines.get("wmul-psp-gu-trilist-b1-d1")!;
    assert.equal(b0d0.fragment.targets[0]?.blend, undefined);
    assert.equal(b0d0.depthStencil?.depthCompare, "always");
    assert.equal(b0d0.depthStencil?.depthWriteEnabled, false);
    assert.equal(b0d0.depthStencil?.format, "depth24plus-stencil8");
    assert.ok(b1d0.fragment.targets[0]?.blend !== undefined);
    assert.equal(b1d0.depthStencil?.depthCompare, "always");
    assert.equal(b1d0.depthStencil?.depthWriteEnabled, false);
    assert.equal(b0d1.fragment.targets[0]?.blend, undefined);
    assert.equal(b0d1.depthStencil?.depthCompare, "less-equal");
    assert.equal(b0d1.depthStencil?.depthWriteEnabled, true);
    assert.ok(b1d1.fragment.targets[0]?.blend !== undefined);
    assert.equal(b1d1.depthStencil?.depthCompare, "less-equal");
    assert.equal(b1d1.depthStencil?.depthWriteEnabled, true);

    // 5. All 5 SetUniforms(slot=0) wrote to DISTINCT 256-byte aligned offsets (0, 256, 512, 768, 1024)
    //    (plus 1 initial write at 0 in ensurePsp3dResources -> slice last 5)
    const frameWrites = slot0Writes.slice(-5);
    assert.deepEqual(
      frameWrites.map((w) => w.offset),
      [0, 256, 512, 768, 1024],
    );
    assert.deepEqual(
      drawRecords.map((d) => d.dynamicOffsets),
      [[0], [256], [512], [768], [1024]],
    );
    assert.equal(drawRecords[0]?.pipeline, "wmul-psp-gu-trilist-b0-d1");
    assert.equal(drawRecords[1]?.pipeline, "wmul-psp-gu-trilist-b0-d1");
    assert.equal(drawRecords[2]?.pipeline, "wmul-psp-gu-trilist-b1-d0");
    assert.equal(drawRecords[3]?.pipeline, "wmul-psp-gu-trilist-b0-d0");
    assert.deepEqual(drawRecords[4]?.blendConstant, {
      r: Math.fround(0.4),
      g: 0.5,
      b: Math.fround(0.6),
      a: 1.0,
    });
    assert.equal(drawRecords[4]?.stencilRef, 5);

    // 6. CaptureVirtualRtt copied exact [128, 128] region into dedicated 128x128 sample texture
    assert.equal(rttCopies.length, 1);
    assert.deepEqual(rttCopies[0]?.size, [128, 128]);
    assert.ok(rttCopies[0]?.dst.includes("128x128"));

    // 7. Dynamic Uniform Slot 0 ring buffer grows seamlessly past 256 batches in a single frame
    const big = new GpuCommandStreamBuilder(65536);
    big.pushBeginPass(0, 3, 0xff000000, 1.0);
    big.pushBindPipeline(ShaderPipelineId.PspGu, 0);
    big.pushUploadVertices(
      PSP_GU_VERTEX_STRIDE_BYTES,
      6,
      makeFullscreenPspQuadVertices({
        color: [1, 1, 1, 1],
        attrFlags: packPspGuVertexAttr({ textured: false }),
      }),
    );
    const sGrow = createDefaultPspGuSlot0(1);
    const packedGrow = packPspGuUniformSlot0(sGrow);
    for (let i = 0; i < 270; i++) {
      big.pushSetUniforms(0, packedGrow);
      big.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    }
    big.pushEndPass();
    drawRecords.length = 0;
    slot0Writes.length = 0;
    gpuBackend.executeGpuCommands(big.toOwnedBytes(), 1, 2);
    assert.equal(slot0Writes.length, 270);
    assert.equal(slot0Writes[269]?.offset, 269 * 256);
    assert.deepEqual(drawRecords[269]?.dynamicOffsets, [269 * 256]);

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

test("Phase 5 QA Regression: WebGL2 dynamic BLEND/DEPTH_TEST/depthMask, DEPTH24_STENCIL8, opaque composite & 128x128 Y-flipped RTT blit", () => {
  const b = new GpuCommandStreamBuilder(4096);
  b.pushBeginPass(1, 7, 0x05102030, 1.0);
  b.pushBindPipeline(ShaderPipelineId.PspGu, 0);
  b.pushSetViewport(0, 0, 128, 128, 0, 1);
  b.pushSetScissor(0, 0, 128, 128);
  const sOpaque = createDefaultPspGuSlot0(1);
  sOpaque.guFlags = PSP_GU_FLAG_BIT.DEPTH_TEST; // ALPHA_BLEND OFF, DEPTH_TEST ON
  b.pushSetUniforms(0, packPspGuUniformSlot0(sOpaque));
  b.pushUploadVertices(
    PSP_GU_VERTEX_STRIDE_BYTES,
    6,
    makeFullscreenPspQuadVertices({
      color: [1, 0, 0, 0],
      attrFlags: packPspGuVertexAttr({ textured: false }),
    }),
  );
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
  b.pushEndPass();
  b.pushCaptureVirtualRtt(1, 0, 0, 128, 128);

  b.pushBeginPass(0, 7, 0x00112233, 1.0);
  b.pushBindPipeline(ShaderPipelineId.PspGu, 0);
  b.pushSetViewport(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT, 0, 1);
  b.pushSetScissor(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT);
  b.pushBindVirtualRtt(0, 1);
  b.pushSetUniforms(0, packPspGuUniformSlot0(sOpaque));
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);

  const sHud = createDefaultPspGuSlot0(1);
  sHud.guFlags = PSP_GU_FLAG_BIT.ALPHA_BLEND; // ALPHA_BLEND ON, DEPTH_TEST OFF
  b.pushSetUniforms(0, packPspGuUniformSlot0(sHud));
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
  b.pushEndPass();

  const glState = {
    blend: false,
    depthTest: false,
    depthMask: true,
    stencilTest: false,
  };
  const drawStates: Array<typeof glState> = [];
  const presentBlendStates: boolean[] = [];
  const blits: Array<readonly number[]> = [];
  const rbFormats: number[] = [];
  let activeFbo: object | null = null;
  let clearStencilVal = -1;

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
    FUNC_ADD: 0x8006,
    SRC_ALPHA: 0x0302,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    LEQUAL: 0x0203,
    ALWAYS: 0x0207,
    KEEP: 0x1e00,
    REPLACE: 0x1e01,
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
      activeFbo = fbo;
    },
    bindRenderbuffer: () => {},
    bufferData: () => {},
    bufferSubData: () => {},
    renderbufferStorage: (_t: number, fmt: number) => {
      rbFormats.push(fmt);
    },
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
    depthMask: (flag: boolean) => {
      glState.depthMask = flag;
    },
    stencilMask: () => {},
    clearStencil: (s: number) => {
      clearStencilVal = s;
    },
    stencilFunc: () => {},
    stencilOp: () => {},
    blendEquation: () => {},
    blendColor: () => {},
    blendFunc: () => {},
    blendFuncSeparate: () => {},
    enable: (cap: number) => {
      if (cap === 0x0be2) glState.blend = true;
      if (cap === 0x0b71) glState.depthTest = true;
      if (cap === 0x0b90) glState.stencilTest = true;
    },
    disable: (cap: number) => {
      if (cap === 0x0be2) glState.blend = false;
      if (cap === 0x0b71) glState.depthTest = false;
      if (cap === 0x0b90) glState.stencilTest = false;
    },
    clearColor: () => {},
    clearDepth: () => {},
    clear: () => {},
    useProgram: () => {},
    bindVertexArray: () => {},
    activeTexture: () => {},
    uniform1i: () => {},
    uniform2f: () => {},
    uniform4f: () => {},
    uniform1ui: () => {},
    drawArrays: () => {
      if (activeFbo === null) {
        presentBlendStates.push(glState.blend);
      } else {
        drawStates.push({ ...glState });
      }
    },
    drawElements: () => {},
    blitFramebuffer: (
      sx0: number,
      sy0: number,
      sx1: number,
      sy1: number,
      dx0: number,
      dy0: number,
      dx1: number,
      dy1: number,
    ) => {
      blits.push([sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1]);
    },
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
    deleteTexture: () => {},
    deleteBuffer: () => {},
    deleteFramebuffer: () => {},
    deleteRenderbuffer: () => {},
    deleteVertexArray: () => {},
  };

  const glBackend = WebGl2Backend.create({
    width: 960,
    height: 544,
    getContext: (k: string) => (k === "webgl2" ? fakeGl : null),
  } as unknown as HTMLCanvasElement);
  assert.ok(glBackend !== null);

  glBackend.executeGpuCommands(b.toOwnedBytes(), 2, 1);

  // 1. Renderbuffer uses DEPTH24_STENCIL8 (0x88f0), not DEPTH_COMPONENT24
  assert.ok(rbFormats.includes(0x88f0));
  assert.equal(clearStencilVal, 0);

  // 2. Draw 0 & 1 (ALPHA_BLEND=0, DEPTH_TEST=1): BLEND OFF, DEPTH_TEST ON, depthMask true
  //    Draw 2 (ALPHA_BLEND=1, DEPTH_TEST=0): BLEND ON, DEPTH_TEST OFF, depthMask false
  assert.equal(drawStates.length, 3);
  assert.deepEqual(drawStates[0], {
    blend: false,
    depthTest: true,
    depthMask: true,
    stencilTest: false,
  });
  assert.deepEqual(drawStates[1], {
    blend: false,
    depthTest: true,
    depthMask: true,
    stencilTest: false,
  });
  assert.deepEqual(drawStates[2], {
    blend: true,
    depthTest: false,
    depthMask: false,
    stencilTest: false,
  });

  // 3. 128x128 RTT @ 2x scale = 256x256 cropped from top of 544px FBO with Y-flip (sy0=544, sy1=288 -> dy0=0, dy1=256)
  assert.equal(blits.length, 1);
  assert.deepEqual(blits[0], [0, 544, 256, 288, 0, 0, 256, 256]);

  // 4. present2D keeps BLEND OFF on opaque PSP 3D composite pass
  glBackend.present2D(
    {
      displayId: 0,
      width: 480,
      height: 272,
      strideBytes: 480 * 4,
      format: "rgba8888",
      pixels: new Uint8Array(480 * 272 * 4),
      interlacedField: "progressive",
    },
    1,
  );
  assert.deepEqual(presentBlendStates, [false, false]);
  glBackend.dispose();
});

test("Phase 5 QA Regression: 128x128 Virtual EDRAM RTT crop fills full [0,1]x[0,1] UV space (PSNR >= 40 dB)", () => {
  // Build a textured fullscreen quad referencing a 128x128 checkerboard directly vs rendered into a 128x128 Virtual RTT
  const makeRttSceneStream = (useVirtualRtt: boolean): Uint8Array => {
    const b = new GpuCommandStreamBuilder(4096);
    const slotOpaque = createDefaultPspGuSlot0(1);
    slotOpaque.guFlags = PSP_GU_FLAG_BIT.TEX;
    const slotUntex = createDefaultPspGuSlot0(1);
    slotUntex.guFlags = 0;

    // 4 colored quadrants rendered into [0..128, 0..128]: TL=Red, TR=Green, BL=Blue, BR=Yellow
    const quadColors: ReadonlyArray<readonly [number, number, number, number, number, number, number]> = [
      [-1, 0, 0, 1, 1, 0, 0], // TL (-1..0, 0..1) Red
      [0, 1, 0, 1, 0, 1, 0], // TR (0..1, 0..1) Green
      [-1, 0, -1, 0, 0, 0, 1], // BL (-1..0, -1..0) Blue
      [0, 1, -1, 0, 1, 1, 0], // BR (0..1, -1..0) Yellow
    ];
    const quadVerts = new Uint8Array(24 * PSP_GU_VERTEX_STRIDE_BYTES);
    const qf = new Float32Array(quadVerts.buffer);
    const untexAttr = packPspGuVertexAttr({ textured: false });
    let vi = 0;
    for (const [x0, x1, y0, y1, r, g, bl] of quadColors) {
      const tris: ReadonlyArray<readonly [number, number]> = [
        [x0, y1],
        [x0, y0],
        [x1, y0],
        [x0, y1],
        [x1, y0],
        [x1, y1],
      ];
      for (const [px, py] of tris) {
        const o = vi * 16;
        qf[o] = px;
        qf[o + 1] = py;
        qf[o + 2] = 0;
        qf[o + 3] = 1;
        qf[o + 4] = r;
        qf[o + 5] = g;
        qf[o + 6] = bl;
        qf[o + 7] = 1;
        qf[o + 14] = untexAttr;
        vi++;
      }
    }

    if (useVirtualRtt) {
      // Pass 1: render 4 quadrants into 128x128 viewport of Virtual RTT #1 and capture 128x128
      b.pushBeginPass(1, 3, 0xff000000, 1.0);
      b.pushBindPipeline(ShaderPipelineId.PspGu, 0);
      b.pushSetViewport(0, 0, 128, 128, 0, 1);
      b.pushSetScissor(0, 0, 128, 128);
      b.pushSetUniforms(0, packPspGuUniformSlot0(slotUntex));
      b.pushUploadVertices(PSP_GU_VERTEX_STRIDE_BYTES, 24, quadVerts);
      b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 24);
      b.pushEndPass();
      b.pushCaptureVirtualRtt(1, 0, 0, 128, 128);

      // Pass 2: sample Virtual RTT #1 across fullscreen [0,1]x[0,1] UVs
      b.pushBeginPass(0, 3, 0xff000000, 1.0);
      b.pushBindPipeline(ShaderPipelineId.PspGu, 0);
      b.pushSetViewport(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT, 0, 1);
      b.pushSetScissor(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT);
      b.pushBindVirtualRtt(0, 1);
      b.pushSetUniforms(0, packPspGuUniformSlot0(slotOpaque));
      const fsVerts = new Uint8Array(6 * PSP_GU_VERTEX_STRIDE_BYTES);
      const fsf = new Float32Array(fsVerts.buffer);
      const texAttr = packPspGuVertexAttr({
        textured: true,
        texFunc: PSP_TEX_FUNC.REPLACE,
        clampU: true,
        clampV: true,
        nearestFilter: true,
      });
      const fsPts: ReadonlyArray<readonly [number, number, number, number]> = [
        [-1, 1, 0, 0],
        [-1, -1, 0, 1],
        [1, -1, 1, 1],
        [-1, 1, 0, 0],
        [1, -1, 1, 1],
        [1, 1, 1, 0],
      ];
      for (let i = 0; i < 6; i++) {
        const o = i * 16;
        fsf[o] = fsPts[i]![0];
        fsf[o + 1] = fsPts[i]![1];
        fsf[o + 2] = 0;
        fsf[o + 3] = 1;
        fsf[o + 4] = 1;
        fsf[o + 5] = 1;
        fsf[o + 6] = 1;
        fsf[o + 7] = 1;
        fsf[o + 12] = fsPts[i]![2];
        fsf[o + 13] = fsPts[i]![3];
        fsf[o + 14] = texAttr;
      }
      b.pushUploadVertices(PSP_GU_VERTEX_STRIDE_BYTES, 6, fsVerts);
      b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
      b.pushEndPass();
    } else {
      // Direct ground-truth fullscreen rendering of the exact same 4 quadrants
      b.pushBeginPass(0, 3, 0xff000000, 1.0);
      b.pushBindPipeline(ShaderPipelineId.PspGu, 0);
      b.pushSetViewport(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT, 0, 1);
      b.pushSetScissor(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT);
      b.pushSetUniforms(0, packPspGuUniformSlot0(slotUntex));
      b.pushUploadVertices(PSP_GU_VERTEX_STRIDE_BYTES, 24, quadVerts);
      b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 24);
      b.pushEndPass();
    }
    return b.toOwnedBytes();
  };

  const rttRef = executePspGuCpuReference(makeRttSceneStream(true), 1);
  const directRef = executePspGuCpuReference(makeRttSceneStream(false), 1);

  assert.deepEqual(rttRef.rttDims[0], { width: 128, height: 128 });
  assert.equal(rttRef.rttPool[0]?.byteLength, 128 * 128 * 4);
  const psnr = computePsnrDb(rttRef.pixels, directRef.pixels);
  assert.ok(psnr >= 40.0, `128x128 Virtual RTT full-UV crop PSNR must be >= 40 dB, got ${psnr.toFixed(2)} dB`);
});

test("Phase 5 QA Regression: PSP save slot routing (.sav/.img/.ms0 -> Slot 1), USER_RAM search region, Standard Gamepad S/E alignment & Slot 0 Pin-to-OPFS isolation", () => {
  // 1. detectMediaSlotForFilename("psp", ...) routes Memory Stick save files to Slot 1
  assert.equal(PSP_MEDIA_SLOT.UMD_DISC, 0);
  assert.equal(PSP_MEDIA_SLOT.MEMORY_STICK, 1);
  assert.equal(detectMediaSlotForFilename("psp", "game.sav"), PSP_MEDIA_SLOT.MEMORY_STICK);
  assert.equal(detectMediaSlotForFilename("psp", "ms0_backup.img"), PSP_MEDIA_SLOT.MEMORY_STICK);
  assert.equal(detectMediaSlotForFilename("psp", "card.MS0"), PSP_MEDIA_SLOT.MEMORY_STICK);
  assert.equal(detectMediaSlotForFilename("psp", "graphicsdemo.pbp"), PSP_MEDIA_SLOT.UMD_DISC);
  assert.equal(detectMediaSlotForFilename("psp", "homebrew.iso"), PSP_MEDIA_SLOT.UMD_DISC);

  // 2. WasmHybridCore("psp") prefers USER_RAM (Region 1) over empty Kernel RAM (Region 0)
  const readRegions: number[] = [];
  const writeRegions: number[] = [];
  const memory = new WebAssembly.Memory({ initial: 16, maximum: 24 });
  const pspHybrid = new WasmHybridCore(
    "psp",
    memory,
    makeBasePspBridge({
      debug_memory_regions_json: () =>
        JSON.stringify([
          { id: 0, name: "MAIN_RAM", base_addr: 0x08000000, size: 32 * 1024 * 1024, writable: true },
          { id: 1, name: "USER_RAM", base_addr: 0x08800000, size: 24 * 1024 * 1024, writable: true },
          { id: 2, name: "EDRAM", base_addr: 0x04000000, size: 2 * 1024 * 1024, writable: true },
        ]),
      debug_read_memory: (regionId: number, _off: number, len: number) => {
        readRegions.push(regionId);
        return new Uint8Array(len);
      },
      debug_write_memory: (regionId: number, _off: number, data: Uint8Array) => {
        writeRegions.push(regionId);
        return data.byteLength;
      },
    }),
  );
  assert.equal(pspHybrid.getRamSize(), 4 * 1024 * 1024);
  pspHybrid.readRam(0x4000, 16);
  pspHybrid.writeRam(0x4000, new Uint8Array([0xaa]));
  assert.deepEqual(readRegions, [1]);
  assert.deepEqual(writeRegions, [1]);

  // 3. PSP Standard Gamepad maps buttons[0] (South) -> S (PAD_BIT.B / Cross) and buttons[1] (East) -> E (PAD_BIT.A / Circle)
  const pspMgr = new InputManager(createSystemDescriptor("psp"));
  const mkPad = (pressed: number[]) => ({
    buttons: Array.from({ length: 17 }, (_, i) => ({
      pressed: pressed.includes(i),
      value: pressed.includes(i) ? 1 : 0,
    })),
    axes: [0, 0, 0, 0],
  });
  const southFrame = unpackInputFrame(pspMgr.samplePacked([mkPad([0])]));
  assert.equal(southFrame.padButtons[0], padButtonBit("S"), "PSP buttons[0] (South) maps to neutral S (Cross)");
  assert.equal(southFrame.padButtons[0], PAD_BIT.B);

  const eastFrame = unpackInputFrame(pspMgr.samplePacked([mkPad([1])]));
  assert.equal(eastFrame.padButtons[0], padButtonBit("E"), "PSP buttons[1] (East) maps to neutral E (Circle)");
  assert.equal(eastFrame.padButtons[0], PAD_BIT.A);

  const westNorthFrame = unpackInputFrame(pspMgr.samplePacked([mkPad([2, 3])]));
  assert.equal(westNorthFrame.padButtons[0], padButtonBit("W") | padButtonBit("N"));

  // Verify NES/SNES/NDS/GBA/GB keep standard buttons[0] -> A, buttons[1] -> B unchanged
  for (const slug of ["nes", "snes", "nds", "gba", "gb"] as const) {
    const mgr = new InputManager(createSystemDescriptor(slug));
    const f0 = unpackInputFrame(mgr.samplePacked([mkPad([0])]));
    const f1 = unpackInputFrame(mgr.samplePacked([mkPad([1])]));
    assert.equal(f0.padButtons[0], PAD_BIT.A, `${slug} buttons[0] stays A`);
    assert.equal(f1.padButtons[0], PAD_BIT.B, `${slug} buttons[1] stays B`);
  }

  // 4. Slot 0 media ALWAYS updates primary media session (Pin-to-OPFS & per-game SaveState/Lock isolation)
  //    even when a Rust SystemDescriptor marks Slot 0 `hot_swappable: true` (as in real WasmulatorPsp).
  assert.equal(shouldUpdatePrimaryMediaSession(0, true), true);
  assert.equal(shouldUpdatePrimaryMediaSession(0, false), true);
  assert.equal(shouldUpdatePrimaryMediaSession(2, true), false);
  assert.equal(shouldUpdatePrimaryMediaSession(1, false), true);
  assert.equal(PSP_DEFAULT_BLEND_PACKED, 0x32);
});
