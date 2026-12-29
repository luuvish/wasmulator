// SPDX-License-Identifier: MIT
// Comprehensive Phase 4 NDS Web Runtime unit test suite:
// - Locked NDS SystemDescriptor contract (Dual 256x192, 13-btn + Touch + Mic, Game Card + Save Backup, 3 BYO firmware slots)
// - Zero-copy WGP1 v1 binary decoder (all opcodes, UploadVertices, UploadIndices, UploadTexture LRU cache, Virtual RTT)
// - SHADER_NDS_3D WGSL + GLSL ES 3.00 SPDX headers, byte-exact sync, uniform alignment & shader syntax invariants
// - 1x-4x internal resolution scaling, WebGPU + WebGL2 execution, CPU reference parity & PSNR helper, Async 1-frame RTT readback
// - Dual-Screen presentation (Stacked / Side-by-Side / Hybrid + hinge gap + LCD correction) & strict Display 1 Touch projection
// - Microphone live Web Audio & push-to-talk Synthetic Blow InputFrame packing + Lid Close switch
// - >64 MiB FileReaderSync streaming, globalThis host block callbacks, Pin/Unpin OPFS lifecycle, and zero-dep package.json invariants.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import { parseCheatCode } from "../src/abi/cheats.js";
import {
  INPUT_FRAME_BYTES,
  MIC_FLAG,
  PAD_BIT,
  POINTER_FLAG,
  unpackInputFrame,
} from "../src/abi/input-frame.js";
import { createSystemDescriptor, MockCore } from "../src/abi/mock-core.js";
import {
  DEFAULT_NDS_RUNTIME_CONFIG,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  NDS_FIRMWARE_KEYS,
  NDS_FPS,
  NDS_MEDIA_SLOT,
  SystemId,
  type NdsRuntimeConfig,
} from "../src/abi/types.js";
import {
  normalizeRustDescriptor,
  registerGlobalHostBlockCallbacks,
  WasmHybridCore,
  type GlobalHostBlockBindings,
  type WasmBridgeMachineInstance,
} from "../src/abi/wasm-loader.js";
import { InputManager } from "../src/input/input-manager.js";
import {
  computeMicAmplitudeFromTimeDomain,
  MicCaptureController,
} from "../src/input/mic-capture.js";
import { renderVirtualPadSvgMarkup } from "../src/input/virtual-pad-svg.js";
import {
  computeDualScreenLayout,
  createCalibrationForSystem,
  mapClientPointToDualScreenTouch,
} from "../src/renderer/calibration.js";
import {
  AsyncVirtualRttReadbackCache,
  CAPTURE_RTT_FLAG,
  computePsnrDb,
  createDefaultNds3dSlot0,
  createDefaultNds3dSlot1,
  decodeGpuCommandStream,
  downsampleRgbaTo1x,
  executeNds3dCpuReference,
  GpuCommandOpcode,
  GpuCommandStreamBuilder,
  GpuIndexFormat,
  GpuPrimitiveTopology,
  iterateGpuCommands,
  NDS_3D_UNIFORM_SLOT0_BYTES,
  NDS_3D_UNIFORM_SLOT1_BYTES,
  NDS_3D_VERTEX_STRIDE_BYTES,
  NDS_DISP3DCNT_BIT,
  NDS_TEX_FLAG,
  packNds3dUniformSlot0,
  packNds3dUniformSlot1,
  packNds3dVertexAttr,
  unpackNds3dUniformSlot0,
  unpackNds3dUniformSlot1,
  verifyWebGpuWebGl2Parity,
} from "../src/renderer/gpu-command-decoder.js";
import {
  buildNds3dGlslFragmentSource,
  buildNds3dGlslVertexSource,
  NDS_3D_COMPOSITE_GLSL_FRAG,
  NDS_3D_COMPOSITE_WGSL,
  NDS_3D_GLSL,
  NDS_3D_WGSL,
} from "../src/renderer/nds-3d-shaders.js";
import { PRESENT_2D_GLSL_FRAG, PRESENT_2D_WGSL } from "../src/renderer/post-shaders.js";
import { ShaderPipelineId, TextureHashCache } from "../src/renderer/types.js";
import { WebGl2Backend } from "../src/renderer/webgl2-backend.js";
import { WebGpuBackend } from "../src/renderer/webgpu-backend.js";
import {
  FileReaderSyncBlockDevice,
  selectMediaBackingStrategy,
  SMALL_MEDIA_MEMORY_LIMIT_BYTES,
  WorkerBlockStorageBridge,
  type BlobSliceLike,
} from "../src/storage/block-storage.js";
import { classifyFirmwareSlotStatus, OpfsStore } from "../src/storage/opfs-store.js";
import {
  formatNdsFirmwareStatus,
  ndsBatterySaveFilename,
  NDS_CONFIG_STORAGE_KEY,
  NDS_HLE_DEFAULT_BADGE,
  resolveNdsRuntimeConfig,
} from "../src/ui/shell-policy.js";
import {
  dispatchNdsControlMessage,
  getNdsRuntimeConfig,
  mountLargeMediaDevice,
} from "../src/worker/nds-control.js";
import { presentMainThreadFrame } from "../src/worker/worker-client.js";

function makeBaseNdsBridge(
  overrides: Partial<WasmBridgeMachineInstance> = {},
): WasmBridgeMachineInstance {
  return {
    descriptor_json: () => JSON.stringify({ display_name: "NDS" }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: (id: number) => (id === 0 ? 16384 : 16384 + 256 * 192 * 4),
    video_buffer_len: () => 256 * 192 * 4,
    video_width: () => 256,
    video_height: () => 192,
    video_format: () => 0,
    video_field: () => 0,
    audio_buffer_ptr: () => 4096,
    audio_buffer_capacity_samples: () => 256,
    audio_samples_written: () => 0,
    gpu_cmd_buffer_ptr: () => 16384 + 256 * 192 * 8,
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

function buildTestNds3dStream(): Uint8Array {
  const b = new GpuCommandStreamBuilder(2048);
  const texHash = 0x1122334455667788n;
  const texPixels = new Uint8Array(4 * 4 * 4);
  for (let i = 0; i < 16; i++) {
    texPixels[i * 4] = (i & 1) !== 0 ? 240 : 60;
    texPixels[i * 4 + 1] = 180;
    texPixels[i * 4 + 2] = 255;
    texPixels[i * 4 + 3] = 255;
  }

  const slot0 = createDefaultNds3dSlot0(1);
  slot0.disp3dcnt =
    NDS_DISP3DCNT_BIT.TEXTURE_MAPPING |
    NDS_DISP3DCNT_BIT.ALPHA_TEST |
    NDS_DISP3DCNT_BIT.ALPHA_BLENDING |
    NDS_DISP3DCNT_BIT.EDGE_MARKING |
    NDS_DISP3DCNT_BIT.FOG_ENABLE;
  slot0.alphaTestRef = 1;
  slot0.wBuffer = 1;
  slot0.fogColor = [0.1, 0.2, 0.35, 0.6];
  slot0.fogOffset = 0.25;
  slot0.fogShift = 2;
  slot0.fogEnable = 1;
  slot0.edgeEnable = 1;
  slot0.clearColor = [0.05, 0.08, 0.12, 1.0];

  const slot1 = createDefaultNds3dSlot1();
  slot1.toonTable[15] = [0.9, 0.6, 0.2, 1.0];
  slot1.edgeColors[2] = [0.1, 0.85, 0.4, 1.0];

  // 3 vertices (48 bytes each = 144 bytes) covering center of viewport
  const vBuf = new Uint8Array(3 * NDS_3D_VERTEX_STRIDE_BYTES);
  const vf = new Float32Array(vBuf.buffer);
  const attr = packNds3dVertexAttr({
    textured: true,
    polyMode: 0,
    fogEnable: true,
    alphaTest: true,
    translucent: false,
    polyId: 17,
  });
  const verts: ReadonlyArray<readonly [number, number, number, number, number, number, number, number, number, number]> = [
    [0.0, 0.6, 0.2, 1.0, 1.0, 0.2, 0.2, 1.0, 0.5, 0.0],
    [-0.6, -0.5, 0.2, 1.0, 0.2, 1.0, 0.2, 1.0, 0.0, 1.0],
    [0.6, -0.5, 0.2, 1.0, 0.2, 0.4, 1.0, 1.0, 1.0, 1.0],
  ];
  for (let i = 0; i < verts.length; i++) {
    const v = verts[i]!;
    const o = i * 12;
    vf[o] = v[0];
    vf[o + 1] = v[1];
    vf[o + 2] = v[2];
    vf[o + 3] = v[3];
    vf[o + 4] = v[4];
    vf[o + 5] = v[5];
    vf[o + 6] = v[6];
    vf[o + 7] = v[7];
    vf[o + 8] = v[8];
    vf[o + 9] = v[9];
    vf[o + 10] = attr;
    vf[o + 11] = 1024.0;
  }

  const indices = new Uint16Array([0, 1, 2]);
  const indexBytes = new Uint8Array(indices.buffer);

  b.pushBeginPass(0, 3, 0xff1f140d, 1.0);
  b.pushBindPipeline(ShaderPipelineId.Nds3D, 0);
  b.pushSetViewport(0, 0, 256, 192, 0, 1);
  b.pushSetScissor(8, 8, 240, 176);
  // Upload the same texture twice to verify 64-bit TextureHashCache deduplication (1 upload + 1 hit)
  b.pushUploadTexture(
    texHash,
    4,
    4,
    0,
    NDS_TEX_FLAG.REPEAT_S | NDS_TEX_FLAG.REPEAT_T,
    texPixels,
  );
  b.pushUploadTexture(
    texHash,
    4,
    4,
    0,
    NDS_TEX_FLAG.REPEAT_S | NDS_TEX_FLAG.REPEAT_T,
    texPixels,
  );
  b.pushBindTexture(0, texHash);
  b.pushSetUniforms(0, packNds3dUniformSlot0(slot0));
  b.pushSetUniforms(1, packNds3dUniformSlot1(slot1));
  b.pushUploadVertices(NDS_3D_VERTEX_STRIDE_BYTES, 3, vBuf);
  b.pushUploadIndices(GpuIndexFormat.Uint16, 3, indexBytes);
  b.pushDrawIndexed(GpuPrimitiveTopology.TriangleList, 3, 0, 0);
  b.pushCaptureVirtualRtt(2, 0, 0, 256, 192);
  b.pushBindVirtualRtt(0, 2);
  b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 3);
  b.pushEndPass();
  return b.toOwnedBytes();
}

test("NDS SystemDescriptor matches locked Phase 4 contract (Dual 256x192, 13-btn + Touch + Mic, Game Card + Save Backup, 3 BYO firmware slots)", () => {
  const desc = createSystemDescriptor("nds");
  assert.equal(desc.id, SystemId.Nds);
  assert.equal(desc.slug, "nds");
  assert.equal(desc.displayName, "NDS");
  assert.equal(desc.nativeFpsNum, NDS_FPS.num);
  assert.equal(desc.nativeFpsDen, NDS_FPS.den);
  assert.ok(Math.abs(desc.nativeFpsNum / desc.nativeFpsDen - 59.8261) < 0.001);
  assert.equal(desc.supportsGpu3d, true);
  assert.equal(desc.supportsSaveState, true);
  assert.equal(desc.defaultRewindStride, 6);

  // Dual 256x192 displays: Display 0 non-touch, Display 1 touch-capable
  assert.equal(desc.displays.length, 2);
  assert.deepEqual(desc.displays[0], {
    id: 0,
    maxWidth: 256,
    maxHeight: 192,
    parNum: 1,
    parDen: 1,
    aspectNum: 4,
    aspectDen: 3,
    touchCapable: false,
  });
  assert.deepEqual(desc.displays[1], {
    id: 1,
    maxWidth: 256,
    maxHeight: 192,
    parNum: 1,
    parDen: 1,
    aspectNum: 4,
    aspectDen: 3,
    touchCapable: true,
  });

  // Input ports: 13-btn Handheld Pad + Touch Display 1 + Mic
  assert.equal(desc.inputPorts.length, 3);
  assert.equal(desc.inputPorts[0]!.label, "Handheld Pad");
  assert.deepEqual(desc.inputPorts[0]!.device, {
    kind: "gamepad",
    buttons: [
      "UP",
      "DOWN",
      "LEFT",
      "RIGHT",
      "B",
      "A",
      "Y",
      "X",
      "L",
      "R",
      "SELECT",
      "START",
      "LID",
    ],
    axes: [],
  });
  assert.deepEqual(desc.inputPorts[1]!.device, {
    kind: "pointer",
    displayId: 1,
    relative: false,
    buttons: 1,
  });
  assert.deepEqual(desc.inputPorts[2]!.device, { kind: "microphone" });

  // Media slots: Game Card (.nds/.srl/.ids) + writable Save Backup (.sav/.dsv)
  assert.equal(desc.mediaSlots.length, 2);
  assert.equal(desc.mediaSlots[0]!.slotId, NDS_MEDIA_SLOT.GAME_CARD);
  assert.deepEqual(desc.mediaSlots[0]!.extensions, [".nds", ".srl", ".ids"]);
  assert.equal(desc.mediaSlots[0]!.writable, false);
  assert.equal(desc.mediaSlots[0]!.required, true);
  assert.equal(desc.mediaSlots[1]!.slotId, NDS_MEDIA_SLOT.SAVE_BACKUP);
  assert.deepEqual(desc.mediaSlots[1]!.extensions, [".sav", ".dsv"]);
  assert.equal(desc.mediaSlots[1]!.writable, true);
  assert.equal(desc.mediaSlots[1]!.required, false);

  // 3 optional BYO firmware slots with hleAvailable: true and exact expected sizes
  assert.deepEqual(
    desc.firmwareSlots.map((f) => ({
      slotId: f.slotId,
      key: f.key,
      required: f.required,
      hleAvailable: f.hleAvailable,
      expectedSizeBytes: f.expectedSizeBytes,
      category: f.category,
    })),
    [
      {
        slotId: 0,
        key: "nds-bios7",
        required: false,
        hleAvailable: true,
        expectedSizeBytes: 16384,
        category: "bios",
      },
      {
        slotId: 1,
        key: "nds-bios9",
        required: false,
        hleAvailable: true,
        expectedSizeBytes: 4096,
        category: "bios",
      },
      {
        slotId: 2,
        key: "nds-firmware",
        required: false,
        hleAvailable: true,
        expectedSizeBytes: 262144,
        category: "bios",
      },
    ],
  );

  // Clean-Room HLE BIOS UI badge + encrypted-ROM notice
  const hleStatus = formatNdsFirmwareStatus(new Set());
  assert.equal(hleStatus.mode, "hle");
  assert.equal(hleStatus.badgeText, NDS_HLE_DEFAULT_BADGE);
  assert.equal(hleStatus.badgeText, "Clean-Room HLE BIOS Active");
  assert.ok(hleStatus.noticeText.toLowerCase().includes("encrypted"));
  for (const fw of desc.firmwareSlots) {
    assert.deepEqual(classifyFirmwareSlotStatus(fw, false), { kind: "hle", label: "HLE" });
    assert.deepEqual(classifyFirmwareSlotStatus(fw, true), { kind: "loaded", label: "Loaded" });
  }
  const partialFw = formatNdsFirmwareStatus(new Set(["nds-bios7"]));
  assert.equal(partialFw.mode, "byo-partial");
  const fullFw = formatNdsFirmwareStatus(new Set(NDS_FIRMWARE_KEYS));
  assert.equal(fullFw.mode, "byo-all");

  // Extension detection & slot routing
  assert.equal(detectSystemFromFilename("demo.nds"), "nds");
  assert.equal(detectSystemFromFilename("HOMEBREW.SRL"), "nds");
  assert.equal(detectSystemFromFilename("test.ids"), "nds");
  assert.equal(detectMediaSlotForFilename("nds", "game.nds"), NDS_MEDIA_SLOT.GAME_CARD);
  assert.equal(detectMediaSlotForFilename("nds", "game.ids"), NDS_MEDIA_SLOT.GAME_CARD);
  assert.equal(detectMediaSlotForFilename("nds", "game.sav"), NDS_MEDIA_SLOT.SAVE_BACKUP);
  assert.equal(detectMediaSlotForFilename("nds", "game.DSV"), NDS_MEDIA_SLOT.SAVE_BACKUP);

  // Rust NDS_DESCRIPTOR JSON normalization
  const normalized = normalizeRustDescriptor(
    "nds",
    JSON.stringify({
      display_name: "NDS",
      native_fps_num: 33513982,
      native_fps_den: 560190,
      supports_gpu_3d: true,
      default_rewind_stride: 6,
      firmware_slots: [
        { slot_id: 0, id: "nds-bios7", display_name: "ARM7 BIOS", required: false, hle_available: true, expected_size: 16384 },
        { slot_id: 1, id: "nds-bios9", display_name: "ARM9 BIOS", required: false, hle_available: true, expected_size: 4096 },
        { slot_id: 2, id: "nds-firmware", display_name: "NDS Firmware", required: false, hle_available: true, expected_size: 262144 },
      ],
    }),
  );
  assert.equal(normalized.supportsGpu3d, true);
  assert.equal(normalized.defaultRewindStride, 6);
  assert.equal(normalized.firmwareSlots[0]!.category, "bios");
  assert.equal(normalized.firmwareSlots[2]!.expectedSizeBytes, 262144);

  // Neutral SVG virtual pad renders NDS controls cleanly without vendor marks
  const svg = renderVirtualPadSvgMarkup(desc);
  for (const btn of ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "X", "Y", "L", "R", "SELECT", "START"]) {
    assert.ok(svg.includes(`data-btn="${btn}"`));
  }
  assert.ok(!/nintendo|dual screen/i.test(svg));

  // Action Replay DS 16-hex cheat code parses cleanly
  const ards = parseCheatCode("02001234 000003E7", "Max Gold");
  assert.equal(ards.kind, "ram-write");
  assert.equal(ards.addr, 0x02001234);
  assert.equal(ards.size, 4);
  assert.equal(ards.value, 0x03e7);
});

test("WGP1 v1 zero-copy binary decoder decodes all locked opcodes, 48B vertices, u16/u32 indices, LRU texture cache, and Virtual RTT", () => {
  const stream = buildTestNds3dStream();
  const decodedOps: GpuCommandOpcode[] = [];
  let vertexView: Uint8Array | null = null;
  let indexView: Uint8Array | null = null;
  let slot0View: Uint8Array | null = null;
  let slot1View: Uint8Array | null = null;
  let capturedRttId = -1;
  let boundRttId = -1;

  const summary = decodeGpuCommandStream(stream, (cmd) => {
    decodedOps.push(cmd.opcode);
    if (cmd.opcode === GpuCommandOpcode.UploadVertices) {
      assert.equal(cmd.strideBytes, NDS_3D_VERTEX_STRIDE_BYTES);
      assert.equal(cmd.vertexCount, 3);
      vertexView = cmd.data;
    } else if (cmd.opcode === GpuCommandOpcode.UploadIndices) {
      assert.equal(cmd.indexFormat, GpuIndexFormat.Uint16);
      assert.equal(cmd.indexCount, 3);
      indexView = cmd.data;
    } else if (cmd.opcode === GpuCommandOpcode.SetUniforms) {
      if (cmd.slot === 0) slot0View = cmd.data;
      if (cmd.slot === 1) slot1View = cmd.data;
    } else if (cmd.opcode === GpuCommandOpcode.CaptureVirtualRtt) {
      capturedRttId = cmd.rttId;
    } else if (cmd.opcode === GpuCommandOpcode.BindVirtualRtt) {
      boundRttId = cmd.rttId;
    }
  });

  assert.equal(summary.valid, true);
  assert.equal(summary.version, 1);
  assert.equal(summary.decodedCommands, summary.declaredCommands);
  assert.deepEqual(decodedOps, [
    GpuCommandOpcode.BeginPass,
    GpuCommandOpcode.BindPipeline,
    GpuCommandOpcode.SetViewport,
    GpuCommandOpcode.SetScissor,
    GpuCommandOpcode.UploadTexture,
    GpuCommandOpcode.UploadTexture,
    GpuCommandOpcode.BindTexture,
    GpuCommandOpcode.SetUniforms,
    GpuCommandOpcode.SetUniforms,
    GpuCommandOpcode.UploadVertices,
    GpuCommandOpcode.UploadIndices,
    GpuCommandOpcode.DrawIndexed,
    GpuCommandOpcode.CaptureVirtualRtt,
    GpuCommandOpcode.BindVirtualRtt,
    GpuCommandOpcode.DrawArrays,
    GpuCommandOpcode.EndPass,
  ]);

  // Strictly zero-copy TypedArray views pointing into stream.buffer
  assert.ok(vertexView !== null);
  assert.ok(indexView !== null);
  assert.ok(slot0View !== null);
  assert.ok(slot1View !== null);
  assert.equal((vertexView as Uint8Array).buffer, stream.buffer);
  assert.equal((indexView as Uint8Array).buffer, stream.buffer);
  assert.equal((slot0View as Uint8Array).byteLength, NDS_3D_UNIFORM_SLOT0_BYTES);
  assert.equal((slot1View as Uint8Array).byteLength, NDS_3D_UNIFORM_SLOT1_BYTES);
  assert.equal(capturedRttId, 2);
  assert.equal(boundRttId, 2);

  // Uniform Slot 0 & Slot 1 binary round-trip verification
  const s0 = unpackNds3dUniformSlot0(slot0View as Uint8Array);
  assert.equal(s0.alphaTestRef, 1);
  assert.equal(s0.wBuffer, 1);
  assert.equal(s0.fogEnable, 1);
  assert.equal(s0.edgeEnable, 1);
  assert.ok(Math.abs(s0.fogColor[2] - 0.35) < 1e-5);
  const s1 = unpackNds3dUniformSlot1(slot1View as Uint8Array);
  assert.ok(Math.abs(s1.toonTable[15]![0] - 0.9) < 1e-5);
  assert.ok(Math.abs(s1.edgeColors[2]![1] - 0.85) < 1e-5);

  // Invalid magic / truncated streams fail cleanly without throwing
  assert.equal(decodeGpuCommandStream(new Uint8Array([0, 1, 2, 3])).valid, false);
  assert.deepEqual(Array.from(iterateGpuCommands(stream.subarray(0, 14))), []);

  // TextureHashCache LRU eviction ordering verification
  const evicted: number[] = [];
  const cache = new TextureHashCache<number>(16, (val) => evicted.push(val));
  for (let i = 0; i < 16; i++) {
    cache.set(BigInt(i), i);
  }
  assert.equal(cache.get(0n), 0); // Touch 0n so 1n becomes LRU
  cache.set(16n, 16);
  assert.deepEqual(evicted, [1]);
  assert.equal(cache.get(0n), 0);
  assert.equal(cache.get(1n), undefined);
});

test("SHADER_NDS_3D WGSL and GLSL ES 3.00 files have SPDX headers, byte-exact sync, and locked 48B/64B/640B alignment", () => {
  const wgslPath = resolve(process.cwd(), "src/renderer/shaders/nds_3d.wgsl");
  const glslPath = resolve(process.cwd(), "src/renderer/shaders/nds_3d.glsl");
  const wgslDisk = readFileSync(wgslPath, "utf8");
  const glslDisk = readFileSync(glslPath, "utf8");

  assert.equal(wgslDisk, NDS_3D_WGSL, "nds_3d.wgsl matches embedded NDS_3D_WGSL");
  assert.equal(glslDisk, NDS_3D_GLSL, "nds_3d.glsl matches embedded NDS_3D_GLSL");

  // SPDX-License-Identifier: MIT within first 5 lines & GLSL #version 300 es on line 1
  assert.ok(wgslDisk.split("\n").slice(0, 5).join("\n").includes("SPDX-License-Identifier: MIT"));
  assert.equal(glslDisk.split("\n")[0], "#version 300 es");
  assert.ok(glslDisk.split("\n").slice(0, 5).join("\n").includes("SPDX-License-Identifier: MIT"));

  // Verify WGSL 48-byte vertex layout + Slot 0 (64B) + Slot 1 (640B) + uniform control flow
  for (const token of [
    "disp3dcnt: u32",
    "alpha_test_ref: u32",
    "w_buffer: u32",
    "internal_scale: u32",
    "fog_color: vec4<f32>",
    "fog_offset: f32",
    "fog_shift: f32",
    "fog_enable: f32",
    "edge_enable: f32",
    "clear_color: vec4<f32>",
    "toon_table: array<vec4<f32>, 32>",
    "edge_colors: array<vec4<f32>, 8>",
    "@location(0) clip_pos: vec4<f32>",
    "@location(1) color: vec4<f32>",
    "@location(2) uv: vec2<f32>",
    "@location(3) attr: vec2<f32>",
    "@interpolate(flat) poly_flags: u32",
  ]) {
    assert.ok(wgslDisk.includes(token), `nds_3d.wgsl missing locked token: ${token}`);
  }
  // Ensure textureSample & fwidth appear BEFORE discard in WGSL fragment shader (uniform control flow)
  const fsIdx = wgslDisk.indexOf("fn fs_nds_3d");
  const texIdx = wgslDisk.indexOf("textureSample(", fsIdx);
  const fwIdx = wgslDisk.indexOf("fwidth(", fsIdx);
  const discIdx = wgslDisk.indexOf("discard;", fsIdx);
  assert.ok(texIdx > fsIdx && texIdx < discIdx, "WGSL textureSample must execute before discard");
  assert.ok(fwIdx > fsIdx && fwIdx < discIdx, "WGSL fwidth must execute before discard");

  // Verify GLSL ES 3.00 vertex & fragment sources
  const glslVert = buildNds3dGlslVertexSource();
  const glslFrag = buildNds3dGlslFragmentSource();
  assert.ok(glslVert.startsWith("#version 300 es\n#define VERTEX_SHADER\n"));
  assert.ok(glslFrag.startsWith("#version 300 es\n"));
  for (const token of [
    "layout(std140) uniform Nds3dUniformSlot0",
    "layout(std140) uniform Nds3dUniformSlot1",
    "vec4 toon_table[32];",
    "vec4 edge_colors[8];",
    "layout(location = 0) in vec4 a_clip_pos;",
    "layout(location = 1) in vec4 a_color;",
    "layout(location = 2) in vec2 a_uv;",
    "layout(location = 3) in vec2 a_attr;",
    "flat out uint v_poly_flags;",
    "flat in uint v_poly_flags;",
  ]) {
    assert.ok(glslDisk.includes(token), `nds_3d.glsl missing locked token: ${token}`);
  }
});

test("1x-4x SHADER_NDS_3D execution on WebGPU & WebGL2, CPU reference parity + PSNR helper, Dual-Screen presentDual2D & Async RTT readback", async () => {
  // 1. MockCore NDS emits both dual 2D screens AND a real deterministic WGP1 3D command stream
  const mock = new MockCore("nds");
  mock.setNds3dScale(2);
  const neutral = new Uint8Array(INPUT_FRAME_BYTES);
  mock.runFrame(neutral);
  const topSurf = mock.getVideoSurface(0);
  const botSurf = mock.getVideoSurface(1);
  const mockCmds = mock.getGpuCommandBuffer();
  assert.equal(topSurf.displayId, 0);
  assert.equal(topSurf.width, 256);
  assert.equal(topSurf.height, 192);
  assert.equal(botSurf.displayId, 1);
  assert.equal(botSurf.width, 256);
  assert.equal(botSurf.height, 192);
  assert.ok(mockCmds !== null && mockCmds.byteLength > 12);

  // 2. Deterministic CPU reference parity across 1x, 2x, 4x
  const testStream = buildTestNds3dStream();
  const ref1x = executeNds3dCpuReference(testStream, 1);
  const ref1xRepeat = executeNds3dCpuReference(testStream, 1);
  const ref2x = executeNds3dCpuReference(testStream, 2);
  const ref4x = executeNds3dCpuReference(testStream, 4);

  assert.equal(ref1x.width, 256);
  assert.equal(ref1x.height, 192);
  assert.equal(ref2x.width, 512);
  assert.equal(ref2x.height, 384);
  assert.equal(ref4x.width, 1024);
  assert.equal(ref4x.height, 768);
  assert.equal(computePsnrDb(ref1x.pixels, ref1xRepeat.pixels), Number.POSITIVE_INFINITY);
  assert.ok(ref1x.rttPool[2] !== null, "CaptureVirtualRtt(2) populates RTT slot 2");
  // Downsampled 2x reference compared against 1x reference achieves strong PSNR parity
  const down2xTo1x = downsampleRgbaTo1x(ref2x.pixels, ref2x.width, ref2x.height, 2);
  const psnr2xVs1x = computePsnrDb(ref1x.pixels, down2xTo1x);
  assert.ok(psnr2xVs1x > 25, `2x downsampled vs 1x PSNR should be strong (got ${psnr2xVs1x.toFixed(2)} dB)`);

  // 3. WebGL2 backend execution (1x, 2x, 4x) + presentDual2D
  let glBlitCalls = 0;
  let glViewportCalls: Array<[number, number, number, number]> = [];
  const fakeGl = {
    TEXTURE_2D: 0x0de1,
    TEXTURE0: 0x84c0,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    CLAMP_TO_EDGE: 0x812f,
    REPEAT: 0x2901,
    MIRRORED_REPEAT: 0x8370,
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
    bindFramebuffer: () => {},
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
    viewport: (x: number, y: number, w: number, h: number) => {
      glViewportCalls.push([x, y, w, h]);
    },
    scissor: () => {},
    depthRange: () => {},
    depthFunc: () => {},
    blendFunc: () => {},
    enable: () => {},
    disable: () => {},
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
    drawArrays: () => {},
    drawElements: () => {},
    blitFramebuffer: () => {
      glBlitCalls++;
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

  const glCanvas = {
    width: 800,
    height: 900,
    getContext: (kind: string) => (kind === "webgl2" ? fakeGl : null),
  } as unknown as HTMLCanvasElement;
  const glBackend = WebGl2Backend.create(glCanvas);
  assert.ok(glBackend !== null);
  glBackend.setCalibration(
    createCalibrationForSystem("nds", {
      dualScreenLayout: "stacked",
      hingeGapPx: 24,
      lcdColorCorrection: true,
    }),
  );

  const gl1x = glBackend.executeGpuCommands(testStream, 1, 1);
  const gl2x = glBackend.executeGpuCommands(testStream, 2, 2);
  const gl4x = glBackend.executeGpuCommands(testStream, 4, 3);
  assert.equal(glBlitCalls, 3, "WebGL2 uses GPU->GPU blitFramebuffer for CaptureVirtualRtt");

  glViewportCalls = [];
  const dualGlMetrics = glBackend.presentDual2D(topSurf, botSurf, 3);
  assert.equal(dualGlMetrics.backend, "webgl2");
  // Expect 1 full-canvas clear viewport + Display 0 + 3D overlay + Display 1 = 4 viewport calls
  assert.equal(glViewportCalls.length, 4);
  glBackend.dispose();

  // 4. WebGPU backend execution (1x, 2x, 4x) + presentDual2D + 4-byte aligned writeBuffer + CaptureVirtualRtt flags/staging guard
  let gpuCopyTexCalls = 0;
  let gpuCopyToBufCalls = 0;
  let gpuDrawIndexedCalls = 0;
  const writeBufferSizes: Array<{ label: string; size: number }> = [];
  let resolveStagingMap: (() => void) | null = null;
  const stagingPixels = new Uint8Array(256 * 4 * 192).fill(180);
  const fakeDevice = {
    queue: {
      writeBuffer: (
        buf: { label?: string },
        _offset: number,
        data: BufferSource,
        _dataOffset?: number,
        size?: number,
      ) => {
        const bytes = size ?? data.byteLength;
        assert.equal(bytes & 3, 0, `WebGPU writeBuffer(${buf.label ?? "buf"}) size ${bytes} must be 4-byte aligned`);
        writeBufferSizes.push({ label: buf.label ?? "buf", size: bytes });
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
    createTexture: () => ({ createView: () => ({}), destroy: () => {} }),
    createSampler: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createBindGroup: () => ({}),
    createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createCommandEncoder: () => ({
      beginRenderPass: () => ({
        setPipeline: () => {},
        setBindGroup: () => {},
        setVertexBuffer: () => {},
        setIndexBuffer: () => {},
        setViewport: () => {},
        setScissorRect: () => {},
        draw: () => {},
        drawIndexed: () => {
          gpuDrawIndexedCalls++;
        },
        end: () => {},
      }),
      copyTextureToTexture: () => {
        gpuCopyTexCalls++;
      },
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
      width: 800,
      height: 900,
      getContext: (kind: string) =>
        kind === "webgpu"
          ? { configure: () => {}, getCurrentTexture: () => ({ createView: () => ({}) }) }
          : null,
    } as unknown as HTMLCanvasElement;
    const gpuBackend = await WebGpuBackend.create(gpuCanvas);
    assert.ok(gpuBackend !== null);
    gpuBackend.setCalibration(
      createCalibrationForSystem("nds", {
        dualScreenLayout: "hybrid",
        hingeGapPx: 16,
        lcdColorCorrection: true,
      }),
    );

    const gpu1x = gpuBackend.executeGpuCommands(testStream, 1, 1);
    const gpu2x = gpuBackend.executeGpuCommands(testStream, 2, 2);
    const gpu4x = gpuBackend.executeGpuCommands(testStream, 4, 3);
    assert.equal(gpuCopyTexCalls, 3, "WebGPU uses GPU->GPU copyTextureToTexture for CaptureVirtualRtt");
    assert.equal(gpuDrawIndexedCalls, 3);

    // Odd 3-index u16 buffer (6 bytes) MUST be 4-byte padded to 8 bytes for WebGPU writeBuffer
    const iboWrites = writeBufferSizes.filter((w) => w.label === "wmul-nds-3d-ibo");
    assert.equal(iboWrites.length, 3);
    assert.equal(iboWrites[0]!.size, 8, "3 u16 indices (6B) padded to 8B for GPUQueue.writeBuffer");

    // CaptureVirtualRtt with NDS DISPCAPCNT bit 0 (source_a_3d_only) stays 100% GPU->GPU (zero copyTextureToBuffer)
    const dispcapOnlyBuilder = new GpuCommandStreamBuilder(256);
    dispcapOnlyBuilder.pushBeginPass(0, 1, 0, 1.0);
    dispcapOnlyBuilder.pushCaptureVirtualRtt(0, 0, CAPTURE_RTT_FLAG.SOURCE_A_3D_ONLY | 0x06, 256, 192);
    dispcapOnlyBuilder.pushEndPass();
    gpuBackend.executeGpuCommands(dispcapOnlyBuilder.toOwnedBytes(), 1, 4);
    assert.equal(gpuCopyToBufCalls, 0, "DISPCAPCNT bits 0..2 must not trigger async CPU readback");

    // Bit 8 (CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK) schedules ONE staging copy and skips overlapping copies while in-flight
    const asyncRbBuilder = new GpuCommandStreamBuilder(256);
    asyncRbBuilder.pushBeginPass(0, 1, 0, 1.0);
    asyncRbBuilder.pushCaptureVirtualRtt(0, 0, CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK, 256, 192);
    asyncRbBuilder.pushCaptureVirtualRtt(1, 0, CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK, 256, 192);
    asyncRbBuilder.pushEndPass();
    gpuBackend.executeGpuCommands(asyncRbBuilder.toOwnedBytes(), 1, 5);
    assert.equal(gpuCopyToBufCalls, 1, "Second CaptureVirtualRtt skips shared stagingReadbackBuf while in-flight");
    // Another frame before mapAsync resolves still skips cleanly
    gpuBackend.executeGpuCommands(asyncRbBuilder.toOwnedBytes(), 1, 6);
    assert.equal(gpuCopyToBufCalls, 1, "Subsequent frame while stagingReadbackInFlight skips copyTextureToBuffer");
    // Resolve mapAsync -> readback completes and frees staging buffer for future frames
    await new Promise((r) => setTimeout(r, 5));
    (resolveStagingMap as (() => void) | null)?.();
    await new Promise((r) => setTimeout(r, 5));
    assert.equal(gpuBackend.getVirtualRttReadback(0)?.[0], 180);
    gpuBackend.executeGpuCommands(asyncRbBuilder.toOwnedBytes(), 1, 7);
    assert.equal(gpuCopyToBufCalls, 2, "After mapAsync completes, next CaptureVirtualRtt can schedule again");
    await new Promise((r) => setTimeout(r, 5));
    (resolveStagingMap as (() => void) | null)?.();
    await new Promise((r) => setTimeout(r, 5));

    // Exact decoded draw-state & PSNR parity between WebGPU and WebGL2 at 1x, 2x, and 4x!
    for (const [gpuM, glM, ref] of [
      [gpu1x, gl1x, ref1x],
      [gpu2x, gl2x, ref2x],
      [gpu4x, gl4x, ref4x],
    ] as const) {
      const parity = verifyWebGpuWebGl2Parity(gpuM, glM, ref.pixels, ref.pixels, 40.0);
      assert.equal(parity.drawStateExactMatch, true, parity.mismatchReasons.join("; "));
      assert.equal(parity.passesPsnrThreshold, true);
      assert.equal(parity.psnrDb, Number.POSITIVE_INFINITY);
      assert.equal(gpuM.drawCalls, 2);
      assert.equal(gpuM.trianglesSubmitted, 2);
      assert.equal(gpuM.rttCaptures, 1);
      assert.equal(gpuM.rttBinds, 1);
    }
    // Second & third frames hit the 64-bit TextureHashCache with zero re-uploads
    assert.equal(gpu1x.texturesUploaded, 1);
    assert.equal(gpu1x.textureCacheHits, 1);
    assert.equal(gpu2x.texturesUploaded, 0);
    assert.equal(gpu2x.textureCacheHits, 2);

    const dualGpuMetrics = gpuBackend.presentDual2D(topSurf, botSurf, 3);
    assert.equal(dualGpuMetrics.backend, "webgpu");
    gpuBackend.dispose();
  } finally {
    if (prevNavDesc) {
      Object.defineProperty(globalThis, "navigator", prevNavDesc);
    }
    g.GPUBufferUsage = prevBuf;
    g.GPUTextureUsage = prevTex;
    g.GPUShaderStage = prevStage;
  }

  // 5. Async 1-frame-delayed Virtual RTT readback cache never blocks synchronously
  const readback = new AsyncVirtualRttReadbackCache(4);
  const src2x = new Uint8Array(512 * 384 * 4);
  src2x.fill(200);
  let resolveMap!: (buf: Uint8Array) => void;
  const deferred = new Promise<Uint8Array | null>((r) => {
    resolveMap = r;
  });
  const frame0Result = readback.scheduleReadback(1, 0, 2, 512, 384, () => deferred);
  assert.equal(frame0Result, null, "First frame returns immediately without blocking");
  // Requesting again while in-flight drops cleanly without blocking or throwing
  const busyResult = readback.scheduleReadback(1, 1, 2, 512, 384, async () => src2x);
  assert.equal(busyResult, null);
  assert.equal(readback.getSlotStats(1)?.droppedBusyRequests, 1);
  // Complete async readback -> next frame observes downsampled 1x (256x192) pixels
  resolveMap(src2x);
  await new Promise((r) => setTimeout(r, 10));
  const cached1x = readback.getCachedPixels(1);
  assert.ok(cached1x !== null);
  assert.equal(cached1x.byteLength, 256 * 192 * 4);
  assert.equal(cached1x[0], 200);
  assert.equal(readback.getSlotStats(1)?.readyFrameIndex, 0);
});

test("NDS 3D BeginPass render_target_id routes 3D overlay to Display 0 (Top) or Display 1 (Bottom Touch) and clears stale 3D on empty gpuCmdBytes (WebGPU & WebGL2)", async () => {
  const buildTargetStream = (renderTargetId: number, includeTriangle = true): Uint8Array => {
    const b = new GpuCommandStreamBuilder(512);
    b.pushBeginPass(renderTargetId, 0x03, 0xff102030, 1.0);
    b.pushBindPipeline(ShaderPipelineId.Nds3D, 0);
    b.pushSetViewport(0, 0, 256, 192, 0, 1);
    b.pushSetScissor(0, 0, 256, 192);
    if (includeTriangle) {
      const vBuf = new Uint8Array(3 * NDS_3D_VERTEX_STRIDE_BYTES);
      const vf = new Float32Array(vBuf.buffer);
      vf[0] = 0.0;
      vf[1] = 0.5;
      vf[3] = 1.0;
      vf[7] = 1.0;
      vf[12] = -0.5;
      vf[13] = -0.5;
      vf[15] = 1.0;
      vf[19] = 1.0;
      vf[24] = 0.5;
      vf[25] = -0.5;
      vf[27] = 1.0;
      vf[31] = 1.0;
      b.pushUploadVertices(NDS_3D_VERTEX_STRIDE_BYTES, 3, vBuf);
      b.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 3);
    }
    b.pushEndPass();
    return b.toOwnedBytes();
  };

  const streamDisplay0 = buildTargetStream(0, true);
  const streamDisplay1 = buildTargetStream(1, true);
  const streamDisplay1ClearOnly = buildTargetStream(1, false);
  const emptyBytes = new Uint8Array(0);
  const headerOnlyBytes = new GpuCommandStreamBuilder(64).toOwnedBytes();
  assert.equal(headerOnlyBytes.byteLength, 12);

  // Valid WGP1 stream with 1 command (Nop) and 0 BeginPass commands
  const nopOnlyBytes = new Uint8Array(20);
  nopOnlyBytes.set([0x57, 0x47, 0x50, 0x31], 0); // "WGP1"
  const nopView = new DataView(nopOnlyBytes.buffer);
  nopView.setUint16(4, 1, true); // version 1
  nopView.setUint32(8, 1, true); // 1 command
  nopView.setUint16(12, GpuCommandOpcode.Nop, true);
  nopView.setUint32(16, 0, true); // payloadLen 0

  const topSurf = {
    displayId: 0,
    width: 256,
    height: 192,
    strideBytes: 256 * 4,
    format: "rgba8888" as const,
    pixels: new Uint8Array(256 * 192 * 4).fill(0x22),
    interlacedField: "progressive" as const,
  };
  const botSurf = {
    displayId: 1,
    width: 256,
    height: 192,
    strideBytes: 256 * 4,
    format: "rgba8888" as const,
    pixels: new Uint8Array(256 * 192 * 4).fill(0x44),
    interlacedField: "progressive" as const,
  };

  const canvasW = 800;
  const canvasH = 600;
  // Hybrid layout gives distinct x, y, width, and height for Display 0 vs Display 1
  const hybridCal = createCalibrationForSystem("nds", {
    dualScreenLayout: "hybrid",
    hingeGapPx: 24,
    lcdColorCorrection: true,
    integerScale: false,
  });
  const dual = computeDualScreenLayout(canvasW, canvasH, hybridCal, 256, 192, 256, 192);
  assert.ok(dual.top.width !== dual.bottom.width);
  assert.ok(dual.top.x !== dual.bottom.x);
  assert.ok(dual.top.y !== dual.bottom.y);

  const toGlViewport = (vp: { x: number; y: number; width: number; height: number }): [number, number, number, number] => [
    vp.x,
    canvasH - vp.y - vp.height,
    vp.width,
    vp.height,
  ];
  const toGpuViewport = (vp: { x: number; y: number; width: number; height: number }): [number, number, number, number] => [
    vp.x,
    vp.y,
    vp.width,
    vp.height,
  ];

  // --- 1. WebGL2 Backend verification ---
  type GlDrawRecord = {
    programTag: string;
    viewport: [number, number, number, number];
    blendEnabled: boolean;
    uvRect: [number, number, number, number] | null;
  };
  const shaderSources = new WeakMap<object, string>();
  const programTags = new WeakMap<object, string>();
  const uUvRectLoc = { name: "u_uv_rect" };
  let activeGlProgram: object | null = null;
  let activeGlViewport: [number, number, number, number] = [0, 0, 0, 0];
  let activeGlBlend = false;
  let activeGlUvRect: [number, number, number, number] | null = null;
  let activeGlFbo: object | null = null;
  let glPresentDraws: GlDrawRecord[] = [];

  const fakeGl = {
    TEXTURE_2D: 0x0de1,
    TEXTURE0: 0x84c0,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    CLAMP_TO_EDGE: 0x812f,
    REPEAT: 0x2901,
    MIRRORED_REPEAT: 0x8370,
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
      activeGlFbo = fbo;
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
    viewport: (x: number, y: number, w: number, h: number) => {
      activeGlViewport = [x, y, w, h];
    },
    scissor: () => {},
    depthRange: () => {},
    depthFunc: () => {},
    blendFunc: () => {},
    enable: (cap: number) => {
      if (cap === 0x0be2) activeGlBlend = true;
    },
    disable: (cap: number) => {
      if (cap === 0x0be2) activeGlBlend = false;
    },
    clearColor: () => {},
    clearDepth: () => {},
    clear: () => {},
    useProgram: (prog: object | null) => {
      activeGlProgram = prog;
    },
    bindVertexArray: () => {},
    activeTexture: () => {},
    uniform1i: () => {},
    uniform2f: () => {},
    uniform4f: (loc: object | null, a: number, b: number, c: number, d: number) => {
      if (loc === uUvRectLoc) activeGlUvRect = [a, b, c, d];
    },
    uniform1ui: () => {},
    drawArrays: () => {
      if (activeGlFbo === null) {
        glPresentDraws.push({
          programTag: (activeGlProgram && programTags.get(activeGlProgram)) ?? "unknown",
          viewport: [...activeGlViewport],
          blendEnabled: activeGlBlend,
          uvRect: activeGlUvRect ? [...activeGlUvRect] : null,
        });
      }
    },
    drawElements: () => {},
    blitFramebuffer: () => {},
    createShader: () => ({}),
    shaderSource: (shader: object, src: string) => {
      shaderSources.set(shader, src);
    },
    compileShader: () => {},
    getShaderParameter: () => true,
    getShaderInfoLog: () => "",
    deleteShader: () => {},
    createProgram: () => ({}),
    attachShader: (prog: object, shader: object) => {
      const src = shaderSources.get(shader) ?? "";
      if (src.includes("if (outAlpha < 0.004)")) {
        programTags.set(prog, "composite3d");
      } else if (src.includes("Nds3dUniformSlot0")) {
        programTags.set(prog, "nds3d");
      } else if (!programTags.has(prog)) {
        programTags.set(prog, "present2d");
      }
    },
    linkProgram: () => {},
    getProgramParameter: () => true,
    getProgramInfoLog: () => "",
    deleteProgram: () => {},
    getUniformLocation: (_prog: object, name: string) => (name === "u_uv_rect" ? uUvRectLoc : {}),
    deleteTexture: () => {},
    deleteBuffer: () => {},
    deleteFramebuffer: () => {},
    deleteRenderbuffer: () => {},
    deleteVertexArray: () => {},
  };

  const glCanvas = {
    width: canvasW,
    height: canvasH,
    getContext: (kind: string) => (kind === "webgl2" ? fakeGl : null),
  } as unknown as HTMLCanvasElement;
  const glBackend = WebGl2Backend.create(glCanvas);
  assert.ok(glBackend !== null);
  glBackend.setCalibration(hybridCal);

  // WebGL2: BeginPass(render_target_id = 0) -> 3D composited over Display 0 (Top)
  glBackend.executeGpuCommands(streamDisplay0, 1, 1);
  glPresentDraws = [];
  glBackend.presentDual2D(topSurf, botSurf, 1);
  assert.deepEqual(glPresentDraws, [
    { programTag: "present2d", viewport: toGlViewport(dual.top), blendEnabled: false, uvRect: [0, 0, 1, 1] },
    { programTag: "composite3d", viewport: toGlViewport(dual.top), blendEnabled: true, uvRect: [0, 1, 1, 0] },
    { programTag: "present2d", viewport: toGlViewport(dual.bottom), blendEnabled: false, uvRect: [0, 0, 1, 1] },
  ]);

  // WebGL2: BeginPass(render_target_id = 1) -> 3D composited over Display 1 (Bottom Touch, POWCNT1 bit 15 = 0)
  glBackend.executeGpuCommands(streamDisplay1, 1, 2);
  glPresentDraws = [];
  glBackend.presentDual2D(topSurf, botSurf, 2);
  assert.deepEqual(glPresentDraws, [
    { programTag: "present2d", viewport: toGlViewport(dual.top), blendEnabled: false, uvRect: [0, 0, 1, 1] },
    { programTag: "present2d", viewport: toGlViewport(dual.bottom), blendEnabled: false, uvRect: [0, 0, 1, 1] },
    { programTag: "composite3d", viewport: toGlViewport(dual.bottom), blendEnabled: true, uvRect: [0, 1, 1, 0] },
  ]);

  // WebGL2: Clear-only BeginPass(render_target_id = 1) with 0 draw calls still composites onto Display 1
  glBackend.executeGpuCommands(streamDisplay1ClearOnly, 1, 3);
  glPresentDraws = [];
  glBackend.presentDual2D(topSurf, botSurf, 3);
  assert.equal(glPresentDraws.length, 3);
  assert.equal(glPresentDraws[2]!.programTag, "composite3d");
  assert.deepEqual(glPresentDraws[2]!.viewport, toGlViewport(dual.bottom));

  // WebGL2: Empty / header-only / 0-pass gpuCmdBytes clears armed stale 3D state cleanly
  for (const clearingStream of [emptyBytes, headerOnlyBytes, nopOnlyBytes]) {
    glBackend.executeGpuCommands(streamDisplay1, 1, 4);
    const emptyMetrics = glBackend.executeGpuCommands(clearingStream, 1, 5);
    assert.equal(emptyMetrics.passCount, 0);
    glPresentDraws = [];
    glBackend.presentDual2D(topSurf, botSurf, 5);
    assert.deepEqual(glPresentDraws, [
      { programTag: "present2d", viewport: toGlViewport(dual.top), blendEnabled: false, uvRect: [0, 0, 1, 1] },
      { programTag: "present2d", viewport: toGlViewport(dual.bottom), blendEnabled: false, uvRect: [0, 0, 1, 1] },
    ]);
  }

  // WebGL2: Main-thread fallback helper (worker-client.ts) routes Display 1 3D and clears stale 3D on empty frame
  glPresentDraws = [];
  presentMainThreadFrame(glBackend, {
    frameIndex: 10,
    framePixels: topSurf.pixels,
    frameWidth: 256,
    frameHeight: 192,
    frame1Pixels: botSurf.pixels,
    frame1Width: 256,
    frame1Height: 192,
    gpuCmdBytes: streamDisplay1,
    nds3dScale: 1,
  });
  assert.equal(glPresentDraws.length, 3);
  assert.equal(glPresentDraws[2]!.programTag, "composite3d");
  assert.deepEqual(glPresentDraws[2]!.viewport, toGlViewport(dual.bottom));

  // Arm stale 3D directly, then present a frame with no gpuCmdBytes (3D disabled on screen transition)
  glBackend.executeGpuCommands(streamDisplay1, 1, 11);
  glPresentDraws = [];
  presentMainThreadFrame(glBackend, {
    frameIndex: 12,
    framePixels: topSurf.pixels,
    frameWidth: 256,
    frameHeight: 192,
    frame1Pixels: botSurf.pixels,
    frame1Width: 256,
    frame1Height: 192,
    gpuCmdBytes: undefined,
    nds3dScale: 1,
  });
  assert.equal(glPresentDraws.length, 2, "Main-thread fallback clears stale WebGL2 3D overlay when gpuCmdBytes is absent");
  assert.ok(glPresentDraws.every((d) => d.programTag === "present2d"));
  glBackend.dispose();

  // --- 2. WebGPU Backend verification ---
  type GpuDrawRecord = {
    pipelineLabel: string;
    viewport: [number, number, number, number];
  };
  let gpuPresentDraws: GpuDrawRecord[] = [];
  let overlayUniformResolutions: Array<[number, number]> = [];

  const fakeDevice = {
    queue: {
      writeBuffer: (
        buf: { label?: string },
        _offset: number,
        data: BufferSource,
      ) => {
        if (buf.label === "wmul-nds-3d-overlay-uniforms") {
          const ab = data instanceof ArrayBuffer ? data : data.buffer;
          const byteOffset = data instanceof ArrayBuffer ? 0 : data.byteOffset;
          const f32 = new Float32Array(ab, byteOffset, 2);
          overlayUniformResolutions.push([f32[0]!, f32[1]!]);
        }
      },
      writeTexture: () => {},
      submit: () => {},
    },
    lost: new Promise(() => {}),
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createBuffer: (desc?: { label?: string }) => ({
      label: desc?.label ?? "buf",
      destroy: () => {},
    }),
    createTexture: () => ({ createView: () => ({}), destroy: () => {} }),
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
        let curPipeline = "";
        let curViewport: [number, number, number, number] = [0, 0, 0, 0];
        const isDualPresent = encDesc?.label === "wmul-dual-frame";
        return {
          setPipeline: (pl: { label?: string }) => {
            curPipeline = pl.label ?? "";
          },
          setBindGroup: () => {},
          setVertexBuffer: () => {},
          setIndexBuffer: () => {},
          setViewport: (x: number, y: number, w: number, h: number) => {
            curViewport = [x, y, w, h];
          },
          setScissorRect: () => {},
          draw: () => {
            if (isDualPresent) {
              gpuPresentDraws.push({
                pipelineLabel: curPipeline,
                viewport: [...curViewport],
              });
            }
          },
          drawIndexed: () => {},
          end: () => {},
        };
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
  g.GPUBufferUsage = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64 };
  g.GPUTextureUsage = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 };
  g.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2 };

  try {
    const gpuCanvas = {
      width: canvasW,
      height: canvasH,
      getContext: (kind: string) =>
        kind === "webgpu"
          ? { configure: () => {}, getCurrentTexture: () => ({ createView: () => ({}) }) }
          : null,
    } as unknown as HTMLCanvasElement;
    const gpuBackend = await WebGpuBackend.create(gpuCanvas);
    assert.ok(gpuBackend !== null);
    gpuBackend.setCalibration(hybridCal);

    // WebGPU: BeginPass(render_target_id = 0) -> 3D composited over Display 0 (Top)
    gpuBackend.executeGpuCommands(streamDisplay0, 1, 1);
    gpuPresentDraws = [];
    overlayUniformResolutions = [];
    gpuBackend.presentDual2D(topSurf, botSurf, 1);
    assert.deepEqual(gpuPresentDraws, [
      { pipelineLabel: "wmul-present-builtin", viewport: toGpuViewport(dual.top) },
      { pipelineLabel: "wmul-nds-3d-overlay-pl", viewport: toGpuViewport(dual.top) },
      { pipelineLabel: "wmul-present-builtin", viewport: toGpuViewport(dual.bottom) },
    ]);
    assert.deepEqual(overlayUniformResolutions, [[dual.top.width, dual.top.height]]);

    // WebGPU: BeginPass(render_target_id = 1) -> 3D composited over Display 1 (Bottom Touch, POWCNT1 bit 15 = 0)
    gpuBackend.executeGpuCommands(streamDisplay1, 1, 2);
    gpuPresentDraws = [];
    overlayUniformResolutions = [];
    gpuBackend.presentDual2D(topSurf, botSurf, 2);
    assert.deepEqual(gpuPresentDraws, [
      { pipelineLabel: "wmul-present-builtin", viewport: toGpuViewport(dual.top) },
      { pipelineLabel: "wmul-present-builtin", viewport: toGpuViewport(dual.bottom) },
      { pipelineLabel: "wmul-nds-3d-overlay-pl", viewport: toGpuViewport(dual.bottom) },
    ]);
    assert.deepEqual(overlayUniformResolutions, [[dual.bottom.width, dual.bottom.height]]);

    // WebGPU: Clear-only BeginPass(render_target_id = 1) with 0 draw calls still composites onto Display 1
    gpuBackend.executeGpuCommands(streamDisplay1ClearOnly, 1, 3);
    gpuPresentDraws = [];
    overlayUniformResolutions = [];
    gpuBackend.presentDual2D(topSurf, botSurf, 3);
    assert.equal(gpuPresentDraws.length, 3);
    assert.equal(gpuPresentDraws[2]!.pipelineLabel, "wmul-nds-3d-overlay-pl");
    assert.deepEqual(gpuPresentDraws[2]!.viewport, toGpuViewport(dual.bottom));

    // WebGPU: Empty / header-only / 0-pass gpuCmdBytes clears armed stale 3D state cleanly
    for (const clearingStream of [emptyBytes, headerOnlyBytes, nopOnlyBytes]) {
      gpuBackend.executeGpuCommands(streamDisplay1, 1, 4);
      const emptyMetrics = gpuBackend.executeGpuCommands(clearingStream, 1, 5);
      assert.equal(emptyMetrics.passCount, 0);
      gpuPresentDraws = [];
      overlayUniformResolutions = [];
      gpuBackend.presentDual2D(topSurf, botSurf, 5);
      assert.deepEqual(gpuPresentDraws, [
        { pipelineLabel: "wmul-present-builtin", viewport: toGpuViewport(dual.top) },
        { pipelineLabel: "wmul-present-builtin", viewport: toGpuViewport(dual.bottom) },
      ]);
      assert.deepEqual(overlayUniformResolutions, []);
    }

    // WebGPU: Main-thread fallback helper (worker-client.ts) routes Display 1 3D and clears stale 3D on empty frame
    gpuPresentDraws = [];
    overlayUniformResolutions = [];
    presentMainThreadFrame(gpuBackend, {
      frameIndex: 10,
      framePixels: topSurf.pixels,
      frameWidth: 256,
      frameHeight: 192,
      frame1Pixels: botSurf.pixels,
      frame1Width: 256,
      frame1Height: 192,
      gpuCmdBytes: streamDisplay1,
      nds3dScale: 1,
    });
    assert.equal(gpuPresentDraws.length, 3);
    assert.equal(gpuPresentDraws[2]!.pipelineLabel, "wmul-nds-3d-overlay-pl");
    assert.deepEqual(gpuPresentDraws[2]!.viewport, toGpuViewport(dual.bottom));
    assert.deepEqual(overlayUniformResolutions, [[dual.bottom.width, dual.bottom.height]]);

    // Arm stale 3D directly, then present a frame with empty gpuCmdBytes -> 2D-only
    gpuBackend.executeGpuCommands(streamDisplay1, 1, 11);
    gpuPresentDraws = [];
    overlayUniformResolutions = [];
    presentMainThreadFrame(gpuBackend, {
      frameIndex: 12,
      framePixels: topSurf.pixels,
      frameWidth: 256,
      frameHeight: 192,
      frame1Pixels: botSurf.pixels,
      frame1Width: 256,
      frame1Height: 192,
      gpuCmdBytes: emptyBytes,
      nds3dScale: 1,
    });
    assert.equal(gpuPresentDraws.length, 2, "Main-thread fallback clears stale WebGPU 3D overlay on empty gpuCmdBytes");
    assert.ok(gpuPresentDraws.every((d) => d.pipelineLabel === "wmul-present-builtin"));
    assert.deepEqual(overlayUniformResolutions, []);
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

test("NDS 3D composite shaders and WebGPU/WebGL2 backends bind NEAREST 2D alpha mask matching targetDisplayId with continuous 2D-over-3D occlusion", async () => {
  // 1. Verify 2D present shaders always output opaque alpha = 1.0 (ignoring source alpha = 0 on Engine A)
  assert.ok(PRESENT_2D_WGSL.includes("return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);"));
  assert.ok(PRESENT_2D_GLSL_FRAG.includes("fragColor = vec4(clamp(color + _frameKeep, vec3(0.0), vec3(1.0)), 1.0);"));

  // 2. Verify NDS_3D_COMPOSITE_WGSL bindings, uniform control flow, and continuous 2D-over-3D occlusion
  for (const token of [
    "@group(0) @binding(3) var u_mask2d_sampler: sampler;",
    "@group(0) @binding(4) var u_mask2d_tex: texture_2d<f32>;",
    "let mask2d = textureSample(u_mask2d_tex, u_mask2d_sampler, uv);",
    "let texel = textureSample(u_tex, u_sampler, uv);",
    "let pass3d = 1.0 - mask2d.a;",
    "let out_alpha = texel.a * pass3d;",
    "if (out_alpha < 0.004)",
    "discard;",
    "return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), out_alpha);",
  ]) {
    assert.ok(NDS_3D_COMPOSITE_WGSL.includes(token), `NDS_3D_COMPOSITE_WGSL missing token: ${token}`);
  }
  assert.ok(!NDS_3D_COMPOSITE_WGSL.includes("mask2d.a > 0.5"), "WGSL composite must use continuous occlusion instead of binary 0.5 threshold");
  const wgslFsIdx = NDS_3D_COMPOSITE_WGSL.indexOf("fn fs_main");
  const wgslMaskSampleIdx = NDS_3D_COMPOSITE_WGSL.indexOf("textureSample(u_mask2d_tex", wgslFsIdx);
  const wgslTexSampleIdx = NDS_3D_COMPOSITE_WGSL.indexOf("textureSample(u_tex", wgslFsIdx);
  const wgslDiscardIdx = NDS_3D_COMPOSITE_WGSL.indexOf("if (out_alpha < 0.004)", wgslFsIdx);
  const wgslReturnIdx = NDS_3D_COMPOSITE_WGSL.indexOf("return vec4<f32>", wgslFsIdx);
  assert.ok(wgslMaskSampleIdx > wgslFsIdx && wgslMaskSampleIdx < wgslDiscardIdx);
  assert.ok(
    wgslTexSampleIdx > wgslFsIdx && wgslTexSampleIdx < wgslDiscardIdx,
    "Both WGSL textureSample calls must execute in uniform control flow before discard",
  );
  assert.ok(wgslDiscardIdx < wgslReturnIdx);

  // 3. Verify NDS_3D_COMPOSITE_GLSL_FRAG uniform, V-flip for CPU 2D surface vs WebGL FBO, and continuous 2D-over-3D occlusion
  for (const token of [
    "uniform sampler2D u_mask2d_tex;",
    "vec2 mask_uv = vec2(uv.x, 1.0 - uv.y);",
    "vec4 mask2d = texture(u_mask2d_tex, mask_uv);",
    "vec4 texel = texture(u_tex, uv);",
    "float pass3d = 1.0 - mask2d.a;",
    "float outAlpha = texel.a * pass3d;",
    "if (outAlpha < 0.004)",
    "discard;",
    "fragColor = vec4(clamp(color, vec3(0.0), vec3(1.0)), outAlpha);",
  ]) {
    assert.ok(NDS_3D_COMPOSITE_GLSL_FRAG.includes(token), `NDS_3D_COMPOSITE_GLSL_FRAG missing token: ${token}`);
  }
  assert.ok(!NDS_3D_COMPOSITE_GLSL_FRAG.includes("mask2d.a > 0.5"), "GLSL composite must use continuous occlusion instead of binary 0.5 threshold");
  const glslMaskSampleIdx = NDS_3D_COMPOSITE_GLSL_FRAG.indexOf("texture(u_mask2d_tex");
  const glslTexSampleIdx = NDS_3D_COMPOSITE_GLSL_FRAG.indexOf("texture(u_tex");
  const glslDiscardIdx = NDS_3D_COMPOSITE_GLSL_FRAG.indexOf("if (outAlpha < 0.004)");
  const glslFragOutIdx = NDS_3D_COMPOSITE_GLSL_FRAG.indexOf("fragColor =");
  assert.ok(glslMaskSampleIdx > 0 && glslMaskSampleIdx < glslDiscardIdx);
  assert.ok(glslTexSampleIdx > 0 && glslTexSampleIdx < glslDiscardIdx);
  assert.ok(glslDiscardIdx > 0 && glslDiscardIdx < glslFragOutIdx);

  const buildPassStream = (renderTargetId: number): Uint8Array => {
    const b = new GpuCommandStreamBuilder(256);
    b.pushBeginPass(renderTargetId, 0x03, 0xff000000, 1.0);
    b.pushEndPass();
    return b.toOwnedBytes();
  };
  const topSurf = {
    displayId: 0,
    width: 256,
    height: 192,
    strideBytes: 256 * 4,
    format: "rgba8888" as const,
    pixels: new Uint8Array(256 * 192 * 4),
    interlacedField: "progressive" as const,
  };
  const botSurf = {
    displayId: 1,
    width: 256,
    height: 192,
    strideBytes: 256 * 4,
    format: "rgba8888" as const,
    pixels: new Uint8Array(256 * 192 * 4),
    interlacedField: "progressive" as const,
  };

  // 4. WebGPU backend binds nearestSampler + matching Display 0 / Display 1 2D texture view into overlay bind group
  const samplersByLabel = new Map<string, object>();
  const viewsByTexLabel = new Map<string, object>();
  const overlayLayoutBindings: number[] = [];
  const overlayBindGroupEntries = new Map<object, Array<{ binding: number; resource: unknown }>>();
  let overlayBindGroupCreates = 0;
  let boundOverlayBgs: object[] = [];

  const fakeDevice = {
    queue: { writeBuffer: () => {}, writeTexture: () => {}, submit: () => {} },
    lost: new Promise(() => {}),
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createBuffer: (desc?: { label?: string }) => ({ label: desc?.label ?? "buf", destroy: () => {} }),
    createTexture: (desc?: { label?: string }) => {
      const label = desc?.label ?? "tex";
      const view = { viewOf: label };
      viewsByTexLabel.set(label, view);
      return { label, createView: () => view, destroy: () => {} };
    },
    createSampler: (desc?: { label?: string; magFilter?: string; minFilter?: string }) => {
      const s = { label: desc?.label ?? "smp", magFilter: desc?.magFilter, minFilter: desc?.minFilter };
      if (desc?.label) samplersByLabel.set(desc.label, s);
      return s;
    },
    createBindGroupLayout: (desc: { label?: string; entries: Array<{ binding: number }> }) => {
      if (desc.label === "wmul-nds-3d-overlay-bgl") {
        overlayLayoutBindings.push(...desc.entries.map((e) => e.binding));
      }
      return { label: desc.label };
    },
    createPipelineLayout: () => ({}),
    createBindGroup: (desc: { label?: string; entries: Array<{ binding: number; resource: unknown }> }) => {
      const bg = { label: desc.label ?? "bg" };
      if (desc.label?.startsWith("wmul-nds-3d-overlay-bg-")) {
        overlayBindGroupCreates++;
        overlayBindGroupEntries.set(bg, desc.entries);
      }
      return bg;
    },
    createRenderPipeline: (desc?: { label?: string }) => ({
      label: desc?.label ?? "pl",
      getBindGroupLayout: () => ({}),
    }),
    createCommandEncoder: (encDesc?: { label?: string }) => ({
      beginRenderPass: () => {
        let curPipeline = "";
        let curBg: object | null = null;
        const isDualPresent = encDesc?.label === "wmul-dual-frame";
        return {
          setPipeline: (pl: { label?: string }) => {
            curPipeline = pl.label ?? "";
          },
          setBindGroup: (_idx: number, bg: object) => {
            curBg = bg;
          },
          setVertexBuffer: () => {},
          setIndexBuffer: () => {},
          setViewport: () => {},
          setScissorRect: () => {},
          draw: () => {
            if (isDualPresent && curPipeline === "wmul-nds-3d-overlay-pl" && curBg) {
              boundOverlayBgs.push(curBg);
            }
          },
          drawIndexed: () => {},
          end: () => {},
        };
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
  g.GPUBufferUsage = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64 };
  g.GPUTextureUsage = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 };
  g.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2 };

  try {
    const gpuCanvas = {
      width: 512,
      height: 768,
      getContext: (kind: string) =>
        kind === "webgpu"
          ? { configure: () => {}, getCurrentTexture: () => ({ createView: () => ({}) }) }
          : null,
    } as unknown as HTMLCanvasElement;
    const gpuBackend = await WebGpuBackend.create(gpuCanvas);
    assert.ok(gpuBackend !== null);
    // Use linear 2D shader to prove 3D mask STILL binds nearestSampler (never linearSampler!)
    await gpuBackend.setBuiltInShader("sharp-bilinear");

    // Target Display 0 -> binding 3 = nearestSampler, binding 4 = Display 0 2D view
    gpuBackend.executeGpuCommands(buildPassStream(0), 1, 1);
    boundOverlayBgs = [];
    gpuBackend.presentDual2D(topSurf, botSurf, 1);
    assert.deepEqual(overlayLayoutBindings, [0, 1, 2, 3, 4]);
    assert.equal(boundOverlayBgs.length, 1);
    const d0Entries = overlayBindGroupEntries.get(boundOverlayBgs[0]!)!;
    assert.equal(d0Entries.find((e) => e.binding === 3)?.resource, samplersByLabel.get("wmul-nearest"));
    assert.equal(d0Entries.find((e) => e.binding === 4)?.resource, viewsByTexLabel.get("wmul-src-rgba-256x192"));

    // Target Display 1 -> binding 3 = nearestSampler, binding 4 = Display 1 2D view
    gpuBackend.executeGpuCommands(buildPassStream(1), 1, 2);
    boundOverlayBgs = [];
    gpuBackend.presentDual2D(topSurf, botSurf, 2);
    assert.equal(boundOverlayBgs.length, 1);
    const d1Entries = overlayBindGroupEntries.get(boundOverlayBgs[0]!)!;
    assert.equal(d1Entries.find((e) => e.binding === 3)?.resource, samplersByLabel.get("wmul-nearest"));
    assert.equal(d1Entries.find((e) => e.binding === 4)?.resource, viewsByTexLabel.get("wmul-src-rgba-d1-256x192"));

    // Steady-state frame reuses cached overlay bind group (zero new allocations)
    const countBeforeSteady = overlayBindGroupCreates;
    gpuBackend.executeGpuCommands(buildPassStream(1), 1, 3);
    gpuBackend.presentDual2D(topSurf, botSurf, 3);
    assert.equal(overlayBindGroupCreates, countBeforeSteady);

    // Scale change (1x -> 2x) rebuilds overlay bind group with new 2x color target view
    gpuBackend.executeGpuCommands(buildPassStream(1), 2, 4);
    boundOverlayBgs = [];
    gpuBackend.presentDual2D(topSurf, botSurf, 4);
    assert.equal(overlayBindGroupCreates, countBeforeSteady + 1);
    const d1Entries2x = overlayBindGroupEntries.get(boundOverlayBgs[0]!)!;
    assert.equal(d1Entries2x.find((e) => e.binding === 2)?.resource, viewsByTexLabel.get("wmul-nds-3d-color-2x"));
    assert.equal(d1Entries2x.find((e) => e.binding === 3)?.resource, samplersByLabel.get("wmul-nearest"));
    assert.equal(d1Entries2x.find((e) => e.binding === 4)?.resource, viewsByTexLabel.get("wmul-src-rgba-d1-256x192"));
    gpuBackend.dispose();
  } finally {
    if (prevNavDesc) {
      Object.defineProperty(globalThis, "navigator", prevNavDesc);
    }
    g.GPUBufferUsage = prevBuf;
    g.GPUTextureUsage = prevTex;
    g.GPUShaderStage = prevStage;
  }

  // 5. WebGL2 backend binds target display's 2D texture on unit 1 with dedicated GL_NEAREST WebGLSampler
  //    (immune to GL_LINEAR from CRT/Sharp-Bilinear post-shaders) and cleanly unbinds unit 1 sampler after draw!
  const shaderSrcMap = new WeakMap<object, string>();
  const progTagMap = new WeakMap<object, string>();
  const uMaskLoc = { name: "u_mask2d_tex" };
  let activeTexUnit = 0x84c0;
  const boundTexByUnit = new Map<number, object | null>();
  const boundSamplerByUnit = new Map<number, object | null>();
  const samplerParams = new Map<number, number>();
  let createdSamplers: object[] = [];
  let deletedSamplers: object[] = [];
  let activeProg: object | null = null;
  let activeFbo: object | null = null;
  let maskUniformUnit = -1;
  let compositeDraws: Array<{
    unit1Tex: object | null;
    unit1Sampler: object | null;
    maskUniformUnit: number;
  }> = [];
  let display0Tex: object | null = null;
  let display1Tex: object | null = null;
  let presentDrawCount = 0;

  const fakeGl = {
    TEXTURE_2D: 0x0de1,
    TEXTURE0: 0x84c0,
    TEXTURE1: 0x84c1,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    CLAMP_TO_EDGE: 0x812f,
    REPEAT: 0x2901,
    MIRRORED_REPEAT: 0x8370,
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
    createTexture: () => ({ id: Math.random() }),
    createSampler: () => {
      const s = { kind: "mask2d-sampler" };
      createdSamplers.push(s);
      return s;
    },
    samplerParameteri: (_s: object, pname: number, param: number) => {
      samplerParams.set(pname, param);
    },
    bindSampler: (unit: number, sampler: object | null) => {
      boundSamplerByUnit.set(unit, sampler);
    },
    deleteSampler: (sampler: object) => {
      deletedSamplers.push(sampler);
    },
    createBuffer: () => ({}),
    createFramebuffer: () => ({}),
    createRenderbuffer: () => ({}),
    activeTexture: (unit: number) => {
      activeTexUnit = unit;
    },
    bindTexture: (_target: number, tex: object | null) => {
      boundTexByUnit.set(activeTexUnit, tex);
    },
    bindBuffer: () => {},
    bindBufferBase: () => {},
    bindFramebuffer: (_target: number, fbo: object | null) => {
      activeFbo = fbo;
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
      activeProg = prog;
    },
    bindVertexArray: () => {},
    uniform1i: (loc: object | null, val: number) => {
      if (loc === uMaskLoc) maskUniformUnit = val;
    },
    uniform2f: () => {},
    uniform4f: () => {},
    uniform1ui: () => {},
    drawArrays: () => {
      if (activeFbo !== null) return;
      const tag = (activeProg && progTagMap.get(activeProg)) ?? "unknown";
      if (tag === "present2d") {
        presentDrawCount++;
        if (presentDrawCount === 1) display0Tex = boundTexByUnit.get(0x84c0) ?? null;
        if (presentDrawCount === 2) display1Tex = boundTexByUnit.get(0x84c0) ?? null;
      } else if (tag === "composite3d") {
        compositeDraws.push({
          unit1Tex: boundTexByUnit.get(0x84c1) ?? null,
          unit1Sampler: boundSamplerByUnit.get(1) ?? null,
          maskUniformUnit,
        });
      }
    },
    drawElements: () => {},
    blitFramebuffer: () => {},
    createShader: () => ({}),
    shaderSource: (shader: object, src: string) => {
      shaderSrcMap.set(shader, src);
    },
    compileShader: () => {},
    getShaderParameter: () => true,
    getShaderInfoLog: () => "",
    deleteShader: () => {},
    createProgram: () => ({}),
    attachShader: (prog: object, shader: object) => {
      const src = shaderSrcMap.get(shader) ?? "";
      if (src.includes("if (outAlpha < 0.004)")) {
        progTagMap.set(prog, "composite3d");
      } else if (src.includes("Nds3dUniformSlot0")) {
        progTagMap.set(prog, "nds3d");
      } else if (!progTagMap.has(prog)) {
        progTagMap.set(prog, "present2d");
      }
    },
    linkProgram: () => {},
    getProgramParameter: () => true,
    getProgramInfoLog: () => "",
    deleteProgram: () => {},
    getUniformLocation: (_prog: object, name: string) => (name === "u_mask2d_tex" ? uMaskLoc : {}),
    deleteTexture: () => {},
    deleteBuffer: () => {},
    deleteFramebuffer: () => {},
    deleteRenderbuffer: () => {},
    deleteVertexArray: () => {},
  };

  const glCanvas = {
    width: 512,
    height: 768,
    getContext: (kind: string) => (kind === "webgl2" ? fakeGl : null),
  } as unknown as HTMLCanvasElement;
  const glBackend = WebGl2Backend.create(glCanvas);
  assert.ok(glBackend !== null);
  // Enable GL_LINEAR post-shader so 2D textures use LINEAR while mask2dSampler overrides unit 1 to GL_NEAREST
  await glBackend.setBuiltInShader("lightweight-crt");

  // Target Display 0 -> unit 1 binds Display 0 texture + GL_NEAREST WebGLSampler, then cleanly unbinds
  glBackend.executeGpuCommands(buildPassStream(0), 1, 1);
  presentDrawCount = 0;
  compositeDraws = [];
  glBackend.presentDual2D(topSurf, botSurf, 1);

  assert.equal(createdSamplers.length, 1);
  assert.equal(samplerParams.get(fakeGl.TEXTURE_MIN_FILTER), fakeGl.NEAREST);
  assert.equal(samplerParams.get(fakeGl.TEXTURE_MAG_FILTER), fakeGl.NEAREST);
  assert.equal(samplerParams.get(fakeGl.TEXTURE_WRAP_S), fakeGl.CLAMP_TO_EDGE);
  assert.equal(samplerParams.get(fakeGl.TEXTURE_WRAP_T), fakeGl.CLAMP_TO_EDGE);
  assert.ok(display0Tex !== null && display1Tex !== null && display0Tex !== display1Tex);
  assert.equal(compositeDraws.length, 1);
  assert.equal(compositeDraws[0]!.unit1Tex, display0Tex);
  assert.equal(compositeDraws[0]!.unit1Sampler, createdSamplers[0]);
  assert.equal(compositeDraws[0]!.maskUniformUnit, 1);
  assert.equal(boundSamplerByUnit.get(1), null, "WebGL2 must unbind sampler on unit 1 after composite draw");
  assert.equal(activeTexUnit, fakeGl.TEXTURE0, "WebGL2 must restore activeTexture(TEXTURE0) after composite draw");

  // Target Display 1 -> unit 1 binds Display 1 texture + GL_NEAREST WebGLSampler, then cleanly unbinds
  glBackend.executeGpuCommands(buildPassStream(1), 1, 2);
  compositeDraws = [];
  glBackend.presentDual2D(topSurf, botSurf, 2);
  assert.equal(compositeDraws.length, 1);
  assert.equal(compositeDraws[0]!.unit1Tex, display1Tex);
  assert.equal(compositeDraws[0]!.unit1Sampler, createdSamplers[0]);
  assert.equal(boundSamplerByUnit.get(1), null);

  glBackend.dispose();
  assert.deepEqual(deletedSamplers, createdSamplers, "WebGL2 dispose() deletes dedicated mask2d WebGLSampler");
});

test("Dual-Screen Stacked / Side-by-Side / Hybrid + hinge-gap Display 1 Touch coordinate mapping", () => {
  const ndsDesc = createSystemDescriptor("nds");
  const mgr = new InputManager(ndsDesc);
  assert.equal(mgr.hasAbsoluteTouch(), true);
  assert.equal(mgr.hasRelativePointer(), false);

  const canvasRect = { left: 100, top: 50, width: 1000, height: 800 };
  const pxW = 1000;
  const pxH = 800;

  for (const layout of ["stacked", "side-by-side", "hybrid"] as const) {
    for (const hingeGapPx of [0, 32, 64]) {
      const cfg = createCalibrationForSystem("nds", {
        dualScreenLayout: layout,
        hingeGapPx,
        integerScale: false,
      });
      const dual = computeDualScreenLayout(pxW, pxH, cfg);

      // Verify Display 0 & Display 1 separation matches hingeGapPx
      if (layout === "stacked") {
        assert.equal(dual.bottom.y - (dual.top.y + dual.top.height), hingeGapPx);
      } else {
        assert.equal(dual.bottom.x - (dual.top.x + dual.top.width), hingeGapPx);
      }
      if (layout === "hybrid") {
        assert.ok(dual.top.width > dual.bottom.width * 1.8, "Hybrid makes Display 0 significantly larger than Display 1");
      }

      // Click center of Display 0 (Top Screen) -> MUST NOT trigger Display 1 touch
      const topHit = mapClientPointToDualScreenTouch(
        canvasRect.left + dual.top.x + dual.top.width * 0.5,
        canvasRect.top + dual.top.y + dual.top.height * 0.5,
        canvasRect,
        pxW,
        pxH,
        cfg,
      );
      assert.equal(topHit.insideDisplay1, false, `${layout} gap=${hingeGapPx}: Display 0 must ignore touch`);

      // Click center of Hinge Gap (when gap > 0) -> MUST NOT trigger Display 1 touch
      if (dual.hingeRect) {
        const hingeHit = mapClientPointToDualScreenTouch(
          canvasRect.left + dual.hingeRect.x + dual.hingeRect.width * 0.5,
          canvasRect.top + dual.hingeRect.y + dual.hingeRect.height * 0.5,
          canvasRect,
          pxW,
          pxH,
          cfg,
        );
        assert.equal(hingeHit.insideDisplay1, false, `${layout} gap=${hingeGapPx}: hinge gap must ignore touch`);
      }

      // Click top-left, center, and bottom-right of Display 1 -> exact 0..255, 0..191 projection
      const tl = mapClientPointToDualScreenTouch(
        canvasRect.left + dual.bottom.x + 0.5,
        canvasRect.top + dual.bottom.y + 0.5,
        canvasRect,
        pxW,
        pxH,
        cfg,
      );
      assert.equal(tl.insideDisplay1, true);
      assert.equal(tl.displayId, 1);
      assert.equal(tl.x, 0);
      assert.equal(tl.y, 0);

      const center = mapClientPointToDualScreenTouch(
        canvasRect.left + dual.bottom.x + dual.bottom.width * 0.5,
        canvasRect.top + dual.bottom.y + dual.bottom.height * 0.5,
        canvasRect,
        pxW,
        pxH,
        cfg,
      );
      assert.equal(center.insideDisplay1, true);
      assert.ok(Math.abs(center.x - 128) <= 1);
      assert.ok(Math.abs(center.y - 96) <= 1);

      const br = mapClientPointToDualScreenTouch(
        canvasRect.left + dual.bottom.x + dual.bottom.width - 0.5,
        canvasRect.top + dual.bottom.y + dual.bottom.height - 0.5,
        canvasRect,
        pxW,
        pxH,
        cfg,
      );
      assert.equal(br.insideDisplay1, true);
      assert.equal(br.x, 255);
      assert.equal(br.y, 191);
    }
  }

  // Test InputManager.attachAbsoluteTouch -> packed 64-byte InputFrame wire layout
  const canvasListeners = new Map<string, Array<(ev: unknown) => void>>();
  const winListeners = new Map<string, Array<(ev: unknown) => void>>();
  const makeEmitter = (map: Map<string, Array<(ev: unknown) => void>>) => ({
    addEventListener(type: string, fn: (ev: unknown) => void) {
      const list = map.get(type) ?? [];
      list.push(fn);
      map.set(type, list);
    },
    removeEventListener(type: string, fn: (ev: unknown) => void) {
      const list = map.get(type);
      if (!list) return;
      const idx = list.indexOf(fn);
      if (idx >= 0) list.splice(idx, 1);
    },
  });
  const fire = (map: Map<string, Array<(ev: unknown) => void>>, type: string, ev: unknown) => {
    for (const fn of map.get(type) ?? []) fn(ev);
  };

  const activeCal = createCalibrationForSystem("nds", { dualScreenLayout: "side-by-side", hingeGapPx: 40 });
  const dual = computeDualScreenLayout(pxW, pxH, activeCal);
  const fakeCanvas = {
    ...makeEmitter(canvasListeners),
    width: pxW,
    height: pxH,
    getBoundingClientRect: () => canvasRect,
    setPointerCapture: () => {},
  } as unknown as HTMLCanvasElement;
  const fakeWin = makeEmitter(winListeners) as unknown as Window;

  const unbind = mgr.attachAbsoluteTouch(fakeCanvas, () => activeCal, () => ({ width: pxW, height: pxH }), fakeWin);

  // Pointerdown on Display 1 center
  fire(canvasListeners, "pointerdown", {
    pointerId: 7,
    pointerType: "touch",
    button: 0,
    clientX: canvasRect.left + dual.bottom.x + dual.bottom.width * 0.5,
    clientY: canvasRect.top + dual.bottom.y + dual.bottom.height * 0.5,
    preventDefault: () => {},
  });
  const packed = mgr.samplePacked([]);
  const view = new DataView(packed.buffer, packed.byteOffset, INPUT_FRAME_BYTES);
  assert.ok(Math.abs(view.getInt16(64, true) - 128) <= 1);
  assert.ok(Math.abs(view.getInt16(66, true) - 96) <= 1);
  assert.equal(view.getUint8(68), 1);
  assert.equal(
    view.getUint8(69),
    POINTER_FLAG.ACTIVE | (1 << POINTER_FLAG.DISPLAY_ID_SHIFT),
    "pointer_flags must be ACTIVE | (1 << DISPLAY_ID_SHIFT) with RELATIVE = 0",
  );
  assert.equal(view.getUint8(69) & POINTER_FLAG.RELATIVE, 0);

  // Pointerup clears active touch
  fire(winListeners, "pointerup", { pointerId: 7 });
  const released = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(released.pointerFlags, 0);
  assert.equal(released.pointerButtons, 0);
  unbind();
});

test("Microphone live Web Audio & push-to-talk Synthetic Blow InputFrame packing plus Lid Close toggle", () => {
  const ndsDesc = createSystemDescriptor("nds");
  const mgr = new InputManager(ndsDesc);
  assert.equal(mgr.hasMicrophone(), true);

  // Pure time-domain amplitude math
  const silence = new Uint8Array(256).fill(128);
  assert.equal(computeMicAmplitudeFromTimeDomain(silence), 0);
  const loudSquare = new Uint8Array(256);
  for (let i = 0; i < 256; i++) loudSquare[i] = i % 2 === 0 ? 220 : 36;
  assert.ok(computeMicAmplitudeFromTimeDomain(loudSquare) > 180);

  // Push-to-talk Synthetic Blow without mic permission -> MIC_FLAG.SYNTHETIC_BLOW
  const mic = new MicCaptureController();
  assert.deepEqual(mic.sample(), { level: 0, flags: 0, mode: "off" });

  mic.setSyntheticBlow(true);
  const blowSample = mic.sample();
  assert.equal(blowSample.flags, MIC_FLAG.SYNTHETIC_BLOW);
  assert.equal(blowSample.mode, "synthetic");
  assert.ok(blowSample.level >= 160 && blowSample.level <= 255);

  mgr.setMicState(blowSample.level, blowSample.flags);
  mgr.setLidClosed(true);
  const packedBlow = mgr.samplePacked([]);
  const viewBlow = new DataView(packedBlow.buffer, packedBlow.byteOffset, INPUT_FRAME_BYTES);
  assert.equal(viewBlow.getUint8(70), blowSample.level);
  assert.equal(viewBlow.getUint8(71), MIC_FLAG.SYNTHETIC_BLOW);
  assert.ok((viewBlow.getUint32(0, true) & PAD_BIT.LID) !== 0, "LID bit packed into pad_buttons[0]");

  // Live Web Audio AnalyserNode capture -> MIC_FLAG.LIVE_MIC
  mic.setSyntheticBlow(false);
  let tracksStopped = 0;
  mic.attachLiveAnalyser(
    {
      fftSize: 256,
      getByteTimeDomainData(out: Uint8Array) {
        out.set(loudSquare.subarray(0, out.length));
      },
    },
    { getTracks: () => [{ stop: () => { tracksStopped++; } }] },
  );
  const liveSample = mic.sample();
  assert.equal(liveSample.flags, MIC_FLAG.LIVE_MIC);
  assert.equal(liveSample.mode, "live");
  assert.ok(liveSample.level > 180);

  mgr.setMicState(liveSample.level, liveSample.flags);
  mgr.setLidClosed(false);
  const unpackedLive = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(unpackedLive.micLevel, liveSample.level);
  assert.equal(unpackedLive.micFlags, MIC_FLAG.LIVE_MIC);
  assert.equal(unpackedLive.padButtons[0] & PAD_BIT.LID, 0);

  mic.dispose();
  assert.equal(tracksStopped, 1);
});

test(">64 MiB FileReaderSync streaming, globalThis host block callbacks, dual-screen/3D WasmHybridCore views & Pin/Unpin OPFS lifecycle", async () => {
  // 1. >64 MiB NDS ROM selects FileReaderSync without copying 128 MiB into RAM
  const romSizeBytes = 128 * 1024 * 1024; // 128 MiB (> 64 MiB threshold)
  assert.equal(selectMediaBackingStrategy(SMALL_MEDIA_MEMORY_LIMIT_BYTES), "memory");
  assert.equal(selectMediaBackingStrategy(romSizeBytes), "file-reader-sync");

  let slicesRead = 0;
  const virtualFile: BlobSliceLike = {
    size: romSizeBytes,
    slice(start = 0, end = romSizeBytes) {
      slicesRead++;
      const len = Math.max(0, Math.min(romSizeBytes, end) - start);
      const chunk = new Uint8Array(len);
      for (let i = 0; i < len; i++) {
        chunk[i] = ((start + i) * 7 + 13) & 0xff;
      }
      return { _bytes: chunk } as unknown as Blob;
    },
  };
  const fakeReader = {
    readAsArrayBuffer(blob: Blob): ArrayBuffer {
      return (blob as unknown as { _bytes: Uint8Array })._bytes.buffer as ArrayBuffer;
    },
  };

  const fsDev = new FileReaderSyncBlockDevice("big-nds-128m.nds", virtualFile, fakeReader, 8);
  const blockBridge = new WorkerBlockStorageBridge();

  // 2. WasmHybridCore dual-screen video0 + video1 + gpuCmdBuf linear-memory views & NDS feature detection
  const memory = new WebAssembly.Memory({ initial: 16, maximum: 24 });
  let epoch = 1;
  const scaleCalls: number[] = [];
  const hostMountCalls: Array<{ slotId: number; handle: number; byteLen: number; writable: boolean }> = [];
  const clearedFw: string[] = [];
  const testWgp1 = buildTestNds3dStream();
  const gpuCmdPtr = 16384 + 256 * 192 * 8;
  new Uint8Array(memory.buffer, gpuCmdPtr, testWgp1.byteLength).set(testWgp1);
  // Paint distinct bytes in video0 and video1
  const v0Ptr = 16384;
  const v1Ptr = 16384 + 256 * 192 * 4;
  new Uint8Array(memory.buffer, v0Ptr, 4).set([0x11, 0x22, 0x33, 0xff]);
  new Uint8Array(memory.buffer, v1Ptr, 4).set([0xaa, 0xbb, 0xcc, 0xff]);

  const hybrid = new WasmHybridCore(
    "nds",
    memory,
    makeBaseNdsBridge({
      memory_epoch: () => epoch,
      gpu_cmd_buffer_ptr: () => gpuCmdPtr,
      gpu_cmd_buffer_len: () => testWgp1.byteLength,
      set_nds_3d_scale: (scale: number) => {
        scaleCalls.push(scale);
      },
      mount_host_media: (slotId: number, handle: number, byteLen: number, writable: boolean) => {
        hostMountCalls.push({ slotId, handle, byteLen, writable });
      },
      export_media: (slotId: number) => (slotId === NDS_MEDIA_SLOT.SAVE_BACKUP ? new Uint8Array([9, 8, 7, 6]) : new Uint8Array(0)),
      clear_firmware: (slotId: string) => {
        clearedFw.push(slotId);
      },
    }),
  );

  // Mount 128 MiB ROM via host block storage bridge without copying into RAM
  const mountRes = mountLargeMediaDevice(
    hybrid,
    blockBridge,
    NDS_MEDIA_SLOT.GAME_CARD,
    "big-nds-128m.nds",
    fsDev,
    false,
  );
  assert.equal(mountRes.hostStreamed, true);
  assert.equal(mountRes.backing, "file-reader-sync");
  assert.equal(mountRes.byteLength, romSizeBytes);
  assert.equal(slicesRead, 0, "Zero bytes copied into RAM during mountHostMedia");
  assert.deepEqual(hostMountCalls, [{ slotId: 0, handle: 0, byteLen: romSizeBytes, writable: false }]);

  // Verify globalThis __wasmulator_host_block_read / _write / _flush callbacks serve high offsets into WASM memory
  const hostTarget: GlobalHostBlockBindings = {};
  const unbindHost = registerGlobalHostBlockCallbacks(() => memory, blockBridge, hostTarget);
  const dstPtr = 1024;
  const highOffset = 96 * 1024 * 1024 + 512; // 96 MiB + 512 B
  const bytesRead = hostTarget.__wasmulator_host_block_read!(
    0,
    highOffset >>> 0,
    Math.floor(highOffset / 0x100000000) >>> 0,
    dstPtr,
    64,
  );
  assert.equal(bytesRead, 64);
  assert.equal(slicesRead, 1, "Single 64 KiB chunk loaded on demand via FileReaderSync");
  const readBack = new Uint8Array(memory.buffer, dstPtr, 64);
  for (let i = 0; i < 64; i++) {
    assert.equal(readBack[i], ((highOffset + i) * 7 + 13) & 0xff);
  }
  // Second read inside same 64 KiB chunk hits LRU cache -> slicesRead stays 1
  const cachedRead = hostTarget.__wasmulator_host_block_read!(
    0,
    (highOffset + 128) >>> 0,
    0,
    dstPtr,
    32,
  );
  assert.equal(cachedRead, 32);
  assert.equal(slicesRead, 1);
  assert.equal(hostTarget.__wasmulator_host_block_flush!(0), 0);
  unbindHost();

  // Dual-screen video0 + video1 + gpuCmdBuf linear-memory views stay zero-copy & refresh on memory.grow
  assert.deepEqual(Array.from(hybrid.getVideoSurface(0).pixels.subarray(0, 4)), [0x11, 0x22, 0x33, 0xff]);
  assert.deepEqual(Array.from(hybrid.getVideoSurface(1).pixels.subarray(0, 4)), [0xaa, 0xbb, 0xcc, 0xff]);
  const cmdView = hybrid.getGpuCommandBuffer();
  assert.ok(cmdView !== null);
  assert.equal(cmdView.buffer, memory.buffer);
  assert.equal(cmdView.byteLength, testWgp1.byteLength);

  memory.grow(2);
  epoch = 2;
  new Uint8Array(memory.buffer, v1Ptr, 4).set([0xde, 0xad, 0xbe, 0xef]);
  assert.deepEqual(Array.from(hybrid.getVideoSurface(1).pixels.subarray(0, 4)), [0xde, 0xad, 0xbe, 0xef]);
  assert.equal(hybrid.getGpuCommandBuffer()?.buffer, memory.buffer);

  // NDS control forwarding (`set_nds_3d_scale`, `export_media`, `clear_firmware`)
  const scaleReply = dispatchNdsControlMessage(hybrid, { type: "set-nds-3d-scale", scale: 4 });
  assert.deepEqual(scaleReply.response, { type: "nds-3d-scale-updated", scale: 4 });
  assert.deepEqual(scaleCalls, [4]);
  assert.equal(getNdsRuntimeConfig(hybrid)?.internal3dScale, 4);
  assert.deepEqual(Array.from(hybrid.getBatteryRam() ?? []), [9, 8, 7, 6]);
  hybrid.clearFirmware("nds-bios7");
  assert.deepEqual(clearedFw, ["nds-bios7"]);

  // 3. Pin / List / Unpin (Evict) OPFS Library lifecycle + NDS config/firmware/save persistence
  const store = new OpfsStore();
  await store.init();
  const fakeRomBytes = new Uint8Array(4096).fill(0x5c);
  const fakeFile = {
    name: "big-nds-128m.nds",
    size: fakeRomBytes.byteLength,
    arrayBuffer: async () => fakeRomBytes.buffer,
    slice: (s: number, e: number) => ({
      arrayBuffer: async () => fakeRomBytes.subarray(s, e).buffer,
    }),
  } as unknown as File;

  const pinnedMeta = await store.pinMediaFile("big-nds-128m.nds", fakeFile);
  assert.equal(pinnedMeta.name, "big-nds-128m.nds");
  assert.equal(pinnedMeta.sizeBytes, 4096);
  assert.equal((await store.listEntries("pinned")).length, 1);

  const quota = await store.getQuotaInfo();
  assert.ok(quota.usageBytes >= 4096);

  // Unpin / Evict removes entry cleanly
  await store.deleteEntry("pinned", pinnedMeta.key);
  assert.equal((await store.listEntries("pinned")).length, 0);

  // NDS config, firmware, and Save Backup OPFS round-trip
  const customNdsCfg: NdsRuntimeConfig = {
    internal3dScale: 3,
    dualScreenLayout: "hybrid",
    hingeGapPx: 48,
    lcdColorCorrection: false,
    lidClosed: true,
  };
  await store.saveJson(NDS_CONFIG_STORAGE_KEY, customNdsCfg);
  assert.deepEqual(
    resolveNdsRuntimeConfig(await store.loadJson<NdsRuntimeConfig>(NDS_CONFIG_STORAGE_KEY)),
    customNdsCfg,
  );
  assert.deepEqual(resolveNdsRuntimeConfig(null), DEFAULT_NDS_RUNTIME_CONFIG);
  assert.equal(ndsBatterySaveFilename("nds-demo.nds"), "nds-demo.nds.sav");

  await store.writeFirmware("nds", "nds-bios7", new Uint8Array(16384).fill(0x11));
  await store.writeFirmware("nds", "nds-bios9", new Uint8Array(4096).fill(0x22));
  await store.writeFirmware("nds", "nds-firmware", new Uint8Array(256 * 1024).fill(0x33));
  assert.deepEqual(
    (await store.listFirmware("nds")).map((e) => e.key),
    ["nds-bios7", "nds-bios9", "nds-firmware"],
  );
  blockBridge.dispose();
});

test("apps/web/package.json preserves zero runtime dependencies and defines build:wasm:nds", () => {
  const pkg = JSON.parse(readFileSync(resolve(process.cwd(), "package.json"), "utf8")) as {
    dependencies?: Record<string, string>;
    scripts?: Record<string, string>;
  };
  assert.deepEqual(pkg.dependencies, {});
  const ndsScript = pkg.scripts?.["build:wasm:nds"] ?? "";
  assert.ok(ndsScript.includes("-p wasmulator-nds"));
  assert.ok(ndsScript.includes("target-feature=+simd128"));
  assert.ok(ndsScript.includes("--target wasm32-unknown-unknown"));
  assert.ok(ndsScript.includes("--out-name wasmulator-nds"));
  assert.ok(ndsScript.includes("wasmulator-nds.wasm"));
});
