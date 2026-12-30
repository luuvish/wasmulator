// SPDX-License-Identifier: MIT
// Comprehensive Phase 9 Wave 1 PC Engine / TurboGrafx-16, SuperGrafx & CD-ROM² Web Runtime tests:
// - Locked PCE SystemDescriptor contract (SystemId.Pce=9, slug "pce", 59.8636 Hz, 512x242 max 4:3,
//   4P Multitap pads, HuCard/CD-ROM²/2 KiB BRAM slots, optional BYO pce-syscard with HLE CD boot stub)
// - Dynamic 256 / 341 / 512 px x 224-242 px calibration (4:3 DAR default, 1:1 PAR toggle,
//   overscan crop on 240p/242p -> 224 lines), VCE 9-bit RGB vs Composite & WebGL2/WebGPU texture reuse
// - Pure worker control module (`pce-control.ts`) & `WasmHybridCore("pce")` contract
//   (`set_pce_profile`, `set_pce_video_options`, `set_pce_pad_mode`, BYO `pce-syscard`, 2 KiB BRAM)
// - `MockCore("pce")` lifecycle (WMLT/WMOV `SystemId.Pce=9`, VCE RGB/Composite, 16-sprite limit,
//   2-button/6-button Avenue Pad 6 + Turbo I/II, 4P Multitap, BRAM dirty tracking, Raw RAM cheats)
// - HuCard (`.pce`, `.sgx`), Optical CD-ROM² (`.cue`, `.bin`, `.chd` >64 MiB FileReaderSync + 64 KiB LRU +
//   Pin to OPFS + host block callbacks), 2 KiB BRAM OPFS persistence (2s debounce + BroadcastChannel lock)
// - 4P Multitap 128B InputFrame packing & neutral MIT SVG virtual touch pad (2-button <-> 6-button switch)
// - Raw RAM cheats & PCE format hints/placeholders
// - Pure Vanilla TS `apps/web/package.json` invariants (`dependencies: {}`, `build:wasm:pce`).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  getCheatFormatHint,
  getCheatPlaceholder,
  parseCheatCode,
  validateCheatCode,
} from "../src/abi/cheats.js";
import {
  BUTTON_BITS,
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  packInputFrame,
  PAD_BIT,
  padButtonBit,
  unpackInputFrame,
} from "../src/abi/input-frame.js";
import { createSystemDescriptor, MockCore } from "../src/abi/mock-core.js";
import {
  decodeWmlt,
  decodeWmov,
  encodeWmov,
} from "../src/abi/rewind-and-containers.js";
import {
  DEFAULT_PCE_PAD_CONFIG,
  DEFAULT_PCE_RUNTIME_CONFIG,
  DEFAULT_PCE_VIDEO_OPTIONS,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  PCE_BRAM_SIZE_BYTES,
  PCE_DISPLAY_MAX_HEIGHT,
  PCE_DISPLAY_MAX_WIDTH,
  PCE_FIRMWARE_KEYS,
  PCE_FPS,
  PCE_HORIZONTAL_MODES,
  PCE_MEDIA_SLOT,
  PCE_SYSCARD_EXPECTED_SIZE_BYTES,
  SYSTEM_SLUGS,
  SystemId,
  systemIdFromSlug,
  systemSlugFromId,
  type PceHardwareProfile,
  type PceRuntimeConfig,
  type VideoSurfaceView,
} from "../src/abi/types.js";
import {
  normalizeRustDescriptor,
  registerGlobalHostBlockCallbacks,
  WasmHybridCore,
  type GlobalHostBlockBindings,
  type WasmBridgeMachineInstance,
} from "../src/abi/wasm-loader.js";
import { InputManager, type GamepadLike } from "../src/input/input-manager.js";
import {
  deriveVirtualPadLayout,
  DPAD_HIT_RECTS,
  renderVirtualPadSvgMarkup,
} from "../src/input/virtual-pad-svg.js";
import {
  applyPceCompositeColorSpaceRgb,
  computeDisplayViewport,
  createCalibrationForSystem,
  describeFramePresentation,
  describePceDotClockMode,
  pceVceGrb333ToRgb888,
} from "../src/renderer/calibration.js";
import { WebGl2Backend } from "../src/renderer/webgl2-backend.js";
import { WebGpuBackend } from "../src/renderer/webgpu-backend.js";
import {
  BLOCK_CACHE_CHUNK_BYTES,
  FileReaderSyncBlockDevice,
  OpfsSyncHandleBlockDevice,
  selectMediaBackingStrategy,
  SMALL_MEDIA_MEMORY_LIMIT_BYTES,
  WorkerBlockStorageBridge,
} from "../src/storage/block-storage.js";
import { DebouncedFlushController } from "../src/storage/debounced-flush.js";
import {
  isOpfsLockError,
  OpfsLockManager,
  type OpfsLockChannelLike,
} from "../src/storage/opfs-lock.js";
import {
  classifyFirmwareSlotStatus,
  createFormattedPceBram,
  hasPceBramHubmHeader,
  inspectPceMediaHeader,
  normalizePceBramBytes,
  OpfsStore,
  validatePceSysCardBytes,
} from "../src/storage/opfs-store.js";
import {
  formatPceFirmwareStatus,
  PCE_CONFIG_STORAGE_KEY,
  PCE_HLE_DEFAULT_BADGE,
  pceBramSaveFilename,
  resolvePceRuntimeConfig,
  shouldKeepActiveSystemForSharedOpticalMedia,
} from "../src/ui/shell-policy.js";
import { mountLargeMediaDevice } from "../src/worker/nds-control.js";
import {
  dispatchPceControlMessage,
  getPceRuntimeConfig,
  recommendedPceRewindStride,
} from "../src/worker/pce-control.js";
import { dispatchSnesControlMessage } from "../src/worker/snes-control.js";

function makeBasePceBridge(
  overrides: Partial<WasmBridgeMachineInstance> = {},
): WasmBridgeMachineInstance {
  return {
    descriptor_json: () =>
      JSON.stringify({
        display_name: "PCE / TG-16",
        native_fps_num: PCE_FPS.num,
        native_fps_den: PCE_FPS.den,
        supports_gpu_3d: false,
        supports_save_state: true,
        default_rewind_stride: 1,
      }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 4096,
    video_buffer_len: () => PCE_DISPLAY_MAX_WIDTH * PCE_DISPLAY_MAX_HEIGHT * 4,
    video_width: () => 256,
    video_height: () => 240,
    video_format: () => 0,
    video_field: () => 0,
    audio_buffer_ptr: () => 4096 + PCE_DISPLAY_MAX_WIDTH * PCE_DISPLAY_MAX_HEIGHT * 4,
    audio_buffer_capacity_samples: () => 256,
    audio_samples_written: () => 0,
    gpu_cmd_buffer_ptr: () => 0,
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
    debug_memory_regions_json: () => JSON.stringify([{ id: 0, size: 8192 }]),
    debug_read_memory: () => new Uint8Array(0),
    debug_write_memory: () => 0,
    ...overrides,
  };
}

function makeStandardPad(pressedIndices: readonly number[]): GamepadLike {
  const buttons = Array.from({ length: 17 }, (_, i) => {
    const pressed = pressedIndices.includes(i);
    return { pressed, value: pressed ? 1 : 0 };
  });
  return { buttons, axes: [0, 0, 0, 0] };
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

test("PCE SystemDescriptor & ABI match Phase 9 contract (SystemId.Pce=9, 59.8636 Hz, 512x242, 4P Multitap, HuCard/CD-ROM²/BRAM, pce-syscard)", () => {
  assert.equal(SystemId.Pce, 9);
  assert.equal(systemSlugFromId(SystemId.Pce), "pce");
  assert.equal(systemIdFromSlug("pce"), SystemId.Pce);
  assert.ok(SYSTEM_SLUGS.includes("pce"));
  assert.deepEqual(PCE_HORIZONTAL_MODES, [256, 341, 512]);
  assert.equal(PCE_BRAM_SIZE_BYTES, 2048);

  const desc = createSystemDescriptor("pce");
  assert.equal(desc.id, SystemId.Pce);
  assert.equal(desc.slug, "pce");
  assert.equal(desc.displayName, "PCE / TG-16");
  assert.equal(desc.nativeFpsNum, 21477272);
  assert.equal(desc.nativeFpsDen, 358770);
  assert.ok(Math.abs(desc.nativeFpsNum / desc.nativeFpsDen - 59.8636) < 0.001);
  assert.equal(desc.supportsGpu3d, false);
  assert.equal(desc.supportsSaveState, true);
  assert.equal(desc.defaultRewindStride, 1);

  // Primary VCE display: up to 512x242, 4:3 DAR, non-touch
  assert.equal(desc.displays.length, 1);
  assert.deepEqual(desc.displays[0], {
    id: 0,
    label: "VCE Output",
    maxWidth: 512,
    maxHeight: 242,
    parNum: 1,
    parDen: 1,
    aspectNum: 4,
    aspectDen: 3,
    touchCapable: false,
  });

  // 4P Multitap input ports (D-Pad, I-VI, Select, Run)
  assert.equal(desc.inputPorts.length, 4);
  const expectedBtns = ["UP", "DOWN", "LEFT", "RIGHT", "II", "I", "III", "IV", "V", "VI", "SELECT", "RUN"];
  for (let p = 0; p < 4; p++) {
    assert.equal(desc.inputPorts[p]!.portId, p);
    assert.deepEqual(desc.inputPorts[p]!.device, {
      kind: "gamepad",
      buttons: expectedBtns,
      axes: [],
    });
  }

  // Media slots: HuCard (.pce/.sgx), CD-ROM² Disc (.cue/.bin/.chd), 2 KiB BRAM (.brm/.sav)
  assert.equal(desc.mediaSlots.length, 3);
  assert.equal(desc.mediaSlots[0]!.slotId, PCE_MEDIA_SLOT.HUCARD);
  assert.deepEqual(desc.mediaSlots[0]!.extensions, [".pce", ".sgx"]);
  assert.equal(desc.mediaSlots[0]!.writable, false);

  assert.equal(desc.mediaSlots[1]!.slotId, PCE_MEDIA_SLOT.CDROM_DISC);
  assert.deepEqual(desc.mediaSlots[1]!.extensions, [".cue", ".bin", ".chd"]);
  assert.equal(desc.mediaSlots[1]!.writable, false);
  assert.equal(desc.mediaSlots[1]!.hotSwappable, true);

  assert.equal(desc.mediaSlots[2]!.slotId, PCE_MEDIA_SLOT.BRAM);
  assert.deepEqual(desc.mediaSlots[2]!.extensions, [".brm", ".sav"]);
  assert.equal(desc.mediaSlots[2]!.writable, true);

  // Extension detection & slot routing (unambiguous .pce/.sgx auto-detect; optical slots scoped to pce)
  assert.equal(detectSystemFromFilename("shooter.pce"), "pce");
  assert.equal(detectSystemFromFilename("SUPER.SGX"), "pce");
  assert.equal(detectMediaSlotForFilename("pce", "shooter.pce"), PCE_MEDIA_SLOT.HUCARD);
  assert.equal(detectMediaSlotForFilename("pce", "dualvdc.sgx"), PCE_MEDIA_SLOT.HUCARD);
  assert.equal(detectMediaSlotForFilename("pce", "disc.cue"), PCE_MEDIA_SLOT.CDROM_DISC);
  assert.equal(detectMediaSlotForFilename("pce", "track01.bin"), PCE_MEDIA_SLOT.CDROM_DISC);
  assert.equal(detectMediaSlotForFilename("pce", "cdgame.chd"), PCE_MEDIA_SLOT.CDROM_DISC);
  assert.equal(detectMediaSlotForFilename("pce", "backup.brm"), PCE_MEDIA_SLOT.BRAM);
  assert.equal(detectMediaSlotForFilename("pce", "backup.sav"), PCE_MEDIA_SLOT.BRAM);

  // Optional local BYO System Card slot (`pce-syscard`) with Clean-Room HLE CD boot stub available
  assert.deepEqual(PCE_FIRMWARE_KEYS, ["pce-syscard"]);
  assert.equal(desc.firmwareSlots.length, 1);
  assert.deepEqual(desc.firmwareSlots[0], {
    slotId: 0,
    key: "pce-syscard",
    label: "System Card ROM (Optional BYO · CD-ROM²)",
    required: false,
    hleAvailable: true,
    expectedSizeBytes: PCE_SYSCARD_EXPECTED_SIZE_BYTES,
    category: "bios",
  });

  // Rust PCE descriptor JSON normalization preserves slots & bios category
  const normalized = normalizeRustDescriptor(
    "pce",
    JSON.stringify({
      display_name: "PCE / TG-16",
      native_fps_num: 21477272,
      native_fps_den: 358770,
      displays: [
        {
          id: 0,
          label: "VCE Output",
          max_width: 512,
          max_height: 242,
          par_num: 1,
          par_den: 1,
          aspect_num: 4,
          aspect_den: 3,
          touch_capable: false,
        },
      ],
      media_slots: [
        { slot_id: 0, name: "HuCard", extensions: ["pce", "sgx"], writable: false, required: false },
        {
          slot_id: 1,
          name: "CD-ROM² Disc",
          extensions: ["cue", "bin", "chd"],
          writable: false,
          required: false,
          hot_swappable: true,
        },
        { slot_id: 2, name: "BRAM", extensions: ["brm", "sav"], writable: true, required: false },
      ],
      firmware_slots: [
        {
          slot_id: 0,
          id: "pce-syscard",
          display_name: "System Card ROM",
          required: false,
          hle_available: true,
          expected_size: 262144,
        },
      ],
    }),
  );
  assert.equal(normalized.id, SystemId.Pce);
  assert.equal(normalized.displays[0]!.maxWidth, 512);
  assert.equal(normalized.displays[0]!.maxHeight, 242);
  assert.deepEqual(normalized.mediaSlots[0]!.extensions, [".pce", ".sgx"]);
  assert.deepEqual(normalized.mediaSlots[1]!.extensions, [".cue", ".bin", ".chd"]);
  assert.equal(normalized.mediaSlots[1]!.hotSwappable, true);
  assert.equal(normalized.firmwareSlots[0]!.category, "bios");
  assert.equal(normalized.firmwareSlots[0]!.hleAvailable, true);
  assert.equal(normalized.firmwareSlots[0]!.expectedSizeBytes, 262144);
});

test("Dynamic 256 / 341 / 512 px x 224-242 px calibration (4:3 DAR default, 1:1 PAR, overscan crop), VCE color & GPU texture reuse", async () => {
  // 1. Default PCE calibration: 4:3 DAR, overscan crop OFF, LCD gamma OFF
  const pceCal43 = createCalibrationForSystem("pce");
  assert.equal(pceCal43.parMode, "4:3");
  assert.equal(pceCal43.overscanCrop, false);
  assert.equal(pceCal43.lcdColorCorrection, false);

  // All 3 VCE horizontal dot-clock modes (256 / 341 / 512) x (224 / 240 / 242) produce identical 4:3 DAR viewport
  const ref43 = computeDisplayViewport(1280, 720, 256, 240, pceCal43);
  assert.equal(ref43.width, 960);
  assert.equal(ref43.height, 720);
  assert.equal(ref43.x, 160);
  assert.equal(ref43.y, 0);
  assert.equal(ref43.uvMinY, 0);
  assert.equal(ref43.uvMaxY, 1);

  for (const w of [256, 341, 512] as const) {
    for (const h of [224, 232, 240, 242] as const) {
      const vp = computeDisplayViewport(1280, 720, w, h, pceCal43);
      assert.equal(vp.width, 960, `4:3 DAR width for ${w}x${h}`);
      assert.equal(vp.height, 720, `4:3 DAR height for ${w}x${h}`);
    }
  }

  // 2. Optional 1:1 PAR toggle differentiates 256px vs 341px vs 512px hi-res cleanly
  const pceCal11 = createCalibrationForSystem("pce", { parMode: "1:1" });
  const vp256 = computeDisplayViewport(1280, 720, 256, 240, pceCal11);
  const vp341 = computeDisplayViewport(1280, 720, 341, 240, pceCal11);
  const vp512 = computeDisplayViewport(1280, 720, 512, 240, pceCal11);
  assert.ok(Math.abs(vp256.width / vp256.height - 256 / 240) < 0.01);
  assert.ok(Math.abs(vp341.width / vp341.height - 341 / 240) < 0.01);
  assert.ok(vp341.width > vp256.width, "341px 7.16 MHz mode renders wider than 256px in 1:1 PAR");
  assert.equal(vp512.width, vp256.width, "512px 10.74 MHz hi-res resolves to 256 logical width without horizontal jump");

  // 3. Optional Overscan Crop toggle trims 240p (8px top/bottom) and 242p (9px top/bottom) -> 224 visible scanlines; 224p untouched
  const pceCalCrop = createCalibrationForSystem("pce", { overscanCrop: true });
  const crop240 = computeDisplayViewport(1280, 720, 341, 240, pceCalCrop);
  assert.ok(Math.abs(crop240.uvMinY - 8 / 240) < 1e-6);
  assert.ok(Math.abs(crop240.uvMaxY - 232 / 240) < 1e-6);

  const crop242 = computeDisplayViewport(1280, 720, 512, 242, pceCalCrop);
  assert.ok(Math.abs(crop242.uvMinY - 9 / 242) < 1e-6);
  assert.ok(Math.abs(crop242.uvMaxY - 233 / 242) < 1e-6);

  const crop224 = computeDisplayViewport(1280, 720, 256, 224, pceCalCrop);
  assert.equal(crop224.uvMinY, 0);
  assert.equal(crop224.uvMaxY, 1);

  // 4. Dot-clock mode classification & VCE 9-bit RGB / Composite helpers
  assert.equal(describePceDotClockMode(256).dotClockMhz, 5.37);
  assert.equal(describePceDotClockMode(341).dotClockMhz, 7.16);
  assert.equal(describePceDotClockMode(512).dotClockMhz, 10.74);

  assert.deepEqual(pceVceGrb333ToRgb888(0o000), [0, 0, 0]);
  assert.deepEqual(pceVceGrb333ToRgb888(0o777), [255, 255, 255]);
  assert.deepEqual(pceVceGrb333ToRgb888(0o070), [255, 0, 0]); // R=7, G=0, B=0
  assert.deepEqual(pceVceGrb333ToRgb888(0o700), [0, 255, 0]); // G=7, R=0, B=0
  assert.deepEqual(pceVceGrb333ToRgb888(0o007), [0, 0, 255]); // B=7, R=0, G=0

  assert.deepEqual(applyPceCompositeColorSpaceRgb(0, 0, 0), [0, 0, 0]);
  const [cr, cg, cb] = applyPceCompositeColorSpaceRgb(219, 109, 36);
  assert.ok(cr !== 219 || cg !== 109 || cb !== 36, "Composite color space shifts mid-tone chroma/gamma");

  const makeSurface = (w: number, h: number): VideoSurfaceView => ({
    displayId: 0,
    width: w,
    height: h,
    strideBytes: w * 4,
    format: "rgba8888",
    pixels: new Uint8Array(w * h * 4),
    interlacedField: "progressive",
  });
  const meta512 = describeFramePresentation(makeSurface(512, 242));
  assert.equal(meta512.isHiRes, true);
  assert.equal(meta512.logicalWidth, 256);
  assert.equal(meta512.logicalHeight, 242);

  // 5. Dynamic 256 -> 341 -> 512 -> 256 switching reuses GPU textures cleanly on WebGL2 & WebGPU
  let glCreateTex = 0;
  let glTexImage = 0;
  let glTexSubImage = 0;
  const fakeGl = {
    TEXTURE_2D: 0x0de1,
    TEXTURE0: 0x84c0,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    CLAMP_TO_EDGE: 0x812f,
    NEAREST: 0x2600,
    LINEAR: 0x2601,
    UNPACK_ALIGNMENT: 0x0cf5,
    UNPACK_ROW_LENGTH: 0x0cf2,
    RGBA8: 0x8058,
    RGBA: 0x1908,
    UNSIGNED_BYTE: 0x1401,
    COLOR_BUFFER_BIT: 0x4000,
    TRIANGLES: 0x0004,
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    FRAMEBUFFER: 0x8d40,
    DEPTH_TEST: 0x0b71,
    SCISSOR_TEST: 0x0c11,
    BLEND: 0x0be2,
    createVertexArray: () => ({}),
    createTexture: () => ({ id: ++glCreateTex }),
    bindTexture: () => {},
    bindFramebuffer: () => {},
    disable: () => {},
    texParameteri: () => {},
    pixelStorei: () => {},
    texImage2D: () => {
      glTexImage++;
    },
    texSubImage2D: () => {
      glTexSubImage++;
    },
    viewport: () => {},
    clearColor: () => {},
    clear: () => {},
    useProgram: () => {},
    bindVertexArray: () => {},
    activeTexture: () => {},
    uniform1i: () => {},
    uniform2f: () => {},
    uniform4f: () => {},
    uniform1ui: () => {},
    drawArrays: () => {},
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
    deleteVertexArray: () => {},
  };
  const glBackend = WebGl2Backend.create({
    width: 1280,
    height: 720,
    getContext: (k: string) => (k === "webgl2" ? fakeGl : null),
  } as unknown as HTMLCanvasElement);
  assert.ok(glBackend !== null);
  glBackend.setCalibration(pceCal43);
  const m256 = glBackend.present2D(makeSurface(256, 240), 1);
  const m341 = glBackend.present2D(makeSurface(341, 240), 2);
  const m512 = glBackend.present2D(makeSurface(512, 242), 3);
  // Repeat all 3 -> zero new allocations (texSubImage2D reuse!)
  const texCountBeforeRepeat = glCreateTex;
  glBackend.present2D(makeSurface(256, 240), 4);
  glBackend.present2D(makeSurface(341, 240), 5);
  glBackend.present2D(makeSurface(512, 242), 6);
  assert.equal(glCreateTex, texCountBeforeRepeat, "WebGL2 reuses cached 256/341/512 textures with zero churn");
  assert.equal(glTexImage, 3);
  assert.equal(glTexSubImage, 3);
  assert.equal(m256.viewportWidth, 960);
  assert.equal(m341.viewportWidth, 960);
  assert.equal(m512.viewportWidth, 960);
  glBackend.dispose();

  // WebGPU texture reuse check across 256 / 341 / 512
  let gpuTexCreated = 0;
  const gpuWritten: Array<readonly [number, number]> = [];
  const fakeDevice = {
    queue: {
      writeBuffer: () => {},
      writeTexture: (
        _dst: unknown,
        _data: unknown,
        _layout: unknown,
        size: readonly [number, number],
      ) => {
        gpuWritten.push(size);
      },
      submit: () => {},
    },
    createBuffer: () => ({ destroy: () => {} }),
    createSampler: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createShaderModule: () => ({}),
    createRenderPipeline: () => ({}),
    createTexture: () => {
      gpuTexCreated++;
      return { createView: () => ({}), destroy: () => {} };
    },
    createBindGroup: () => ({}),
    createCommandEncoder: () => ({
      beginRenderPass: () => ({
        setPipeline: () => {},
        setBindGroup: () => {},
        setViewport: () => {},
        draw: () => {},
        end: () => {},
      }),
      finish: () => ({}),
    }),
    destroy: () => {},
  };
  const g = globalThis as unknown as Record<string, unknown>;
  const prevNav = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const prevBuf = g.GPUBufferUsage;
  const prevTex = g.GPUTextureUsage;
  const prevStage = g.GPUShaderStage;
  try {
    Object.defineProperty(globalThis, "navigator", {
      value: {
        gpu: {
          getPreferredCanvasFormat: () => "bgra8unorm",
          requestAdapter: async () => ({ requestDevice: async () => fakeDevice }),
        },
      },
      configurable: true,
      writable: true,
    });
    g.GPUBufferUsage = { UNIFORM: 1, COPY_DST: 2 };
    g.GPUTextureUsage = { TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4 };
    g.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2 };

    const gpuBackend = await WebGpuBackend.create({
      width: 1280,
      height: 720,
      getContext: (k: string) =>
        k === "webgpu"
          ? { configure: () => {}, getCurrentTexture: () => ({ createView: () => ({}) }) }
          : null,
    } as unknown as HTMLCanvasElement);
    assert.ok(gpuBackend !== null);
    gpuBackend.setCalibration(pceCal43);
    gpuBackend.present2D(makeSurface(256, 224), 1);
    gpuBackend.present2D(makeSurface(341, 240), 2);
    gpuBackend.present2D(makeSurface(512, 242), 3);
    const createdBeforeRepeat = gpuTexCreated;
    gpuBackend.present2D(makeSurface(256, 224), 4);
    gpuBackend.present2D(makeSurface(341, 240), 5);
    gpuBackend.present2D(makeSurface(512, 242), 6);
    assert.equal(gpuTexCreated, createdBeforeRepeat, "WebGPU reuses cached 256/341/512 textures cleanly");
    assert.deepEqual(gpuWritten.slice(0, 3), [
      [256, 224],
      [341, 240],
      [512, 242],
    ]);
    gpuBackend.dispose();
  } finally {
    if (prevNav) Object.defineProperty(globalThis, "navigator", prevNav);
    g.GPUBufferUsage = prevBuf;
    g.GPUTextureUsage = prevTex;
    g.GPUShaderStage = prevStage;
  }
});

test("pce-control.ts & WasmHybridCore('pce') forward set_pce_profile, set_pce_video_options, set_pce_pad_mode, pce-syscard & 2 KiB BRAM", () => {
  const memory = new WebAssembly.Memory({ initial: 12, maximum: 16 });
  const profileCalls: string[] = [];
  const videoCalls: Array<{ colorSpace: string; spriteLimit: boolean }> = [];
  const padCalls: Array<{ mode: string; turboI: boolean; turboII: boolean }> = [];
  const rewindConfigCalls: Array<{ enabled: boolean; maxMb: number; stride: number }> = [];
  const fwCalls: Array<{ slotId: string; len: number }> = [];
  const clearedFwCalls: string[] = [];
  let bramStore = createFormattedPceBram();
  let mockRewindBytes = 0;
  let mockFrameNum = 0;
  let activeW = 256;
  let activeH = 240;

  const bridge = makeBasePceBridge({
    video_width: () => activeW,
    video_height: () => activeH,
    run_frame: () => {
      mockFrameNum += 1;
      mockRewindBytes += 4096;
      return 801;
    },
    frame_number: () => BigInt(mockFrameNum),
    rewind_memory_bytes: () => mockRewindBytes,
    set_pce_profile: (profile: string) => {
      profileCalls.push(profile);
      if (profile === "supergrafx" || profile === "arcade-card") {
        mockRewindBytes = 0;
        mockFrameNum = 0;
      }
    },
    set_pce_video_options: (colorSpace: string, spriteLimit: boolean) => {
      videoCalls.push({ colorSpace, spriteLimit });
    },
    set_pce_pad_mode: (mode: string, turboI: boolean, turboII: boolean) => {
      padCalls.push({ mode, turboI, turboII });
    },
    set_rewind_config: (enabled: boolean, maxMb: number, stride: number) => {
      rewindConfigCalls.push({ enabled, maxMb, stride });
    },
    mount_firmware: (slotId: string, bytes: Uint8Array) => {
      fwCalls.push({ slotId, len: bytes.byteLength });
    },
    clear_firmware: (slotId: string) => {
      clearedFwCalls.push(slotId);
    },
    mount_media: (slotId: number, bytes: Uint8Array, writable: boolean) => {
      if (slotId === PCE_MEDIA_SLOT.BRAM && writable) {
        bramStore = normalizePceBramBytes(bytes);
      }
    },
    export_media: (slotId: number) => {
      if (slotId === PCE_MEDIA_SLOT.BRAM) {
        return new Uint8Array(bramStore);
      }
      return new Uint8Array(0);
    },
  });

  const hybrid = new WasmHybridCore("pce", memory, bridge);
  assert.equal(hybrid.descriptor.id, SystemId.Pce);
  assert.deepEqual(getPceRuntimeConfig(hybrid), DEFAULT_PCE_RUNTIME_CONFIG);

  // Run 2 frames then verify profile switching across all 6 hardware profiles
  const neutral = new Uint8Array(INPUT_FRAME_BYTES);
  hybrid.runFrame(neutral);
  hybrid.runFrame(neutral);
  assert.equal(hybrid.getRewindStats().bufferedFrames, 2);

  const allProfiles: readonly PceHardwareProfile[] = [
    "auto",
    "pce",
    "supergrafx",
    "cdrom2",
    "super-cdrom2",
    "arcade-card",
  ];
  for (const profile of allProfiles) {
    const res = dispatchPceControlMessage(hybrid, { type: "set-pce-profile", profile });
    assert.equal(res.clearRewind, true);
    const expectedStride = profile === "arcade-card" ? 4 : 1;
    assert.equal(res.recommendedRewindStride, expectedStride);
    assert.equal(recommendedPceRewindStride(profile), expectedStride);
    assert.deepEqual(res.response, {
      type: "pce-profile-updated",
      profile,
      recommendedRewindStride: expectedStride,
    });
  }
  assert.deepEqual(profileCalls, allProfiles);
  assert.equal(hybrid.descriptor.defaultRewindStride, 4);
  assert.equal(hybrid.getRewindStats().stride, 4);
  assert.equal(hybrid.getRewindStats().bufferedFrames, 0);
  assert.deepEqual(rewindConfigCalls, [{ enabled: true, maxMb: 64, stride: 4 }]);

  // Switching back from arcade-card -> pce restores native rewind stride 1 on bridge & stats
  dispatchPceControlMessage(hybrid, { type: "set-pce-profile", profile: "pce" });
  assert.equal(hybrid.descriptor.defaultRewindStride, 1);
  assert.equal(hybrid.getRewindStats().stride, 1);
  assert.deepEqual(rewindConfigCalls, [
    { enabled: true, maxMb: 64, stride: 4 },
    { enabled: true, maxMb: 64, stride: 1 },
  ]);

  // VCE color space & 16-sprite/scanline limit forwarding
  const vid1 = dispatchPceControlMessage(hybrid, {
    type: "set-pce-video-options",
    options: { colorSpace: "composite", spriteLimit: false },
  });
  assert.deepEqual(vid1.response, {
    type: "pce-video-options-updated",
    options: { colorSpace: "composite", spriteLimit: false },
  });
  const vid2 = dispatchPceControlMessage(hybrid, {
    type: "set-pce-video-options",
    options: { colorSpace: "rgb", spriteLimit: true },
  });
  assert.deepEqual(vid2.response, {
    type: "pce-video-options-updated",
    options: { colorSpace: "rgb", spriteLimit: true },
  });
  assert.deepEqual(videoCalls, [
    { colorSpace: "composite", spriteLimit: false },
    { colorSpace: "rgb", spriteLimit: true },
  ]);

  // Controller mode (2-button vs 6-button Avenue Pad 6) & Turbo I/II toggles forwarding
  const pad1 = dispatchPceControlMessage(hybrid, {
    type: "set-pce-pad-mode",
    config: { mode: "6-button", turboI: true, turboII: false },
  });
  assert.deepEqual(pad1.response, {
    type: "pce-pad-mode-updated",
    config: { mode: "6-button", turboI: true, turboII: false },
  });
  const pad2 = dispatchPceControlMessage(hybrid, {
    type: "set-pce-pad-mode",
    config: { mode: "2-button", turboI: false, turboII: true },
  });
  assert.deepEqual(pad2.response, {
    type: "pce-pad-mode-updated",
    config: { mode: "2-button", turboI: false, turboII: true },
  });
  assert.deepEqual(padCalls, [
    { mode: "6-button", turboI: true, turboII: false },
    { mode: "2-button", turboI: false, turboII: true },
  ]);

  // Dynamic surface view across 256 / 341 / 512 x 224-242 over linear memory
  activeW = 341;
  activeH = 240;
  assert.equal(hybrid.getVideoSurface().pixels.byteLength, 341 * 240 * 4);
  activeW = 512;
  activeH = 242;
  assert.equal(hybrid.getVideoSurface().pixels.byteLength, 512 * 242 * 4);

  // BYO System Card (`pce-syscard`) mount/validate/clear
  const sysCard256k = new Uint8Array(262144).fill(0xea);
  const okFw = dispatchSnesControlMessage(hybrid, {
    type: "mount-firmware",
    slotKey: "pce-syscard",
    bytes: sysCard256k,
  });
  assert.equal(okFw.response?.type, "firmware-mounted");
  if (okFw.response?.type === "firmware-mounted") {
    assert.equal(okFw.response.ok, true);
  }
  // Invalid 100-byte file rejected cleanly
  const badFw = dispatchSnesControlMessage(hybrid, {
    type: "mount-firmware",
    slotKey: "pce-syscard",
    bytes: new Uint8Array(100),
  });
  assert.equal(badFw.response?.type, "firmware-mounted");
  if (badFw.response?.type === "firmware-mounted") {
    assert.equal(badFw.response.ok, false);
    assert.ok(badFw.response.error?.includes("System Card"));
  }
  dispatchSnesControlMessage(hybrid, { type: "clear-firmware", slotKey: "pce-syscard" });
  assert.deepEqual(fwCalls, [{ slotId: "pce-syscard", len: 262144 }]);
  assert.deepEqual(clearedFwCalls, ["pce-syscard"]);

  // 2 KiB BRAM load & export through WasmHybridCore
  const bram = createFormattedPceBram();
  bram[32] = 0x77;
  bram[2047] = 0x99;
  hybrid.loadBatteryRam(bram);
  const exported = hybrid.getBatteryRam();
  assert.ok(exported !== null);
  assert.equal(exported.byteLength, PCE_BRAM_SIZE_BYTES);
  assert.deepEqual(exported, bram);

  // Feature-detection safety when WASM bridge lacks optional PCE control exports
  const minimal = new WasmHybridCore("pce", memory, makeBasePceBridge());
  dispatchPceControlMessage(minimal, { type: "set-pce-profile", profile: "supergrafx" });
  dispatchPceControlMessage(minimal, {
    type: "set-pce-video-options",
    options: { colorSpace: "composite", spriteLimit: false },
  });
  dispatchPceControlMessage(minimal, {
    type: "set-pce-pad-mode",
    config: { mode: "6-button", turboI: true, turboII: true },
  });
  assert.equal(minimal.getPceProfile(), "supergrafx");
  assert.deepEqual(minimal.getPceVideoOptions(), { colorSpace: "composite", spriteLimit: false });
  assert.deepEqual(minimal.getPcePadConfig(), { mode: "6-button", turboI: true, turboII: true });
});

test("MockCore('pce') renders dynamic 256/341/512 modes, RGB vs Composite, 16-sprite limit, 2/6-btn Turbo, WMLT & WMOV (SystemId.Pce=9)", () => {
  const core = new MockCore("pce");
  const neutral = new Uint8Array(INPUT_FRAME_BYTES);

  // Default 256x240, auto profile resolves to pce -> supergrafx (.sgx) -> super-cdrom2 (disc)
  core.runFrame(neutral);
  assert.equal(core.getVideoSurface().width, 256);
  assert.equal(core.getVideoSurface().height, 240);
  assert.equal(core.getEffectivePceHardwareProfile(), "pce");

  core.mountMedia(PCE_MEDIA_SLOT.HUCARD, "dualvdc.sgx", new Uint8Array(32768));
  assert.equal(core.getEffectivePceHardwareProfile(), "supergrafx");
  core.ejectMedia(PCE_MEDIA_SLOT.HUCARD);
  core.mountMedia(PCE_MEDIA_SLOT.CDROM_DISC, "game.chd", new Uint8Array(1024));
  assert.equal(core.getEffectivePceHardwareProfile(), "super-cdrom2");
  core.setPceProfile("arcade-card");
  assert.equal(core.getEffectivePceHardwareProfile(), "arcade-card");
  assert.equal(core.descriptor.defaultRewindStride, 4);

  // Dynamic horizontal mode switching: 256 -> 341 -> 512 x 242
  core.setDisplayMode(341, 240);
  core.runFrame(neutral);
  assert.equal(core.getVideoSurface().width, 341);
  assert.equal(core.getVideoSurface().pixels.byteLength, 341 * 240 * 4);

  core.setDisplayMode(512, 242);
  core.runFrame(neutral);
  assert.equal(core.getVideoSurface().width, 512);
  assert.equal(core.getVideoSurface().height, 242);
  assert.equal(core.getVideoSurface().pixels.byteLength, 512 * 242 * 4);

  // VCE RGB vs Composite visibly transforms rendered pixels
  core.setDisplayMode(256, 240);
  core.setPceVideoOptions({ colorSpace: "rgb", spriteLimit: true });
  core.runFrame(neutral);
  const rgbSnap = new Uint8Array(core.getVideoSurface().pixels);

  core.setPceVideoOptions({ colorSpace: "composite", spriteLimit: true });
  core.runFrame(neutral);
  const compSnap = new Uint8Array(core.getVideoSurface().pixels);
  // Compare VCE palette swatch band (row 20, cols 16..240)
  let colorDiffs = 0;
  for (let x = 16; x < 240; x++) {
    const off = (20 * 256 + x) * 4;
    if (
      rgbSnap[off] !== compSnap[off] ||
      rgbSnap[off + 1] !== compSnap[off + 1] ||
      rgbSnap[off + 2] !== compSnap[off + 2]
    ) {
      colorDiffs++;
    }
  }
  assert.ok(colorDiffs > 50, "VCE Composite vs RGB must visibly alter rendered color band");

  // 16-sprite/scanline limit vs no-sprite-limit visibly alters sprites 16..19 on row 62
  core.setPceVideoOptions({ colorSpace: "rgb", spriteLimit: true });
  core.runFrame(neutral);
  const limitedSnap = new Uint8Array(core.getVideoSurface().pixels);

  core.setPceVideoOptions({ colorSpace: "rgb", spriteLimit: false });
  core.runFrame(neutral);
  const unlimitedSnap = new Uint8Array(core.getVideoSurface().pixels);

  const sprite17X = 8 + 17 * Math.max(10, Math.floor((256 - 16) / 20)) + 2;
  const sprOff = (62 * 256 + sprite17X) * 4;
  assert.ok(
    limitedSnap[sprOff] !== unlimitedSnap[sprOff] ||
      limitedSnap[sprOff + 1] !== unlimitedSnap[sprOff + 1],
    "Disabling 16-sprite limit must render sprites 17..20 on scanline",
  );

  // 2-button mode masks III-VI; 6-button Avenue Pad 6 passes III-VI; Turbo I/II toggles across frames
  const padFrame = createEmptyInputFrame();
  padFrame.padButtons[0] = PAD_BIT.A | PAD_BIT.B | PAD_BIT.X | PAD_BIT.Y | PAD_BIT.L | PAD_BIT.R;
  const padBytes = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(padFrame, padBytes);

  core.setPcePadConfig({ mode: "2-button", turboI: false, turboII: false });
  core.runFrame(padBytes);
  assert.equal(
    core.getPceLastEffectiveButtons()[0] & (PAD_BIT.X | PAD_BIT.Y | PAD_BIT.L | PAD_BIT.R),
    0,
    "2-button mode masks Avenue Pad 6 buttons III-VI",
  );

  core.setPcePadConfig({ mode: "6-button", turboI: true, turboII: true });
  const observedI = new Set<boolean>();
  const observedII = new Set<boolean>();
  for (let f = 0; f < 6; f++) {
    core.runFrame(padBytes);
    const eff = core.getPceLastEffectiveButtons()[0];
    assert.equal(
      eff & (PAD_BIT.X | PAD_BIT.Y | PAD_BIT.L | PAD_BIT.R),
      PAD_BIT.X | PAD_BIT.Y | PAD_BIT.L | PAD_BIT.R,
      "6-button mode exposes III-VI",
    );
    observedI.add((eff & PAD_BIT.A) !== 0);
    observedII.add((eff & PAD_BIT.B) !== 0);
  }
  assert.equal(observedI.size, 2, "Turbo I modulates button I on/off across frames");
  assert.equal(observedII.size, 2, "Turbo II modulates button II on/off across frames");

  // WMLT SaveState round-trip carries SystemId.Pce (9)
  const saved = core.saveState();
  const decodedState = decodeWmlt(saved);
  assert.equal(decodedState.systemId, SystemId.Pce);
  core.runFrame(neutral);
  core.loadState(saved);

  // WMOV v2 movie round-trip carries SystemId.Pce (9)
  const movieBytes = encodeWmov({
    systemId: SystemId.Pce,
    flags: 0,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: new Uint8Array(0),
    frames: [padBytes, padBytes],
  });
  const decodedMovie = decodeWmov(movieBytes);
  assert.equal(decodedMovie.systemId, SystemId.Pce);
  assert.equal(decodedMovie.frames.length, 2);
});

test("PCE HuCard/CD-ROM² >64 MiB FileReaderSync + 64 KiB LRU + Pin to OPFS, 2 KiB BRAM OPFS persistence & BYO pce-syscard", async () => {
  // 1. HuCard (.pce/.sgx + 512B copier header) and Optical (.chd MComprHD / .cue / .bin) header inspection
  const hucardHeadered = inspectPceMediaHeader("game.pce", new Uint8Array(64), 32768 + 512);
  assert.equal(hucardHeadered.format, "hucard");
  assert.equal(hucardHeadered.hasCopierHeader, true);
  assert.equal(hucardHeadered.isOptical, false);

  const sgx = inspectPceMediaHeader("battle.sgx", new Uint8Array(64), 524288);
  assert.equal(sgx.format, "supergrafx");
  assert.equal(sgx.hasCopierHeader, false);
  assert.equal(sgx.isOptical, false);

  const chdMagic = new Uint8Array([0x4d, 0x43, 0x6f, 0x6d, 0x70, 0x72, 0x48, 0x44, 0, 0, 0, 0]);
  const chdInfo = inspectPceMediaHeader("cdrom2.chd", chdMagic, 450 * 1024 * 1024);
  assert.equal(chdInfo.format, "chd");
  assert.equal(chdInfo.isOptical, true);
  assert.equal(inspectPceMediaHeader("disc.cue", new Uint8Array(16)).format, "cue");
  assert.equal(inspectPceMediaHeader("track02.bin", new Uint8Array(16)).format, "bin");

  // 2. Optical CD-ROM² >64 MiB streaming via FileReaderSync + 64 KiB LRU + globalThis host callbacks + OPFS Pin
  const virtualDiscSize = 512 * 1024 * 1024; // 512 MiB Super CD-ROM² .chd/.bin
  assert.equal(selectMediaBackingStrategy(SMALL_MEDIA_MEMORY_LIMIT_BYTES), "memory");
  assert.equal(selectMediaBackingStrategy(virtualDiscSize), "file-reader-sync");

  let readerCalls = 0;
  const fakeLargeFile = {
    size: virtualDiscSize,
    slice(start = 0, end = virtualDiscSize) {
      const len = Math.max(0, end - start);
      const chunk = new Uint8Array(len);
      for (let i = 0; i < len; i++) {
        chunk[i] = ((start + i) * 7 + 3) & 0xff;
      }
      return { _bytes: chunk } as unknown as Blob;
    },
  };
  const fakeSyncReader = {
    readAsArrayBuffer(blob: Blob): ArrayBuffer {
      readerCalls++;
      return (blob as unknown as { _bytes: Uint8Array })._bytes.slice().buffer;
    },
  };

  const discDev = new FileReaderSyncBlockDevice("super-cd.chd", fakeLargeFile, fakeSyncReader);
  const blockBridge = new WorkerBlockStorageBridge();
  const hostMountCalls: Array<{ slotId: number; handle: number; byteLen: number; writable: boolean }> = [];
  const memory = new WebAssembly.Memory({ initial: 12, maximum: 16 });
  const hybrid = new WasmHybridCore(
    "pce",
    memory,
    makeBasePceBridge({
      mount_host_media: (slotId, handle, byteLen, writable) => {
        hostMountCalls.push({ slotId, handle, byteLen, writable });
      },
    }),
  );

  const mounted = mountLargeMediaDevice(
    hybrid,
    blockBridge,
    PCE_MEDIA_SLOT.CDROM_DISC,
    "super-cd.chd",
    discDev,
    false,
  );
  assert.equal(mounted.hostStreamed, true);
  assert.equal(mounted.backing, "file-reader-sync");
  assert.equal(mounted.byteLength, virtualDiscSize);
  assert.deepEqual(hostMountCalls, [
    { slotId: PCE_MEDIA_SLOT.CDROM_DISC, handle: PCE_MEDIA_SLOT.CDROM_DISC, byteLen: virtualDiscSize, writable: false },
  ]);

  // Verify globalThis synchronous host block callbacks read across 64 KiB LRU boundary with cache hit on repeat
  const bindings: GlobalHostBlockBindings = {};
  const restoreBindings = registerGlobalHostBlockCallbacks(() => memory, blockBridge, bindings);
  try {
    const readOffset = 256 * 1024 * 1024 + BLOCK_CACHE_CHUNK_BYTES - 16;
    const dstPtr = 2048;
    const bytesRead1 = bindings.__wasmulator_host_block_read!(
      PCE_MEDIA_SLOT.CDROM_DISC,
      readOffset >>> 0,
      Math.floor(readOffset / 0x100000000),
      dstPtr,
      64,
    );
    assert.equal(bytesRead1, 64);
    assert.equal(readerCalls, 2, "Cross-boundary read fetches exactly two 64 KiB chunks");
    const linearView = new Uint8Array(memory.buffer, dstPtr, 64);
    for (let i = 0; i < 64; i++) {
      assert.equal(linearView[i], ((readOffset + i) * 7 + 3) & 0xff);
    }
    // Second identical read served 100% from 64 KiB LRU cache (0 additional FileReaderSync reads)
    bindings.__wasmulator_host_block_read!(
      PCE_MEDIA_SLOT.CDROM_DISC,
      readOffset >>> 0,
      Math.floor(readOffset / 0x100000000),
      dstPtr,
      64,
    );
    assert.equal(readerCalls, 2);
  } finally {
    restoreBindings();
  }

  // Optional Pin to OPFS SyncAccessHandle backing
  const pinnedBacking = new Uint8Array(131072).fill(0x5c);
  const fakeSyncHandle = {
    getSize: () => pinnedBacking.byteLength,
    read: (buf: ArrayBufferView, opts?: { at?: number }) => {
      const at = opts?.at ?? 0;
      const dst = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
      const count = Math.min(dst.byteLength, Math.max(0, pinnedBacking.byteLength - at));
      dst.set(pinnedBacking.subarray(at, at + count), 0);
      return count;
    },
    write: () => 0,
    flush: () => {},
    close: () => {},
  } as unknown as FileSystemSyncAccessHandle;
  const pinnedDev = new OpfsSyncHandleBlockDevice("super-cd.chd", fakeSyncHandle, false);
  const pinnedMount = mountLargeMediaDevice(
    hybrid,
    blockBridge,
    PCE_MEDIA_SLOT.CDROM_DISC,
    "super-cd.chd",
    pinnedDev,
    false,
  );
  assert.equal(pinnedMount.backing, "opfs-sync-handle");
  assert.equal(pinnedMount.byteLength, 131072);
  blockBridge.dispose();

  // 3. 2 KiB BRAM OPFS persistence (2s debounced flush + multi-tab BroadcastChannel lock guard + HUBM header)
  const bramCore = new MockCore("pce");
  const initialBram = bramCore.getBatteryRam();
  assert.ok(initialBram !== null);
  assert.equal(initialBram.byteLength, PCE_BRAM_SIZE_BYTES);
  assert.equal(hasPceBramHubmHeader(initialBram), true);

  // Press RUN (START) to mutate BRAM byte 16 while preserving HUBM header
  const runIn = createEmptyInputFrame();
  runIn.padButtons[0] = PAD_BIT.START;
  const runBuf = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(runIn, runBuf);
  bramCore.runFrame(runBuf);
  assert.equal(bramCore.consumeBatteryDirty(), true);
  const updatedBram = bramCore.getBatteryRam()!;
  assert.equal(hasPceBramHubmHeader(updatedBram), true);
  assert.equal(updatedBram[16], 1);

  const store = new OpfsStore();
  await store.init();
  const bus = createInMemoryBroadcastBus();
  const tab1Locks = new OpfsLockManager(bus.createChannel);
  const tab2Locks = new OpfsLockManager(bus.createChannel);
  const mediaKey = "pce-super-cd.chd";
  const bramFileKey = pceBramSaveFilename(mediaKey);
  assert.equal(bramFileKey, "pce-super-cd.chd.brm");

  assert.equal((await tab1Locks.acquire(mediaKey, 30)).status, "owned");
  assert.equal((await tab2Locks.acquire(mediaKey, 30)).status, "read-only-conflict");
  assert.equal(tab2Locks.isReadOnly(mediaKey), true);
  assert.equal(isOpfsLockError({ name: "NoModificationAllowedError" }), true);

  const flusher = new DebouncedFlushController(async () => {
    if (tab1Locks.isReadOnly(mediaKey)) return;
    const data = bramCore.getBatteryRam();
    if (data) await store.writeBytes("saves", bramFileKey, data);
  }, 40);
  flusher.markDirty();
  await new Promise((r) => setTimeout(r, 80));
  flusher.dispose();

  const persistedBram = await store.readBytes("saves", bramFileKey);
  assert.ok(persistedBram !== null);
  assert.equal(persistedBram.byteLength, PCE_BRAM_SIZE_BYTES);
  const reloadedCore = new MockCore("pce");
  reloadedCore.loadBatteryRam(persistedBram);
  assert.equal(reloadedCore.getBatteryRam()![16], 1);
  assert.equal(hasPceBramHubmHeader(reloadedCore.getBatteryRam()!), true);
  tab1Locks.dispose();
  tab2Locks.dispose();

  // 4. Optional BYO System Card (`pce-syscard`) validation, OPFS persistence & Clean-Room HLE CD boot stub badge
  assert.equal(validatePceSysCardBytes("pce-syscard", new Uint8Array(131072)).ok, true);
  assert.equal(validatePceSysCardBytes("pce-syscard", new Uint8Array(262144)).ok, true);
  assert.equal(validatePceSysCardBytes("pce-syscard", new Uint8Array(262144 + 512)).ok, true);
  assert.equal(validatePceSysCardBytes("pce-syscard", new Uint8Array(0)).ok, false);
  assert.equal(validatePceSysCardBytes("pce-syscard", new Uint8Array(1234)).ok, false);

  const pceDesc = createSystemDescriptor("pce");
  assert.deepEqual(classifyFirmwareSlotStatus(pceDesc.firmwareSlots[0]!, false), {
    kind: "hle",
    label: "HLE",
  });
  assert.deepEqual(classifyFirmwareSlotStatus(pceDesc.firmwareSlots[0]!, true), {
    kind: "loaded",
    label: "Loaded",
  });

  const hleBadge = formatPceFirmwareStatus(new Set());
  assert.equal(hleBadge.mode, "hle");
  assert.equal(hleBadge.badgeText, PCE_HLE_DEFAULT_BADGE);
  assert.ok(hleBadge.badgeText.includes("Clean-Room HLE CD Boot Stub"));

  const byoBadge = formatPceFirmwareStatus(new Set(["pce-syscard"]));
  assert.equal(byoBadge.mode, "byo");
  assert.deepEqual(byoBadge.loadedKeys, ["pce-syscard"]);

  await store.writeFirmware("pce", "pce-syscard", new Uint8Array(131072).fill(0x42));
  assert.deepEqual(
    (await store.listFirmware("pce")).map((f) => f.key),
    ["pce-syscard"],
  );
  await store.deleteFirmware("pce", "pce-syscard");
  assert.equal(await store.readFirmware("pce", "pce-syscard"), null);

  // 5. PceRuntimeConfig OPFS settings round-trip
  const customCfg: PceRuntimeConfig = {
    hardwareProfile: "arcade-card",
    videoOptions: { colorSpace: "composite", spriteLimit: false },
    padConfig: { mode: "6-button", turboI: true, turboII: true },
  };
  await store.saveJson(PCE_CONFIG_STORAGE_KEY, customCfg);
  const loadedCfg = await store.loadJson<PceRuntimeConfig>(PCE_CONFIG_STORAGE_KEY);
  assert.deepEqual(resolvePceRuntimeConfig(loadedCfg), customCfg);
  assert.deepEqual(resolvePceRuntimeConfig(null), {
    hardwareProfile: "auto",
    videoOptions: DEFAULT_PCE_VIDEO_OPTIONS,
    padConfig: DEFAULT_PCE_PAD_CONFIG,
  });
});

test("PCE 4P Multitap InputFrame packing (D-Pad, I-VI, Run, Select) & neutral MIT SVG virtual pad (2-button vs 6-button Avenue Pad 6)", () => {
  // 1. Canonical padButtonBit mapping for PCE buttons
  assert.equal(padButtonBit("I"), BUTTON_BITS.A);
  assert.equal(padButtonBit("II"), BUTTON_BITS.B);
  assert.equal(padButtonBit("III"), BUTTON_BITS.X);
  assert.equal(padButtonBit("IV"), BUTTON_BITS.Y);
  assert.equal(padButtonBit("V"), BUTTON_BITS.L);
  assert.equal(padButtonBit("VI"), BUTTON_BITS.R);
  assert.equal(padButtonBit("SELECT"), BUTTON_BITS.SELECT);
  assert.equal(padButtonBit("RUN"), BUTTON_BITS.START);

  // 2. 4P Multitap via 128B InputFrame (keyboard P1/P2 + 4 Web Gamepads P1-P4)
  const pceDesc = createSystemDescriptor("pce");
  const mgr = new InputManager(pceDesc);
  assert.equal(mgr.getBindings().ports.length, 4);
  assert.equal(mgr.hasAnalogStick(), false);

  // Keyboard P1 presses I, III, VI, RUN; 4 Gamepads press distinct buttons across all 4 Multitap ports
  mgr.setKeyState("KeyX", true); // I
  mgr.setKeyState("KeyS", true); // III
  mgr.setKeyState("KeyE", true); // VI
  mgr.setKeyState("Enter", true); // RUN

  const gp0 = makeStandardPad([12]); // UP
  const gp1 = makeStandardPad([1, 8]); // II (B) + SELECT
  const gp2 = makeStandardPad([2, 3, 14]); // III (X) + IV (Y) + LEFT
  const gp3 = makeStandardPad([4, 5, 9, 15]); // V (L) + VI (R) + RUN (START) + RIGHT

  const packed = mgr.samplePacked([gp0, gp1, gp2, gp3]);
  assert.equal(packed.byteLength, INPUT_FRAME_BYTES);
  const frame = unpackInputFrame(packed);

  assert.equal(
    frame.padButtons[0],
    BUTTON_BITS.UP | BUTTON_BITS.A | BUTTON_BITS.X | BUTTON_BITS.R | BUTTON_BITS.START,
  );
  assert.equal(frame.padButtons[1], BUTTON_BITS.B | BUTTON_BITS.SELECT);
  assert.equal(frame.padButtons[2], BUTTON_BITS.X | BUTTON_BITS.Y | BUTTON_BITS.LEFT);
  assert.equal(
    frame.padButtons[3],
    BUTTON_BITS.L | BUTTON_BITS.R | BUTTON_BITS.START | BUTTON_BITS.RIGHT,
  );

  // Virtual touch button clicks route PCE button names (I..VI, RUN, SELECT) cleanly into Port 0
  mgr.setKeyState("KeyX", false);
  mgr.setKeyState("KeyS", false);
  mgr.setKeyState("KeyE", false);
  mgr.setKeyState("Enter", false);
  mgr.setVirtualButton("IV", true);
  mgr.setVirtualButton("V", true);
  mgr.setVirtualButton("RUN", true);
  const vFrame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(vFrame.padButtons[0], BUTTON_BITS.Y | BUTTON_BITS.L | BUTTON_BITS.START);

  // 3. Neutral MIT SVG virtual touch pad: 2-button default vs 6-button Avenue Pad 6 mode
  const layout2 = deriveVirtualPadLayout(pceDesc);
  assert.equal(layout2.hasShoulders, false);
  assert.equal(layout2.hasAnalogStick, false);
  assert.deepEqual(
    layout2.actionButtons.map((b) => b.id),
    ["II", "I"],
  );
  assert.deepEqual(layout2.centerButtons, ["SELECT", "RUN"]);

  const svg2 = renderVirtualPadSvgMarkup(pceDesc, { pcePadMode: "2-button" });
  for (const btn of ["UP", "DOWN", "LEFT", "RIGHT", "II", "I", "SELECT", "RUN"]) {
    assert.ok(svg2.includes(`data-btn="${btn}"`), `2-button SVG missing ${btn}`);
  }
  assert.ok(!svg2.includes('data-btn="III"') && !svg2.includes('data-btn="VI"'));
  assert.ok(!/nec|hudson|pc\s?engine|turbografx|avenue/i.test(svg2), "2-button SVG stays strictly neutral");

  const layout6 = deriveVirtualPadLayout(pceDesc, { pcePadMode: "6-button" });
  assert.equal(layout6.hasShoulders, false);
  assert.equal(layout6.hasAnalogStick, false);
  assert.deepEqual(
    layout6.actionButtons.map((b) => b.id),
    ["IV", "V", "VI", "III", "II", "I"],
  );
  assert.deepEqual(layout6.centerButtons, ["SELECT", "RUN"]);

  // Verify ZERO geometric overlap across all 6 action circles and within 0..160 bounds
  for (let i = 0; i < layout6.actionButtons.length; i++) {
    const a = layout6.actionButtons[i]!;
    assert.ok(a.cx - a.r >= 0 && a.cx + a.r <= 160);
    assert.ok(a.cy - a.r >= 0 && a.cy + a.r <= 160);
    for (let j = i + 1; j < layout6.actionButtons.length; j++) {
      const b = layout6.actionButtons[j]!;
      assert.ok(
        Math.hypot(a.cx - b.cx, a.cy - b.cy) > a.r + b.r,
        `PCE 6-button circles ${a.id} and ${b.id} must not overlap`,
      );
    }
  }
  for (let i = 0; i < DPAD_HIT_RECTS.length; i++) {
    const r1 = DPAD_HIT_RECTS[i]!;
    for (let j = i + 1; j < DPAD_HIT_RECTS.length; j++) {
      const r2 = DPAD_HIT_RECTS[j]!;
      const separated =
        r1.x + r1.width <= r2.x ||
        r2.x + r2.width <= r1.x ||
        r1.y + r1.height <= r2.y ||
        r2.y + r2.height <= r1.y;
      assert.ok(separated);
    }
  }

  const svg6 = renderVirtualPadSvgMarkup(pceDesc, { pcePadMode: "6-button" });
  for (const btn of ["UP", "DOWN", "LEFT", "RIGHT", "I", "II", "III", "IV", "V", "VI", "SELECT", "RUN"]) {
    assert.ok(svg6.includes(`data-btn="${btn}"`), `6-button SVG missing ${btn}`);
  }
  assert.ok(!/nec|hudson|pc\s?engine|turbografx|avenue/i.test(svg6), "6-button SVG stays strictly neutral");
});

test("PCE Raw RAM cheats, format hints/placeholders & MockCore('pce') live RAM freeze", () => {
  // 1-byte, 2-byte, 4-byte Raw RAM cheats (with & without $/0x prefix)
  const raw8 = parseCheatCode("2010:99", "Lives", "pce");
  assert.equal(raw8.kind, "ram-write");
  assert.equal(raw8.addr, 0x2010);
  assert.equal(raw8.size, 1);
  assert.equal(raw8.value, 0x99);
  assert.equal(raw8.code, "2010:99");

  const rawDollar = parseCheatCode("$2014:FF", "Energy", "pce");
  assert.equal(rawDollar.addr, 0x2014);
  assert.equal(rawDollar.value, 0xff);
  assert.equal(rawDollar.code, "2014:FF");

  const raw16 = parseCheatCode("2020:2:03E7", "Score 16-bit", "pce");
  assert.equal(raw16.addr, 0x2020);
  assert.equal(raw16.size, 2);
  assert.equal(raw16.value, 0x03e7);

  const raw32 = parseCheatCode("0x2040:4:12345678", "Score 32-bit", "pce");
  assert.equal(raw32.addr, 0x2040);
  assert.equal(raw32.size, 4);
  assert.equal(raw32.value, 0x12345678);

  // Rust wasmulator-runtime parity: conditional =CMP, ROM:ADDR:VAL=CMP, REGION:ADDR:SIZE:VAL, and 8-hex AAAAAAVV
  const rawCmp = parseCheatCode("2010:8:03=01", "Conditional RAM", "pce");
  assert.equal(rawCmp.kind, "ram-write");
  assert.equal(rawCmp.addr, 0x2010);
  assert.equal(rawCmp.size, 1);
  assert.equal(rawCmp.value, 0x03);
  assert.equal(rawCmp.compare, 0x01);

  const rawRom = parseCheatCode("ROM:14BC:00=03", "HuCard ROM Patch", "pce");
  assert.equal(rawRom.kind, "rom-compare-replace");
  assert.equal(rawRom.addr, 0x14bc);
  assert.equal(rawRom.value, 0x00);
  assert.equal(rawRom.compare, 0x03);

  const rawRegion = parseCheatCode("01:001234:16:ABCD", "CD RAM Region", "pce");
  assert.equal(rawRegion.kind, "ram-write");
  assert.equal(rawRegion.bank, 1);
  assert.equal(rawRegion.addr, 0x1234);
  assert.equal(rawRegion.size, 2);
  assert.equal(rawRegion.value, 0xabcd);

  const hex8 = parseCheatCode("1F001099", "21-bit Physical RAM", "pce");
  assert.equal(hex8.kind, "ram-write");
  assert.equal(hex8.addr, 0x1f0010);
  assert.equal(hex8.size, 1);
  assert.equal(hex8.value, 0x99);

  // Validation wrapper & rejection of non-PCE / malformed codes
  assert.equal(validateCheatCode("2000:FF", "pce").ok, true);
  assert.equal(validateCheatCode("2000:2:03E7", "pce").ok, true);
  assert.equal(validateCheatCode("00201099", "pce").ok, true);
  assert.equal(validateCheatCode("ROM:14BC:00=03", "pce").ok, true);
  assert.equal(validateCheatCode("SXIOPO", "pce").ok, false);
  assert.equal(validateCheatCode("001-50F", "pce").ok, false);
  assert.equal(validateCheatCode("NOT-A-CODE", "pce").ok, false);
  // Multi-'=' and empty compare suffixes must be rejected cleanly (matching Rust split_once('='))
  assert.equal(validateCheatCode("2000:FF=01=02", "pce").ok, false);
  assert.equal(validateCheatCode("ROM:14BC:00=03=04", "pce").ok, false);
  assert.equal(validateCheatCode("2000:FF=", "pce").ok, false);
  assert.throws(() => parseCheatCode("2000:FF=01=02", undefined, "pce"), /Invalid raw cheat compare/);

  // Format hint & placeholder for <wmul-cheat-panel>
  const hint = getCheatFormatHint("pce");
  assert.ok(hint.includes("Raw RAM/ROM"));
  assert.ok(hint.includes("2000:FF"));
  assert.ok(hint.includes("AAAAAAVV"));
  const placeholder = getCheatPlaceholder("pce");
  assert.ok(placeholder.includes("2000:FF"));
  assert.ok(placeholder.includes("2000:2:03E7"));

  // MockCore('pce') applies Raw RAM cheats targeting both $2000-$3FFF and direct WRAM offsets
  const core = new MockCore("pce");
  core.syncCheats([
    parseCheatCode("2010:AB", "WRAM Bank $F8", "pce"),
    parseCheatCode("0020:2:CAFE", "Direct 16-bit", "pce"),
  ]);
  core.runFrame(new Uint8Array(INPUT_FRAME_BYTES));
  assert.equal(core.readRam(0x10, 1)[0], 0xab);
  assert.deepEqual(Array.from(core.readRam(0x20, 2)), [0xfe, 0xca]);
});

test("apps/web/package.json preserves zero runtime dependencies and defines build:wasm:pce + README entry", () => {
  const pkgPath = resolve(process.cwd(), "package.json");
  const pkg = JSON.parse(readFileSync(pkgPath, "utf8")) as {
    dependencies?: Record<string, string>;
    scripts?: Record<string, string>;
  };

  assert.deepEqual(
    pkg.dependencies ?? {},
    {},
    "apps/web must stay pure Vanilla TS with zero runtime dependencies",
  );
  const script = pkg.scripts?.["build:wasm:pce"];
  assert.ok(typeof script === "string" && script.length > 0, "package.json must define build:wasm:pce");
  assert.ok(script.includes("+simd128"), "build:wasm:pce must enable wasm32 simd128");
  assert.ok(script.includes("-p wasmulator-pce"), "build:wasm:pce must build wasmulator-pce crate");
  assert.ok(script.includes("wasmulator-pce.wasm"), "build:wasm:pce must output wasmulator-pce.wasm");

  const readmePath = resolve(process.cwd(), "public/wasm/README.md");
  const readme = readFileSync(readmePath, "utf8");
  assert.ok(readme.includes("wasmulator-pce.wasm"), "public/wasm/README.md must document wasmulator-pce.wasm");
  assert.ok(readme.includes("wasmulator-psx.wasm"), "public/wasm/README.md must document wasmulator-psx.wasm");
  assert.ok(typeof pkg.scripts?.["build:wasm:psx"] === "string", "package.json must preserve build:wasm:psx alongside build:wasm:pce");

  // Shared optical media routing preserves active PCE for CD-ROM² .cue/.bin/.chd while allowing explicit PSX headers/extensions
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("pce", "psx", "rondo.cue"), true);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("pce", "psx", "rondo.chd"), true);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("pce", "psx", "track01.bin"), true);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("pce", "psx", "homebrew.psexe"), false);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("nes", "psx", "game.cue"), false);
  const psxExeHdr = new Uint8Array(64);
  psxExeHdr.set(new TextEncoder().encode("PS-X EXE"), 0);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("pce", "psx", "demo.bin", psxExeHdr), false);
});
