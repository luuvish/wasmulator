// SPDX-License-Identifier: MIT
// Comprehensive Phase 7 Wave 1 GB / GBC Web Runtime unit test suite:
// - Locked GB/GBC SystemDescriptor contract (SystemId=7, 160x144 10:9 1:1 PAR, 59.7275 Hz, 1P pad,
//   .gb/.gbc + Battery RAM/RTC slots, optional BYO gb-boot 256 B & gbc-boot 2304 B with Fast-Boot)
// - Display calibration, DMG 4-shade palettes (Classic Olive / Pocket Gray / Custom 4-color RGB),
//   CGB LCD color-correction matrix, and MIT LCD Dot-Grid post shader integration (WebGPU & WebGL2)
// - Worker control forwarding (`gb-control.ts`) & `WasmHybridCore("gb")` bridge + `MockCore("gb")`
// - Cartridge header inspection ($0143/$0147/$0149), Battery RAM + 48-byte MBC3 RTC OPFS persistence
//   (2s debounced flush + BroadcastChannel multi-tab lock guard), and BYO Boot ROM validation
// - 1P Gamepad InputFrame packing, neutral MIT SVG virtual touch pad, and MBC5 haptic rumble pipeline
// - GB/GBC Game Genie (XXX-XXX, XXX-XXX-XXX), GameShark (01XXYYYY & bank prefixes), Raw cheats & hints
// - Pure Vanilla TS `apps/web/package.json` invariants (`dependencies: {}`, `build:wasm:gb`).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  getCheatFormatHint,
  getCheatPlaceholder,
  parseCheatCode,
  parseGbGameGenieCode,
  parseGbGameSharkCode,
  validateCheatCode,
} from "../src/abi/cheats.js";
import {
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  packInputFrame,
  PAD_BIT,
  unpackInputFrame,
} from "../src/abi/input-frame.js";
import { createSystemDescriptor, MockCore } from "../src/abi/mock-core.js";
import {
  decodeWmlt,
  decodeWmov,
  encodeWmov,
} from "../src/abi/rewind-and-containers.js";
import {
  DEFAULT_GB_RUNTIME_CONFIG,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  GB_BOOT_ROM_SIZE_BYTES,
  GB_DISPLAY_HEIGHT,
  GB_DISPLAY_WIDTH,
  GB_DMG_PALETTE_CLASSIC_OLIVE,
  GB_DMG_PALETTE_POCKET_GRAY,
  GB_FIRMWARE_KEYS,
  GB_FPS,
  GB_MBC3_RTC_BYTES,
  GB_MEDIA_SLOT,
  GBC_BOOT_ROM_SIZE_BYTES,
  SYSTEM_SLUGS,
  SystemId,
  systemIdFromSlug,
  systemSlugFromId,
  type GbDmgPaletteColors,
  type GbMbc3RtcState,
  type GbRuntimeConfig,
  type VideoSurfaceView,
} from "../src/abi/types.js";
import {
  normalizeRustDescriptor,
  WasmHybridCore,
  type WasmBridgeMachineInstance,
} from "../src/abi/wasm-loader.js";
import {
  InputManager,
  type DualRumbleEffectParams,
  type GamepadLike,
} from "../src/input/input-manager.js";
import {
  deriveVirtualPadLayout,
  DPAD_HIT_RECTS,
  renderVirtualPadSvgMarkup,
} from "../src/input/virtual-pad-svg.js";
import {
  applyCgbLcdColorCorrectionRgb,
  computeDisplayViewport,
  createCalibrationForSystem,
  GB_LCD_DOT_GRID_PARAMS,
  gbRgbTripleToHex,
  packGbDmgPaletteRgb12,
  parseHexToGbRgbTriple,
  resolveGbDmgPalette,
} from "../src/renderer/calibration.js";
import { getBuiltInShaderMeta } from "../src/renderer/post-shaders.js";
import { WebGl2Backend } from "../src/renderer/webgl2-backend.js";
import { WebGpuBackend } from "../src/renderer/webgpu-backend.js";
import { DebouncedFlushController } from "../src/storage/debounced-flush.js";
import {
  OpfsLockManager,
  type OpfsLockChannelLike,
} from "../src/storage/opfs-lock.js";
import {
  classifyFirmwareSlotStatus,
  createDefaultGbMbc3Rtc,
  decodeGbMbc3Rtc,
  encodeGbMbc3Rtc,
  inspectGbCartridgeHeader,
  OpfsStore,
  packGbBatteryAndRtc,
  unpackGbBatteryAndRtc,
  validateGbBootRomBytes,
} from "../src/storage/opfs-store.js";
import {
  formatGbFirmwareStatus,
  GB_CONFIG_STORAGE_KEY,
  GB_FAST_BOOT_DEFAULT_BADGE,
  gbBatterySaveFilename,
  gbRtcSaveFilename,
  resolveGbRuntimeConfig,
} from "../src/ui/shell-policy.js";
import {
  dispatchGbControlMessage,
  getGbRuntimeConfig,
  resolveRendererCalibration,
} from "../src/worker/gb-control.js";
import { dispatchSnesControlMessage } from "../src/worker/snes-control.js";
import { applyMainThreadCalibration } from "../src/worker/worker-client.js";
import type { CalibrationConfig } from "../src/renderer/calibration.js";
import type { RenderBackend } from "../src/renderer/types.js";

function makeSyntheticGbRom(opts: {
  title?: string;
  cgbFlag?: number;
  cartridgeType?: number;
  ramCode?: number;
}): Uint8Array {
  const rom = new Uint8Array(0x8000);
  const title = (opts.title ?? "CLEANROOM").slice(0, 11);
  for (let i = 0; i < title.length; i++) {
    rom[0x0134 + i] = title.charCodeAt(i);
  }
  rom[0x0143] = opts.cgbFlag ?? 0x00;
  rom[0x0147] = opts.cartridgeType ?? 0x00;
  rom[0x0149] = opts.ramCode ?? 0x00;
  return rom;
}

function makeBaseGbBridge(
  overrides: Partial<WasmBridgeMachineInstance> = {},
): WasmBridgeMachineInstance {
  return {
    descriptor_json: () =>
      JSON.stringify({
        display_name: "GB / GBC",
        native_fps_num: GB_FPS.num,
        native_fps_den: GB_FPS.den,
        supports_gpu_3d: false,
        supports_save_state: true,
        default_rewind_stride: 1,
      }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 4096,
    video_buffer_len: () => GB_DISPLAY_WIDTH * GB_DISPLAY_HEIGHT * 4,
    video_width: () => GB_DISPLAY_WIDTH,
    video_height: () => GB_DISPLAY_HEIGHT,
    video_format: () => 0,
    video_field: () => 0,
    audio_buffer_ptr: () => 4096 + GB_DISPLAY_WIDTH * GB_DISPLAY_HEIGHT * 4,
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

test("GB / GBC SystemDescriptor matches Phase 7 contract (SystemId=7, 160x144 10:9 1:1 PAR, 59.7275 Hz, 1P pad, BYO boot slots)", () => {
  assert.equal(SystemId.Gb, 7);
  assert.equal(systemSlugFromId(SystemId.Gb), "gb");
  assert.equal(systemIdFromSlug("gb"), SystemId.Gb);
  assert.ok(SYSTEM_SLUGS.includes("gb"));

  const desc = createSystemDescriptor("gb");
  assert.equal(desc.id, SystemId.Gb);
  assert.equal(desc.slug, "gb");
  assert.equal(desc.displayName, "GB / GBC");
  assert.equal(desc.nativeFpsNum, 4194304);
  assert.equal(desc.nativeFpsDen, 70224);
  assert.ok(Math.abs(desc.nativeFpsNum / desc.nativeFpsDen - 59.7275) < 0.001);
  assert.equal(desc.supportsGpu3d, false);
  assert.equal(desc.supportsSaveState, true);
  assert.equal(desc.defaultRewindStride, 1);

  // Single 160x144 display (10:9, 1:1 PAR, non-touch)
  assert.equal(desc.displays.length, 1);
  assert.deepEqual(desc.displays[0], {
    id: 0,
    label: "LCD",
    maxWidth: 160,
    maxHeight: 144,
    parNum: 1,
    parDen: 1,
    aspectNum: 10,
    aspectDen: 9,
    touchCapable: false,
  });

  // 1P Handheld Pad: D-Pad + B, A, Select, Start
  assert.equal(desc.inputPorts.length, 1);
  assert.deepEqual(desc.inputPorts[0], {
    portId: 0,
    label: "Handheld Pad",
    device: {
      kind: "gamepad",
      buttons: ["UP", "DOWN", "LEFT", "RIGHT", "B", "A", "SELECT", "START"],
      axes: [],
    },
  });

  // Media slots: Cartridge (.gb/.gbc) + writable Battery RAM / RTC Save (.sav/.rtc)
  assert.equal(desc.mediaSlots.length, 2);
  assert.equal(desc.mediaSlots[0]!.slotId, GB_MEDIA_SLOT.CARTRIDGE);
  assert.deepEqual(desc.mediaSlots[0]!.extensions, [".gb", ".gbc"]);
  assert.equal(desc.mediaSlots[0]!.writable, false);
  assert.equal(desc.mediaSlots[0]!.required, true);

  assert.equal(desc.mediaSlots[1]!.slotId, GB_MEDIA_SLOT.SAVE_RAM);
  assert.deepEqual(desc.mediaSlots[1]!.extensions, [".sav", ".rtc"]);
  assert.equal(desc.mediaSlots[1]!.writable, true);
  assert.equal(desc.mediaSlots[1]!.required, false);

  // Extension detection & slot routing
  assert.equal(detectSystemFromFilename("demo.gb"), "gb");
  assert.equal(detectSystemFromFilename("COLOR_DEMO.GBC"), "gb");
  assert.equal(detectMediaSlotForFilename("gb", "demo.gb"), GB_MEDIA_SLOT.CARTRIDGE);
  assert.equal(detectMediaSlotForFilename("gb", "demo.gbc"), GB_MEDIA_SLOT.CARTRIDGE);
  assert.equal(detectMediaSlotForFilename("gb", "demo.sav"), GB_MEDIA_SLOT.SAVE_RAM);
  assert.equal(detectMediaSlotForFilename("gb", "demo.rtc"), GB_MEDIA_SLOT.SAVE_RAM);

  // Optional BYO Boot ROM slots: gb-boot (256 B) and gbc-boot (2304 B)
  assert.deepEqual(GB_FIRMWARE_KEYS, ["gb-boot", "gbc-boot"]);
  assert.equal(desc.firmwareSlots.length, 2);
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
        key: "gb-boot",
        required: false,
        hleAvailable: true,
        expectedSizeBytes: 256,
        category: "bios",
      },
      {
        slotId: 1,
        key: "gbc-boot",
        required: false,
        hleAvailable: true,
        expectedSizeBytes: 2304,
        category: "bios",
      },
    ],
  );

  // Rust GB descriptor JSON normalization preserves exact sizes & bios category
  const normalized = normalizeRustDescriptor(
    "gb",
    JSON.stringify({
      display_name: "GB / GBC",
      native_fps_num: 4194304,
      native_fps_den: 70224,
      displays: [
        {
          id: 0,
          label: "LCD",
          max_width: 160,
          max_height: 144,
          par_num: 1,
          par_den: 1,
          aspect_num: 10,
          aspect_den: 9,
          touch_capable: false,
        },
      ],
      media_slots: [
        { slot_id: 0, name: "Cartridge", extensions: ["gb", "gbc"], writable: false, required: true },
        { slot_id: 1, name: "Battery Save", extensions: ["sav", "rtc"], writable: true, required: false },
      ],
      firmware_slots: [
        { slot_id: 0, id: "gb-boot", display_name: "DMG Boot ROM", required: false, hle_available: true, expected_size: 256 },
        { slot_id: 1, id: "gbc-boot", display_name: "CGB Boot ROM", required: false, hle_available: true, expected_size: 2304 },
      ],
    }),
  );
  assert.equal(normalized.id, SystemId.Gb);
  assert.equal(normalized.displays[0]!.maxWidth, 160);
  assert.equal(normalized.displays[0]!.maxHeight, 144);
  assert.deepEqual(normalized.mediaSlots[0]!.extensions, [".gb", ".gbc"]);
  assert.equal(normalized.firmwareSlots[0]!.category, "bios");
  assert.equal(normalized.firmwareSlots[0]!.expectedSizeBytes, 256);
  assert.equal(normalized.firmwareSlots[1]!.category, "bios");
  assert.equal(normalized.firmwareSlots[1]!.expectedSizeBytes, 2304);
});

test("GB / GBC Display Calibration (160x144 10:9 1:1 PAR), DMG 4-shade palettes, CGB LCD color correction & LCD Dot-Grid shader", async () => {
  // 1. Calibration defaults: 1:1 PAR, no overscan crop, CGB LCD color correction ON
  const gbCal = createCalibrationForSystem("gb");
  assert.equal(gbCal.parMode, "1:1");
  assert.equal(gbCal.overscanCrop, false);
  assert.equal(gbCal.lcdColorCorrection, true);

  const vpFill = computeDisplayViewport(1280, 720, 160, 144, gbCal);
  assert.equal(vpFill.height, 720);
  assert.equal(vpFill.width, 800); // exact 10:9 ratio (720 * 160 / 144 = 800)
  assert.equal(vpFill.x, 240);
  assert.equal(vpFill.y, 0);
  assert.equal(vpFill.uvMinY, 0);
  assert.equal(vpFill.uvMaxY, 1);

  const vpInt = computeDisplayViewport(1000, 800, 160, 144, {
    ...gbCal,
    integerScale: true,
  });
  assert.equal(vpInt.width, 800); // 5x integer (160 * 5)
  assert.equal(vpInt.height, 720); // 5x integer (144 * 5)

  // 2. DMG 4-shade palettes: Classic Olive, Pocket Gray, Custom 4-color RGB + RGB12 packing + hex helpers
  const olive = resolveGbDmgPalette("classic-olive");
  assert.deepEqual(olive, GB_DMG_PALETTE_CLASSIC_OLIVE);
  const pocket = resolveGbDmgPalette("pocket-gray");
  assert.deepEqual(pocket, GB_DMG_PALETTE_POCKET_GRAY);
  assert.ok(JSON.stringify(olive) !== JSON.stringify(pocket));

  const customColors: GbDmgPaletteColors = [
    [0xff, 0xf0, 0xd8],
    [0xd0, 0x90, 0x60],
    [0x80, 0x40, 0x30],
    [0x20, 0x10, 0x18],
  ];
  const resolvedCustom = resolveGbDmgPalette("custom", customColors);
  assert.deepEqual(resolvedCustom, customColors);

  const packed12 = packGbDmgPaletteRgb12(customColors);
  assert.equal(packed12.byteLength, 12);
  assert.deepEqual(Array.from(packed12), [
    0xff, 0xf0, 0xd8,
    0xd0, 0x90, 0x60,
    0x80, 0x40, 0x30,
    0x20, 0x10, 0x18,
  ]);
  assert.equal(gbRgbTripleToHex([0xe0, 0xf8, 0xd0]), "#e0f8d0");
  assert.deepEqual(parseHexToGbRgbTriple("#88c070"), [0x88, 0xc0, 0x70]);
  assert.deepEqual(parseHexToGbRgbTriple("invalid", [1, 2, 3]), [1, 2, 3]);

  // 3. CGB reflective TFT LCD color-correction matrix preserves black/bounds and softens pure neon primaries
  assert.deepEqual(applyCgbLcdColorCorrectionRgb(0, 0, 0), [0, 0, 0]);
  const [cr, cg, cb] = applyCgbLcdColorCorrectionRgb(255, 0, 0);
  assert.ok(cr < 255 && cr > 200, "Corrected pure red softens slightly on reflective CGB LCD");
  assert.ok(cg > 0 && cb > 0, "Cross-channel matrix blends subtle subpixel warmth");

  // 4. Built-in MIT LCD Dot-Grid post shader integrates cleanly for 160x144 GB surface on WebGL2 & WebGPU
  const dotGridMeta = getBuiltInShaderMeta("lcd-dot-grid");
  assert.equal(dotGridMeta.modeIndex, 3);
  assert.equal(dotGridMeta.name, "LCD Dot Grid");
  assert.deepEqual(GB_LCD_DOT_GRID_PARAMS, dotGridMeta.defaultParams);

  const gbSurface: VideoSurfaceView = {
    displayId: 0,
    width: 160,
    height: 144,
    strideBytes: 160 * 4,
    format: "rgba8888",
    pixels: new Uint8Array(160 * 144 * 4).fill(0xaa),
    interlacedField: "progressive",
  };

  let glModeUniform = -1;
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
    createTexture: () => ({}),
    bindTexture: () => {},
    bindFramebuffer: () => {},
    disable: () => {},
    texParameteri: () => {},
    pixelStorei: () => {},
    texImage2D: () => {},
    texSubImage2D: () => {},
    viewport: () => {},
    clearColor: () => {},
    clear: () => {},
    useProgram: () => {},
    bindVertexArray: () => {},
    activeTexture: () => {},
    uniform1i: () => {},
    uniform2f: () => {},
    uniform4f: () => {},
    uniform1ui: (loc: { name?: string } | null, v: number) => {
      if (loc?.name === "u_mode") glModeUniform = v;
    },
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
    getUniformLocation: (_prog: unknown, name: string) => ({ name }),
    deleteTexture: () => {},
    deleteVertexArray: () => {},
  };
  const glBackend = WebGl2Backend.create({
    width: 1280,
    height: 720,
    getContext: (k: string) => (k === "webgl2" ? fakeGl : null),
  } as unknown as HTMLCanvasElement);
  assert.ok(glBackend !== null);
  glBackend.setCalibration(gbCal);
  const shaderRes = await glBackend.setBuiltInShader("lcd-dot-grid", GB_LCD_DOT_GRID_PARAMS);
  assert.equal(shaderRes.ok, true);
  assert.equal(shaderRes.activeShaderName, "LCD Dot Grid");
  const glMetrics = glBackend.present2D(gbSurface, 1);
  assert.equal(glModeUniform, 3, "WebGL2 must bind u_mode=3 (LCD Dot Grid) for GB/GBC");
  assert.equal(glMetrics.sourceWidth, 160);
  assert.equal(glMetrics.sourceHeight, 144);
  assert.equal(glMetrics.viewportWidth, 800);
  assert.equal(glMetrics.viewportHeight, 720);
  glBackend.dispose();

  // Verify WebGPU backend presents 160x144 with LCD Dot Grid active
  let gpuTexSize: readonly [number, number] | null = null;
  const fakeDevice = {
    queue: {
      writeBuffer: () => {},
      writeTexture: (
        _dst: unknown,
        _data: unknown,
        _layout: unknown,
        size: readonly [number, number],
      ) => {
        gpuTexSize = size;
      },
      submit: () => {},
    },
    createBuffer: () => ({ destroy: () => {} }),
    createSampler: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createShaderModule: () => ({}),
    createRenderPipeline: () => ({}),
    createTexture: () => ({ createView: () => ({}), destroy: () => {} }),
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
    gpuBackend.setCalibration(gbCal);
    const gpuShaderRes = await gpuBackend.setBuiltInShader("lcd-dot-grid", GB_LCD_DOT_GRID_PARAMS);
    assert.equal(gpuShaderRes.ok, true);
    assert.equal(gpuShaderRes.activeShaderName, "LCD Dot Grid");
    const gpuMetrics = gpuBackend.present2D(gbSurface, 1);
    assert.deepEqual(gpuTexSize, [160, 144]);
    assert.equal(gpuMetrics.viewportWidth, 800);
    assert.equal(gpuMetrics.viewportHeight, 720);
    gpuBackend.dispose();
  } finally {
    if (prevNav) Object.defineProperty(globalThis, "navigator", prevNav);
    g.GPUBufferUsage = prevBuf;
    g.GPUTextureUsage = prevTex;
    g.GPUShaderStage = prevStage;
  }
});

test("WasmHybridCore('gb') and gb-control.ts forward profile, DMG palette, CGB color correction, BYO boot ROMs & save RAM", () => {
  const memory = new WebAssembly.Memory({ initial: 4, maximum: 8 });
  const profileCalls: string[] = [];
  const paletteCalls: Uint8Array[] = [];
  const colorCorrCalls: boolean[] = [];
  const fwCalls: Array<{ slotId: string; len: number }> = [];
  const clearedFwCalls: string[] = [];
  let savedSram = new Uint8Array(8192 + GB_MBC3_RTC_BYTES);
  let mockRewindBytes = 0;
  let mockFrameNum = 0;

  const bridge = makeBaseGbBridge({
    run_frame: () => {
      mockFrameNum += 1;
      mockRewindBytes += 2048;
      return 803;
    },
    frame_number: () => BigInt(mockFrameNum),
    rewind_memory_bytes: () => mockRewindBytes,
    set_gb_profile: (profile: string) => {
      profileCalls.push(profile);
      if (profile === "cgb") {
        // Simulate hardware mode switch clearing native Rust rewind ring buffer
        mockRewindBytes = 0;
        mockFrameNum = 0;
      }
    },
    set_gb_dmg_palette: (rgb12: Uint8Array) => paletteCalls.push(new Uint8Array(rgb12)),
    set_gb_color_correction: (enabled: boolean) => colorCorrCalls.push(enabled),
    mount_firmware: (slotId: string, bytes: Uint8Array) => {
      fwCalls.push({ slotId, len: bytes.byteLength });
    },
    clear_firmware: (slotId: string) => {
      clearedFwCalls.push(slotId);
    },
    mount_media: (slotId: number, bytes: Uint8Array, writable: boolean) => {
      if (slotId === GB_MEDIA_SLOT.SAVE_RAM && writable) {
        savedSram = new Uint8Array(bytes);
      }
    },
    export_media: (slotId: number) => {
      if (slotId === GB_MEDIA_SLOT.SAVE_RAM) {
        return new Uint8Array(savedSram);
      }
      return new Uint8Array(0);
    },
  });

  const hybrid = new WasmHybridCore("gb", memory, bridge);
  assert.equal(hybrid.descriptor.id, SystemId.Gb);
  assert.equal(hybrid.handlesNativeGbColorCorrection, true);
  assert.equal(getGbRuntimeConfig(hybrid)?.hardwareProfile, "auto");

  // Run 3 frames so native rewind history is populated, then test profile switches:
  // Auto -> DMG (same mode) preserves rewindBufferedFrames; DMG -> CGB (mode change) resets to 0.
  const neutral = new Uint8Array(INPUT_FRAME_BYTES);
  hybrid.runFrame(neutral);
  hybrid.runFrame(neutral);
  hybrid.runFrame(neutral);
  assert.equal(hybrid.getRewindStats().bufferedFrames, 3);

  // Profile forwarding (Auto -> DMG -> CGB)
  const dmgReply = dispatchGbControlMessage(hybrid, { type: "set-gb-profile", profile: "dmg" });
  assert.equal(dmgReply.clearRewind, true);
  assert.deepEqual(dmgReply.response, { type: "gb-profile-updated", profile: "dmg" });
  assert.equal(hybrid.getRewindStats().bufferedFrames, 3);
  const cgbReply = dispatchGbControlMessage(hybrid, { type: "set-gb-profile", profile: "cgb" });
  assert.deepEqual(cgbReply.response, { type: "gb-profile-updated", profile: "cgb" });
  assert.equal(hybrid.getRewindStats().bufferedFrames, 0);
  assert.equal(hybrid.getRewindStats().usedBytes, 0);
  // Next frame after mode switch counts cleanly from 1 (not 4)
  hybrid.runFrame(neutral);
  assert.equal(hybrid.getRewindStats().bufferedFrames, 1);
  assert.deepEqual(profileCalls, ["dmg", "cgb"]);

  // DMG 4-shade palette forwarding (Pocket Gray & Custom 4-color RGB -> 12-byte RGB12)
  const pocketReply = dispatchGbControlMessage(hybrid, {
    type: "set-gb-dmg-palette",
    preset: "pocket-gray",
  });
  assert.equal(pocketReply.response?.type, "gb-dmg-palette-updated");
  if (pocketReply.response?.type === "gb-dmg-palette-updated") {
    assert.equal(pocketReply.response.preset, "pocket-gray");
    assert.deepEqual(pocketReply.response.colors, GB_DMG_PALETTE_POCKET_GRAY);
  }
  assert.deepEqual(paletteCalls[0], packGbDmgPaletteRgb12(GB_DMG_PALETTE_POCKET_GRAY));

  const customPal: GbDmgPaletteColors = [
    [0xf8, 0xe8, 0xc8],
    [0xc0, 0x80, 0x50],
    [0x60, 0x38, 0x30],
    [0x10, 0x08, 0x10],
  ];
  dispatchGbControlMessage(hybrid, {
    type: "set-gb-dmg-palette",
    preset: "custom",
    customColors: customPal,
  });
  assert.deepEqual(paletteCalls[1], packGbDmgPaletteRgb12(customPal));

  // CGB LCD color-correction forwarding
  const ccOff = dispatchGbControlMessage(hybrid, {
    type: "set-gb-color-correction",
    enabled: false,
  });
  assert.deepEqual(ccOff.response, { type: "gb-color-correction-updated", enabled: false });
  const ccOn = dispatchGbControlMessage(hybrid, {
    type: "set-gb-color-correction",
    enabled: true,
  });
  assert.deepEqual(ccOn.response, { type: "gb-color-correction-updated", enabled: true });
  assert.deepEqual(colorCorrCalls, [false, true]);

  // BYO Boot ROM mounting with exact size enforcement (gb-boot 256 B, gbc-boot 2304 B)
  const dmgBoot = new Uint8Array(GB_BOOT_ROM_SIZE_BYTES).fill(0x31);
  const cgbBoot = new Uint8Array(GBC_BOOT_ROM_SIZE_BYTES).fill(0xaf);
  const mountDmgRes = dispatchSnesControlMessage(hybrid, {
    type: "mount-firmware",
    slotKey: "gb-boot",
    bytes: dmgBoot,
  });
  assert.equal(mountDmgRes.response?.type, "firmware-mounted");
  if (mountDmgRes.response?.type === "firmware-mounted") {
    assert.equal(mountDmgRes.response.ok, true);
  }
  const mountCgbRes = dispatchSnesControlMessage(hybrid, {
    type: "mount-firmware",
    slotKey: "gbc-boot",
    bytes: cgbBoot,
  });
  assert.equal(mountCgbRes.response?.type, "firmware-mounted");
  if (mountCgbRes.response?.type === "firmware-mounted") {
    assert.equal(mountCgbRes.response.ok, true);
  }
  // Wrong size rejected cleanly without invoking bridge
  const badSizeRes = dispatchSnesControlMessage(hybrid, {
    type: "mount-firmware",
    slotKey: "gb-boot",
    bytes: new Uint8Array(128),
  });
  assert.equal(badSizeRes.response?.type, "firmware-mounted");
  if (badSizeRes.response?.type === "firmware-mounted") {
    assert.equal(badSizeRes.response.ok, false);
    assert.ok(badSizeRes.response.error?.includes("256 B"));
  }
  assert.deepEqual(fwCalls, [
    { slotId: "gb-boot", len: 256 },
    { slotId: "gbc-boot", len: 2304 },
  ]);

  dispatchSnesControlMessage(hybrid, { type: "clear-firmware", slotKey: "gb-boot" });
  assert.deepEqual(clearedFwCalls, ["gb-boot"]);

  // Battery RAM + MBC3 RTC slot load/flush through WasmHybridCore
  const sramPayload = new Uint8Array(8192);
  sramPayload[0] = 0x55;
  sramPayload[8191] = 0xaa;
  const rtc: GbMbc3RtcState = {
    ...createDefaultGbMbc3Rtc(1700000000),
    seconds: 42,
    minutes: 15,
    hours: 9,
    daysLow: 12,
  };
  const combined = packGbBatteryAndRtc(sramPayload, rtc);
  hybrid.loadBatteryRam(combined);
  const exported = hybrid.getBatteryRam();
  assert.ok(exported !== null);
  assert.deepEqual(exported, combined);

  // Feature-detection safety when running against WASM without optional GB exports
  const minimalHybrid = new WasmHybridCore("gb", memory, makeBaseGbBridge());
  assert.equal(minimalHybrid.handlesNativeGbColorCorrection, false);
  dispatchGbControlMessage(minimalHybrid, { type: "set-gb-profile", profile: "dmg" });
  dispatchGbControlMessage(minimalHybrid, { type: "set-gb-dmg-palette", preset: "pocket-gray" });
  dispatchGbControlMessage(minimalHybrid, { type: "set-gb-color-correction", enabled: false });
  assert.equal(minimalHybrid.getGbProfile(), "dmg");
  assert.equal(minimalHybrid.getGbDmgPalette().preset, "pocket-gray");
  assert.equal(minimalHybrid.getGbColorCorrection(), false);

  // Main-thread fallback & worker renderer calibration guard prevents double CGB LCD color correction
  const gbCal = createCalibrationForSystem("gb", { lcdColorCorrection: true });
  assert.equal(
    resolveRendererCalibration("gb", gbCal, true).lcdColorCorrection,
    false,
    "Native GB color-correcting core must mask GPU lcdColorCorrection to prevent double-apply",
  );
  assert.equal(
    resolveRendererCalibration("gb", gbCal, false).lcdColorCorrection,
    true,
    "GB core without native color correction preserves GPU lcdColorCorrection",
  );
  assert.equal(
    resolveRendererCalibration("nds", gbCal, true).lcdColorCorrection,
    true,
    "Non-GB systems are unaffected by native GB color-correction guard",
  );

  const receivedCals: CalibrationConfig[] = [];
  const fakeMainRenderer = {
    setCalibration: (cal: CalibrationConfig) => receivedCals.push({ ...cal }),
  } as unknown as RenderBackend;
  applyMainThreadCalibration(fakeMainRenderer, "gb", gbCal, true);
  applyMainThreadCalibration(fakeMainRenderer, "gb", gbCal, false);
  assert.equal(receivedCals[0]!.lcdColorCorrection, false);
  assert.equal(receivedCals[1]!.lcdColorCorrection, true);
});

test("MockCore('gb') renders 160x144 DMG/CGB frames, switches palettes & color correction, and round-trips WMLT & WMOV with SystemId.Gb=7", () => {
  const core = new MockCore("gb");
  const neutral = new Uint8Array(INPUT_FRAME_BYTES);

  // Default Auto with no cart -> DMG mode, 160x144, Classic Olive palette
  core.runFrame(neutral);
  const surf0 = core.getVideoSurface();
  assert.equal(surf0.width, 160);
  assert.equal(surf0.height, 144);
  assert.equal(surf0.pixels.byteLength, 160 * 144 * 4);
  assert.equal(core.getEffectiveGbHardwareMode(), "dmg");
  // Row 12, col 4 is inside DMG shade-0 bar -> Classic Olive shade 0 (0xE0, 0xF8, 0xD0)
  const shade0Off = (12 * 160 + 4) * 4;
  assert.deepEqual(
    Array.from(surf0.pixels.subarray(shade0Off, shade0Off + 3)),
    GB_DMG_PALETTE_CLASSIC_OLIVE[0],
  );

  // Switch DMG palette to Pocket Gray -> rendered pixels update immediately
  core.setGbDmgPalette("pocket-gray");
  core.runFrame(neutral);
  assert.deepEqual(
    Array.from(core.getVideoSurface().pixels.subarray(shade0Off, shade0Off + 3)),
    GB_DMG_PALETTE_POCKET_GRAY[0],
  );

  // Switch DMG palette to Custom 4-color RGB -> rendered pixels match exact custom RGB
  const customRgb: GbDmgPaletteColors = [
    [0xfa, 0xec, 0xc0],
    [0xb4, 0x82, 0x46],
    [0x62, 0x3c, 0x24],
    [0x18, 0x10, 0x14],
  ];
  core.setGbDmgPalette("custom", customRgb);
  core.runFrame(neutral);
  assert.deepEqual(
    Array.from(core.getVideoSurface().pixels.subarray(shade0Off, shade0Off + 3)),
    customRgb[0],
  );

  // Mount CGB cartridge ($0143 = 0xC0) -> Auto resolves to CGB mode
  const cgbRom = makeSyntheticGbRom({
    title: "CGBTEST",
    cgbFlag: 0xc0,
    cartridgeType: 0x10, // MBC3 + Timer + RAM + Battery
    ramCode: 0x03,
  });
  core.mountMedia(GB_MEDIA_SLOT.CARTRIDGE, "cgbtest.gbc", cgbRom);
  assert.equal(core.getEffectiveGbHardwareMode(), "cgb");

  // Force DMG profile overrides Auto -> DMG
  core.setGbProfile("dmg");
  assert.equal(core.getEffectiveGbHardwareMode(), "dmg");
  core.setGbProfile("auto");
  assert.equal(core.getEffectiveGbHardwareMode(), "cgb");

  // CGB LCD color-correction toggle visibly alters CGB color bar pixels (bar 5 = pure red at col 105, row 12)
  const redBarOff = (12 * 160 + 105) * 4;
  core.setGbColorCorrection(false);
  core.runFrame(neutral);
  const rawCgbRgb = Array.from(core.getVideoSurface().pixels.subarray(redBarOff, redBarOff + 3));
  assert.deepEqual(rawCgbRgb, [240, 48, 48]);

  core.setGbColorCorrection(true);
  core.runFrame(neutral);
  const correctedCgbRgb = Array.from(
    core.getVideoSurface().pixels.subarray(redBarOff, redBarOff + 3),
  );
  assert.ok(JSON.stringify(correctedCgbRgb) !== JSON.stringify(rawCgbRgb));
  assert.deepEqual(correctedCgbRgb, applyCgbLcdColorCorrectionRgb(240, 48, 48));

  // WMLT SaveState round-trip carries SystemId.Gb (7)
  const state = core.saveState();
  const decodedState = decodeWmlt(state);
  assert.equal(decodedState.systemId, SystemId.Gb);
  core.runFrame(neutral);
  core.loadState(state);

  // WMOV v2 movie round-trip carries SystemId.Gb (7)
  const f1 = new Uint8Array(INPUT_FRAME_BYTES);
  const st = createEmptyInputFrame();
  st.padButtons[0] = PAD_BIT.RIGHT | PAD_BIT.A;
  packInputFrame(st, f1);
  const movieBytes = encodeWmov({
    systemId: SystemId.Gb,
    flags: 0,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: new Uint8Array(0),
    frames: [f1, f1],
  });
  const decodedMovie = decodeWmov(movieBytes);
  assert.equal(decodedMovie.systemId, SystemId.Gb);
  assert.equal(decodedMovie.frames.length, 2);
});

test("GB cartridge header inspector, MBC3 RTC + Battery RAM OPFS persistence (2s debounce + BroadcastChannel lock) & BYO boot ROM slots", async () => {
  // 1. Header inspection across DMG, CGB-enhanced, CGB-only, MBC3+RTC, MBC5+Rumble, MBC2
  const mbc3RtcRom = makeSyntheticGbRom({
    title: "RTCGAME",
    cgbFlag: 0x80,
    cartridgeType: 0x10,
    ramCode: 0x05, // 64 KiB MBC30
  });
  const hMbc3 = inspectGbCartridgeHeader(mbc3RtcRom);
  assert.equal(hMbc3.title, "RTCGAME");
  assert.equal(hMbc3.cgbSupported, true);
  assert.equal(hMbc3.cgbOnly, false);
  assert.equal(hMbc3.mbcKind, "mbc3");
  assert.equal(hMbc3.hasBattery, true);
  assert.equal(hMbc3.hasRtc, true);
  assert.equal(hMbc3.hasRumble, false);
  assert.equal(hMbc3.ramSizeBytes, 65536);

  const mbc5RumbleRom = makeSyntheticGbRom({
    title: "RUMBLE",
    cgbFlag: 0xc0,
    cartridgeType: 0x1e,
    ramCode: 0x03,
  });
  const hMbc5 = inspectGbCartridgeHeader(mbc5RumbleRom);
  assert.equal(hMbc5.cgbOnly, true);
  assert.equal(hMbc5.mbcKind, "mbc5");
  assert.equal(hMbc5.hasBattery, true);
  assert.equal(hMbc5.hasRumble, true);
  assert.equal(hMbc5.ramSizeBytes, 32768);

  const mbc2Rom = makeSyntheticGbRom({
    title: "MBC2",
    cgbFlag: 0x00,
    cartridgeType: 0x06,
    ramCode: 0x00,
  });
  const hMbc2 = inspectGbCartridgeHeader(mbc2Rom);
  assert.equal(hMbc2.mbcKind, "mbc2");
  assert.equal(hMbc2.hasBattery, true);
  assert.equal(hMbc2.ramSizeBytes, 512);

  // 2. MBC3 RTC 48-byte binary round-trip & combined SRAM+RTC pack/unpack
  const rtc: GbMbc3RtcState = {
    seconds: 59,
    minutes: 45,
    hours: 23,
    daysLow: 0xfe,
    daysHigh: 0x41, // halt bit + day bit 8
    latchedSeconds: 12,
    latchedMinutes: 34,
    latchedHours: 5,
    latchedDaysLow: 0x09,
    latchedDaysHigh: 0x01,
    timestampUnixSec: 1735689600,
  };
  const encodedRtc = encodeGbMbc3Rtc(rtc);
  assert.equal(encodedRtc.byteLength, GB_MBC3_RTC_BYTES);
  assert.deepEqual(decodeGbMbc3Rtc(encodedRtc), rtc);

  const sram = new Uint8Array(8192);
  sram[0] = 0x11;
  sram[8191] = 0xee;
  const packedSave = packGbBatteryAndRtc(sram, rtc);
  assert.equal(packedSave.byteLength, 8192 + 48);
  const unpacked = unpackGbBatteryAndRtc(packedSave, 8192);
  assert.deepEqual(unpacked.sram, sram);
  assert.deepEqual(unpacked.rtc, rtc);

  // 3. MockCore MBC3 RTC progression + OPFS debounced flush + multi-tab BroadcastChannel lock guard
  const core = new MockCore("gb");
  core.mountMedia(GB_MEDIA_SLOT.CARTRIDGE, "rtc.gbc", mbc3RtcRom);
  core.setGbRtcState(rtc);
  const startBuf = new Uint8Array(INPUT_FRAME_BYTES);
  const startIn = createEmptyInputFrame();
  startIn.padButtons[0] = PAD_BIT.START;
  packInputFrame(startIn, startBuf);
  core.runFrame(startBuf);
  assert.equal(core.consumeBatteryDirty(), true);
  assert.equal(core.getGbRtcState()?.seconds, 0);
  assert.equal(core.getGbRtcState()?.minutes, 46);

  const store = new OpfsStore();
  await store.init();
  const bus = createInMemoryBroadcastBus();
  const tab1Locks = new OpfsLockManager(bus.createChannel);
  const tab2Locks = new OpfsLockManager(bus.createChannel);
  const mediaKey = "gb-rtc.gbc";
  const saveKey = gbBatterySaveFilename(mediaKey);
  assert.equal(saveKey, "gb-rtc.gbc.sav");
  assert.equal(gbRtcSaveFilename(mediaKey), "gb-rtc.gbc.rtc");

  const lock1 = await tab1Locks.acquire(mediaKey, 30);
  assert.equal(lock1.status, "owned");
  const lock2 = await tab2Locks.acquire(mediaKey, 30);
  assert.equal(lock2.status, "read-only-conflict");
  assert.equal(tab2Locks.isReadOnly(mediaKey), true);

  // Tab 1 flushes battery RAM + MBC3 RTC via debounced flush controller
  const flushCtrl = new DebouncedFlushController(async () => {
    if (tab1Locks.isReadOnly(mediaKey)) return;
    const data = core.getBatteryRam();
    if (data) await store.writeBytes("saves", saveKey, data);
  }, 40);
  flushCtrl.markDirty();
  await new Promise((r) => setTimeout(r, 80));
  flushCtrl.dispose();

  const persisted = await store.readBytes("saves", saveKey);
  assert.ok(persisted !== null);
  const reloaded = new MockCore("gb");
  reloaded.mountMedia(GB_MEDIA_SLOT.CARTRIDGE, "rtc.gbc", mbc3RtcRom);
  reloaded.loadBatteryRam(persisted);
  assert.equal(reloaded.getGbRtcState()?.minutes, 46);
  assert.equal(reloaded.getGbRtcState()?.timestampUnixSec, rtc.timestampUnixSec + 1);

  // Mounting a standalone 48-byte .rtc file into SAVE_RAM updates RTC while preserving SRAM
  const standaloneRtc: GbMbc3RtcState = { ...rtc, hours: 11, minutes: 22, seconds: 33 };
  reloaded.mountMedia(GB_MEDIA_SLOT.SAVE_RAM, "rtc.rtc", encodeGbMbc3Rtc(standaloneRtc), 48, true);
  assert.equal(reloaded.getGbRtcState()?.hours, 11);
  assert.equal(reloaded.getGbRtcState()?.minutes, 22);
  assert.equal(reloaded.getGbRtcState()?.seconds, 33);
  assert.equal(reloaded.getBatteryRam()?.[0], persisted[0]);
  tab1Locks.dispose();
  tab2Locks.dispose();

  // 4. BYO Boot ROM slots validation, OPFS persistence & Clean-Room Instant Fast-Boot status badges
  assert.equal(validateGbBootRomBytes("gb-boot", new Uint8Array(256)).ok, true);
  assert.equal(validateGbBootRomBytes("gb-boot", new Uint8Array(255)).ok, false);
  assert.equal(validateGbBootRomBytes("gbc-boot", new Uint8Array(2304)).ok, true);
  assert.equal(validateGbBootRomBytes("gbc-boot", new Uint8Array(2048)).ok, false);

  const gbDesc = createSystemDescriptor("gb");
  for (const slot of gbDesc.firmwareSlots) {
    assert.deepEqual(classifyFirmwareSlotStatus(slot, false), { kind: "hle", label: "HLE" });
    assert.deepEqual(classifyFirmwareSlotStatus(slot, true), { kind: "loaded", label: "Loaded" });
  }
  const fastBootStatus = formatGbFirmwareStatus(new Set());
  assert.equal(fastBootStatus.mode, "fast-boot");
  assert.equal(fastBootStatus.badgeText, GB_FAST_BOOT_DEFAULT_BADGE);

  const partialFw = formatGbFirmwareStatus(new Set(["gb-boot"]));
  assert.equal(partialFw.mode, "byo-partial");
  assert.deepEqual(partialFw.loadedKeys, ["gb-boot"]);

  const allFw = formatGbFirmwareStatus(new Set(["gb-boot", "gbc-boot"]));
  assert.equal(allFw.mode, "byo-all");
  assert.equal(allFw.loadedKeys.length, 2);

  await store.writeFirmware("gb", "gb-boot", new Uint8Array(256).fill(0xaa));
  await store.writeFirmware("gb", "gbc-boot", new Uint8Array(2304).fill(0xbb));
  assert.deepEqual(
    (await store.listFirmware("gb")).map((f) => f.key),
    ["gb-boot", "gbc-boot"],
  );
  await store.deleteFirmware("gb", "gb-boot");
  assert.equal(await store.readFirmware("gb", "gb-boot"), null);

  // 5. GbRuntimeConfig OPFS settings persistence & validation
  const customCfg: GbRuntimeConfig = {
    hardwareProfile: "cgb",
    dmgPalettePreset: "custom",
    customDmgPalette: [
      [0xff, 0xf8, 0xe0],
      [0xb0, 0x90, 0x60],
      [0x50, 0x40, 0x30],
      [0x10, 0x0c, 0x08],
    ],
    cgbLcdColorCorrection: false,
    lcdDotGridShader: true,
  };
  await store.saveJson(GB_CONFIG_STORAGE_KEY, customCfg);
  const loadedCfg = await store.loadJson<GbRuntimeConfig>(GB_CONFIG_STORAGE_KEY);
  assert.deepEqual(resolveGbRuntimeConfig(loadedCfg), customCfg);
  assert.deepEqual(resolveGbRuntimeConfig(null), DEFAULT_GB_RUNTIME_CONFIG);
});

test("GB 1P Gamepad InputFrame packing, neutral MIT SVG virtual touch pad & MBC5 haptic rumble pipeline", () => {
  const gbDesc = createSystemDescriptor("gb");
  const mgr = new InputManager(gbDesc);
  assert.equal(mgr.getBindings().ports.length, 1);
  assert.equal(mgr.hasAnalogStick(), false);
  assert.equal(mgr.hasKeyboardMatrix(), false);
  assert.equal(mgr.hasRelativePointer(), false);
  assert.equal(mgr.hasAbsoluteTouch(), false);

  // 1. 1P keyboard + Gamepad packing for all 8 GB buttons (D-Pad, A, B, Select, Start)
  mgr.setKeyState("ArrowUp", true);
  mgr.setKeyState("KeyX", true); // A
  mgr.setKeyState("KeyZ", true); // B
  mgr.setKeyState("ShiftRight", true); // SELECT
  mgr.setKeyState("Enter", true); // START
  const packed = mgr.samplePacked([]);
  const frame = unpackInputFrame(packed);
  assert.equal(
    frame.padButtons[0],
    PAD_BIT.UP | PAD_BIT.A | PAD_BIT.B | PAD_BIT.SELECT | PAD_BIT.START,
  );
  assert.equal(frame.padButtons[1], 0);

  // 2. Neutral MIT SVG virtual touch pad layout: D-Pad + A/B + Select/Start, zero shoulders/stick, zero overlap, zero vendor trademarks
  const layout = deriveVirtualPadLayout(gbDesc);
  assert.equal(layout.hasShoulders, false);
  assert.equal(layout.hasAnalogStick, false);
  assert.deepEqual(
    layout.actionButtons.map((b) => b.id),
    ["B", "A"],
  );
  assert.deepEqual(layout.centerButtons, ["SELECT", "START"]);

  // Verify A & B circles do not overlap
  const btnB = layout.actionButtons[0]!;
  const btnA = layout.actionButtons[1]!;
  assert.ok(Math.hypot(btnA.cx - btnB.cx, btnA.cy - btnB.cy) > btnA.r + btnB.r);

  // Verify D-Pad hit rects do not overlap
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

  const svg = renderVirtualPadSvgMarkup(gbDesc);
  for (const btn of ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "SELECT", "START"]) {
    assert.ok(svg.includes(`data-btn="${btn}"`), `GB virtual pad missing ${btn}`);
  }
  assert.ok(!svg.includes('data-btn="L"') && !svg.includes('data-btn="R"'));
  assert.ok(!svg.includes("vpad-stick"));
  assert.ok(!/nintendo|game\s?boy/i.test(svg), "Virtual pad SVG must stay strictly neutral");

  // 3. MBC5 Rumble end-to-end pipeline: MockCore + WasmHybridCore -> FrameStats.rumble[0] -> Web Gamepad vibrationActuator
  const events: Array<{ kind: "play" | "reset"; params?: DualRumbleEffectParams }> = [];
  const mockPad: GamepadLike = {
    buttons: Array.from({ length: 16 }, () => ({ pressed: false, value: 0 })),
    axes: [0, 0, 0, 0],
    vibrationActuator: {
      type: "dual-rumble",
      playEffect: (_type, params) => {
        events.push({ kind: "play", params });
        return Promise.resolve("complete");
      },
      reset: () => {
        events.push({ kind: "reset" });
        return Promise.resolve("complete");
      },
    },
  };

  // 3a. MockCore with MBC5+Rumble cart
  const rumbleRom = makeSyntheticGbRom({
    title: "MBC5RUMBLE",
    cgbFlag: 0x80,
    cartridgeType: 0x1e,
    ramCode: 0x02,
  });
  const gbCore = new MockCore("gb");
  gbCore.mountMedia(GB_MEDIA_SLOT.CARTRIDGE, "rumble.gbc", rumbleRom);
  gbCore.setGbMbc5RumbleMotor(true);
  const statsOn = gbCore.runFrame(new Uint8Array(INPUT_FRAME_BYTES));
  assert.deepEqual(statsOn.rumble[0], [200, 160]);

  const countOn = mgr.applyRumble(statsOn.rumble, [mockPad], 1000);
  assert.equal(countOn, 1);
  assert.equal(events.length, 1);
  assert.equal(events[0]!.kind, "play");
  assert.ok(Math.abs((events[0]!.params?.strongMagnitude ?? 0) - 200 / 255) < 1e-6);
  assert.ok(Math.abs((events[0]!.params?.weakMagnitude ?? 0) - 160 / 255) < 1e-6);

  gbCore.setGbMbc5RumbleMotor(false);
  const statsOff = gbCore.runFrame(new Uint8Array(INPUT_FRAME_BYTES));
  assert.deepEqual(statsOff.rumble[0], [0, 0]);
  const countOff = mgr.applyRumble(statsOff.rumble, [mockPad], 1032);
  assert.equal(countOff, 1);
  assert.equal(events[1]!.kind, "reset");

  // 3b. WasmHybridCore("gb") reads packed u16 last_frame_rumble(0) from MBC5 WASM core
  const memory = new WebAssembly.Memory({ initial: 4, maximum: 6 });
  const hybrid = new WasmHybridCore(
    "gb",
    memory,
    makeBaseGbBridge({
      last_frame_rumble: (port: number) => (port === 0 ? 0xc0ff : 0),
    }),
  );
  const hybridStats = hybrid.runFrame(new Uint8Array(INPUT_FRAME_BYTES));
  assert.deepEqual(hybridStats.rumble[0], [0xff, 0xc0]);
  assert.equal(mgr.applyRumble(hybridStats.rumble, [mockPad], 2000), 1);
  assert.ok(Math.abs((events[2]!.params?.strongMagnitude ?? 0) - 1.0) < 1e-6);
  assert.ok(Math.abs((events[2]!.params?.weakMagnitude ?? 0) - 0xc0 / 255) < 1e-6);
});

test("GB / GBC Cheats: Game Genie (XXX-XXX, XXX-XXX-XXX), GameShark (01XXYYYY & bank codes), Raw RAM & panel hints", () => {
  // 1. GB Game Genie 6-char (XXX-XXX): value = AB, addr = ((F^0xF)<<12)|(C<<8)|(D<<4)|E
  const gg6 = parseGbGameGenieCode("001-50F", "NOP Entry");
  assert.equal(gg6.kind, "rom-compare-replace");
  assert.equal(gg6.code, "001-50F");
  assert.equal(gg6.value, 0x00);
  assert.equal(gg6.addr, 0x0150);
  assert.equal(gg6.compare, undefined);

  const gg6Max = parseCheatCode("A5F-FF8", "Top ROM", "gb");
  assert.equal(gg6Max.kind, "rom-compare-replace");
  assert.equal(gg6Max.value, 0xa5);
  assert.equal(gg6Max.addr, 0x7fff);

  // 2. GB Game Genie 9-char (XXX-XXX-XXX): compare = ROR2((G<<4)|I) ^ 0xBA
  const gg9Cases: ReadonlyArray<readonly [string, number, number, number]> = [
    ["001-50F-E6A", 0x0150, 0x00, 0x00], // compare 0x00
    ["012-34E-E6E", 0x1234, 0x01, 0x01], // compare 0x01
    ["023-45D-E62", 0x2345, 0x02, 0x02], // compare 0x02
    ["034-56C-E66", 0x3456, 0x03, 0x03], // compare 0x03
    ["001-50F-19E", 0x0150, 0x00, 0x3d], // compare 0x3D (SM83 DEC A)
    ["001-50F-3B7", 0x0150, 0x00, 0x77], // compare 0x77 (SM83 LD (HL), A)
  ];
  for (const [code, expectedAddr, expectedVal, expectedCmp] of gg9Cases) {
    const parsed = parseCheatCode(code, undefined, "gb");
    assert.equal(parsed.kind, "rom-compare-replace", `code ${code}`);
    assert.equal(parsed.addr, expectedAddr, `addr for ${code}`);
    assert.equal(parsed.value, expectedVal, `value for ${code}`);
    assert.equal(parsed.compare, expectedCmp, `compare for ${code}`);
  }
  // Also auto-detects dashed XXX-XXX and XXX-XXX-XXX in generic mode (without systemSlug)
  assert.equal(parseCheatCode("001-50F-19E").compare, 0x3d);
  assert.equal(parseCheatCode("001-50F").addr, 0x0150);

  // Rejects GB Game Genie targeting non-ROM (>= 0x8000, i.e. 6th hex digit < 8)
  assert.throws(() => parseGbGameGenieCode("001-507"), /\$0000-\$7FFF/);
  assert.throws(() => parseGbGameGenieCode("001-50"), /Invalid GB\/GBC Game Genie/);

  // 3. GB / GBC GameShark: 01XXYYYY (little-endian 16-bit RAM address + 8-bit value)
  const gs1 = parseGbGameSharkCode("01FF50C0", "Max Item");
  assert.equal(gs1.kind, "ram-write");
  assert.equal(gs1.code, "01FF50C0");
  assert.equal(gs1.value, 0xff);
  assert.equal(gs1.addr, 0xc050);
  assert.equal(gs1.size, 1);
  assert.equal(gs1.bank, undefined);

  const gs2 = parseCheatCode("019938D3", "Lives", "gb");
  assert.equal(gs2.kind, "ram-write");
  assert.equal(gs2.value, 0x99);
  assert.equal(gs2.addr, 0xd338);

  // Generic mode auto-detects 01XXYYYY targeting RAM >= $8000 as GB GameShark
  const gsGeneric = parseCheatCode("017F80FF");
  assert.equal(gsGeneric.addr, 0xff80);
  assert.equal(gsGeneric.value, 0x7f);

  // CGB WRAM bank (90..97): SVBK maps bank 0 (0x90) -> bank 1 in $D000-$DFFF and Echo $F000-$FDFF
  const gsWramBank0Alias = parseCheatCode("905500D0", "WRAM SVBK 0->1", "gb");
  assert.equal(gsWramBank0Alias.addr, 0xd000);
  assert.equal(gsWramBank0Alias.value, 0x55);
  assert.equal(gsWramBank0Alias.bank, 1);

  const gsWramEcho = parseCheatCode("906612F1", "WRAM Echo SVBK 0->1", "gb");
  assert.equal(gsWramEcho.addr, 0xd112);
  assert.equal(gsWramEcho.value, 0x66);
  assert.equal(gsWramEcho.bank, 1);

  const gsWramBank = parseCheatCode("92AA00D0", "WRAM Bank 2", "gb");
  assert.equal(gsWramBank.addr, 0xd000);
  assert.equal(gsWramBank.value, 0xaa);
  assert.equal(gsWramBank.bank, 2);

  // Fixed WRAM0 ($C000-$CFFF) ignores SVBK bank selection
  const gsWramFixed0 = parseCheatCode("937705C0", "WRAM Fixed 0", "gb");
  assert.equal(gsWramFixed0.addr, 0xc005);
  assert.equal(gsWramFixed0.bank, undefined);

  // Cartridge SRAM bank (80..8F) strictly enforces $A000-$BFFF
  const gsSramBank = parseCheatCode("83CC10A0", "SRAM Bank 3", "gb");
  assert.equal(gsSramBank.addr, 0xa010);
  assert.equal(gsSramBank.value, 0xcc);
  assert.equal(gsSramBank.bank, 3);

  // Rejects disabled 00 prefix, unsupported prefixes, ROM addresses (< $8000), and out-of-range 8X SRAM codes
  assert.throws(() => parseGbGameSharkCode("00FF50C0"), /Unsupported GB\/GBC GameShark/);
  assert.throws(() => parseCheatCode("00FF50C0", undefined, "gb"), /Unsupported GB\/GBC GameShark/);
  assert.throws(() => parseGbGameSharkCode("02FF50C0"), /Unsupported GB\/GBC GameShark/);
  assert.throws(() => parseGbGameSharkCode("01FF5001"), /\$8000-\$FFFF/);
  assert.throws(() => parseGbGameSharkCode("80FF00C0"), /\$A000-\$BFFF/);
  assert.throws(() => parseGbGameSharkCode("8FFF0080"), /\$A000-\$BFFF/);
  assert.throws(() => parseCheatCode("82AA00D0", undefined, "gb"), /\$A000-\$BFFF/);

  // 4. Raw RAM cheats on GB
  const rawGb = parseCheatCode("C010:42", "Raw WRAM", "gb");
  assert.equal(rawGb.kind, "ram-write");
  assert.equal(rawGb.addr, 0xc010);
  assert.equal(rawGb.value, 0x42);
  assert.equal(rawGb.size, 1);

  const rawGb16 = parseCheatCode("C020:2:1234", "Raw 16-bit", "gb");
  assert.equal(rawGb16.addr, 0xc020);
  assert.equal(rawGb16.size, 2);
  assert.equal(rawGb16.value, 0x1234);

  // 5. Validation wrapper & Cheat panel hints/placeholders for GB/GBC
  assert.equal(validateCheatCode("001-50F-19E", "gb").ok, true);
  assert.equal(validateCheatCode("01FF50C0", "gb").ok, true);
  assert.equal(validateCheatCode("C000:FF", "gb").ok, true);
  assert.equal(validateCheatCode("NOT-A-CODE", "gb").ok, false);

  const gbHint = getCheatFormatHint("gb");
  assert.ok(gbHint.includes("XXX-XXX"));
  assert.ok(gbHint.includes("XXX-XXX-XXX"));
  assert.ok(gbHint.includes("01XXYYYY"));
  assert.ok(gbHint.includes("Raw"));
  const gbPlaceholder = getCheatPlaceholder("gb");
  assert.ok(gbPlaceholder.includes("001-50F"));
  assert.ok(gbPlaceholder.includes("01FF50C0"));

  // 6. MockCore("gb") applies GameShark WRAM ($C000..$DFFF) cheats live during runFrame
  const gbCore = new MockCore("gb");
  gbCore.syncCheats([parseCheatCode("01AB10C0", "WRAM Freeze", "gb")]);
  gbCore.runFrame(new Uint8Array(INPUT_FRAME_BYTES));
  assert.equal(gbCore.readRam(0x10, 1)[0], 0xab);
});

test("apps/web/package.json preserves zero runtime dependencies and defines build:wasm:gb", () => {
  const pkgPath = resolve(process.cwd(), "package.json");
  const pkg = JSON.parse(readFileSync(pkgPath, "utf8")) as {
    dependencies?: Record<string, string>;
    scripts?: Record<string, string>;
  };

  assert.deepEqual(pkg.dependencies ?? {}, {}, "apps/web must stay pure Vanilla TS with zero runtime dependencies");
  const script = pkg.scripts?.["build:wasm:gb"];
  assert.ok(typeof script === "string" && script.length > 0, "package.json must define build:wasm:gb");
  assert.ok(script.includes("+simd128"), "build:wasm:gb must enable wasm32 simd128");
  assert.ok(script.includes("-p wasmulator-gb"), "build:wasm:gb must build wasmulator-gb crate");
  assert.ok(script.includes("wasmulator-gb.wasm"), "build:wasm:gb must output wasmulator-gb.wasm");
});
