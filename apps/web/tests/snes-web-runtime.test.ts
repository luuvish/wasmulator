// SPDX-License-Identifier: MIT
// Comprehensive Phase 3 SNES Web Runtime unit test suite:
// - Locked SNES SystemDescriptor contract (512x448, 8:7 PAR, 2P 12-btn + SNES Mouse, Cartridge + SRAM, 5 optional BYO DSP slots)
// - SNES worker protocol & control forwarding (region, Pseudo-HiRes blend, Bob/Weave deinterlace, mouse port, BYO DSP firmware & SRAM)
// - Relative SNES Mouse InputFrame packing (POINTER_FLAG.ACTIVE | RELATIVE, signed deltas, L/R buttons) & 12-button neutral SVG virtual pad
// - Dynamic hi-res/interlace frame presentation metadata (256x224 / 256x239 / 512x224 / 512x448) & zero-churn GPU texture reuse
// - Pure Vanilla TS package.json invariants (`dependencies: {}` and `build:wasm:snes`)

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  INPUT_FRAME_BYTES,
  PAD_BIT,
  POINTER_FLAG,
  unpackInputFrame,
} from "../src/abi/input-frame.js";
import { createSystemDescriptor, MockCore } from "../src/abi/mock-core.js";
import {
  DEFAULT_SNES_RUNTIME_CONFIG,
  DEFAULT_SNES_VIDEO_OPTIONS,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  SNES_DSP_FIRMWARE_KEYS,
  SNES_MEDIA_SLOT,
  SNES_NTSC_FPS,
  SNES_PAL_FPS,
  SystemId,
  type SnesRuntimeConfig,
  type VideoSurfaceView,
} from "../src/abi/types.js";
import {
  normalizeRustDescriptor,
  WasmHybridCore,
  type WasmBridgeMachineInstance,
} from "../src/abi/wasm-loader.js";
import { InputManager } from "../src/input/input-manager.js";
import {
  deriveVirtualPadLayout,
  DPAD_HIT_RECTS,
  renderVirtualPadSvgMarkup,
} from "../src/input/virtual-pad-svg.js";
import {
  computeDisplayViewport,
  createCalibrationForSystem,
  describeFramePresentation,
} from "../src/renderer/calibration.js";
import { WebGl2Backend } from "../src/renderer/webgl2-backend.js";
import { WebGpuBackend } from "../src/renderer/webgpu-backend.js";
import { DebouncedFlushController } from "../src/storage/debounced-flush.js";
import { classifyFirmwareSlotStatus, OpfsStore } from "../src/storage/opfs-store.js";
import {
  formatSnesDspFirmwareStatus,
  resolveSnesRuntimeConfig,
  snesBatterySaveFilename,
  SNES_CONFIG_STORAGE_KEY,
  SNES_HLE_DEFAULT_BADGE,
} from "../src/ui/shell-policy.js";
import {
  dispatchSnesControlMessage,
  getSnesRuntimeConfig,
} from "../src/worker/snes-control.js";

function makeBaseSnesBridge(
  overrides: Partial<WasmBridgeMachineInstance> = {},
): WasmBridgeMachineInstance {
  return {
    descriptor_json: () => JSON.stringify({ display_name: "SNES" }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 16384,
    video_buffer_len: () => 512 * 448 * 4,
    video_width: () => 256,
    video_height: () => 224,
    video_format: () => 0,
    video_field: () => 0,
    audio_buffer_ptr: () => 4096,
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
    debug_memory_regions_json: () => "[]",
    debug_read_memory: () => new Uint8Array(0),
    debug_write_memory: () => 0,
    ...overrides,
  };
}

test("SNES SystemDescriptor matches locked Phase 3 contract (512x448, 8:7 PAR, 2P+Mouse, Cart+SRAM, 5 optional BYO DSP slots)", () => {
  const desc = createSystemDescriptor("snes");
  assert.equal(desc.id, SystemId.Snes);
  assert.equal(desc.slug, "snes");
  assert.equal(desc.displayName, "SNES");
  assert.equal(desc.nativeFpsNum, SNES_NTSC_FPS.num);
  assert.equal(desc.nativeFpsDen, SNES_NTSC_FPS.den);
  assert.ok(Math.abs(desc.nativeFpsNum / desc.nativeFpsDen - 60.0988) < 0.001);
  assert.equal(desc.supportsGpu3d, false);
  assert.equal(desc.supportsSaveState, true);
  assert.equal(desc.defaultRewindStride, 1);

  // Display 0: 512x448 max, 8:7 PAR, 4:3 aspect, non-touch
  assert.equal(desc.displays.length, 1);
  assert.deepEqual(desc.displays[0], {
    id: 0,
    maxWidth: 512,
    maxHeight: 448,
    parNum: 8,
    parDen: 7,
    aspectNum: 4,
    aspectDen: 3,
    touchCapable: false,
  });

  // Input ports: Port 0 P1 Pad (12 buttons), Port 1 P2 Pad (12 buttons), Port 2 SNES Mouse
  assert.equal(desc.inputPorts.length, 3);
  const expectedButtons = [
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
  ];
  assert.equal(desc.inputPorts[0]!.portId, 0);
  assert.equal(desc.inputPorts[0]!.label, "Player 1 Pad");
  assert.deepEqual(desc.inputPorts[0]!.device, {
    kind: "gamepad",
    buttons: expectedButtons,
    axes: [],
  });
  assert.equal(desc.inputPorts[1]!.portId, 1);
  assert.equal(desc.inputPorts[1]!.label, "Player 2 Pad");
  assert.deepEqual(desc.inputPorts[1]!.device, {
    kind: "gamepad",
    buttons: expectedButtons,
    axes: [],
  });
  assert.equal(desc.inputPorts[2]!.portId, 2);
  assert.equal(desc.inputPorts[2]!.label, "SNES Mouse");
  assert.deepEqual(desc.inputPorts[2]!.device, {
    kind: "pointer",
    displayId: 0,
    relative: true,
    buttons: 2,
  });

  // Media slots: Cartridge (.sfc/.smc/.fig/.swc read-only required) + Battery Save SRAM (.srm/.sav writable optional)
  assert.equal(desc.mediaSlots.length, 2);
  assert.equal(desc.mediaSlots[0]!.slotId, SNES_MEDIA_SLOT.CARTRIDGE);
  assert.equal(desc.mediaSlots[0]!.label, "Cartridge");
  assert.deepEqual(desc.mediaSlots[0]!.extensions, [".sfc", ".smc", ".fig", ".swc"]);
  assert.equal(desc.mediaSlots[0]!.writable, false);
  assert.equal(desc.mediaSlots[0]!.required, true);

  assert.equal(desc.mediaSlots[1]!.slotId, SNES_MEDIA_SLOT.SRAM);
  assert.equal(desc.mediaSlots[1]!.label, "Battery Save (SRAM)");
  assert.deepEqual(desc.mediaSlots[1]!.extensions, [".srm", ".sav"]);
  assert.equal(desc.mediaSlots[1]!.writable, true);
  assert.equal(desc.mediaSlots[1]!.required, false);

  // Firmware slots: exact 5 optional BYO DSP uPD77C25 slots with hleAvailable: true and 8192 expected size
  assert.deepEqual(
    desc.firmwareSlots.map((f) => ({
      slotId: f.slotId,
      key: f.key,
      label: f.label,
      required: f.required,
      hleAvailable: f.hleAvailable,
      expectedSizeBytes: f.expectedSizeBytes,
    })),
    [
      {
        slotId: 0,
        key: "snes-dsp1",
        label: "DSP-1 uPD77C25 (Optional BYO LLE)",
        required: false,
        hleAvailable: true,
        expectedSizeBytes: 8192,
      },
      {
        slotId: 1,
        key: "snes-dsp1b",
        label: "DSP-1B uPD77C25 (Optional BYO LLE)",
        required: false,
        hleAvailable: true,
        expectedSizeBytes: 8192,
      },
      {
        slotId: 2,
        key: "snes-dsp2",
        label: "DSP-2 uPD77C25 (Optional BYO LLE)",
        required: false,
        hleAvailable: true,
        expectedSizeBytes: 8192,
      },
      {
        slotId: 3,
        key: "snes-dsp3",
        label: "DSP-3 uPD77C25 (Optional BYO LLE)",
        required: false,
        hleAvailable: true,
        expectedSizeBytes: 8192,
      },
      {
        slotId: 4,
        key: "snes-dsp4",
        label: "DSP-4 uPD77C25 (Optional BYO LLE)",
        required: false,
        hleAvailable: true,
        expectedSizeBytes: 8192,
      },
    ],
  );

  // Default HLE firmware status badge & per-slot status pills
  const emptyStatus = formatSnesDspFirmwareStatus(new Set());
  assert.equal(emptyStatus.mode, "hle");
  assert.equal(emptyStatus.badgeText, SNES_HLE_DEFAULT_BADGE);
  assert.equal(emptyStatus.badgeText, "Clean-Room HLE Active (No BIOS/DSP ROM required)");
  for (const fw of desc.firmwareSlots) {
    assert.deepEqual(classifyFirmwareSlotStatus(fw, false), { kind: "hle", label: "HLE" });
    assert.deepEqual(classifyFirmwareSlotStatus(fw, true), { kind: "loaded", label: "Loaded" });
  }

  const partialStatus = formatSnesDspFirmwareStatus(new Set(["snes-dsp1", "snes-dsp4"]));
  assert.equal(partialStatus.mode, "lle-partial");
  assert.deepEqual(partialStatus.loadedDspKeys, ["snes-dsp1", "snes-dsp4"]);

  const allStatus = formatSnesDspFirmwareStatus(new Set(SNES_DSP_FIRMWARE_KEYS));
  assert.equal(allStatus.mode, "lle-all");
  assert.equal(allStatus.loadedDspKeys.length, 5);

  // Extension detection & slot routing
  assert.equal(detectSystemFromFilename("homebrew.sfc"), "snes");
  assert.equal(detectSystemFromFilename("DEMO.SMC"), "snes");
  assert.equal(detectSystemFromFilename("homebrew.fig"), "snes");
  assert.equal(detectSystemFromFilename("DEMO.FIG"), "snes");
  assert.equal(detectSystemFromFilename("homebrew.swc"), "snes");
  assert.equal(detectSystemFromFilename("DEMO.SWC"), "snes");
  assert.equal(detectMediaSlotForFilename("snes", "game.sfc"), SNES_MEDIA_SLOT.CARTRIDGE);
  assert.equal(detectMediaSlotForFilename("snes", "game.smc"), SNES_MEDIA_SLOT.CARTRIDGE);
  assert.equal(detectMediaSlotForFilename("snes", "game.fig"), SNES_MEDIA_SLOT.CARTRIDGE);
  assert.equal(detectMediaSlotForFilename("snes", "GAME.FIG"), SNES_MEDIA_SLOT.CARTRIDGE);
  assert.equal(detectMediaSlotForFilename("snes", "game.swc"), SNES_MEDIA_SLOT.CARTRIDGE);
  assert.equal(detectMediaSlotForFilename("snes", "GAME.SWC"), SNES_MEDIA_SLOT.CARTRIDGE);
  assert.equal(detectMediaSlotForFilename("snes", "game.srm"), SNES_MEDIA_SLOT.SRAM);
  assert.equal(detectMediaSlotForFilename("snes", "game.sav"), SNES_MEDIA_SLOT.SRAM);

  // Rust SNES_DESCRIPTOR JSON normalization
  const normalized = normalizeRustDescriptor(
    "snes",
    JSON.stringify({
      display_name: "SNES",
      native_fps_num: 39375000,
      native_fps_den: 655171,
      displays: [
        {
          id: 0,
          max_width: 512,
          max_height: 448,
          par_num: 8,
          par_den: 7,
          aspect_num: 4,
          aspect_den: 3,
          touch_capable: false,
        },
      ],
      input_ports: [
        {
          port_id: 2,
          label: "SNES Mouse",
          kind: { type: "Pointer", display_id: 0, relative: true, buttons: 2 },
        },
      ],
      media_slots: [
        { slot_id: 0, name: "Cartridge", extensions: ["sfc", "smc", "fig", "swc"], writable: false, required: true },
        { slot_id: 1, name: "Battery Save (SRAM)", extensions: ["srm", "sav"], writable: true, required: false },
      ],
      firmware_slots: [
        {
          slot_id: 0,
          id: "snes-dsp1",
          display_name: "DSP-1 uPD77C25 (Optional BYO LLE)",
          required: false,
          hle_available: true,
          expected_size: 8192,
        },
      ],
    }),
  );
  assert.equal(normalized.displays[0]!.maxWidth, 512);
  assert.equal(normalized.displays[0]!.maxHeight, 448);
  assert.deepEqual(normalized.mediaSlots[0]!.extensions, [".sfc", ".smc", ".fig", ".swc"]);
  assert.deepEqual(normalized.mediaSlots[1]!.extensions, [".srm", ".sav"]);
  assert.equal(normalized.mediaSlots[1]!.writable, true);
  assert.equal(normalized.firmwareSlots[0]!.hleAvailable, true);
  assert.equal(normalized.firmwareSlots[0]!.expectedSizeBytes, 8192);
});

test("SNES worker protocol & control forwarding cover region, Pseudo-HiRes/Bob-Weave, mouse port, BYO DSP firmware & SRAM", async () => {
  // 1. WasmHybridCore control forwarding via worker protocol dispatcher
  const memory = new WebAssembly.Memory({ initial: 20, maximum: 24 });
  const regionCalls: string[] = [];
  const videoOptCalls: Array<{ pseudoHiresBlend: boolean; deinterlace: string }> = [];
  const mousePortCalls: number[] = [];
  const mountedMediaCalls: Array<{ slotId: number; len: number; writable: boolean }> = [];
  const mountedFwCalls: Array<{ slotId: string; len: number }> = [];
  const clearedFwCalls: string[] = [];
  let sramStore = new Uint8Array(8192);
  let dirtyFlag = false;

  const bridge = makeBaseSnesBridge({
    persistent_dirty: () => dirtyFlag,
    set_region: (region: string) => {
      regionCalls.push(region);
    },
    set_snes_video_options: (pseudoHiresBlend: boolean, deinterlace: string) => {
      videoOptCalls.push({ pseudoHiresBlend, deinterlace });
    },
    set_snes_mouse_port: (port: number) => {
      mousePortCalls.push(port);
    },
    mount_media: (slotId: number, bytes: Uint8Array, writable: boolean) => {
      mountedMediaCalls.push({ slotId, len: bytes.byteLength, writable });
      if (slotId === SNES_MEDIA_SLOT.SRAM) {
        sramStore = new Uint8Array(bytes);
      }
    },
    export_media: (slotId: number) => {
      if (slotId === SNES_MEDIA_SLOT.SRAM) {
        return new Uint8Array(sramStore);
      }
      return new Uint8Array(0);
    },
    mount_firmware: (slotId: string, bytes: Uint8Array) => {
      mountedFwCalls.push({ slotId, len: bytes.byteLength });
    },
    clear_firmware: (slotId: string) => {
      clearedFwCalls.push(slotId);
    },
  });

  const hybrid = new WasmHybridCore("snes", memory, bridge);
  assert.deepEqual(getSnesRuntimeConfig(hybrid), DEFAULT_SNES_RUNTIME_CONFIG);

  // Region forwarding: PAL -> NTSC
  const palReply = dispatchSnesControlMessage(hybrid, { type: "set-snes-region", region: "pal" });
  assert.equal(palReply.clearRewind, true);
  assert.deepEqual(palReply.response, {
    type: "snes-region-updated",
    region: "pal",
    nativeFpsNum: SNES_PAL_FPS.num,
    nativeFpsDen: SNES_PAL_FPS.den,
  });
  const ntscReply = dispatchSnesControlMessage(hybrid, { type: "set-snes-region", region: "ntsc" });
  assert.deepEqual(ntscReply.response, {
    type: "snes-region-updated",
    region: "ntsc",
    nativeFpsNum: SNES_NTSC_FPS.num,
    nativeFpsDen: SNES_NTSC_FPS.den,
  });
  assert.deepEqual(regionCalls, ["pal", "ntsc"]);

  // Video options forwarding: Pseudo-HiRes horizontal blend + Bob/Weave deinterlace
  const bobReply = dispatchSnesControlMessage(hybrid, {
    type: "set-snes-video-options",
    options: { pseudoHiresBlend: false, deinterlace: "bob" },
  });
  assert.deepEqual(bobReply.response, {
    type: "snes-video-options-updated",
    options: { pseudoHiresBlend: false, deinterlace: "bob" },
  });
  const weaveReply = dispatchSnesControlMessage(hybrid, {
    type: "set-snes-video-options",
    options: { pseudoHiresBlend: true, deinterlace: "weave" },
  });
  assert.deepEqual(weaveReply.response, {
    type: "snes-video-options-updated",
    options: { pseudoHiresBlend: true, deinterlace: "weave" },
  });
  assert.deepEqual(videoOptCalls, [
    { pseudoHiresBlend: false, deinterlace: "bob" },
    { pseudoHiresBlend: true, deinterlace: "weave" },
  ]);

  // SNES Mouse port forwarding (-1 auto/off, 0 Port 1, 1 Port 2)
  for (const port of [0, 1, -1] as const) {
    const portReply = dispatchSnesControlMessage(hybrid, {
      type: "set-snes-mouse-port",
      port,
    });
    assert.deepEqual(portReply.response, {
      type: "snes-mouse-port-updated",
      port,
    });
  }
  assert.deepEqual(mousePortCalls, [0, 1, -1]);

  // Optional BYO DSP firmware upload & clear (`mount_firmware` / `clear_firmware`)
  const dspRom = new Uint8Array(8192).fill(0x5a);
  const fwMountReply = dispatchSnesControlMessage(hybrid, {
    type: "mount-firmware",
    slotKey: "snes-dsp1",
    bytes: dspRom,
  });
  assert.equal(fwMountReply.response?.type, "firmware-mounted");
  if (fwMountReply.response?.type === "firmware-mounted") {
    assert.equal(fwMountReply.response.ok, true);
    assert.equal(fwMountReply.response.slotKey, "snes-dsp1");
  }
  const fwClearReply = dispatchSnesControlMessage(hybrid, {
    type: "clear-firmware",
    slotKey: "snes-dsp1",
  });
  assert.equal(fwClearReply.response?.type, "firmware-cleared");
  if (fwClearReply.response?.type === "firmware-cleared") {
    assert.equal(fwClearReply.response.ok, true);
    assert.equal(fwClearReply.response.slotKey, "snes-dsp1");
  }
  assert.deepEqual(mountedFwCalls, [{ slotId: "snes-dsp1", len: 8192 }]);
  assert.deepEqual(clearedFwCalls, ["snes-dsp1"]);

  // Battery SRAM slot 1 load (`mount_media(1, bytes, true)`) + OPFS export (`export_media(1)`)
  const initialSram = new Uint8Array(8192);
  initialSram[0] = 0x42;
  initialSram[8191] = 0x99;
  dispatchSnesControlMessage(hybrid, { type: "load-battery", bytes: initialSram });
  assert.deepEqual(mountedMediaCalls, [{ slotId: SNES_MEDIA_SLOT.SRAM, len: 8192, writable: true }]);

  // Simulate game mutating SRAM byte and marking persistent_dirty()
  sramStore[16] = 0xde;
  dirtyFlag = true;
  assert.equal(hybrid.consumeBatteryDirty(), true);

  const batteryReply = dispatchSnesControlMessage(hybrid, {
    type: "flush-battery",
    reqId: 10,
    reason: "debounce-2s",
  });
  assert.equal(batteryReply.response?.type, "battery-data");
  if (batteryReply.response?.type === "battery-data") {
    assert.ok(batteryReply.response.bytes !== null);
    assert.equal(batteryReply.response.bytes.byteLength, 8192);
    assert.equal(batteryReply.response.bytes[0], 0x42);
    assert.equal(batteryReply.response.bytes[16], 0xde);
    assert.equal(batteryReply.response.bytes[8191], 0x99);
  }

  const slotExportReply = dispatchSnesControlMessage(hybrid, {
    type: "flush-media-slot",
    reqId: 11,
    slotId: SNES_MEDIA_SLOT.SRAM,
    reason: "manual-save",
  });
  assert.equal(slotExportReply.response?.type, "media-slot-data");
  if (slotExportReply.response?.type === "media-slot-data") {
    assert.equal(slotExportReply.response.slotId, SNES_MEDIA_SLOT.SRAM);
    assert.equal(slotExportReply.response.bytes?.[16], 0xde);
  }

  // 2. Feature-detection safety when running against WASM without optional SNES exports
  const minimalHybrid = new WasmHybridCore("snes", memory, makeBaseSnesBridge());
  dispatchSnesControlMessage(minimalHybrid, { type: "set-snes-region", region: "pal" });
  dispatchSnesControlMessage(minimalHybrid, {
    type: "set-snes-video-options",
    options: { pseudoHiresBlend: false, deinterlace: "bob" },
  });
  dispatchSnesControlMessage(minimalHybrid, { type: "set-snes-mouse-port", port: 1 });
  dispatchSnesControlMessage(minimalHybrid, { type: "clear-firmware", slotKey: "snes-dsp2" });
  assert.equal(minimalHybrid.getSnesRegion(), "pal");
  assert.deepEqual(minimalHybrid.getSnesVideoOptions(), {
    pseudoHiresBlend: false,
    deinterlace: "bob",
  });
  assert.equal(minimalHybrid.getSnesMousePort(), 1);

  // 3. MockCore SNES renders valid test pattern & handles region, Pseudo-HiRes, Bob/Weave & SRAM cleanly
  const mock = new MockCore("snes");
  assert.equal(mock.getVideoSurface().width, 256);
  assert.equal(mock.getVideoSurface().height, 224);

  const neutral = new Uint8Array(INPUT_FRAME_BYTES);
  dispatchSnesControlMessage(mock, {
    type: "set-snes-video-options",
    options: { pseudoHiresBlend: false, deinterlace: "weave" },
  });
  mock.runFrame(neutral);
  const rawPixels = new Uint8Array(mock.getVideoSurface().pixels);

  mock.reset("hard");
  dispatchSnesControlMessage(mock, {
    type: "set-snes-video-options",
    options: { pseudoHiresBlend: true, deinterlace: "weave" },
  });
  mock.runFrame(neutral);
  const blendedPixels = new Uint8Array(mock.getVideoSurface().pixels);
  // Pseudo-HiRes horizontal blend averages adjacent pixels on the calibration band (row 58, col 16/17)
  const offEven = (58 * 256 + 16) * 4;
  const offOdd = offEven + 4;
  assert.ok(
    rawPixels[offEven] !== rawPixels[offOdd],
    "Unblended Pseudo-HiRes swatch has distinct adjacent sub/main pixels",
  );
  assert.equal(
    blendedPixels[offEven],
    blendedPixels[offOdd],
    "Pseudo-HiRes horizontal blending merges adjacent sub/main pixels",
  );

  // PAL switch adapts MockCore FPS & 239-line height cleanly; interlace 512x448 Bob/Weave succeeds
  dispatchSnesControlMessage(mock, { type: "set-snes-region", region: "pal" });
  assert.equal(mock.descriptor.nativeFpsNum, SNES_PAL_FPS.num);
  assert.equal(mock.getVideoSurface().height, 239);

  mock.setDisplayMode(512, 448, "even");
  dispatchSnesControlMessage(mock, {
    type: "set-snes-video-options",
    options: { pseudoHiresBlend: true, deinterlace: "bob" },
  });
  mock.runFrame(neutral);
  const bobSurface = mock.getVideoSurface();
  assert.equal(bobSurface.width, 512);
  assert.equal(bobSurface.height, 448);
  assert.ok(bobSurface.interlacedField === "even" || bobSurface.interlacedField === "odd");

  // 4. OPFS persistence for SNES BYO DSP firmware, Battery SRAM (.srm), and snes-config settings
  const store = new OpfsStore();
  await store.init();
  await store.writeFirmware("snes", "snes-dsp1", dspRom);
  await store.writeFirmware("snes", "snes-dsp4", dspRom);
  assert.deepEqual(
    (await store.listFirmware("snes")).map((e) => e.key),
    ["snes-dsp1", "snes-dsp4"],
  );
  await store.deleteFirmware("snes", "snes-dsp1");
  assert.equal(await store.readFirmware("snes", "snes-dsp1"), null);

  const srmKey = snesBatterySaveFilename("snes-rpg.sfc");
  assert.equal(srmKey, "snes-rpg.sfc.srm");
  assert.equal(snesBatterySaveFilename("snes-rpg.fig"), "snes-rpg.fig.srm");
  assert.equal(snesBatterySaveFilename("snes-rpg.swc"), "snes-rpg.swc.srm");
  const flusher = new DebouncedFlushController(async () => {
    await store.writeBytes("saves", srmKey, sramStore);
  }, 40);
  flusher.markDirty();
  await new Promise((r) => setTimeout(r, 80));
  flusher.dispose();
  assert.deepEqual(await store.readBytes("saves", srmKey), sramStore);

  const customCfg: SnesRuntimeConfig = {
    region: "pal",
    videoOptions: { pseudoHiresBlend: false, deinterlace: "bob" },
    mousePort: 1,
  };
  await store.saveJson(SNES_CONFIG_STORAGE_KEY, customCfg);
  const loadedCfg = await store.loadJson<SnesRuntimeConfig>(SNES_CONFIG_STORAGE_KEY);
  assert.deepEqual(resolveSnesRuntimeConfig(loadedCfg), customCfg);
  assert.deepEqual(resolveSnesRuntimeConfig(null), {
    region: "ntsc",
    videoOptions: DEFAULT_SNES_VIDEO_OPTIONS,
    mousePort: -1,
  });
});

test("Relative SNES Mouse InputFrame packing (ACTIVE | RELATIVE, signed deltas, L/R buttons) & 12-button neutral SVG virtual pad", () => {
  const snesDesc = createSystemDescriptor("snes");
  const mgr = new InputManager(snesDesc);
  assert.equal(mgr.hasRelativePointer(), true);
  assert.equal(mgr.hasKeyboardMatrix(), false);
  assert.equal(mgr.getBindings().ports.length, 2);

  // Verify all 12 SNES gamepad buttons bind and pack cleanly on P1
  mgr.setKeyState("KeyS", true); // X
  mgr.setKeyState("KeyA", true); // Y
  mgr.setKeyState("KeyQ", true); // L
  mgr.setKeyState("KeyE", true); // R
  let frame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(
    frame.padButtons[0] & (PAD_BIT.X | PAD_BIT.Y | PAD_BIT.L | PAD_BIT.R),
    PAD_BIT.X | PAD_BIT.Y | PAD_BIT.L | PAD_BIT.R,
  );
  mgr.setKeyState("KeyS", false);
  mgr.setKeyState("KeyA", false);
  mgr.setKeyState("KeyQ", false);
  mgr.setKeyState("KeyE", false);

  // Pointer Lock lifecycle + signed relative deltas + L/R buttons
  const docListeners = new Map<string, Array<(ev: unknown) => void>>();
  const winListeners = new Map<string, Array<(ev: unknown) => void>>();
  const canvasListeners = new Map<string, Array<(ev: unknown) => void>>();
  const makeTarget = (map: Map<string, Array<(ev: unknown) => void>>) => ({
    addEventListener(type: string, fn: (ev: unknown) => void) {
      const arr = map.get(type) ?? [];
      arr.push(fn);
      map.set(type, arr);
    },
    removeEventListener(type: string, fn: (ev: unknown) => void) {
      const arr = map.get(type);
      if (!arr) return;
      const idx = arr.indexOf(fn);
      if (idx >= 0) arr.splice(idx, 1);
    },
  });
  const fire = (map: Map<string, Array<(ev: unknown) => void>>, type: string, ev: unknown) => {
    for (const fn of map.get(type) ?? []) fn(ev);
  };

  const fakeCanvas = makeTarget(canvasListeners) as unknown as HTMLCanvasElement;
  const fakeDoc = { ...makeTarget(docListeners), pointerLockElement: null as Element | null };
  const fakeWin = makeTarget(winListeners) as unknown as Window;
  const unbind = mgr.attachPointerLock(fakeCanvas, fakeDoc as unknown as Document, fakeWin);

  // Unlocked mouse movement is ignored
  fire(winListeners, "mousemove", { movementX: 25, movementY: -15 });
  frame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(frame.pointerFlags, 0);
  assert.equal(frame.pointerX, 0);
  assert.equal(frame.pointerY, 0);

  // Engage Pointer Lock
  fakeDoc.pointerLockElement = fakeCanvas;
  fire(docListeners, "pointerlockchange", {});
  assert.equal(mgr.isPointerLockActive(), true);

  fire(winListeners, "mousemove", { movementX: -14, movementY: 9 });
  fire(winListeners, "mousemove", { movementX: -6, movementY: 11 });
  fire(winListeners, "mousedown", { button: 0, preventDefault: () => {} }); // Left button (bit 0)
  fire(winListeners, "mousedown", { button: 2, preventDefault: () => {} }); // Right button (bit 1)

  const packed = mgr.samplePacked([]);
  assert.equal(packed.byteLength, INPUT_FRAME_BYTES);
  const view = new DataView(packed.buffer, packed.byteOffset, INPUT_FRAME_BYTES);
  // Check raw binary wire layout matching crates/core/api/src/input.rs (128B Phase 4.5 layout)
  assert.equal(view.getInt16(64, true), -20, "pointer_x signed i16 LE");
  assert.equal(view.getInt16(66, true), 20, "pointer_y signed i16 LE");
  assert.equal(view.getUint8(68), 0x03, "pointer_buttons L|R");
  assert.equal(
    view.getUint8(69),
    POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE,
    "pointer_flags ACTIVE | RELATIVE | display 0",
  );

  frame = unpackInputFrame(packed);
  assert.equal(frame.pointerX, -20);
  assert.equal(frame.pointerY, 20);
  assert.equal(frame.pointerButtons, 0x03);
  assert.equal(
    frame.pointerFlags & (POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE),
    POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE,
  );

  // Next frame with no movement resets relative deltas to 0 while keeping Right button pressed
  fire(winListeners, "mouseup", { button: 0 });
  frame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(frame.pointerX, 0);
  assert.equal(frame.pointerY, 0);
  assert.equal(frame.pointerButtons, 0x02);
  assert.equal(
    frame.pointerFlags & (POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE),
    POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE,
  );

  // Release Pointer Lock -> flags and buttons clear
  fakeDoc.pointerLockElement = null;
  fire(docListeners, "pointerlockchange", {});
  assert.equal(mgr.isPointerLockActive(), false);
  frame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(frame.pointerButtons, 0);
  assert.equal(frame.pointerFlags, 0);
  unbind();

  // Neutral SVG Virtual Touch Pad renders all 12 SNES buttons cleanly with ZERO geometric overlap
  const layout = deriveVirtualPadLayout(snesDesc);
  assert.equal(layout.hasShoulders, true);
  assert.deepEqual(
    layout.actionButtons.map((b) => b.id),
    ["X", "B", "Y", "A"],
  );
  assert.deepEqual(layout.centerButtons, ["SELECT", "START"]);

  // Verify A/B/X/Y circle pairwise distance > sum of radii and within 0..160 bounds
  for (let i = 0; i < layout.actionButtons.length; i++) {
    const a = layout.actionButtons[i]!;
    assert.ok(a.cx - a.r >= 0 && a.cx + a.r <= 160);
    assert.ok(a.cy - a.r >= 0 && a.cy + a.r <= 160);
    for (let j = i + 1; j < layout.actionButtons.length; j++) {
      const b = layout.actionButtons[j]!;
      const dist = Math.hypot(a.cx - b.cx, a.cy - b.cy);
      assert.ok(dist > a.r + b.r, `Face buttons ${a.id} and ${b.id} must not overlap`);
    }
  }

  // Verify D-pad hit rects have ZERO pairwise overlap
  for (let i = 0; i < DPAD_HIT_RECTS.length; i++) {
    const r1 = DPAD_HIT_RECTS[i]!;
    for (let j = i + 1; j < DPAD_HIT_RECTS.length; j++) {
      const r2 = DPAD_HIT_RECTS[j]!;
      const separated =
        r1.x + r1.width <= r2.x ||
        r2.x + r2.width <= r1.x ||
        r1.y + r1.height <= r2.y ||
        r2.y + r2.height <= r1.y;
      assert.ok(separated, `D-Pad rects ${r1.id} and ${r2.id} must not overlap`);
    }
  }

  const svgMarkup = renderVirtualPadSvgMarkup(snesDesc);
  for (const btn of ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "X", "Y", "L", "R", "SELECT", "START"]) {
    assert.ok(svgMarkup.includes(`data-btn="${btn}"`), `Virtual pad missing SNES button ${btn}`);
  }
  assert.ok(!/nintendo|super famicom|snes/i.test(svgMarkup), "Virtual pad SVG must stay strictly neutral");
});

test("Dynamic SNES hi-res & interlace frame presentation metadata (256x224, 256x239, 512x224, 512x448) and zero-churn GPU texture reuse", async () => {
  const snesCal87 = createCalibrationForSystem("snes");
  assert.equal(snesCal87.parMode, "8:7");
  assert.equal(snesCal87.overscanCrop, false);
  assert.equal(snesCal87.pseudoHiresBlend, true);
  assert.equal(snesCal87.deinterlace, "weave");

  const snesCal11 = createCalibrationForSystem("snes", { parMode: "1:1" });

  // All 4 NTSC SNES geometry variants (256x224, 512x224, 256x448, 512x448) keep identical viewport (zero jump)
  const ntscModes: ReadonlyArray<readonly [number, number, VideoSurfaceView["interlacedField"], boolean, boolean]> = [
    [256, 224, "progressive", false, false],
    [512, 224, "progressive", true, false],
    [256, 448, "even", false, true],
    [512, 448, "odd", true, true],
  ];

  const refVp87 = computeDisplayViewport(1280, 720, 256, 224, snesCal87);
  const refVp11 = computeDisplayViewport(1280, 720, 256, 224, snesCal11);
  assert.ok(Math.abs(refVp87.width / refVp87.height - (256 * (8 / 7)) / 224) < 0.01);
  assert.ok(Math.abs(refVp11.width / refVp11.height - 256 / 224) < 0.01);
  assert.ok(refVp87.width > refVp11.width, "8:7 PAR renders wider than 1:1 square pixels");

  const makeSurface = (
    width: number,
    height: number,
    interlacedField: VideoSurfaceView["interlacedField"],
  ): VideoSurfaceView => ({
    displayId: 0,
    width,
    height,
    strideBytes: width * 4,
    format: "rgba8888",
    pixels: new Uint8Array(width * height * 4),
    interlacedField,
  });

  for (const [w, h, field, expectHiRes, expectInterlaced] of ntscModes) {
    const meta = describeFramePresentation(makeSurface(w, h, field));
    assert.equal(meta.width, w);
    assert.equal(meta.height, h);
    assert.equal(meta.logicalWidth, 256);
    assert.equal(meta.logicalHeight, 224);
    assert.equal(meta.isHiRes, expectHiRes);
    assert.equal(meta.isInterlaced, expectInterlaced);
    assert.equal(meta.interlacedField, field);

    assert.deepEqual(
      computeDisplayViewport(1280, 720, w, h, snesCal87, field),
      refVp87,
      `SNES ${w}x${h} must preserve exact 8:7 PAR viewport without aspect jump`,
    );
    assert.deepEqual(
      computeDisplayViewport(1280, 720, w, h, snesCal11, field),
      refVp11,
      `SNES ${w}x${h} must preserve exact 1:1 viewport without aspect jump`,
    );
  }

  // PAL 256x239 metadata & Bob deinterlace UV shift on single-field interlaced output
  const palMeta = describeFramePresentation(makeSurface(256, 239, "progressive"));
  assert.equal(palMeta.logicalWidth, 256);
  assert.equal(palMeta.logicalHeight, 239);
  assert.equal(palMeta.isHiRes, false);
  assert.equal(palMeta.isInterlaced, false);

  const bobCal = createCalibrationForSystem("snes", { deinterlace: "bob" });
  const bobEven = computeDisplayViewport(1280, 720, 512, 224, bobCal, "even");
  const bobOdd = computeDisplayViewport(1280, 720, 512, 224, bobCal, "odd");
  assert.ok(bobOdd.uvMinY > bobEven.uvMinY, "Bob mode shifts odd field vertically relative to even field");

  // WasmHybridCore dynamic linear-memory surface switching across all 4 SNES resolutions
  const memory = new WebAssembly.Memory({ initial: 20, maximum: 24 });
  let activeW = 256;
  let activeH = 224;
  let activeField = 0;
  const hybrid = new WasmHybridCore(
    "snes",
    memory,
    makeBaseSnesBridge({
      video_width: () => activeW,
      video_height: () => activeH,
      video_field: () => activeField,
    }),
  );

  for (const [w, h, fCode, fName] of [
    [256, 224, 0, "progressive"],
    [256, 239, 0, "progressive"],
    [512, 224, 0, "progressive"],
    [512, 448, 1, "even"],
    [512, 448, 2, "odd"],
    [256, 224, 0, "progressive"],
  ] as const) {
    activeW = w;
    activeH = h;
    activeField = fCode;
    const surf = hybrid.getVideoSurface();
    assert.equal(surf.width, w);
    assert.equal(surf.height, h);
    assert.equal(surf.interlacedField, fName);
    assert.equal(surf.pixels.byteLength, w * h * 4);
    assert.equal(surf.pixels.buffer, memory.buffer, "Zero-copy view into WASM linear memory");
  }

  // WebGL2 dynamic switching across all 4 SNES resolutions reuses cached textures with zero churn
  let glTexImageCalls = 0;
  let glTexSubImageCalls = 0;
  let glTexDeleteCalls = 0;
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
    createVertexArray: () => ({}),
    createTexture: () => ({}),
    bindTexture: () => {},
    texParameteri: () => {},
    pixelStorei: () => {},
    texImage2D: () => {
      glTexImageCalls++;
    },
    texSubImage2D: () => {
      glTexSubImageCalls++;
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
    deleteTexture: () => {
      glTexDeleteCalls++;
    },
    deleteVertexArray: () => {},
  };

  const glCanvas = {
    width: 1280,
    height: 720,
    getContext: (kind: string) => (kind === "webgl2" ? fakeGl : null),
  } as unknown as HTMLCanvasElement;
  const glBackend = WebGl2Backend.create(glCanvas);
  assert.ok(glBackend !== null);
  glBackend.setCalibration(snesCal87);

  const r1 = glBackend.present2D(makeSurface(256, 224, "progressive"), 1);
  const r2 = glBackend.present2D(makeSurface(256, 239, "progressive"), 2);
  const r3 = glBackend.present2D(makeSurface(512, 224, "progressive"), 3);
  const r4 = glBackend.present2D(makeSurface(512, 448, "even"), 4);
  const r5 = glBackend.present2D(makeSurface(512, 448, "odd"), 5);
  const r6 = glBackend.present2D(makeSurface(256, 224, "progressive"), 6);

  assert.equal(glTexImageCalls, 4, "Each of the 4 SNES resolutions allocates a GL texture once");
  assert.equal(glTexSubImageCalls, 2, "Switching back and alternating interlace fields reuse textures");
  assert.equal(glTexDeleteCalls, 0, "Zero GL texture eviction churn across all 4 SNES modes");
  assert.equal(r1.sourceWidth, 256);
  assert.equal(r1.sourceHeight, 224);
  assert.equal(r2.sourceHeight, 239);
  assert.equal(r3.sourceWidth, 512);
  assert.equal(r4.interlacedField, "even");
  assert.equal(r5.interlacedField, "odd");
  assert.equal(r1.viewportWidth, r3.viewportWidth);
  assert.equal(r3.viewportWidth, r4.viewportWidth);
  assert.equal(r4.viewportHeight, r6.viewportHeight);
  glBackend.dispose();

  // WebGPU dynamic switching across all 4 SNES resolutions keeps all 4 cached with zero evictions
  let gpuCreateTex = 0;
  let gpuDestroyTex = 0;
  const fakeDevice = {
    queue: { writeBuffer: () => {}, writeTexture: () => {}, submit: () => {} },
    lost: new Promise(() => {}),
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createBuffer: () => ({ destroy: () => {} }),
    createTexture: () => {
      gpuCreateTex++;
      return {
        createView: () => ({}),
        destroy: () => {
          gpuDestroyTex++;
        },
      };
    },
    createSampler: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createBindGroup: () => ({}),
    createRenderPipeline: () => ({}),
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
  g.GPUBufferUsage = { COPY_DST: 8, UNIFORM: 64 };
  g.GPUTextureUsage = { COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 };
  g.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2 };

  try {
    const gpuCanvas = {
      width: 1280,
      height: 720,
      getContext: (kind: string) =>
        kind === "webgpu"
          ? { configure: () => {}, getCurrentTexture: () => ({ createView: () => ({}) }) }
          : null,
    } as unknown as HTMLCanvasElement;

    const gpuBackend = await WebGpuBackend.create(gpuCanvas);
    assert.ok(gpuBackend !== null);
    gpuBackend.setCalibration(snesCal87);
    const baseCreates = gpuCreateTex;

    const g1 = gpuBackend.present2D(makeSurface(256, 224, "progressive"), 1);
    gpuBackend.present2D(makeSurface(256, 239, "progressive"), 2);
    const g3 = gpuBackend.present2D(makeSurface(512, 224, "progressive"), 3);
    const g4 = gpuBackend.present2D(makeSurface(512, 448, "even"), 4);
    const createsAfterAll4 = gpuCreateTex;
    assert.equal(createsAfterAll4 - baseCreates, 4);
    assert.equal(gpuDestroyTex, 0, "Zero WebGPU texture eviction churn across all 4 SNES modes");

    // Revisit all modes -> ZERO additional texture allocations
    const g5 = gpuBackend.present2D(makeSurface(512, 448, "odd"), 5);
    gpuBackend.present2D(makeSurface(256, 224, "progressive"), 6);
    gpuBackend.present2D(makeSurface(512, 224, "progressive"), 7);
    assert.equal(gpuCreateTex, createsAfterAll4);
    assert.equal(g1.viewportWidth, g3.viewportWidth);
    assert.equal(g3.viewportWidth, g4.viewportWidth);
    assert.equal(g5.interlacedField, "odd");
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

test("apps/web/package.json preserves zero runtime dependencies and defines build:wasm:snes", () => {
  const pkg = JSON.parse(readFileSync(resolve(process.cwd(), "package.json"), "utf8")) as {
    dependencies?: Record<string, string>;
    scripts?: Record<string, string>;
  };
  assert.deepEqual(pkg.dependencies, {});
  const snesScript = pkg.scripts?.["build:wasm:snes"] ?? "";
  assert.ok(snesScript.includes("-p wasmulator-snes"));
  assert.ok(snesScript.includes("target-feature=+simd128"));
  assert.ok(snesScript.includes("--out-name wasmulator-snes"));
  assert.ok(snesScript.includes("wasmulator-snes.wasm"));
});
