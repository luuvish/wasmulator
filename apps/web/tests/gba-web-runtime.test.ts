// SPDX-License-Identifier: MIT
// Comprehensive Phase 6 GBA Web Runtime unit test suite:
// - Locked GBA SystemId (= 6), SystemSlug ("gba"), GBA_FPS (16777216/280896), GBA_MEDIA_SLOT, GBA_FIRMWARE_KEYS
// - SystemDescriptor metadata (240x160 3:2 1:1 PAR, 1P 10-btn Gamepad, .gba cartridge + save backup, gba-bios 16 KiB HLE)
// - .gba auto-detection & slot routing, Rust descriptor normalization, and 3:2 1:1 PAR calibration
// - WasmHybridCore & gba-control.ts setGbaVideoOptions -> WASM set_video_options(bool), BYO gba-bios & OPFS save persistence
// - GBA GameShark / Action Replay v1/v3 8-hex + 8-hex cheat decoding (8/16/32-bit, conditional, slide, ROM patch)
// - Neutral MIT SVG virtual touch pad layout (D-Pad, A, B, L, R, Start, Select; zero trademarked symbols)
// - MockCore GBA lifecycle (240x160, LCD color correction LUT, 10-btn input, WMLT SaveState, Rewind, WMOV v2) & package.json invariants.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import { parseCheatCode, parseGbaCheatCode, parseGbaCheatLines } from "../src/abi/cheats.js";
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
  RewindBuffer,
} from "../src/abi/rewind-and-containers.js";
import {
  DEFAULT_GBA_RUNTIME_CONFIG,
  DEFAULT_GBA_VIDEO_OPTIONS,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  GBA_FIRMWARE_KEYS,
  GBA_FPS,
  GBA_MEDIA_SLOT,
  SYSTEM_SLUGS,
  SystemId,
  systemIdFromSlug,
  systemSlugFromId,
  type GbaRuntimeConfig,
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
} from "../src/renderer/calibration.js";
import { DebouncedFlushController } from "../src/storage/debounced-flush.js";
import { classifyFirmwareSlotStatus, OpfsStore } from "../src/storage/opfs-store.js";
import {
  formatGbaFirmwareStatus,
  gbaBatterySaveFilename,
  GBA_CONFIG_STORAGE_KEY,
  GBA_HLE_DEFAULT_BADGE,
  resolveGbaRuntimeConfig,
} from "../src/ui/shell-policy.js";
import {
  dispatchGbaControlMessage,
  getGbaRuntimeConfig,
} from "../src/worker/gba-control.js";
import { dispatchSnesControlMessage } from "../src/worker/snes-control.js";

function makeBaseGbaBridge(
  overrides: Partial<WasmBridgeMachineInstance> = {},
): WasmBridgeMachineInstance {
  return {
    descriptor_json: () => JSON.stringify({ display_name: "GBA" }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 16384,
    video_buffer_len: () => 240 * 160 * 4,
    video_width: () => 240,
    video_height: () => 160,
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

test("GBA SystemId (= 6), constants, SystemDescriptor (240x160, gba-bios HLE slot), .gba auto-detect & calibration match Phase 6 spec", () => {
  assert.equal(SystemId.Gba, 6);
  assert.equal(systemSlugFromId(SystemId.Gba), "gba");
  assert.equal(systemIdFromSlug("gba"), SystemId.Gba);
  assert.ok(SYSTEM_SLUGS.includes("gba"));

  assert.deepEqual(GBA_FPS, { num: 16777216, den: 280896 });
  assert.deepEqual(GBA_MEDIA_SLOT, { CARTRIDGE: 0, SAVE: 1 });
  assert.deepEqual(GBA_FIRMWARE_KEYS, ["gba-bios"]);
  assert.deepEqual(DEFAULT_GBA_VIDEO_OPTIONS, { lcdColorCorrection: true });

  const desc = createSystemDescriptor("gba");
  assert.equal(desc.id, SystemId.Gba);
  assert.equal(desc.slug, "gba");
  assert.equal(desc.displayName, "GBA");
  assert.equal(desc.nativeFpsNum, 16777216);
  assert.equal(desc.nativeFpsDen, 280896);
  assert.ok(Math.abs(desc.nativeFpsNum / desc.nativeFpsDen - 59.7275) < 0.001);
  assert.equal(desc.supportsGpu3d, false);
  assert.equal(desc.supportsSaveState, true);
  assert.equal(desc.defaultRewindStride, 1);

  // Single 240x160 3:2 1:1 PAR non-touch LCD
  assert.equal(desc.displays.length, 1);
  assert.deepEqual(desc.displays[0], {
    id: 0,
    maxWidth: 240,
    maxHeight: 160,
    parNum: 1,
    parDen: 1,
    aspectNum: 3,
    aspectDen: 2,
    touchCapable: false,
  });

  // 1P Handheld Gamepad (10 GBA buttons, zero axes)
  assert.equal(desc.inputPorts.length, 1);
  assert.equal(desc.inputPorts[0]!.portId, 0);
  assert.deepEqual(desc.inputPorts[0]!.device, {
    kind: "gamepad",
    buttons: ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "L", "R", "SELECT", "START"],
    axes: [],
  });

  // Media slots: .gba Cartridge (slot 0) + writable Save Backup (slot 1)
  assert.equal(desc.mediaSlots.length, 2);
  assert.equal(desc.mediaSlots[0]!.slotId, GBA_MEDIA_SLOT.CARTRIDGE);
  assert.deepEqual(desc.mediaSlots[0]!.extensions, [".gba"]);
  assert.equal(desc.mediaSlots[0]!.writable, false);
  assert.equal(desc.mediaSlots[0]!.required, true);
  assert.equal(desc.mediaSlots[1]!.slotId, GBA_MEDIA_SLOT.SAVE);
  assert.equal(desc.mediaSlots[1]!.writable, true);
  assert.equal(desc.mediaSlots[1]!.required, false);

  // Optional BYO gba-bios (16 KiB) with clean-room HLE default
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
        key: "gba-bios",
        required: false,
        hleAvailable: true,
        expectedSizeBytes: 16384,
        category: "bios",
      },
    ],
  );

  // HLE default status vs BYO gba-bios installed status
  const hleStatus = formatGbaFirmwareStatus(new Set());
  assert.equal(hleStatus.mode, "hle");
  assert.equal(hleStatus.badgeText, GBA_HLE_DEFAULT_BADGE);
  assert.deepEqual(classifyFirmwareSlotStatus(desc.firmwareSlots[0]!, false), {
    kind: "hle",
    label: "HLE",
  });
  assert.deepEqual(classifyFirmwareSlotStatus(desc.firmwareSlots[0]!, true), {
    kind: "loaded",
    label: "Loaded",
  });
  const byoStatus = formatGbaFirmwareStatus(new Set(["gba-bios"]));
  assert.equal(byoStatus.mode, "byo");
  assert.deepEqual(byoStatus.loadedKeys, ["gba-bios"]);

  // Auto-detection & slot routing for .gba and save files
  assert.equal(detectSystemFromFilename("homebrew.gba"), "gba");
  assert.equal(detectSystemFromFilename("ARM_TEST.GBA"), "gba");
  assert.equal(detectMediaSlotForFilename("gba", "demo.gba"), GBA_MEDIA_SLOT.CARTRIDGE);
  assert.equal(detectMediaSlotForFilename("gba", "demo.sav"), GBA_MEDIA_SLOT.SAVE);
  assert.equal(detectMediaSlotForFilename("gba", "demo.srm"), GBA_MEDIA_SLOT.SAVE);
  assert.equal(detectMediaSlotForFilename("gba", "demo.eep"), GBA_MEDIA_SLOT.SAVE);
  assert.equal(detectMediaSlotForFilename("gba", "demo.fla"), GBA_MEDIA_SLOT.SAVE);

  // Rust GBA_DESCRIPTOR JSON normalization
  const normalized = normalizeRustDescriptor(
    "gba",
    JSON.stringify({
      display_name: "GBA",
      native_fps_num: 16777216,
      native_fps_den: 280896,
      displays: [
        {
          id: 0,
          max_width: 240,
          max_height: 160,
          par_num: 1,
          par_den: 1,
          aspect_num: 3,
          aspect_den: 2,
          touch_capable: false,
        },
      ],
      input_ports: [
        {
          port_id: 0,
          label: "Handheld Pad",
          kind: {
            type: "Gamepad",
            buttons: [
              { id: "up" },
              { id: "down" },
              { id: "left" },
              { id: "right" },
              { id: "a" },
              { id: "b" },
              { id: "l" },
              { id: "r" },
              { id: "select" },
              { id: "start" },
            ],
            axes: [],
          },
        },
      ],
      media_slots: [
        {
          slot_id: 0,
          name: "Cartridge",
          extensions: [".gba"],
          writable: false,
          required: true,
        },
      ],
      firmware_slots: [
        {
          slot_id: 0,
          id: "gba-bios",
          display_name: "GBA BIOS (Optional BYO)",
          required: false,
          hle_available: true,
          expected_size: 16384,
        },
      ],
      supports_gpu_3d: false,
      supports_save_state: true,
      default_rewind_stride: 1,
    }),
  );
  assert.equal(normalized.id, SystemId.Gba);
  assert.equal(normalized.displays[0]!.maxWidth, 240);
  assert.equal(normalized.displays[0]!.maxHeight, 160);
  assert.equal(normalized.firmwareSlots[0]!.key, "gba-bios");
  assert.equal(normalized.firmwareSlots[0]!.expectedSizeBytes, 16384);
  assert.equal(normalized.firmwareSlots[0]!.hleAvailable, true);
  assert.equal(normalized.firmwareSlots[0]!.category, "bios");
  assert.equal(normalized.supportsGpu3d, false);
  assert.equal(normalized.defaultRewindStride, 1);

  // GBA Display calibration keeps exact 3:2 aspect ratio at 1:1 PAR without NES overscan crop
  const gbaCal = createCalibrationForSystem("gba");
  assert.equal(gbaCal.parMode, "1:1");
  assert.equal(gbaCal.overscanCrop, false);
  assert.equal(gbaCal.lcdColorCorrection, false);
  const vp = computeDisplayViewport(1200, 900, 240, 160, gbaCal);
  assert.ok(Math.abs(vp.width / vp.height - 1.5) < 0.01);
});

test("WasmHybridCore & gba-control.ts forward setGbaVideoOptions -> set_video_options(bool), BYO gba-bios & OPFS save persistence", async () => {
  const memory = new WebAssembly.Memory({ initial: 16, maximum: 20 });
  const videoOptCalls: boolean[] = [];
  const mountedFwCalls: Array<{ slotId: string; len: number }> = [];
  const clearedFwCalls: string[] = [];
  const mountedMediaCalls: Array<{ slotId: number; len: number; writable: boolean }> = [];
  let saveStore = new Uint8Array(32768);
  let dirtyFlag = false;

  const bridge = makeBaseGbaBridge({
    persistent_dirty: () => dirtyFlag,
    video_options_json: () => JSON.stringify({ lcd_color_correction: true }),
    set_video_options: (lcdColorCorrection: boolean) => {
      videoOptCalls.push(lcdColorCorrection);
    },
    mount_firmware: (slotId: string, bytes: Uint8Array) => {
      mountedFwCalls.push({ slotId, len: bytes.byteLength });
    },
    clear_firmware: (slotId: string) => {
      clearedFwCalls.push(slotId);
    },
    mount_media: (slotId: number, bytes: Uint8Array, writable: boolean) => {
      mountedMediaCalls.push({ slotId, len: bytes.byteLength, writable });
      if (slotId === GBA_MEDIA_SLOT.SAVE) {
        saveStore = new Uint8Array(bytes);
      }
    },
    export_media: (slotId: number) => {
      if (slotId === GBA_MEDIA_SLOT.SAVE) {
        return new Uint8Array(saveStore);
      }
      return new Uint8Array(0);
    },
  });

  const hybrid = new WasmHybridCore("gba", memory, bridge);
  assert.deepEqual(getGbaRuntimeConfig(hybrid), DEFAULT_GBA_RUNTIME_CONFIG);

  // Worker protocol forwarding: set-gba-video-options -> bridge.set_video_options(bool)
  const offReply = dispatchGbaControlMessage(hybrid, {
    type: "set-gba-video-options",
    options: { lcdColorCorrection: false },
  });
  assert.deepEqual(offReply.response, {
    type: "gba-video-options-updated",
    options: { lcdColorCorrection: false },
  });
  const onReply = dispatchGbaControlMessage(hybrid, {
    type: "set-gba-video-options",
    options: { lcdColorCorrection: true },
  });
  assert.deepEqual(onReply.response, {
    type: "gba-video-options-updated",
    options: { lcdColorCorrection: true },
  });
  hybrid.setVideoOptions(false);
  assert.deepEqual(videoOptCalls, [false, true, false]);
  assert.deepEqual(hybrid.getGbaVideoOptions(), { lcdColorCorrection: false });

  // Feature-detection safety on minimal WASM bridge without set_video_options
  const minimalHybrid = new WasmHybridCore("gba", memory, makeBaseGbaBridge());
  dispatchGbaControlMessage(minimalHybrid, {
    type: "set-gba-video-options",
    options: { lcdColorCorrection: false },
  });
  assert.deepEqual(minimalHybrid.getGbaVideoOptions(), { lcdColorCorrection: false });

  // Optional BYO gba-bios (16 KiB) mount & clear -> reverts cleanly to HLE
  const fakeBios = new Uint8Array(16384).fill(0xaa);
  const fwMountReply = dispatchSnesControlMessage(hybrid, {
    type: "mount-firmware",
    slotKey: "gba-bios",
    bytes: fakeBios,
  });
  assert.equal(fwMountReply.response?.type, "firmware-mounted");
  if (fwMountReply.response?.type === "firmware-mounted") {
    assert.equal(fwMountReply.response.ok, true);
    assert.equal(fwMountReply.response.slotKey, "gba-bios");
  }
  const fwClearReply = dispatchSnesControlMessage(hybrid, {
    type: "clear-firmware",
    slotKey: "gba-bios",
  });
  assert.equal(fwClearReply.response?.type, "firmware-cleared");
  if (fwClearReply.response?.type === "firmware-cleared") {
    assert.equal(fwClearReply.response.ok, true);
    assert.equal(fwClearReply.response.slotKey, "gba-bios");
  }
  assert.deepEqual(mountedFwCalls, [{ slotId: "gba-bios", len: 16384 }]);
  assert.deepEqual(clearedFwCalls, ["gba-bios"]);

  // Battery / Flash / EEPROM / RTC save slot load + dirty flush round-trip
  const initialSave = new Uint8Array(32768);
  initialSave[0] = 0x51;
  initialSave[32767] = 0xa9;
  dispatchSnesControlMessage(hybrid, { type: "load-battery", bytes: initialSave });
  assert.deepEqual(mountedMediaCalls, [
    { slotId: GBA_MEDIA_SLOT.SAVE, len: 32768, writable: true },
  ]);

  saveStore[64] = 0x77;
  dirtyFlag = true;
  assert.equal(hybrid.consumeBatteryDirty(), true);

  const batteryReply = dispatchSnesControlMessage(hybrid, {
    type: "flush-battery",
    reqId: 42,
    reason: "debounce-2s",
  });
  assert.equal(batteryReply.response?.type, "battery-data");
  if (batteryReply.response?.type === "battery-data") {
    assert.ok(batteryReply.response.bytes !== null);
    assert.equal(batteryReply.response.bytes.byteLength, 32768);
    assert.equal(batteryReply.response.bytes[0], 0x51);
    assert.equal(batteryReply.response.bytes[64], 0x77);
    assert.equal(batteryReply.response.bytes[32767], 0xa9);
  }

  // OPFS persistence for gba-bios, .sav battery save, and gba-config settings
  const store = new OpfsStore();
  await store.init();
  await store.writeFirmware("gba", "gba-bios", fakeBios);
  assert.deepEqual(
    (await store.listFirmware("gba")).map((e) => e.key),
    ["gba-bios"],
  );
  assert.deepEqual(await store.readFirmware("gba", "gba-bios"), fakeBios);
  await store.deleteFirmware("gba", "gba-bios");
  assert.equal(await store.readFirmware("gba", "gba-bios"), null);

  const savKey = gbaBatterySaveFilename("gba-homebrew.gba");
  assert.equal(savKey, "gba-homebrew.gba.sav");
  const flusher = new DebouncedFlushController(async () => {
    await store.writeBytes("saves", savKey, saveStore);
  }, 40);
  flusher.markDirty();
  await new Promise((r) => setTimeout(r, 80));
  flusher.dispose();
  assert.deepEqual(await store.readBytes("saves", savKey), saveStore);

  const customCfg: GbaRuntimeConfig = { videoOptions: { lcdColorCorrection: false } };
  await store.saveJson(GBA_CONFIG_STORAGE_KEY, customCfg);
  assert.deepEqual(
    resolveGbaRuntimeConfig(await store.loadJson<GbaRuntimeConfig>(GBA_CONFIG_STORAGE_KEY)),
    customCfg,
  );
  assert.deepEqual(resolveGbaRuntimeConfig(null), DEFAULT_GBA_RUNTIME_CONFIG);
});

test("GBA GameShark / Action Replay 8-hex + 8-hex cheat decoder matches Rust GbaCheatDecoder parity (8/16/32-bit, 0xE patch, 0x7/8/9/A/D conds + D0/D2 terminators, 8/16/32-bit 0x4 slides)", () => {
  // 8-bit RAM write (op 0)
  const w8 = parseCheatCode("02001234 000000AB", "HP Byte", "gba");
  assert.equal(w8.kind, "ram-write");
  assert.equal(w8.addr, 0x02001234);
  assert.equal(w8.size, 1);
  assert.equal(w8.value, 0xab);
  assert.equal(w8.code, "02001234 000000AB");

  // 16-bit RAM write (op 1) with colon separator
  const w16 = parseCheatCode("13000020:000003E7", "Coins Half", "gba");
  assert.equal(w16.kind, "ram-write");
  assert.equal(w16.addr, 0x03000020);
  assert.equal(w16.size, 2);
  assert.equal(w16.value, 0x03e7);
  assert.equal(w16.code, "13000020 000003E7");

  // 32-bit RAM write (op 2) contiguous 16-hex
  const w32 = parseGbaCheatCode("22004000DEADBEEF", "Score Word");
  assert.equal(w32.kind, "ram-write");
  assert.equal(w32.addr, 0x02004000);
  assert.equal(w32.size, 4);
  assert.equal(w32.value, 0xdeadbeef);
  assert.equal(w32.code, "22004000 DEADBEEF");

  // Conditional 8-bit (0x8), 16-bit (0x7/0x9/0xD), 32-bit (0xA) with width matching & D0/D2 terminators
  const cond8 = parseGbaCheatLines(
    "82001234 00000005\n02001234 00000099\nD0000000 00000000\n02001234 00000077",
    "Cond8",
  );
  assert.equal(cond8.length, 2);
  assert.equal(cond8[0]!.size, 1);
  assert.equal(cond8[0]!.compare, 0x05);
  assert.equal(cond8[1]!.compare, undefined, "D0000000 00000000 pops conditional");
  assert.equal(
    cond8[0]!.code,
    "82001234 00000005\n02001234 00000099\nD0000000 00000000\n02001234 00000077",
    "Multi-line script preserved verbatim on entry.code for WasmulatorGba.add_cheat",
  );

  // Width mismatch between 8-bit conditional and 16-bit write must NOT attach compare
  const condMismatch = parseGbaCheatCode("82001234 00000005\n12001234 000003E7", "Mismatch");
  assert.equal(condMismatch.size, 2);
  assert.equal(condMismatch.compare, undefined);

  // 16-bit conditional (0x9) + nested 32-bit conditional (0xA) + D2000000 00000000 full clear
  const condNested = parseGbaCheatLines(
    "92001234 00000005\nA2002000 11223344\n22002000 DEADBEEF\nD2000000 00000000\n12001234 00000123",
    "Nested",
  );
  assert.equal(condNested.length, 2);
  assert.equal(condNested[0]!.size, 4);
  assert.equal(condNested[0]!.compare, 0x11223344);
  assert.equal(condNested[1]!.size, 2);
  assert.equal(condNested[1]!.compare, undefined, "D2000000 00000000 clears entire cond stack");

  // 16-bit conditional (0xD + 0x1)
  const cond16 = parseCheatCode(
    "D2001234 00000005\n12001234 000003E7",
    "Conditional Gold",
    "gba",
  );
  assert.equal(cond16.kind, "ram-write");
  assert.equal(cond16.addr, 0x02001234);
  assert.equal(cond16.size, 2);
  assert.equal(cond16.value, 0x03e7);
  assert.equal(cond16.compare, 0x0005);
  assert.equal(cond16.code, "D2001234 00000005\n12001234 000003E7");

  // 0xE multi-byte patch block (7 bytes -> U32 + U16 + U8 LE writes, preserving full normalized script)
  const patchScript = "E2001000 00000007\n04030201 00070605";
  const patchLines = parseGbaCheatLines(patchScript, "MultiPatch");
  assert.deepEqual(
    patchLines.map((e) => ({ addr: e.addr, size: e.size, value: e.value, code: e.code })),
    [
      { addr: 0x02001000, size: 4, value: 0x04030201, code: patchScript },
      { addr: 0x02001004, size: 2, value: 0x0605, code: patchScript },
      { addr: 0x02001006, size: 1, value: 0x07, code: patchScript },
    ],
  );
  assert.throws(
    () => parseGbaCheatLines("E2001000 00000010\n04030201 08070605"),
    /Truncated GBA 0xE/,
  );

  // 0x4 slide / serial patch width parity: 8-bit, 16-bit, and 32-bit slides
  const slide8 = parseGbaCheatLines("42001000 00000001\n00030001 00000002", "Slide8");
  assert.deepEqual(
    slide8.map((e) => ({ addr: e.addr, size: e.size, value: e.value })),
    [
      { addr: 0x02001000, size: 1, value: 1 },
      { addr: 0x02001001, size: 1, value: 3 },
      { addr: 0x02001002, size: 1, value: 5 },
    ],
  );
  const slide16 = parseGbaCheatLines("42001000 00000010\n00020002 00000005", "Slide16");
  assert.deepEqual(
    slide16.map((e) => ({ addr: e.addr, size: e.size, value: e.value })),
    [
      { addr: 0x02001000, size: 2, value: 0x10 },
      { addr: 0x02001002, size: 2, value: 0x15 },
    ],
  );
  const slide32 = parseGbaCheatLines("42001000 00000001\n00030004 00000002", "Slide32");
  assert.deepEqual(
    slide32.map((e) => ({ addr: e.addr, size: e.size, value: e.value })),
    [
      { addr: 0x02001000, size: 4, value: 1 },
      { addr: 0x02001004, size: 4, value: 3 },
      { addr: 0x02001008, size: 4, value: 5 },
    ],
  );
  const slide32BigStride = parseGbaCheatLines("42001000 00000100\n00020008 00000001", "Slide32Big");
  assert.equal(slide32BigStride[0]!.size, 4);
  assert.equal(slide32BigStride[1]!.addr, 0x02001008);

  // 16-bit ROM patch (op 6)
  const romPatch = parseGbaCheatCode("68001234 0000CAFE", "ROM Patch");
  assert.equal(romPatch.kind, "rom-compare-replace");
  assert.equal(romPatch.addr, 0x08001234);
  assert.equal(romPatch.size, 2);
  assert.equal(romPatch.value, 0xcafe);

  // Raw RAM syntax still works in GBA mode
  const rawGba = parseCheatCode("0010:FF", "Raw Byte", "gba");
  assert.equal(rawGba.kind, "ram-write");
  assert.equal(rawGba.addr, 0x10);
  assert.equal(rawGba.size, 1);
  assert.equal(rawGba.value, 0xff);

  // Existing NDS ARDS 16-hex semantics stay intact when systemSlug is omitted or "nds"
  const ards = parseCheatCode("02001234 000003E7", "NDS ARDS");
  assert.equal(ards.size, 4);
  assert.equal(ards.addr, 0x02001234);
  assert.equal(ards.value, 0x03e7);
});

test("Neutral MIT SVG virtual touch pad renders GBA layout (D-Pad, A, B, L, R, Start, Select) with zero overlap & zero trademarks", () => {
  const gbaDesc = createSystemDescriptor("gba");
  const layout = deriveVirtualPadLayout(gbaDesc);
  assert.equal(layout.systemName, "GBA");
  assert.equal(layout.hasShoulders, true);
  assert.equal(layout.hasAnalogStick, false);
  assert.deepEqual(
    layout.actionButtons.map((b) => b.id),
    ["B", "A"],
  );
  assert.deepEqual(layout.centerButtons, ["SELECT", "START"]);

  // Verify A & B circles stay inside 0..160 SVG bounds with zero overlap
  for (let i = 0; i < layout.actionButtons.length; i++) {
    const a = layout.actionButtons[i]!;
    assert.ok(a.cx - a.r >= 0 && a.cx + a.r <= 160);
    assert.ok(a.cy - a.r >= 0 && a.cy + a.r <= 160);
    for (let j = i + 1; j < layout.actionButtons.length; j++) {
      const b = layout.actionButtons[j]!;
      assert.ok(Math.hypot(a.cx - b.cx, a.cy - b.cy) > a.r + b.r);
    }
  }

  // Verify D-Pad hit rects never overlap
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

  const svg = renderVirtualPadSvgMarkup(gbaDesc);
  for (const btn of ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "L", "R", "SELECT", "START"]) {
    assert.ok(svg.includes(`data-btn="${btn}"`), `GBA virtual pad missing button ${btn}`);
  }
  assert.ok(!svg.includes('data-btn="X"'), "GBA virtual pad must not include X button");
  assert.ok(!svg.includes('data-btn="Y"'), "GBA virtual pad must not include Y button");
  assert.ok(!svg.includes('data-el="vpad-stick"'), "GBA virtual pad must not include analog stick");
  assert.ok(
    !/nintendo|game\s*boy|advance|gba/i.test(svg),
    "GBA virtual pad SVG must remain strictly neutral without vendor marks",
  );
});

test("MockCore GBA lifecycle: 240x160 output, LCD color correction toggle, 10-btn InputManager, cheats, WMLT SaveState, Rewind & WMOV v2", () => {
  const gbaDesc = createSystemDescriptor("gba");
  const mgr = new InputManager(gbaDesc);
  assert.equal(mgr.hasKeyboardMatrix(), false);
  assert.equal(mgr.hasRelativePointer(), false);
  assert.equal(mgr.hasAbsoluteTouch(), false);
  assert.equal(mgr.hasMicrophone(), false);
  assert.equal(mgr.getBindings().ports.length, 1);

  // Verify all 10 GBA buttons pack into canonical 128-byte InputFrame
  mgr.setKeyState("ArrowRight", true);
  mgr.setKeyState("KeyX", true); // A
  mgr.setKeyState("KeyZ", true); // B
  mgr.setKeyState("KeyQ", true); // L
  mgr.setKeyState("KeyE", true); // R
  mgr.setKeyState("Enter", true); // START
  const packed = mgr.samplePacked([]);
  assert.equal(packed.byteLength, INPUT_FRAME_BYTES);
  const unpacked = unpackInputFrame(packed);
  assert.equal(
    unpacked.padButtons[0] & (PAD_BIT.RIGHT | PAD_BIT.A | PAD_BIT.B | PAD_BIT.L | PAD_BIT.R | PAD_BIT.START),
    PAD_BIT.RIGHT | PAD_BIT.A | PAD_BIT.B | PAD_BIT.L | PAD_BIT.R | PAD_BIT.START,
  );

  // MockCore GBA renders 240x160 and toggles LCD color correction via setVideoOptions / setGbaVideoOptions
  const mock = new MockCore("gba");
  const romBytes = new Uint8Array(1024).fill(0x47);
  mock.mountMedia(GBA_MEDIA_SLOT.CARTRIDGE, "demo.gba", romBytes);

  const neutral = new Uint8Array(INPUT_FRAME_BYTES);
  mock.setVideoOptions(false);
  mock.runFrame(neutral);
  const rawSurface = mock.getVideoSurface(0);
  assert.equal(rawSurface.width, 240);
  assert.equal(rawSurface.height, 160);
  assert.equal(rawSurface.pixels.byteLength, 240 * 160 * 4);
  const rawCopy = new Uint8Array(rawSurface.pixels);

  mock.reset("hard");
  mock.setVideoOptions(true);
  mock.runFrame(neutral);
  const correctedPixels = new Uint8Array(mock.getVideoSurface(0).pixels);
  let diffPixels = 0;
  for (let i = 0; i < rawCopy.length; i += 4) {
    if (
      rawCopy[i] !== correctedPixels[i] ||
      rawCopy[i + 1] !== correctedPixels[i + 1] ||
      rawCopy[i + 2] !== correctedPixels[i + 2]
    ) {
      diffPixels++;
    }
  }
  assert.ok(diffPixels > 1000, "GBA LCD color correction LUT must measurably transform pixels");

  // Conditional GBA cheat executes on MockCore only when compare matches
  mock.writeRam(0x0010, new Uint8Array([0x05, 0x00]));
  const condCheat = parseCheatCode("D0000010 00000005\n10000010 000003E7", "Cond", "gba");
  mock.syncCheats([condCheat]);
  mock.runFrame(neutral);
  const ramAfterMatch = mock.readRam(0x0010, 2);
  assert.equal(ramAfterMatch[0]! | (ramAfterMatch[1]! << 8), 0x03e7);

  // SaveState (WMLT) + Rewind (stride 1) + WMOV v2 movie round-trip with SystemId.Gba
  const rw = new RewindBuffer(4, gbaDesc.defaultRewindStride);
  const frames: Uint8Array[] = [];
  const stateInput = createEmptyInputFrame();
  stateInput.padButtons[0] = PAD_BIT.RIGHT | PAD_BIT.START;
  const stepBuf = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(stateInput, stepBuf);

  const states: Uint8Array[] = [];
  for (let i = 0; i < 6; i++) {
    mock.runFrame(stepBuf);
    frames.push(new Uint8Array(stepBuf));
    const st = mock.saveState();
    assert.equal(decodeWmlt(st).systemId, SystemId.Gba);
    states.push(st);
    rw.push(st);
  }
  assert.equal(mock.consumeBatteryDirty(), true);
  assert.deepEqual(rw.pop(2), states[3]);

  const movieBytes = encodeWmov({
    systemId: SystemId.Gba,
    flags: 0,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: new Uint8Array(0),
    frames,
  });
  const decodedMovie = decodeWmov(movieBytes);
  assert.equal(decodedMovie.systemId, SystemId.Gba);
  assert.equal(decodedMovie.frames.length, 6);
});

test("apps/web package.json, wasm-loader, and UI components wire GBA cleanly with zero runtime dependencies", () => {
  const pkgPath = resolve(process.cwd(), "package.json");
  const pkg = JSON.parse(readFileSync(pkgPath, "utf8")) as {
    dependencies?: Record<string, string>;
    scripts?: Record<string, string>;
  };
  assert.deepEqual(pkg.dependencies ?? {}, {}, "apps/web must stay Pure Vanilla TS with zero runtime deps");
  const gbaScript = pkg.scripts?.["build:wasm:gba"] ?? "";
  assert.ok(gbaScript.includes("-p wasmulator-gba"));
  assert.ok(gbaScript.includes("+simd128"));
  assert.ok(gbaScript.includes("wasmulator-gba"));
  assert.ok(gbaScript.includes("wasmulator_gba.wasm"));

  // Verify WASM class routing to WasmulatorGba
  const loaderSrc = readFileSync(resolve(process.cwd(), "src/abi/wasm-loader.ts"), "utf8");
  assert.ok(loaderSrc.includes('gba: "WasmulatorGba"'));

  // Verify app-shell .gba accept filter & GBA display/storage wiring
  const shellSrc = readFileSync(resolve(process.cwd(), "src/ui/app-shell.ts"), "utf8");
  assert.ok(shellSrc.includes(".gba"));
  assert.ok(shellSrc.includes("wmul:gba-video-options-change"));

  const displaySrc = readFileSync(
    resolve(process.cwd(), "src/ui/components/wmul-display-panel.ts"),
    "utf8",
  );
  assert.ok(displaySrc.includes('data-el="gba-video-card"'));
  assert.ok(displaySrc.includes('data-el="gba-lcd-color-correction"'));

  const storageSrc = readFileSync(
    resolve(process.cwd(), "src/ui/components/wmul-storage-panel.ts"),
    "utf8",
  );
  assert.ok(storageSrc.includes('data-el="gba-config-card"'));
  assert.ok(storageSrc.includes('data-el="gba-hle-badge"'));
});
