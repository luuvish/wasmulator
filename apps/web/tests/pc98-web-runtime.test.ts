// SPDX-License-Identifier: MIT
// Comprehensive Phase 13 NEC PC-9801 / PC-9821 Web Runtime unit test suite:
// - Locked SystemId.Pc98 (= 14), SYSTEM_SLUGS, SystemDescriptor (640x480 max 4:3 DAR, 56.42 Hz / 60.0 Hz,
//   16x8 PC-98 scan-code KeyboardMatrix + 2-button Bus Mouse + 2P OPN Joypads, FDD0/FDD1/HDD0/CDROM all optional,
//   4 optional BYO firmware slots with HLE fallback) & pure Vanilla TS package.json build:wasm:pc98 invariants
// - Extension auto-detection (.fdi/.hdm/.nfd/.xdf/.flp/.hdi/.nhd/.thd -> pc98; .d88 stays pc88 unless pc98 active)
// - Clean-room 16x8 PC-98 scan-code keyboard matrix (0x00..=0x7F incl. NFER/XFER/VF1-5/ROLL/INS/DEL/HELP/COPY/STOP/F1-10)
//   + F5 passthrough / F6 Quick-Save & Shift+Esc capture exit + Bus Mouse + 2P OPN Joypad + neutral MIT SVG touch pad
// - WasmHybridCore("pc98") locked ABI bindings (set_pc98_profile + rewindBufferedFrames reset, clear_firmware,
//   pc98_disk_count/current/select/names_json, pc98_media_slot_dirty, export_media, import/export_cow_overlay,
//   mount_host_media(slotId, bigint, readFn), pc98_cow_stats_json, pc98_jit_stats_json)
// - Sparse WCOV CoW OPFS HDD overlay save/load/reset + >64 MiB FileReaderSync streaming + 2s debounce + BroadcastChannel lock
// - Multi-disk .d88 archive selector, 4 BYO firmware validation & HLE fallback, diskless HLE boot allowed,
//   MockCore("pc98") 640x400/640x480 PEGC + Kanji + 24kHz scanlines + SaveState/Rewind/WMOV & UI wiring.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { getCheatFormatHint, getCheatPlaceholder, parseCheatCode } from "../src/abi/cheats.js";
import {
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  isMatrixKeyPressedInFrame,
  KeyboardLayoutCode,
  packInputFrame,
  PAD_BIT,
  POINTER_FLAG,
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
  DEFAULT_PC98_RUNTIME_CONFIG,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  detectSystemFromMedia,
  PC98_DISPLAY_HEIGHT_24K,
  PC98_DISPLAY_HEIGHT_31K,
  PC98_DISPLAY_MAX_HEIGHT,
  PC98_DISPLAY_MAX_WIDTH,
  PC98_DISPLAY_WIDTH,
  PC98_FIRMWARE_KEYS,
  PC98_FIRMWARE_SIZES,
  PC98_FPS_24KHZ,
  PC98_FPS_31KHZ,
  PC98_MEDIA_SLOT,
  SYSTEM_SLUGS,
  SystemId,
  systemIdFromSlug,
  systemSlugFromId,
  type Pc98HostMediaReadFn,
  type Pc98RuntimeConfig,
} from "../src/abi/types.js";
import {
  normalizeRustDescriptor,
  WasmHybridCore,
  type WasmPc98BridgeMachineInstance,
} from "../src/abi/wasm-loader.js";
import {
  getPc98LayoutDisplayName,
  getPc98LayoutHint,
  InputManager,
  isPc98MatrixKeyCode,
  mapKeyboardCodeToPc98Matrix,
  PC98_GAMEPLAY_PASSTHROUGH_CODES,
  PC98_KEYBOARD_COLS,
  PC98_KEYBOARD_ROWS,
  PC98_SCAN_CODE,
  writePressedCodesToPc98Matrix,
} from "../src/input/input-manager.js";
import {
  deriveVirtualPadLayout,
  renderVirtualPadSvgMarkup,
} from "../src/input/virtual-pad-svg.js";
import {
  computeDisplayViewport,
  createCalibrationForSystem,
} from "../src/renderer/calibration.js";
import {
  FileReaderSyncBlockDevice,
  OpfsSyncHandleBlockDevice,
  selectMediaBackingStrategy,
  WorkerBlockStorageBridge,
} from "../src/storage/block-storage.js";
import { DebouncedFlushController } from "../src/storage/debounced-flush.js";
import { OpfsLockManager, type OpfsLockChannelLike } from "../src/storage/opfs-lock.js";
import {
  classifyFirmwareSlotStatus,
  decodeWcovOverlay,
  encodeWcovOverlay,
  getPc98FirmwareSlotHint,
  isValidWcovOverlay,
  OpfsStore,
  PC98_COW_BLOCK_SIZE,
  pc98CowOverlayKey,
  validatePc98FirmwareBytes,
} from "../src/storage/opfs-store.js";
import {
  formatPc98FirmwareStatus,
  getFirmwareSlotSizeHint,
  getPc98FirmwareSlots,
  PC98_HLE_DEFAULT_BADGE,
} from "../src/ui/firmware-registry.js";
import {
  formatPc98CowStatsSummary,
  formatPc98SubDiskOptionLabel,
  getKeyboardCaptureReleaseHint,
  isIdleWaitingForMedia,
  PC98_CONFIG_STORAGE_KEY,
  resolveGlobalShortcut,
  resolvePc98RuntimeConfig,
  shouldHardResetOnMediaMount,
  shouldKeepActiveSystemForSharedOpticalMedia,
  shouldResetAfterOpfsFirmwareAutoMount,
  SystemInitBarrier,
} from "../src/ui/shell-policy.js";
import { mountLargeMediaDevice } from "../src/worker/nds-control.js";
import { executeCoreRewindStep } from "../src/worker/pc88-control.js";
import {
  dispatchPc98ControlMessage,
  flushPc98CowOverlayToOpfs,
  getPc98RuntimeConfig,
  normalizePc98RuntimeConfig,
  queryPc98CowStats,
  queryPc98DiskInfo,
  queryPc98JitStats,
  resetPc98CowOverlayInOpfs,
  restorePc98CowOverlayFromOpfs,
} from "../src/worker/pc98-control.js";

function makeBasePc98Bridge(
  overrides: Partial<WasmPc98BridgeMachineInstance> = {},
): WasmPc98BridgeMachineInstance {
  return {
    descriptor_json: () =>
      JSON.stringify({
        display_name: "NEC PC-9801 / PC-9821",
        native_fps_num: PC98_FPS_24KHZ.num,
        native_fps_den: PC98_FPS_24KHZ.den,
        supports_gpu_3d: false,
        supports_save_state: true,
        default_rewind_stride: 4,
      }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 16384,
    video_buffer_len: () => PC98_DISPLAY_MAX_WIDTH * PC98_DISPLAY_MAX_HEIGHT * 4,
    video_width: () => PC98_DISPLAY_WIDTH,
    video_height: () => PC98_DISPLAY_HEIGHT_24K,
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
    debug_memory_regions_json: () => JSON.stringify([{ id: 0, size: 655360 }]),
    debug_read_memory: () => new Uint8Array(0),
    debug_write_memory: () => 0,
    ...overrides,
  };
}

function makeSyntheticMultiDiskD88(diskNames: readonly string[], diskSize = 688): Uint8Array {
  const total = diskNames.length * diskSize;
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  for (let idx = 0; idx < diskNames.length; idx++) {
    const base = idx * diskSize;
    const name = diskNames[idx] ?? "";
    for (let i = 0; i < Math.min(16, name.length); i++) {
      out[base + i] = name.charCodeAt(i) & 0x7f;
    }
    out[base + 0x1b] = 0x20; // 2HD PC-98 media type
    view.setUint32(base + 0x1c, diskSize, true);
  }
  return out;
}

class InMemoryBroadcastHub {
  private readonly peers = new Set<(ev: MessageEvent) => void>();

  createChannel(): OpfsLockChannelLike {
    const listeners = new Set<(ev: MessageEvent) => void>();
    const dispatch = (ev: MessageEvent): void => {
      for (const fn of listeners) fn(ev);
    };
    this.peers.add(dispatch);
    return {
      postMessage: (message: unknown) => {
        for (const peer of this.peers) {
          if (peer !== dispatch) {
            queueMicrotask(() => peer({ data: message } as MessageEvent));
          }
        }
      },
      addEventListener: (_type, listener) => {
        listeners.add(listener);
      },
      removeEventListener: (_type, listener) => {
        listeners.delete(listener);
      },
      close: () => {
        listeners.clear();
        this.peers.delete(dispatch);
      },
    };
  }
}

test("PC-9801 / PC-9821 SystemId (= 14), Descriptor, Calibration & package.json build:wasm:pc98 invariants", () => {
  assert.equal(SystemId.Pc98, 14);
  assert.equal(systemSlugFromId(SystemId.Pc98), "pc98");
  assert.equal(systemIdFromSlug("pc98"), SystemId.Pc98);
  assert.ok(SYSTEM_SLUGS.includes("pc98"));

  const desc = createSystemDescriptor("pc98");
  assert.equal(desc.id, SystemId.Pc98);
  assert.equal(desc.slug, "pc98");
  assert.equal(desc.displayName, "NEC PC-9801 / PC-9821");
  assert.equal(desc.nativeFpsNum, 56420);
  assert.equal(desc.nativeFpsDen, 1000);
  assert.ok(Math.abs(PC98_FPS_24KHZ.num / PC98_FPS_24KHZ.den - 56.42) < 1e-6);
  assert.ok(Math.abs(PC98_FPS_31KHZ.num / PC98_FPS_31KHZ.den - 60.0) < 1e-6);
  assert.equal(desc.defaultRewindStride, 4);
  assert.equal(desc.supportsGpu3d, false);
  assert.equal(desc.supportsSaveState, true);

  // Display 0: 640x480 max CRT, 1:1 PAR, 4:3 DAR, non-touch
  assert.equal(desc.displays.length, 1);
  assert.deepEqual(desc.displays[0], {
    id: 0,
    label: "CRT",
    maxWidth: 640,
    maxHeight: 480,
    parNum: 1,
    parDen: 1,
    aspectNum: 4,
    aspectDen: 3,
    touchCapable: false,
  });

  // Calibration: both 640x400 (24.8 kHz) and 640x480 (31.4 kHz PEGC) produce identical 4:3 DAR viewport
  const cal = createCalibrationForSystem("pc98");
  assert.equal(cal.parMode, "4:3");
  assert.equal(cal.overscanCrop, false);
  const vp400 = computeDisplayViewport(1280, 720, 640, 400, cal);
  const vp480 = computeDisplayViewport(1280, 720, 640, 480, cal);
  assert.deepEqual(vp400, vp480);
  assert.ok(Math.abs(vp400.width / vp400.height - 4 / 3) < 0.01);

  // Exact locked Input Ports 0..3
  assert.equal(desc.inputPorts.length, 4);
  assert.equal(desc.inputPorts[0]!.portId, 0);
  assert.deepEqual(desc.inputPorts[0]!.device, {
    kind: "keyboard-matrix",
    rows: 16,
    cols: 8,
    layouts: ["intl", "jis"],
  });
  assert.equal(desc.inputPorts[1]!.portId, 1);
  assert.deepEqual(desc.inputPorts[1]!.device, {
    kind: "pointer",
    displayId: 0,
    relative: true,
    buttons: 2,
  });
  assert.equal(desc.inputPorts[2]!.portId, 2);
  assert.equal(desc.inputPorts[2]!.device.kind, "gamepad");
  assert.equal(desc.inputPorts[3]!.portId, 3);
  assert.equal(desc.inputPorts[3]!.device.kind, "gamepad");

  // Exact locked Media Slots 0..3 (ALL required: false)
  assert.deepEqual(
    desc.mediaSlots.map((s) => ({
      slotId: s.slotId,
      label: s.label,
      extensions: s.extensions,
      writable: s.writable,
      required: s.required,
      hotSwappable: Boolean(s.hotSwappable),
    })),
    [
      {
        slotId: PC98_MEDIA_SLOT.FDD0,
        label: "Floppy Drive 1 (FDD0)",
        extensions: [".fdi", ".d88", ".hdm", ".nfd", ".xdf", ".flp"],
        writable: true,
        required: false,
        hotSwappable: true,
      },
      {
        slotId: PC98_MEDIA_SLOT.FDD1,
        label: "Floppy Drive 2 (FDD1)",
        extensions: [".fdi", ".d88", ".hdm", ".nfd", ".xdf", ".flp"],
        writable: true,
        required: false,
        hotSwappable: true,
      },
      {
        slotId: PC98_MEDIA_SLOT.HDD0,
        label: "Hard Disk 1 (HDD0 SASI/IDE)",
        extensions: [".hdi", ".nhd", ".thd"],
        writable: true,
        required: false,
        hotSwappable: false,
      },
      {
        slotId: PC98_MEDIA_SLOT.CDROM,
        label: "CD-ROM Drive (PC-9821 IDE)",
        extensions: [".cue", ".iso", ".chd"],
        writable: false,
        required: false,
        hotSwappable: true,
      },
    ],
  );

  // Exact locked 4 optional BYO Firmware Slots (ALL required: false, hleAvailable: true)
  assert.deepEqual(PC98_FIRMWARE_KEYS, ["pc98-bios", "pc98-font", "pc98-sound", "pc98-itf"]);
  assert.deepEqual(desc.firmwareSlots, getPc98FirmwareSlots());
  assert.deepEqual(
    desc.firmwareSlots.map((f) => ({
      slotId: f.slotId,
      key: f.key,
      expectedSizeBytes: f.expectedSizeBytes,
      required: f.required,
      hleAvailable: f.hleAvailable,
    })),
    [
      { slotId: 0, key: "pc98-bios", expectedSizeBytes: 98304, required: false, hleAvailable: true },
      { slotId: 1, key: "pc98-font", expectedSizeBytes: 294912, required: false, hleAvailable: true },
      { slotId: 2, key: "pc98-sound", expectedSizeBytes: 16384, required: false, hleAvailable: true },
      { slotId: 3, key: "pc98-itf", expectedSizeBytes: 32768, required: false, hleAvailable: true },
    ],
  );

  // Pure Vanilla TS package.json invariants (zero runtime deps + simd128 build:wasm:pc98)
  const pkgPath = decodeURIComponent(new URL("../../package.json", import.meta.url).pathname);
  const pkg = JSON.parse(readFileSync(pkgPath, "utf8")) as {
    dependencies: Record<string, string>;
    scripts: Record<string, string>;
  };
  assert.deepEqual(pkg.dependencies, {});
  const script = pkg.scripts["build:wasm:pc98"];
  assert.ok(typeof script === "string");
  assert.ok(script.includes("target-feature=+simd128"));
  assert.ok(script.includes("wasmulator-pc98"));
  assert.ok(script.includes("wasmulator_pc98.wasm"));
});

test("PC-98 auto-detection, slot routing, shared .d88/CD-ROM policy, diskless HLE boot & Raw RAM cheats", () => {
  for (const name of [
    "boot.fdi",
    "DISK.HDM",
    "t98.nfd",
    "floppy.flp",
    "system.hdi",
    "win95.nhd",
    "sasi.thd",
  ]) {
    assert.equal(detectSystemFromFilename(name), "pc98", `${name} must auto-detect to pc98`);
    assert.equal(detectSystemFromMedia(name), "pc98");
  }

  // .d88 stays default-owned by pc88 and .xdf stays default-owned by x68k when another system is active;
  // both stay on pc98 when pc98 is already active.
  assert.equal(detectSystemFromFilename("shared.d88"), "pc88");
  assert.equal(detectSystemFromFilename("xdf_disk.xdf"), "x68k");
  assert.equal(
    shouldKeepActiveSystemForSharedOpticalMedia("pc98", "pc88", "shared.d88"),
    true,
    ".d88 must stay on pc98 when pc98 is already active",
  );
  assert.equal(
    shouldKeepActiveSystemForSharedOpticalMedia("pc98", "x68k", "xdf_disk.xdf"),
    true,
    ".xdf must stay on pc98 when pc98 is already active",
  );
  assert.equal(
    shouldKeepActiveSystemForSharedOpticalMedia("nes", "pc88", "shared.d88"),
    false,
  );

  // Shared optical (.cue/.iso/.chd) stays on pc98 unless PSX/PSP header magic is present
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("pc98", "psx", "pc98_cd.cue"), true);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("pc98", "psp", "pc98_cd.iso"), true);
  const psxExeHdr = new TextEncoder().encode("PS-X EXE        ");
  assert.equal(
    shouldKeepActiveSystemForSharedOpticalMedia("pc98", "psx", "homebrew.cue", psxExeHdr),
    false,
  );

  // Slot routing: FDD0 -> FDD1, HDD0 -> 2, CDROM -> 3
  assert.equal(detectMediaSlotForFilename("pc98", "disk1.fdi"), PC98_MEDIA_SLOT.FDD0);
  assert.equal(detectMediaSlotForFilename("pc98", "disk1.d88"), PC98_MEDIA_SLOT.FDD0);
  assert.equal(
    detectMediaSlotForFilename("pc98", "disk2.fdi", new Set([PC98_MEDIA_SLOT.FDD0])),
    PC98_MEDIA_SLOT.FDD1,
  );
  assert.equal(detectMediaSlotForFilename("pc98", "boot.hdi"), PC98_MEDIA_SLOT.HDD0);
  assert.equal(detectMediaSlotForFilename("pc98", "drive.nhd"), PC98_MEDIA_SLOT.HDD0);
  assert.equal(detectMediaSlotForFilename("pc98", "sasi.thd"), PC98_MEDIA_SLOT.HDD0);
  assert.equal(detectMediaSlotForFilename("pc98", "pc9821.iso"), PC98_MEDIA_SLOT.CDROM);
  assert.equal(detectMediaSlotForFilename("pc98", "pc9821.chd"), PC98_MEDIA_SLOT.CDROM);

  // Diskless HLE boot MUST be allowed immediately (isIdleWaitingForMedia === false)
  assert.equal(isIdleWaitingForMedia(false, false, createSystemDescriptor("pc98")), false);

  // Hard reset policy: first FDD0 and HDD0 auto-boot reset; FDD0 swap, FDD1, and CDROM hot-swap
  assert.equal(shouldHardResetOnMediaMount("pc98", PC98_MEDIA_SLOT.FDD0, new Set()), true);
  assert.equal(
    shouldHardResetOnMediaMount("pc98", PC98_MEDIA_SLOT.FDD0, new Set([PC98_MEDIA_SLOT.FDD0])),
    false,
  );
  assert.equal(shouldHardResetOnMediaMount("pc98", PC98_MEDIA_SLOT.FDD1, new Set()), false);
  assert.equal(shouldHardResetOnMediaMount("pc98", PC98_MEDIA_SLOT.HDD0, new Set()), true);
  assert.equal(shouldHardResetOnMediaMount("pc98", PC98_MEDIA_SLOT.CDROM, new Set()), false);
  assert.equal(shouldResetAfterOpfsFirmwareAutoMount("pc98", 0), false);
  assert.equal(shouldResetAfterOpfsFirmwareAutoMount("pc98", 1), true);

  // Cheats
  assert.ok(getCheatFormatHint("pc98").includes("PC-9801"));
  assert.ok(getCheatPlaceholder("pc98").includes("00100:FF"));
  const cheat = parseCheatCode("00100:2:03E7", "HP", "pc98");
  assert.equal(cheat.kind, "ram-write");
  assert.equal(cheat.addr, 0x00100);
  assert.equal(cheat.size, 2);
  assert.equal(cheat.value, 0x03e7);
});

test("PC-98 16x8 scan-code keyboard matrix (0x00..=0x7F), F5/Esc capture policy, Bus Mouse, 2P Joypad & neutral MIT SVG touch pad", () => {
  assert.equal(PC98_KEYBOARD_ROWS, 16);
  assert.equal(PC98_KEYBOARD_COLS, 8);
  assert.equal(getPc98LayoutDisplayName("intl"), "International (QWERTY)");
  assert.equal(getPc98LayoutDisplayName("jis"), "Japanese (JIS)");
  assert.ok(getPc98LayoutHint("intl").includes("XFER"));
  assert.ok(getPc98LayoutHint("jis").includes("NFER"));

  // Verify every locked PC-98 scan code from Phase 13 ABI
  const expectedScanCodes: ReadonlyArray<readonly [string, number, "intl" | "jis"]> = [
    ["Escape", 0x00, "intl"],
    ["Space", 0x34, "intl"],
    ["Convert", 0x35, "intl"], // XFER
    ["AltRight", 0x35, "intl"], // XFER Intl fallback
    ["PageUp", 0x36, "intl"], // ROLL UP
    ["PageDown", 0x37, "intl"], // ROLL DOWN
    ["Insert", 0x38, "intl"], // INS
    ["Delete", 0x39, "intl"], // DEL
    ["ArrowUp", 0x3a, "intl"],
    ["ArrowLeft", 0x3b, "intl"],
    ["ArrowRight", 0x3c, "intl"],
    ["ArrowDown", 0x3d, "intl"],
    ["Home", 0x3e, "intl"], // HOME CLR
    ["Help", 0x3f, "intl"], // HELP
    ["NonConvert", 0x51, "intl"], // NFER
    ["F13", 0x52, "intl"], // VF1
    ["F14", 0x53, "intl"], // VF2
    ["F15", 0x54, "intl"], // VF3
    ["F16", 0x55, "intl"], // VF4
    ["F17", 0x56, "intl"], // VF5
    ["Pause", 0x60, "intl"], // STOP
    ["PrintScreen", 0x61, "intl"], // COPY
    ["F1", 0x62, "intl"],
    ["F5", 0x66, "intl"],
    ["F10", 0x6b, "intl"],
    ["ShiftLeft", 0x70, "intl"],
    ["CapsLock", 0x71, "intl"],
    ["KanaMode", 0x72, "jis"],
    ["AltLeft", 0x73, "intl"], // GRPH
    ["ControlLeft", 0x74, "intl"],
    ["Backquote", 0x1a, "intl"], // '@' in Intl
    ["BracketLeft", 0x1a, "jis"], // '@' in JIS
    ["BracketRight", 0x1b, "jis"], // '[' in JIS
    ["Backslash", 0x28, "jis"], // ']' in JIS
  ];

  for (const [code, scanCode, layout] of expectedScanCodes) {
    const coord = mapKeyboardCodeToPc98Matrix(code, layout);
    assert.ok(coord, `Expected mapping for ${code} (${layout})`);
    assert.equal(coord.scanCode, scanCode, `${code} (${layout}) scan code`);
    assert.equal(coord.row, scanCode >> 3);
    assert.equal(coord.col, scanCode & 7);
    assert.equal(isPc98MatrixKeyCode(code, layout), true);
  }
  assert.equal(isPc98MatrixKeyCode("NonExistentKey", "intl"), false);

  // Pack 16-byte matrix cleanly
  const mat = new Uint8Array(16);
  writePressedCodesToPc98Matrix(["NonConvert", "Convert", "F13", "F17", "F10", "Pause"], "intl", mat);
  assert.equal((mat[PC98_SCAN_CODE.NFER >> 3]! & (1 << (PC98_SCAN_CODE.NFER & 7))) !== 0, true);
  assert.equal((mat[PC98_SCAN_CODE.XFER >> 3]! & (1 << (PC98_SCAN_CODE.XFER & 7))) !== 0, true);
  assert.equal((mat[PC98_SCAN_CODE.VF1 >> 3]! & (1 << (PC98_SCAN_CODE.VF1 & 7))) !== 0, true);
  assert.equal((mat[PC98_SCAN_CODE.VF5 >> 3]! & (1 << (PC98_SCAN_CODE.VF5 & 7))) !== 0, true);
  assert.equal((mat[PC98_SCAN_CODE.F10 >> 3]! & (1 << (PC98_SCAN_CODE.F10 & 7))) !== 0, true);
  assert.equal((mat[PC98_SCAN_CODE.STOP >> 3]! & (1 << (PC98_SCAN_CODE.STOP & 7))) !== 0, true);

  // Shortcut & Capture policy: F5 passthrough, F6 Quick-Save, Shift+Esc capture exit
  assert.equal(resolveGlobalShortcut("F5", true, false, "pc98"), null);
  assert.equal(resolveGlobalShortcut("F5", true, true, "pc98"), null);
  assert.equal(resolveGlobalShortcut("F6", true, false, "pc98"), "quick-save");
  assert.equal(resolveGlobalShortcut("F6", true, true, "pc98"), null);
  assert.equal(resolveGlobalShortcut("F7", true, false, "pc98"), "quick-load");
  assert.equal(resolveGlobalShortcut("Space", true, false, "pc98"), null);
  assert.equal(resolveGlobalShortcut("KeyP", true, false, "pc98"), "toggle-pause");
  assert.equal(getKeyboardCaptureReleaseHint("pc98"), "Shift+Esc or Ctrl+Shift+K");

  // InputManager: Capture OFF forwards passthrough keys + maps 2P OPN Joypads to padButtons[0] / padButtons[1]
  const mgr = new InputManager(createSystemDescriptor("pc98"));
  assert.equal(mgr.hasKeyboardMatrix(), true);
  assert.equal(mgr.hasRelativePointer(), true);
  assert.ok(PC98_GAMEPLAY_PASSTHROUGH_CODES.has("F5"));
  assert.ok(PC98_GAMEPLAY_PASSTHROUGH_CODES.has("Escape"));

  mgr.setKeyState("F5", true);
  mgr.setKeyState("Space", true);
  mgr.setKeyState("KeyX", true); // P1 OPN Joypad A -> padButtons[0]
  mgr.setKeyState("KeyO", true); // P2 OPN Joypad A -> padButtons[1]
  let frame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(
    isMatrixKeyPressedInFrame(frame, PC98_SCAN_CODE.F5 >> 3, PC98_SCAN_CODE.F5 & 7),
    true,
    "F5 passes through to PC-98 scan code 0x66",
  );
  assert.equal(
    isMatrixKeyPressedInFrame(frame, PC98_SCAN_CODE.SPACE >> 3, PC98_SCAN_CODE.SPACE & 7),
    true,
  );
  assert.equal(frame.padButtons[0] & PAD_BIT.A, PAD_BIT.A, "P1 OPN Joypad routes to padButtons[0]");
  assert.equal(frame.padButtons[1] & PAD_BIT.A, PAD_BIT.A, "P2 OPN Joypad routes to padButtons[1]");
  assert.equal(
    isMatrixKeyPressedInFrame(frame, PC98_SCAN_CODE.X >> 3, PC98_SCAN_CODE.X & 7),
    false,
    "KeyX must not leak into PC-98 matrix when Capture is OFF",
  );

  // Capture ON + JIS + Bus Mouse relative deltas + plain Esc vs Shift+Esc
  const listeners = new Map<string, Array<(ev: unknown) => void>>();
  const fakeWindow = {
    addEventListener(type: string, fn: (ev: unknown) => void) {
      const arr = listeners.get(type) ?? [];
      arr.push(fn);
      listeners.set(type, arr);
    },
    removeEventListener() {},
  } as unknown as Window;
  const attachMgr = new InputManager(createSystemDescriptor("pc98"));
  attachMgr.setKeyboardLayout("jis");
  const unbind = attachMgr.attachKeyboard(fakeWindow);
  const fireKeyDown = (ev: Record<string, unknown>) => {
    let prevented = false;
    const full = {
      target: null,
      ctrlKey: false,
      shiftKey: false,
      repeat: false,
      preventDefault: () => {
        prevented = true;
      },
      ...ev,
    };
    for (const fn of listeners.get("keydown") ?? []) fn(full);
    return prevented;
  };

  assert.equal(fireKeyDown({ code: "KeyK", ctrlKey: true, shiftKey: true }), true);
  assert.equal(attachMgr.isKeyboardCaptured(), true);
  assert.equal(fireKeyDown({ code: "Escape", shiftKey: false }), true);
  assert.equal(attachMgr.isKeyboardCaptured(), true, "Plain Escape must stay in Capture and send ESC");
  let packed = attachMgr.samplePacked([]);
  assert.equal(packed[88], KeyboardLayoutCode.Jis);
  frame = unpackInputFrame(packed);
  assert.equal(isMatrixKeyPressedInFrame(frame, 0, 0), true, "Unshifted PC-98 ESC (0x00) pressed");
  assert.equal(
    isMatrixKeyPressedInFrame(frame, PC98_SCAN_CODE.SHIFT >> 3, PC98_SCAN_CODE.SHIFT & 7),
    false,
    "SHIFT bit must remain clear on plain Escape",
  );

  assert.equal(fireKeyDown({ code: "Escape", shiftKey: true }), true);
  assert.equal(attachMgr.isKeyboardCaptured(), false, "Shift+Escape releases PC-98 Keyboard Capture");
  unbind();

  // Relative Bus Mouse routing
  mgr.setPointerLockActive(true);
  mgr.accumulateRelativePointerDelta(18, -11);
  mgr.setRelativeMouseButton("right", true);
  frame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(frame.pointerX, 18);
  assert.equal(frame.pointerY, -11);
  assert.equal(frame.pointerButtons, 0x02);
  assert.equal(
    frame.pointerFlags & (POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE),
    POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE,
  );
  assert.equal((frame.pointerFlags >>> POINTER_FLAG.DISPLAY_ID_SHIFT) & 0b11, 0);

  // Neutral MIT SVG Virtual Touch Pad renders 6-button D-Pad + A/B without trademarks
  const vpadLayout = deriveVirtualPadLayout(createSystemDescriptor("pc98"));
  assert.deepEqual(
    vpadLayout.actionButtons.map((b) => b.id),
    ["B", "A"],
  );
  const svgMarkup = renderVirtualPadSvgMarkup(createSystemDescriptor("pc98"));
  assert.ok(svgMarkup.includes('data-btn="UP"'));
  assert.ok(svgMarkup.includes('data-btn="A"'));
  assert.ok(svgMarkup.includes('data-btn="B"'));
});

test("WasmHybridCore('pc98') enforces all locked PC-98 ABI bindings, rewindBufferedFrames reset & >64 MiB host streaming", () => {
  const norm = normalizeRustDescriptor(
    "pc98",
    JSON.stringify({
      display_name: "NEC PC-9801 / PC-9821",
      native_fps_num: 56420,
      native_fps_den: 1000,
      default_rewind_stride: 4,
      displays: [
        {
          id: 0,
          label: "CRT",
          max_width: 640,
          max_height: 480,
          par_num: 1,
          par_den: 1,
          aspect_num: 4,
          aspect_den: 3,
          touch_capable: false,
        },
      ],
      firmware_slots: [
        { slot_id: 0, id: "pc98-bios", display_name: "BIOS", required: false, hle_available: true, expected_size: 98304 },
        { slot_id: 1, id: "pc98-font", display_name: "Font", required: false, hle_available: true, expected_size: 294912 },
        { slot_id: 2, id: "pc98-sound", display_name: "Sound", required: false, hle_available: true, expected_size: 16384 },
        { slot_id: 3, id: "pc98-itf", display_name: "ITF", required: false, hle_available: true, expected_size: 32768 },
      ],
    }),
  );
  assert.equal(norm.id, SystemId.Pc98);
  assert.equal(norm.defaultRewindStride, 4);
  assert.equal(norm.firmwareSlots[0]!.category, "bios");
  assert.equal(norm.firmwareSlots[1]!.category, "extension");
  assert.equal(norm.firmwareSlots[2]!.category, "bios");
  assert.equal(norm.firmwareSlots[3]!.category, "bios");

  const memory = new WebAssembly.Memory({ initial: 32, maximum: 48 });
  let curVideoHeight = 400;
  let rewindMemBytes = 0;
  const profileCalls: Array<{ profile: string; soundBoard: string; scanlines24k: boolean }> = [];
  const selectDiskCalls: Array<{ slotId: number; diskIndex: number }> = [];
  const selectedDisk = new Map<number, number>([[0, 0]]);
  const dirtySlotSet = new Set<number>();
  const mountedFw: string[] = [];
  const clearedFw: string[] = [];
  let cowOverlayBytes = encodeWcovOverlay(new Map([[3, new Uint8Array(PC98_COW_BLOCK_SIZE).fill(0x5a)]]));
  const importedCowCalls: Array<{ slotId: number; len: number }> = [];
  const hostMountCalls: Array<{ slotId: number; sizeBytes: bigint; readFn: Pc98HostMediaReadFn }> = [];
  const exportedFdd0 = new Uint8Array([0x46, 0x44, 0x49, 0x30]);

  const bridge = makeBasePc98Bridge({
    video_height: () => curVideoHeight,
    run_frame: () => {
      rewindMemBytes += 4096;
      return 850;
    },
    rewind_memory_bytes: () => rewindMemBytes,
    set_pc98_profile: (profile, soundBoard, scanlines24k) => {
      profileCalls.push({ profile, soundBoard, scanlines24k });
      curVideoHeight = profile === "pc9821" && !scanlines24k ? 480 : 400;
      rewindMemBytes = 0;
    },
    clear_firmware: (slotId) => {
      clearedFw.push(slotId);
    },
    mount_firmware: (slotId) => {
      mountedFw.push(slotId);
    },
    pc98_disk_count: (slotId) => (slotId === 0 ? 3 : 0),
    pc98_current_disk: (slotId) => selectedDisk.get(slotId) ?? 0,
    pc98_select_disk: (slotId, diskIndex) => {
      selectDiskCalls.push({ slotId, diskIndex });
      selectedDisk.set(slotId, diskIndex);
    },
    pc98_disk_names_json: (slotId) =>
      slotId === 0 ? JSON.stringify(["SYSTEM", "DATA A", "DATA B"]) : "[]",
    pc98_media_slot_dirty: (slotId) => dirtySlotSet.has(slotId),
    export_media: (slotId) => (slotId === 0 ? exportedFdd0 : cowOverlayBytes),
    import_cow_overlay: (slotId, bytes) => {
      importedCowCalls.push({ slotId, len: bytes.byteLength });
      cowOverlayBytes = new Uint8Array(bytes);
    },
    export_cow_overlay: () => cowOverlayBytes,
    mount_host_media: (slotId, sizeBytes, readFn) => {
      hostMountCalls.push({ slotId, sizeBytes, readFn });
    },
    pc98_cow_stats_json: () =>
      JSON.stringify({
        mounted: true,
        dirtyBlocks: cowOverlayBytes.byteLength > 0 ? 1 : 0,
        totalOverlayBytes: cowOverlayBytes.byteLength,
        baseSizeBytes: 128 * 1024 * 1024,
      }),
    pc98_jit_stats_json: () =>
      JSON.stringify({
        enabled: true,
        blocksCompiled: 42,
        blocksExecuted: 12000,
        smcInvalidations: 3,
        bailouts: 1,
      }),
  });

  const hybrid = new WasmHybridCore("pc98", memory, bridge);
  const neutral = new Uint8Array(INPUT_FRAME_BYTES);
  for (let i = 0; i < 8; i++) hybrid.runFrame(neutral);
  assert.equal(hybrid.getRewindStats().bufferedFrames, 8);

  // 1. set_pc98_profile resets rewindBufferedFrames to 0 and updates FPS & displayName
  const profRes = dispatchPc98ControlMessage(hybrid, {
    type: "set-pc98-profile",
    profile: "pc9821",
    soundBoard: "86-cs4231",
    scanlines24k: false,
  });
  assert.equal(profRes.clearRewind, true);
  assert.equal(hybrid.getRewindStats().bufferedFrames, 0);
  assert.deepEqual(profileCalls, [
    { profile: "pc9821", soundBoard: "86-cs4231", scanlines24k: false },
  ]);
  assert.equal(hybrid.descriptor.displayName, "NEC PC-9821");
  assert.equal(hybrid.descriptor.nativeFpsNum, 60000);
  assert.equal(hybrid.descriptor.nativeFpsDen, 1000);

  // Even when a bridge leaves rewind_memory_bytes() > 0, setPc98Profile MUST clear bufferedFrames
  for (let i = 0; i < 4; i++) hybrid.runFrame(neutral);
  rewindMemBytes = 8192;
  hybrid.setPc98Profile("pc9801vx", "86", true);
  assert.equal(hybrid.getRewindStats().bufferedFrames, 0);
  assert.equal(hybrid.descriptor.displayName, "NEC PC-9801VX");
  assert.equal(hybrid.descriptor.nativeFpsNum, 56420);

  // 2. Multi-disk .d88 selector RPC via pc98-control
  assert.deepEqual(queryPc98DiskInfo(hybrid, PC98_MEDIA_SLOT.FDD0), {
    slotId: 0,
    diskCount: 3,
    currentDisk: 0,
    diskNames: ["SYSTEM", "DATA A", "DATA B"],
  });
  const selRes = dispatchPc98ControlMessage(hybrid, {
    type: "pc98-select-disk",
    slotId: PC98_MEDIA_SLOT.FDD0,
    diskIndex: 2,
  });
  assert.equal(selRes.clearRewind, false);
  assert.deepEqual(selectDiskCalls, [{ slotId: 0, diskIndex: 2 }]);
  assert.equal(queryPc98DiskInfo(hybrid, PC98_MEDIA_SLOT.FDD0)?.currentDisk, 2);

  // 3. >64 MiB FileReaderSync HDD0 streaming via mount_host_media(2, bigint, readFn) + per-slot dirty
  const virtualHddSize = 128 * 1024 * 1024;
  const fakeLargeFile = {
    size: virtualHddSize,
    slice(start = 0, end = virtualHddSize) {
      const len = Math.max(0, end - start);
      const bytes = new Uint8Array(len);
      for (let i = 0; i < len; i++) {
        bytes[i] = ((start + i) >>> 8) & 0xff;
      }
      return { _bytes: bytes } as unknown as Blob;
    },
  };
  const fakeReader = {
    readAsArrayBuffer(blob: Blob) {
      return (blob as unknown as { _bytes: Uint8Array })._bytes.slice().buffer;
    },
  };
  assert.equal(selectMediaBackingStrategy(virtualHddSize), "file-reader-sync");
  const hddDev = new FileReaderSyncBlockDevice("pc9821-win.hdi", fakeLargeFile, fakeReader);
  const blockBridge = new WorkerBlockStorageBridge();
  const mountedHdd = mountLargeMediaDevice(
    hybrid,
    blockBridge,
    PC98_MEDIA_SLOT.HDD0,
    "pc9821-win.hdi",
    hddDev,
    true,
  );
  assert.equal(mountedHdd.hostStreamed, true);
  assert.equal(mountedHdd.backing, "file-reader-sync");
  assert.equal(hostMountCalls.length, 1);
  assert.equal(hostMountCalls[0]!.slotId, PC98_MEDIA_SLOT.HDD0);
  assert.equal(hostMountCalls[0]!.sizeBytes, BigInt(virtualHddSize));
  const probeBuf = new Uint8Array(16);
  const readCount = hostMountCalls[0]!.readFn(BigInt(0x12300), probeBuf);
  assert.equal(readCount, 16);
  assert.equal(probeBuf[0], 0x23);

  // Per-slot dirty tracking reports HDD0 even though base HDD is host-streamed (NOT in RAM!)
  hybrid.mountMedia(PC98_MEDIA_SLOT.FDD0, "boot.fdi", new Uint8Array(1024), 1024, true);
  dirtySlotSet.add(PC98_MEDIA_SLOT.HDD0);
  assert.deepEqual(hybrid.consumeDirtyMediaSlots(), [PC98_MEDIA_SLOT.HDD0]);
  dirtySlotSet.add(PC98_MEDIA_SLOT.FDD0);
  assert.deepEqual(hybrid.consumeDirtyMediaSlots().sort(), [0, 2]);
  assert.deepEqual(hybrid.getMediaBytes(PC98_MEDIA_SLOT.FDD0), exportedFdd0);
  assert.deepEqual(hybrid.getMediaBytes(PC98_MEDIA_SLOT.HDD0), cowOverlayBytes);

  // 4. CoW overlay import/export + CoW/JIT stats JSON parsing
  hybrid.importCowOverlay(PC98_MEDIA_SLOT.HDD0, new Uint8Array(0));
  assert.deepEqual(importedCowCalls, [{ slotId: 2, len: 0 }]);
  assert.equal(queryPc98CowStats(hybrid)?.dirtyBlocks, 0);
  assert.deepEqual(queryPc98JitStats(hybrid), {
    enabled: true,
    blocksCompiled: 42,
    blocksExecuted: 12000,
    smcInvalidations: 3,
    bailouts: 1,
  });

  // 5. Pinned <=64 MiB floppy on FDD0 loads FULL bytes via mount_media (not mount_host_media!)
  const fullFdiSize = 1265664;
  const fullFdi = new Uint8Array(fullFdiSize);
  fullFdi[fullFdiSize - 1] = 0x7e;
  const syncHandle = {
    getSize: () => fullFdiSize,
    read: (buf: ArrayBufferView, opts?: { at?: number }) => {
      const at = opts?.at ?? 0;
      const dst = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
      const n = Math.min(65536, dst.byteLength, Math.max(0, fullFdiSize - at));
      dst.set(fullFdi.subarray(at, at + n), 0);
      return n;
    },
    write: () => 0,
    flush: () => {},
    close: () => {},
  } as unknown as FileSystemSyncAccessHandle;
  const pinnedFdd = new OpfsSyncHandleBlockDevice("pinned.fdi", syncHandle, true);
  const mountedPinned = mountLargeMediaDevice(
    hybrid,
    blockBridge,
    PC98_MEDIA_SLOT.FDD0,
    "pinned.fdi",
    pinnedFdd,
    true,
  );
  assert.equal(mountedPinned.hostStreamed, false);
  assert.equal(mountedPinned.fullBytesLoaded, true);
  blockBridge.dispose();

  // 6. All 4 BYO firmware slots mount & clear cleanly
  hybrid.mountFirmware("pc98-bios", new Uint8Array(PC98_FIRMWARE_SIZES.BIOS));
  hybrid.mountFirmware("pc98-font", new Uint8Array(PC98_FIRMWARE_SIZES.FONT_256K));
  hybrid.mountFirmware("pc98-sound", new Uint8Array(PC98_FIRMWARE_SIZES.SOUND));
  hybrid.mountFirmware("pc98-itf", new Uint8Array(PC98_FIRMWARE_SIZES.ITF));
  hybrid.clearFirmware("pc98-bios");
  hybrid.clearFirmware("pc98-font");
  assert.deepEqual(mountedFw, [...PC98_FIRMWARE_KEYS]);
  assert.deepEqual(clearedFw, ["pc98-bios", "pc98-font"]);
});

test("Sparse CoW OPFS HDD overlay save / load / reset + >64 MiB FileReaderSync + 2s debounce + BroadcastChannel lock guard", async () => {
  // 1. WCOV binary codec round-trip
  const blocks = new Map<number, Uint8Array>([
    [12, new Uint8Array(PC98_COW_BLOCK_SIZE).fill(0xab)],
    [2, new Uint8Array(PC98_COW_BLOCK_SIZE).fill(0xcd)],
  ]);
  const encoded = encodeWcovOverlay(blocks);
  assert.equal(isValidWcovOverlay(encoded), true);
  const decoded = decodeWcovOverlay(encoded);
  assert.equal(decoded.blockSize, PC98_COW_BLOCK_SIZE);
  assert.equal(decoded.blocks.size, 2);
  assert.equal(decoded.blocks.get(2)![0], 0xcd);
  assert.equal(decoded.blocks.get(12)![4095], 0xab);
  assert.equal(decodeWcovOverlay(new Uint8Array(0)).blocks.size, 0);

  // 2. Mount 128 MiB >64 MiB HDD via FileReaderSync on MockCore("pc98"), mutate 2 sectors, flush sparse WCOV to OPFS
  const virtualSize = 128 * 1024 * 1024;
  const fakeFile = {
    size: virtualSize,
    slice(start = 0, end = virtualSize) {
      const len = Math.max(0, end - start);
      const out = new Uint8Array(len);
      out.fill(0x11);
      return { _bytes: out } as unknown as Blob;
    },
  };
  const fakeReader = {
    readAsArrayBuffer(blob: Blob) {
      return (blob as unknown as { _bytes: Uint8Array })._bytes.slice().buffer;
    },
  };

  const opfs = new OpfsStore();
  await opfs.init();
  const blockBridge = new WorkerBlockStorageBridge();

  const core1 = new MockCore("pc98");
  const dev1 = new FileReaderSyncBlockDevice("pc98-big.hdi", fakeFile, fakeReader);
  const mounted = mountLargeMediaDevice(
    core1,
    blockBridge,
    PC98_MEDIA_SLOT.HDD0,
    "pc98-big.hdi",
    dev1,
    true,
  );
  assert.equal(mounted.hostStreamed, true);
  assert.equal(core1.readPc98HddByte(0x5000), 0x11);

  // Mutate two sectors in two different 4 KiB blocks
  assert.equal(core1.writeMediaSectorByte(PC98_MEDIA_SLOT.HDD0, 0x5000, 0xee), true);
  assert.equal(core1.writeMediaSectorByte(PC98_MEDIA_SLOT.HDD0, 0x9001, 0x77), true);
  assert.deepEqual(core1.consumeDirtyMediaSlots(), [PC98_MEDIA_SLOT.HDD0]);
  assert.equal(core1.getPc98CowStats()?.dirtyBlocks, 2);

  // Auto-flush sparse WCOV via DebouncedFlushController (NEVER duplicates 128 MiB base HDD!)
  let flushedBytes = 0;
  const flusher = new DebouncedFlushController(async () => {
    const res = await flushPc98CowOverlayToOpfs(core1, opfs, "pc98-big.hdi", false);
    flushedBytes = res.bytesWritten;
  }, 50);
  flusher.markDirty();
  await new Promise((r) => setTimeout(r, 90));
  flusher.dispose();

  const expectedSparseBytes = 16 + 2 * (4 + PC98_COW_BLOCK_SIZE);
  assert.equal(flushedBytes, expectedSparseBytes, "OPFS overlay must stay sparse (~8 KiB), NOT 128 MiB");
  const stored = await opfs.readCowOverlay(pc98CowOverlayKey("pc98-big.hdi"));
  assert.equal(stored?.byteLength, expectedSparseBytes);
  assert.ok(formatPc98CowStatsSummary(core1.getPc98CowStats()).includes("2 dirty blk"));

  // 3. Reload into a brand-new core instance -> restorePc98CowOverlayFromOpfs restores both writes
  const core2 = new MockCore("pc98");
  const dev2 = new FileReaderSyncBlockDevice("pc98-big.hdi", fakeFile, fakeReader);
  mountLargeMediaDevice(core2, blockBridge, PC98_MEDIA_SLOT.HDD0, "pc98-big.hdi", dev2, true);
  assert.equal(core2.readPc98HddByte(0x5000), 0x11, "Base HDD remains immutable before overlay restore");
  const restored = await restorePc98CowOverlayFromOpfs(core2, opfs, "pc98-big.hdi");
  assert.equal(restored.restored, true);
  assert.equal(core2.readPc98HddByte(0x5000), 0xee);
  assert.equal(core2.readPc98HddByte(0x9001), 0x77);
  assert.equal(core2.getPc98CowStats()?.dirtyBlocks, 2);

  // 4. BroadcastChannel multi-tab lock guard blocks CoW overlay overwrite cleanly
  const hub = new InMemoryBroadcastHub();
  const lockTabA = new OpfsLockManager(() => hub.createChannel(), "tab-a");
  const lockTabB = new OpfsLockManager(() => hub.createChannel(), "tab-b");
  const cowKey = pc98CowOverlayKey("pc98-big.hdi");
  const stA = await lockTabA.acquire(cowKey, 30);
  const stB = await lockTabB.acquire(cowKey, 30);
  assert.equal(stA.status, "owned");
  assert.equal(stB.status, "read-only-conflict");

  const blockedFlush = await flushPc98CowOverlayToOpfs(core2, opfs, "pc98-big.hdi", lockTabB.isReadOnly(cowKey));
  assert.equal(blockedFlush.flushed, false);
  assert.equal(blockedFlush.readOnlyBlocked, true);
  const blockedReset = await resetPc98CowOverlayInOpfs(core2, opfs, "pc98-big.hdi", lockTabB.isReadOnly(cowKey));
  assert.equal(blockedReset.reset, false);
  assert.equal(blockedReset.readOnlyBlocked, true);

  lockTabA.dispose();
  lockTabB.dispose();

  // 5. Reset CoW Overlay clears dirty blocks in core & removes OPFS .wcov file
  const resetRes = await resetPc98CowOverlayInOpfs(core2, opfs, "pc98-big.hdi", false);
  assert.equal(resetRes.reset, true);
  assert.equal(core2.getPc98CowStats()?.dirtyBlocks, 0);
  assert.equal(core2.readPc98HddByte(0x5000), 0x11, "Base HDD restored cleanly after CoW reset");
  assert.equal(await opfs.readCowOverlay(cowKey), null);
  blockBridge.dispose();
});

test("PC-98 4 BYO firmware validation, firmware-registry hints & HLE fallback + multi-disk .d88 selector", () => {
  // Size validation across all 4 slots
  assert.equal(validatePc98FirmwareBytes("pc98-bios", new Uint8Array(98304)).ok, true);
  assert.equal(validatePc98FirmwareBytes("pc98-bios", new Uint8Array(65536)).ok, false);
  assert.equal(validatePc98FirmwareBytes("pc98-font", new Uint8Array(262144)).ok, true);
  assert.equal(validatePc98FirmwareBytes("pc98-font", new Uint8Array(294912)).ok, true);
  assert.equal(validatePc98FirmwareBytes("pc98-font", new Uint8Array(131072)).ok, false);
  assert.equal(validatePc98FirmwareBytes("pc98-sound", new Uint8Array(16384)).ok, true);
  assert.equal(validatePc98FirmwareBytes("pc98-sound", new Uint8Array(8192)).ok, false);
  assert.equal(validatePc98FirmwareBytes("pc98-itf", new Uint8Array(32768)).ok, true);
  assert.equal(validatePc98FirmwareBytes("pc98-itf", new Uint8Array(16384)).ok, false);

  assert.ok(getPc98FirmwareSlotHint("pc98-bios")?.includes("96 KiB"));
  assert.ok(getPc98FirmwareSlotHint("pc98-font")?.includes("256 KiB"));
  assert.ok(getFirmwareSlotSizeHint("pc98", "pc98-sound")?.includes("16 KiB"));
  assert.ok(getFirmwareSlotSizeHint("pc98", "pc98-itf")?.includes("32 KiB"));

  const hleSummary = formatPc98FirmwareStatus(new Set());
  assert.equal(hleSummary.mode, "hle");
  assert.equal(hleSummary.badgeText, PC98_HLE_DEFAULT_BADGE);
  assert.equal(formatPc98FirmwareStatus(new Set(["pc98-bios"])).mode, "byo-partial");
  assert.equal(formatPc98FirmwareStatus(new Set(PC98_FIRMWARE_KEYS)).mode, "byo-all");

  for (const slot of createSystemDescriptor("pc98").firmwareSlots) {
    assert.equal(classifyFirmwareSlotStatus(slot, false).kind, "hle");
    assert.equal(classifyFirmwareSlotStatus(slot, true).kind, "loaded");
  }

  // MockCore firmware validation & clear fallback
  const mock = new MockCore("pc98");
  assert.throws(() => mock.mountFirmware("pc98-bios", new Uint8Array(1024)), /98304 B/);
  assert.throws(() => mock.mountFirmware("pc98-font", new Uint8Array(1024)), /262144 B/);
  mock.mountFirmware("pc98-bios", new Uint8Array(98304));
  mock.mountFirmware("pc98-font", new Uint8Array(294912));
  mock.clearFirmware("pc98-bios");

  // Multi-disk .d88 archive on PC-98 FDD0 & FDD1
  const multiD88 = makeSyntheticMultiDiskD88(["BOOT 98", "SCENARIO 1", ""]);
  mock.mountMedia(PC98_MEDIA_SLOT.FDD0, "rpg.d88", multiD88, multiD88.byteLength, true);
  assert.deepEqual(queryPc98DiskInfo(mock, PC98_MEDIA_SLOT.FDD0), {
    slotId: 0,
    diskCount: 3,
    currentDisk: 0,
    diskNames: ["BOOT 98", "SCENARIO 1", ""],
  });
  const sel = dispatchPc98ControlMessage(mock, {
    type: "pc98-select-disk",
    slotId: PC98_MEDIA_SLOT.FDD0,
    diskIndex: 1,
  });
  assert.equal(sel.clearRewind, false);
  assert.deepEqual(sel.response, {
    type: "pc98-disk-info",
    info: {
      slotId: 0,
      diskCount: 3,
      currentDisk: 1,
      diskNames: ["BOOT 98", "SCENARIO 1", ""],
    },
  });
  assert.equal(formatPc98SubDiskOptionLabel(0, "BOOT 98"), "Disk 1: BOOT 98");
  assert.equal(formatPc98SubDiskOptionLabel(2, ""), "Disk 3");
});

test("MockCore('pc98') end-to-end (640x400/640x480 PEGC + 24kHz scanlines + SaveState/Rewind/WMOV) & UI component wiring", async () => {
  assert.equal(getPc98RuntimeConfig(new MockCore("nes")), undefined);
  assert.deepEqual(normalizePc98RuntimeConfig(null), DEFAULT_PC98_RUNTIME_CONFIG);

  const core = new MockCore("pc98");
  const neutral = new Uint8Array(INPUT_FRAME_BYTES);

  // Initial 24.8 kHz 640x400 frame
  core.runFrame(neutral);
  const surf400 = core.getVideoSurface();
  assert.equal(surf400.width, PC98_DISPLAY_WIDTH);
  assert.equal(surf400.height, PC98_DISPLAY_HEIGHT_24K);

  // Switching to pc9821 (scanlines24k: false) renders 640x480 PEGC 256-color @ 60.0 Hz
  const pegcRes = dispatchPc98ControlMessage(core, {
    type: "set-pc98-profile",
    profile: "pc9821",
    soundBoard: "86-cs4231",
    scanlines24k: false,
  });
  assert.equal(pegcRes.clearRewind, true);
  core.runFrame(neutral);
  const surf480 = core.getVideoSurface();
  assert.equal(surf480.width, PC98_DISPLAY_WIDTH);
  assert.equal(surf480.height, PC98_DISPLAY_HEIGHT_31K);
  assert.equal(core.descriptor.nativeFpsNum, 60000);
  assert.equal(core.descriptor.nativeFpsDen, 1000);

  // Toggling scanlines24k alone preserves rewind and blanks odd scanlines in 640x400 viewport
  const scanRes = dispatchPc98ControlMessage(core, {
    type: "set-pc98-profile",
    profile: "pc9821",
    soundBoard: "86-cs4231",
    scanlines24k: true,
  });
  assert.equal(scanRes.clearRewind, false);
  core.runFrame(neutral);
  const surfScan = core.getVideoSurface();
  assert.equal(surfScan.height, PC98_DISPLAY_HEIGHT_24K);
  for (const oddY of [53, 85, 199, 341]) {
    const off = (oddY * 640 + 160) * 4;
    assert.deepEqual(
      [surfScan.pixels[off], surfScan.pixels[off + 1], surfScan.pixels[off + 2], surfScan.pixels[off + 3]],
      [0, 0, 0, 255],
      `Odd scanline y=${oddY} must be darkened when scanlines24k=true`,
    );
  }

  // Audio output is finite & clean
  const input = createEmptyInputFrame();
  input.padButtons[0] = PAD_BIT.RIGHT | PAD_BIT.A;
  input.keyboardMatrix[PC98_SCAN_CODE.XFER >> 3] = 1 << (PC98_SCAN_CODE.XFER & 7);
  const packed = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(input, packed);
  core.runFrame(packed);
  const audio = core.getAudioSamples();
  assert.ok(audio.length > 0);
  for (let i = 0; i < audio.length; i++) {
    assert.equal(Number.isFinite(audio[i]), true);
    assert.ok(Math.abs(audio[i]!) <= 1.0);
  }

  // SaveState (WMLT SystemId.Pc98 = 14) + Rewind + WMOV v2 round-trip
  const rw = new RewindBuffer(16, 4);
  const snapshots: Uint8Array[] = [];
  for (let i = 0; i < 8; i++) {
    core.runFrame(packed);
    const st = core.saveState();
    assert.equal(decodeWmlt(st).systemId, SystemId.Pc98);
    snapshots.push(st);
    rw.push(st);
  }
  const rwStep = executeCoreRewindStep(core, rw, 1);
  assert.equal(rwStep.ok, true);
  assert.ok(rwStep.surface && rwStep.surface.pixels.byteLength > 0);

  const wmovBytes = encodeWmov({
    systemId: SystemId.Pc98,
    flags: 1,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: snapshots[0]!,
    frames: [packed, neutral],
  });
  const decodedMovie = decodeWmov(wmovBytes);
  assert.equal(decodedMovie.systemId, SystemId.Pc98);
  assert.equal(decodedMovie.frames.length, 2);

  // Persisted PC-98 config & SystemInitBarrier check
  const store = new OpfsStore();
  await store.init();
  const cfg: Pc98RuntimeConfig = { profile: "pc9801vm", soundBoard: "26k", scanlines24k: true };
  await store.saveJson(PC98_CONFIG_STORAGE_KEY, cfg);
  assert.deepEqual(
    resolvePc98RuntimeConfig(await store.loadJson<Pc98RuntimeConfig>(PC98_CONFIG_STORAGE_KEY)),
    cfg,
  );
  const barrier = new SystemInitBarrier();
  const gen = barrier.begin();
  assert.equal(barrier.complete(gen), true);

  // Verify UI components & app-shell wire PC-98 controls, multi-disk .d88, CoW Reset & accept filters
  const toolbarSrc = readFileSync(
    decodeURIComponent(new URL("../../src/ui/components/wmul-toolbar.ts", import.meta.url).pathname),
    "utf8",
  );
  const displaySrc = readFileSync(
    decodeURIComponent(new URL("../../src/ui/components/wmul-display-panel.ts", import.meta.url).pathname),
    "utf8",
  );
  const storageSrc = readFileSync(
    decodeURIComponent(new URL("../../src/ui/components/wmul-storage-panel.ts", import.meta.url).pathname),
    "utf8",
  );
  const mapperSrc = readFileSync(
    decodeURIComponent(new URL("../../src/ui/components/wmul-input-mapper.ts", import.meta.url).pathname),
    "utf8",
  );
  const appShellSrc = readFileSync(
    decodeURIComponent(new URL("../../src/ui/app-shell.ts", import.meta.url).pathname),
    "utf8",
  );
  assert.ok(toolbarSrc.includes("PC-9801 / 9821"));
  assert.ok(toolbarSrc.includes("pc98-tb-profile"));
  assert.ok(toolbarSrc.includes("pc98-tb-sound"));
  assert.ok(toolbarSrc.includes("pc98-tb-scanlines"));
  assert.ok(displaySrc.includes("pc98-video-card"));
  assert.ok(displaySrc.includes("pc98-scanlines24k"));
  assert.ok(storageSrc.includes("pc98-config-card"));
  assert.ok(storageSrc.includes("data-pc98-select-disk"));
  assert.ok(storageSrc.includes("pc98-reset-cow-overlay"));
  assert.ok(mapperSrc.includes("getPc98LayoutDisplayName"));
  assert.ok(appShellSrc.includes(".fdi,.hdm,.nfd,.xdf,.flp,.hdi,.nhd,.thd"));
  assert.ok(appShellSrc.includes("wmul:pc98-reset-cow-overlay"));
  assert.ok(appShellSrc.includes("writeCowOverlay"));
});
