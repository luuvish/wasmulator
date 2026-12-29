// SPDX-License-Identifier: MIT
// Comprehensive Phase 10 NEC PC-8801 Web Runtime unit test suite:
// - Locked SystemId.Pc88 (= 10), SYSTEM_SLUGS, SystemDescriptor (640x400 4:3 DAR, 55.42 Hz / 60.05 Hz,
//   OPN Joypad + 12x8 KeyboardMatrix + Bus Mouse, Drive 1/2 .d88/.d77/.dsk + Cassette .t88/.cmt,
//   7 optional BYO firmware slots with HLE fallback) & pure Vanilla TS package.json invariants
// - .d88/.d77/.t88/.cmt auto-detection & Drive 1 -> Drive 2 / Cassette slot routing (zero MSX .dsk regression)
// - Clean-room 12x8 PC-8801 keyboard matrix (Intl + JIS + Tenkey + GRPH/KANA/STOP/COPY/HELP/ROLL UP-DOWN/HOME CLR/F1-F10)
//   + InputManager passthrough (Space/Enter/Arrows/Esc/F1-F5/Numpad) & Capture mode + Bus Mouse relative deltas
// - Worker control dispatcher (`pc88-control.ts`: set-pc88-profile mk2sr/ma, v2/v1h/v1s/n, scanlines200)
// - WasmHybridCore("pc88") set_pc88_profile, cassette controls, .d88 export_media & BYO clear_firmware
// - MockCore("pc88") 640x400 8-of-512 analog palette + 200-line scanline toggle + WMLT SaveState + Rewind +
//   WMOV v2 + .d88 dirty OPFS flush + .t88/.cmt cassette transport + shell-policy boot/hot-swap rules.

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
import {
  createSystemDescriptor,
  MockCore,
  parsePc88TapeBlockOffsets,
  PC88_T88_HEADER_PREFIX,
} from "../src/abi/mock-core.js";
import {
  decodeWmlt,
  decodeWmov,
  encodeWmov,
  RewindBuffer,
} from "../src/abi/rewind-and-containers.js";
import {
  DEFAULT_PC88_RUNTIME_CONFIG,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  detectSystemFromMedia,
  PC88_DISPLAY_HEIGHT,
  PC88_DISPLAY_WIDTH,
  PC88_FIRMWARE_KEYS,
  PC88_FPS_15KHZ,
  PC88_FPS_24KHZ,
  PC88_MEDIA_SLOT,
  SYSTEM_SLUGS,
  SystemId,
  systemIdFromSlug,
  systemSlugFromId,
  type Pc88RuntimeConfig,
} from "../src/abi/types.js";
import {
  normalizeRustDescriptor,
  WasmHybridCore,
  type WasmBridgeMachineInstance,
} from "../src/abi/wasm-loader.js";
import {
  getPc88LayoutDisplayName,
  getPc88LayoutHint,
  InputManager,
  isPc88MatrixKeyCode,
  mapKeyboardCodeToPc88Matrix,
  PC88_GAMEPLAY_PASSTHROUGH_CODES,
  PC88_KEYBOARD_COLS,
  PC88_KEYBOARD_ROWS,
  writePressedCodesToPc88Matrix,
} from "../src/input/input-manager.js";
import {
  computeDisplayViewport,
  createCalibrationForSystem,
} from "../src/renderer/calibration.js";
import { DebouncedFlushController } from "../src/storage/debounced-flush.js";
import { classifyFirmwareSlotStatus, OpfsStore } from "../src/storage/opfs-store.js";
import {
  formatPc88FirmwareStatus,
  PC88_CONFIG_STORAGE_KEY,
  PC88_HLE_DEFAULT_BADGE,
  resolveGlobalShortcut,
  resolvePc88RuntimeConfig,
  shouldHardResetOnMediaMount,
} from "../src/ui/shell-policy.js";
import {
  dispatchPc88ControlMessage,
  getPc88RuntimeConfig,
  normalizePc88RuntimeConfig,
} from "../src/worker/pc88-control.js";

function makeBasePc88Bridge(
  overrides: Partial<WasmBridgeMachineInstance> = {},
): WasmBridgeMachineInstance {
  return {
    descriptor_json: () =>
      JSON.stringify({
        display_name: "PC-8801mkII SR",
        native_fps_num: PC88_FPS_24KHZ.num,
        native_fps_den: PC88_FPS_24KHZ.den,
        supports_gpu_3d: false,
        supports_save_state: true,
        default_rewind_stride: 1,
      }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 16384,
    video_buffer_len: () => PC88_DISPLAY_WIDTH * PC88_DISPLAY_HEIGHT * 4,
    video_width: () => PC88_DISPLAY_WIDTH,
    video_height: () => PC88_DISPLAY_HEIGHT,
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
    debug_memory_regions_json: () => JSON.stringify([{ id: 0, size: 65536 }]),
    debug_read_memory: () => new Uint8Array(0),
    debug_write_memory: () => 0,
    ...overrides,
  };
}

function makeSyntheticT88(dataChunkLengths: readonly number[]): Uint8Array {
  // 24-byte header + version chunk + N data (0x0101) chunks + end (0x0000) chunk
  const versionChunkLen = 4 + 2;
  const endChunkLen = 4;
  const dataTotal = dataChunkLengths.reduce((acc, n) => acc + 4 + n, 0);
  const out = new Uint8Array(24 + versionChunkLen + dataTotal + endChunkLen);
  for (let i = 0; i < PC88_T88_HEADER_PREFIX.length; i++) {
    out[i] = PC88_T88_HEADER_PREFIX.charCodeAt(i);
  }
  out[23] = 0;
  const view = new DataView(out.buffer);
  let pos = 24;
  // Version chunk 0x0001
  view.setUint16(pos, 0x0001, true);
  view.setUint16(pos + 2, 2, true);
  view.setUint16(pos + 4, 0x0100, true);
  pos += 6;
  // Data chunks 0x0101
  for (let i = 0; i < dataChunkLengths.length; i++) {
    const len = dataChunkLengths[i]!;
    view.setUint16(pos, 0x0101, true);
    view.setUint16(pos + 2, len, true);
    for (let j = 0; j < len; j++) {
      out[pos + 4 + j] = (0x41 + i + j) & 0xff;
    }
    pos += 4 + len;
  }
  // End chunk 0x0000
  view.setUint16(pos, 0x0000, true);
  view.setUint16(pos + 2, 0, true);
  return out;
}

test("PC-8801 SystemId (= 10), Descriptor (640x400 4:3, 55.42 Hz, 3 media + 7 firmware slots) & package.json invariants", () => {
  assert.equal(SystemId.Pc88, 10);
  assert.equal(systemSlugFromId(SystemId.Pc88), "pc88");
  assert.equal(systemIdFromSlug("pc88"), SystemId.Pc88);
  assert.ok(SYSTEM_SLUGS.includes("pc88"));

  const desc = createSystemDescriptor("pc88");
  assert.equal(desc.id, SystemId.Pc88);
  assert.equal(desc.slug, "pc88");
  assert.equal(desc.displayName, "PC-8801mkII SR");
  assert.equal(desc.nativeFpsNum, 5542);
  assert.equal(desc.nativeFpsDen, 100);
  assert.ok(Math.abs(desc.nativeFpsNum / desc.nativeFpsDen - 55.42) < 1e-6);
  assert.equal(desc.supportsGpu3d, false);
  assert.equal(desc.supportsSaveState, true);
  assert.equal(desc.defaultRewindStride, 1);

  // Single 640x400 display (4:3 DAR, 1:1 PAR, non-touch)
  assert.equal(desc.displays.length, 1);
  assert.deepEqual(desc.displays[0], {
    id: 0,
    label: "CRT Display",
    maxWidth: 640,
    maxHeight: 400,
    parNum: 1,
    parDen: 1,
    aspectNum: 4,
    aspectDen: 3,
    touchCapable: false,
  });

  // Input ports: OPN Joypad + 12x8 PC-8801 Keyboard (intl/jis) + 2-button Bus Mouse
  assert.equal(desc.inputPorts.length, 3);
  assert.equal(desc.inputPorts[0]!.device.kind, "gamepad");
  const kbd = desc.inputPorts[1]!.device;
  assert.equal(kbd.kind, "keyboard-matrix");
  if (kbd.kind === "keyboard-matrix") {
    assert.equal(kbd.rows, 12);
    assert.equal(kbd.cols, 8);
    assert.deepEqual(kbd.layouts, ["intl", "jis"]);
  }
  const mouse = desc.inputPorts[2]!.device;
  assert.equal(mouse.kind, "pointer");
  if (mouse.kind === "pointer") {
    assert.equal(mouse.relative, true);
    assert.equal(mouse.buttons, 2);
  }

  // Exact locked Media Slots 0..2
  assert.deepEqual(
    desc.mediaSlots.map((s) => ({
      slotId: s.slotId,
      label: s.label,
      extensions: s.extensions,
      writable: s.writable,
      hotSwappable: Boolean(s.hotSwappable),
      required: s.required,
    })),
    [
      {
        slotId: PC88_MEDIA_SLOT.DRIVE_1,
        label: "Floppy Drive 1",
        extensions: [".d88", ".d77", ".dsk"],
        writable: true,
        hotSwappable: true,
        required: false,
      },
      {
        slotId: PC88_MEDIA_SLOT.DRIVE_2,
        label: "Floppy Drive 2",
        extensions: [".d88", ".d77", ".dsk"],
        writable: true,
        hotSwappable: true,
        required: false,
      },
      {
        slotId: PC88_MEDIA_SLOT.CASSETTE,
        label: "Cassette Tape",
        extensions: [".t88", ".cmt"],
        writable: false,
        hotSwappable: true,
        required: false,
      },
    ],
  );

  // Exact locked 7 optional Firmware Slots (all hleAvailable: true, required: false)
  assert.deepEqual(PC88_FIRMWARE_KEYS, [
    "pc88-n88",
    "pc88-n88-0",
    "pc88-n88-1",
    "pc88-n88-2",
    "pc88-n88-3",
    "pc88-disk",
    "pc88-kanji",
  ]);
  assert.deepEqual(
    desc.firmwareSlots.map((f) => ({
      slotId: f.slotId,
      key: f.key,
      label: f.label,
      category: f.category,
      expectedSizeBytes: f.expectedSizeBytes,
      hleAvailable: f.hleAvailable,
      required: f.required,
    })),
    [
      {
        slotId: 0,
        key: "pc88-n88",
        label: "N88-BASIC Main ROM (32 KiB)",
        category: "bios",
        expectedSizeBytes: 32768,
        hleAvailable: true,
        required: false,
      },
      {
        slotId: 1,
        key: "pc88-n88-0",
        label: "N88-BASIC Ext ROM 0 (8 KiB)",
        category: "bios",
        expectedSizeBytes: 8192,
        hleAvailable: true,
        required: false,
      },
      {
        slotId: 2,
        key: "pc88-n88-1",
        label: "N88-BASIC Ext ROM 1 (8 KiB)",
        category: "bios",
        expectedSizeBytes: 8192,
        hleAvailable: true,
        required: false,
      },
      {
        slotId: 3,
        key: "pc88-n88-2",
        label: "N88-BASIC Ext ROM 2 (8 KiB)",
        category: "bios",
        expectedSizeBytes: 8192,
        hleAvailable: true,
        required: false,
      },
      {
        slotId: 4,
        key: "pc88-n88-3",
        label: "N88-BASIC Ext ROM 3 (8 KiB)",
        category: "bios",
        expectedSizeBytes: 8192,
        hleAvailable: true,
        required: false,
      },
      {
        slotId: 5,
        key: "pc88-disk",
        label: "Sub-CPU Disk BIOS ROM",
        category: "bios",
        expectedSizeBytes: 2048,
        hleAvailable: true,
        required: false,
      },
      {
        slotId: 6,
        key: "pc88-kanji",
        label: "Kanji ROM Lv1+Lv2",
        category: "extension",
        expectedSizeBytes: 262144,
        hleAvailable: true,
        required: false,
      },
    ],
  );

  // Pure Vanilla TS package.json invariants
  const pkgPath = decodeURIComponent(new URL("../../package.json", import.meta.url).pathname);
  const pkg = JSON.parse(readFileSync(pkgPath, "utf8")) as {
    dependencies: Record<string, string>;
    scripts: Record<string, string>;
  };
  assert.deepEqual(pkg.dependencies, {});
  assert.ok(typeof pkg.scripts["build:wasm:pc88"] === "string");
  assert.ok(pkg.scripts["build:wasm:pc88"]!.includes("wasmulator-pc88"));
  assert.ok(pkg.scripts["build:wasm:pc88"]!.includes("wasmulator_pc88.wasm"));
});

test("PC-8801 extension detection (.d88/.d77/.t88/.cmt) & Drive 1 -> Drive 2 / Cassette slot routing", () => {
  for (const name of ["disk1.d88", "DISK2.D77", "tape.t88", "PROGRAM.CMT"]) {
    assert.equal(detectSystemFromFilename(name), "pc88");
    assert.equal(detectSystemFromMedia(name), "pc88");
  }
  // Zero MSX regression: raw .dsk still auto-detects as MSX
  assert.equal(detectSystemFromFilename("msx_game.dsk"), "msx");

  // Drive 1 -> Drive 2 routing for .d88 / .d77 / .dsk
  assert.equal(detectMediaSlotForFilename("pc88", "disk1.d88"), PC88_MEDIA_SLOT.DRIVE_1);
  assert.equal(detectMediaSlotForFilename("pc88", "disk1.d77"), PC88_MEDIA_SLOT.DRIVE_1);
  assert.equal(detectMediaSlotForFilename("pc88", "disk1.dsk"), PC88_MEDIA_SLOT.DRIVE_1);
  assert.equal(
    detectMediaSlotForFilename("pc88", "disk2.d88", new Set([PC88_MEDIA_SLOT.DRIVE_1])),
    PC88_MEDIA_SLOT.DRIVE_2,
  );
  assert.equal(
    detectMediaSlotForFilename("pc88", "disk2.d77", new Set([PC88_MEDIA_SLOT.DRIVE_1])),
    PC88_MEDIA_SLOT.DRIVE_2,
  );
  assert.equal(
    detectMediaSlotForFilename(
      "pc88",
      "disk3.d88",
      new Set([PC88_MEDIA_SLOT.DRIVE_1, PC88_MEDIA_SLOT.DRIVE_2]),
    ),
    PC88_MEDIA_SLOT.DRIVE_1,
  );

  // Cassette slot routing for .t88 / .cmt
  assert.equal(detectMediaSlotForFilename("pc88", "loader.t88"), PC88_MEDIA_SLOT.CASSETTE);
  assert.equal(detectMediaSlotForFilename("pc88", "basic.cmt"), PC88_MEDIA_SLOT.CASSETTE);
  assert.equal(
    detectMediaSlotForFilename("pc88", "loader.t88", new Set([PC88_MEDIA_SLOT.DRIVE_1])),
    PC88_MEDIA_SLOT.CASSETTE,
  );

  // Raw RAM cheat hints and parser work cleanly on PC-8801
  assert.ok(getCheatFormatHint("pc88").includes("PC-8801"));
  assert.ok(getCheatPlaceholder("pc88").includes("C000:FF"));
  const rawCheat = parseCheatCode("C000:FF", "Lives", "pc88");
  assert.equal(rawCheat.kind, "ram-write");
  assert.equal(rawCheat.addr, 0xc000);
  assert.equal(rawCheat.value, 0xff);
});

test("PC-8801 12x8 keyboard matrix covers Intl, JIS, Tenkey, GRPH, KANA, STOP, COPY, HELP, ROLL UP/DOWN, HOME CLR & F1-F10", () => {
  assert.equal(PC88_KEYBOARD_ROWS, 12);
  assert.equal(PC88_KEYBOARD_COLS, 8);
  assert.equal(getPc88LayoutDisplayName("intl"), "International (QWERTY)");
  assert.equal(getPc88LayoutDisplayName("jis"), "Japanese (JIS)");
  assert.ok(getPc88LayoutHint("intl").includes("GRPH"));
  assert.ok(getPc88LayoutHint("jis").includes("KANA"));

  // Row 0 ($00): Tenkey 0..7
  for (let d = 0; d <= 7; d++) {
    assert.deepEqual(mapKeyboardCodeToPc88Matrix(`Numpad${d}`, "intl"), { row: 0, col: d });
  }

  // Row 1 ($01): Tenkey 8, 9, *, +, =, ,, ., RETURN
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Numpad8", "intl"), { row: 1, col: 0 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Numpad9", "intl"), { row: 1, col: 1 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("NumpadMultiply", "intl"), { row: 1, col: 2 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("NumpadAdd", "intl"), { row: 1, col: 3 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("NumpadEqual", "intl"), { row: 1, col: 4 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("NumpadComma", "intl"), { row: 1, col: 5 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("NumpadDecimal", "intl"), { row: 1, col: 6 });
  assert.equal(mapKeyboardCodeToPc88Matrix("Enter", "intl")?.row, 1);
  assert.equal(mapKeyboardCodeToPc88Matrix("Enter", "intl")?.col, 7);
  assert.equal(mapKeyboardCodeToPc88Matrix("NumpadEnter", "intl")?.row, 1);
  assert.equal(mapKeyboardCodeToPc88Matrix("NumpadEnter", "intl")?.col, 7);

  // Rows 2..5: @, A..Z, [, \, ], ^, -
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Backquote", "intl"), { row: 2, col: 0 }); // '@' in Intl
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("KeyA", "intl"), { row: 2, col: 1 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("KeyG", "intl"), { row: 2, col: 7 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("KeyH", "intl"), { row: 3, col: 0 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("KeyO", "intl"), { row: 3, col: 7 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("KeyP", "intl"), { row: 4, col: 0 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("KeyW", "intl"), { row: 4, col: 7 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("KeyX", "intl"), { row: 5, col: 0 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("KeyZ", "intl"), { row: 5, col: 2 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("BracketLeft", "intl"), { row: 5, col: 3 }); // '['
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Backslash", "intl"), { row: 5, col: 4 }); // '\'
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("BracketRight", "intl"), { row: 5, col: 5 }); // ']'
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Equal", "intl"), { row: 5, col: 6 }); // '^'
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Minus", "intl"), { row: 5, col: 7 }); // '-'

  // JIS punctuation overrides (@, [, ¥, ], GRPH/Convert)
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("BracketLeft", "jis"), { row: 2, col: 0 }); // '@'
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("BracketRight", "jis"), { row: 5, col: 3 }); // '['
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("IntlYen", "jis"), { row: 5, col: 4 }); // '¥'
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Backslash", "jis"), { row: 5, col: 5 }); // ']'
  assert.equal(mapKeyboardCodeToPc88Matrix("Convert", "jis")?.row, 8);
  assert.equal(mapKeyboardCodeToPc88Matrix("Convert", "jis")?.col, 4); // GRPH

  // Rows 6..7: Digits 0..9, :, ;, ,, ., /, _
  for (let d = 0; d <= 7; d++) {
    assert.deepEqual(mapKeyboardCodeToPc88Matrix(`Digit${d}`, "intl"), { row: 6, col: d });
  }
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Digit8", "intl"), { row: 7, col: 0 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Digit9", "intl"), { row: 7, col: 1 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Quote", "intl"), { row: 7, col: 2 }); // ':'
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Semicolon", "intl"), { row: 7, col: 3 }); // ';'
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Comma", "intl"), { row: 7, col: 4 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Period", "intl"), { row: 7, col: 5 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Slash", "intl"), { row: 7, col: 6 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("IntlRo", "intl"), { row: 7, col: 7 }); // '_'

  // Row 8 ($08): HOME CLR, UP, RIGHT, INS/DEL, GRPH, KANA, SHIFT, CTRL
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Home", "intl"), { row: 8, col: 0 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("ArrowUp", "intl"), { row: 8, col: 1 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("ArrowRight", "intl"), { row: 8, col: 2 });
  assert.equal(mapKeyboardCodeToPc88Matrix("Backspace", "intl")?.row, 8);
  assert.equal(mapKeyboardCodeToPc88Matrix("Backspace", "intl")?.col, 3);
  assert.equal(mapKeyboardCodeToPc88Matrix("Delete", "intl")?.row, 8);
  assert.equal(mapKeyboardCodeToPc88Matrix("Delete", "intl")?.col, 3);
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("AltLeft", "intl"), { row: 8, col: 4 }); // GRPH
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("AltRight", "intl"), { row: 8, col: 5 }); // KANA
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("KanaMode", "jis"), { row: 8, col: 5 }); // KANA
  assert.equal(mapKeyboardCodeToPc88Matrix("ShiftLeft", "intl")?.row, 8);
  assert.equal(mapKeyboardCodeToPc88Matrix("ShiftLeft", "intl")?.col, 6);
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("ControlLeft", "intl"), { row: 8, col: 7 });

  // Row 9 ($09): STOP, F1..F5, SPACE, ESC
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Pause", "intl"), { row: 9, col: 0 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("End", "intl"), { row: 9, col: 0 });
  assert.equal(mapKeyboardCodeToPc88Matrix("F1", "intl")?.row, 9);
  assert.equal(mapKeyboardCodeToPc88Matrix("F1", "intl")?.col, 1);
  assert.equal(mapKeyboardCodeToPc88Matrix("F5", "intl")?.row, 9);
  assert.equal(mapKeyboardCodeToPc88Matrix("F5", "intl")?.col, 5);
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Space", "intl"), { row: 9, col: 6 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Escape", "intl"), { row: 9, col: 7 });

  // Row 10 ($0A): TAB, DOWN, LEFT, HELP, COPY, -(Num), /(Num), CAPS
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Tab", "intl"), { row: 10, col: 0 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("ArrowDown", "intl"), { row: 10, col: 1 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("ArrowLeft", "intl"), { row: 10, col: 2 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("Help", "intl"), { row: 10, col: 3 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("PrintScreen", "intl"), { row: 10, col: 4 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("NumpadSubtract", "intl"), { row: 10, col: 5 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("NumpadDivide", "intl"), { row: 10, col: 6 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("CapsLock", "intl"), { row: 10, col: 7 });

  // Row 11 ($0B): ROLL UP, ROLL DOWN
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("PageUp", "intl"), { row: 11, col: 0 });
  assert.deepEqual(mapKeyboardCodeToPc88Matrix("PageDown", "intl"), { row: 11, col: 1 });

  // F6..F10 pack both Shift+F1..F5 in rows 8..9 AND SR+ extended row 12 bits 0..4
  const full16 = new Uint8Array(16);
  writePressedCodesToPc88Matrix(["F6", "F10", "ShiftRight"], "intl", full16);
  assert.equal((full16[9]! & (1 << 1)) !== 0, true, "F6 sets F1 bit");
  assert.equal((full16[9]! & (1 << 5)) !== 0, true, "F10 sets F5 bit");
  assert.equal((full16[8]! & (1 << 6)) !== 0, true, "F6/F10 sets SHIFT bit");
  assert.equal((full16[12]! & (1 << 0)) !== 0, true, "F6 sets SR+ port $0C bit 0");
  assert.equal((full16[12]! & (1 << 4)) !== 0, true, "F10 sets SR+ port $0C bit 4");
  assert.equal((full16[14]! & (1 << 3)) !== 0, true, "ShiftRight sets SR+ port $0E bit 3");

  // Packing into a strict 12-byte slice never overflows
  const strict12 = new Uint8Array(12);
  writePressedCodesToPc88Matrix(["F6", "Enter", "PageUp"], "intl", strict12);
  assert.equal((strict12[9]! & (1 << 1)) !== 0, true);
  assert.equal((strict12[1]! & (1 << 7)) !== 0, true);
  assert.equal((strict12[11]! & (1 << 0)) !== 0, true);
  assert.equal(isPc88MatrixKeyCode("PageUp", "intl"), true);
  assert.equal(isPc88MatrixKeyCode("NonExistentKey", "intl"), false);
});

test("InputManager integrates PC-8801 passthrough, Capture mode, JIS layout, and Bus Mouse relative deltas", () => {
  const mgr = new InputManager(createSystemDescriptor("pc88"));
  assert.equal(mgr.hasKeyboardMatrix(), true);
  assert.equal(mgr.hasRelativePointer(), true);
  assert.equal(mgr.isKeyboardCaptured(), false);

  // Space never pauses PC-88 (hasKeyboardMatrix === true); KeyP pauses when capture is OFF
  assert.equal(resolveGlobalShortcut("Space", true, false), null);
  assert.equal(resolveGlobalShortcut("KeyP", true, false), "toggle-pause");
  assert.equal(resolveGlobalShortcut("KeyP", true, true), null);

  // Capture OFF: Space, Enter, Arrows, Esc, F1-F5, Numpad forward to PC-88 matrix while KeyX drives OPN Joypad
  assert.ok(PC88_GAMEPLAY_PASSTHROUGH_CODES.has("Space"));
  assert.ok(PC88_GAMEPLAY_PASSTHROUGH_CODES.has("Enter"));
  assert.ok(PC88_GAMEPLAY_PASSTHROUGH_CODES.has("Escape"));
  assert.ok(PC88_GAMEPLAY_PASSTHROUGH_CODES.has("F5"));
  assert.ok(PC88_GAMEPLAY_PASSTHROUGH_CODES.has("Numpad8"));

  mgr.setKeyState("Space", true);
  mgr.setKeyState("Enter", true);
  mgr.setKeyState("ArrowUp", true);
  mgr.setKeyState("ArrowDown", true);
  mgr.setKeyState("Escape", true);
  mgr.setKeyState("F5", true);
  mgr.setKeyState("KeyX", true); // OPN Joypad A (must NOT leak to Row 5 Col 0 when Capture OFF)
  let frame = unpackInputFrame(mgr.samplePacked([]));

  assert.equal(isMatrixKeyPressedInFrame(frame, 9, 6), true, "Space -> Row 9 Col 6");
  assert.equal(isMatrixKeyPressedInFrame(frame, 1, 7), true, "Enter -> Row 1 Col 7");
  assert.equal(isMatrixKeyPressedInFrame(frame, 8, 1), true, "ArrowUp -> Row 8 Col 1");
  assert.equal(isMatrixKeyPressedInFrame(frame, 10, 1), true, "ArrowDown -> Row 10 Col 1");
  assert.equal(isMatrixKeyPressedInFrame(frame, 9, 7), true, "Escape -> Row 9 Col 7");
  assert.equal(isMatrixKeyPressedInFrame(frame, 9, 5), true, "F5 -> Row 9 Col 5");
  assert.equal(frame.padButtons[0] & PAD_BIT.A, PAD_BIT.A, "KeyX drives OPN Joypad A");
  assert.equal(isMatrixKeyPressedInFrame(frame, 5, 0), false, "KeyX must not leak when Capture OFF");

  // Capture ON + JIS layout: full A-Z/punctuation/GRPH/KANA/STOP/ROLL route exclusively to PC-88 matrix
  mgr.setKeyboardLayout("jis");
  mgr.setKeyboardCapture(true);
  mgr.setKeyState("KeyX", true); // Row 5 Col 0
  mgr.setKeyState("BracketLeft", true); // JIS '@' -> Row 2 Col 0
  mgr.setKeyState("AltLeft", true); // GRPH -> Row 8 Col 4
  mgr.setKeyState("KanaMode", true); // KANA -> Row 8 Col 5
  mgr.setKeyState("Pause", true); // STOP -> Row 9 Col 0
  mgr.setKeyState("PageUp", true); // ROLL UP -> Row 11 Col 0
  mgr.setKeyState("PageDown", true); // ROLL DOWN -> Row 11 Col 1

  const packed = mgr.samplePacked([]);
  assert.equal(packed.byteLength, INPUT_FRAME_BYTES);
  assert.equal(packed[88], KeyboardLayoutCode.Jis);
  frame = unpackInputFrame(packed);
  assert.equal(frame.padButtons[0], 0, "Joypad bindings suppressed while Keyboard Capture is ON");
  assert.equal(isMatrixKeyPressedInFrame(frame, 5, 0), true);
  assert.equal(isMatrixKeyPressedInFrame(frame, 2, 0), true);
  assert.equal(isMatrixKeyPressedInFrame(frame, 8, 4), true);
  assert.equal(isMatrixKeyPressedInFrame(frame, 8, 5), true);
  assert.equal(isMatrixKeyPressedInFrame(frame, 9, 0), true);
  assert.equal(isMatrixKeyPressedInFrame(frame, 11, 0), true);
  assert.equal(isMatrixKeyPressedInFrame(frame, 11, 1), true);

  // Bus Mouse relative pointer delta accumulation + reset
  mgr.setPointerLockActive(true);
  mgr.accumulateRelativePointerDelta(-14, 9);
  mgr.setRelativeMouseButton("left", true);
  frame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(frame.pointerX, -14);
  assert.equal(frame.pointerY, 9);
  assert.equal(frame.pointerButtons, 0x01);
  assert.equal(
    frame.pointerFlags & (POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE),
    POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE,
  );
  frame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(frame.pointerX, 0);
  assert.equal(frame.pointerY, 0);

  // Switching from MSX korean-2bulsik to PC-88 normalizes layout safely to "intl"
  const msxMgr = new InputManager(createSystemDescriptor("msx"));
  msxMgr.setKeyboardLayout("korean-2bulsik");
  msxMgr.setDescriptor(createSystemDescriptor("pc88"));
  assert.equal(msxMgr.getKeyboardLayout(), "intl");

  // attachKeyboard toggles capture on Ctrl+Shift+K, releases on Escape, and prevents default on PC-88 passthrough/matrix keys
  const listeners = new Map<string, Array<(ev: unknown) => void>>();
  const fakeWindow = {
    addEventListener(type: string, fn: (ev: unknown) => void) {
      const arr = listeners.get(type) ?? [];
      arr.push(fn);
      listeners.set(type, arr);
    },
    removeEventListener() {},
  } as unknown as Window;
  const attachMgr = new InputManager(createSystemDescriptor("pc88"));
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
  assert.equal(fireKeyDown({ code: "F5" }), true, "PC-88 passthrough F5 prevents default when Capture OFF");
  assert.equal(fireKeyDown({ code: "KeyK", ctrlKey: true, shiftKey: true }), true);
  assert.equal(attachMgr.isKeyboardCaptured(), true);
  assert.equal(fireKeyDown({ code: "PageUp" }), true, "PC-88 matrix ROLL UP prevents default when Capture ON");
  assert.equal(isMatrixKeyPressedInFrame(unpackInputFrame(attachMgr.samplePacked([])), 11, 0), true);
  assert.equal(fireKeyDown({ code: "Escape" }), true);
  assert.equal(attachMgr.isKeyboardCaptured(), false);
  unbind();
});

test("pc88-control dispatches set-pc88-profile (mk2sr/ma, v2/v1h/v1s/n, scanlines200) and updates FPS & rewind policy", () => {
  assert.equal(getPc88RuntimeConfig(new MockCore("nes")), undefined);
  assert.deepEqual(normalizePc88RuntimeConfig(null), DEFAULT_PC88_RUNTIME_CONFIG);

  const core = new MockCore("pc88");
  assert.deepEqual(getPc88RuntimeConfig(core), {
    profile: "mk2sr",
    mode: "v2",
    scanlines200: false,
  });

  // Toggling scanlines200 alone must NOT invalidate rewind buffer
  const scanRes = dispatchPc88ControlMessage(core, {
    type: "set-pc88-profile",
    profile: "mk2sr",
    mode: "v2",
    scanlines200: true,
  });
  assert.equal(scanRes.clearRewind, false);
  assert.deepEqual(scanRes.response, {
    type: "pc88-profile-updated",
    profile: "mk2sr",
    mode: "v2",
    scanlines200: true,
    displayName: "PC-8801mkII SR",
    nativeFpsNum: PC88_FPS_24KHZ.num,
    nativeFpsDen: PC88_FPS_24KHZ.den,
  });

  // Switching to PC-8801MA + N mode (15 kHz 60.05 Hz) clears rewind and updates displayName + FPS
  const maRes = dispatchPc88ControlMessage(core, {
    type: "set-pc88-profile",
    profile: "ma",
    mode: "n",
    scanlines200: true,
  });
  assert.equal(maRes.clearRewind, true);
  assert.deepEqual(maRes.response, {
    type: "pc88-profile-updated",
    profile: "ma",
    mode: "n",
    scanlines200: true,
    displayName: "PC-8801MA",
    nativeFpsNum: PC88_FPS_15KHZ.num,
    nativeFpsDen: PC88_FPS_15KHZ.den,
  });
  assert.equal(core.descriptor.displayName, "PC-8801MA");
  assert.equal(core.descriptor.nativeFpsNum, 6005);
  assert.equal(core.descriptor.nativeFpsDen, 100);

  // Switching to V1H / V1S returns to 55.42 Hz (24 kHz)
  const v1hRes = dispatchPc88ControlMessage(core, {
    type: "set-pc88-profile",
    profile: "ma",
    mode: "v1h",
    scanlines200: false,
  });
  assert.equal(v1hRes.clearRewind, true);
  assert.equal(core.descriptor.nativeFpsNum, 5542);
  assert.equal(core.descriptor.nativeFpsDen, 100);
});

test("WasmHybridCore('pc88') forwards set_pc88_profile, cassette transport, .d88 export_media & BYO clear_firmware", () => {
  // Descriptor normalization from Rust JSON
  const normalized = normalizeRustDescriptor(
    "pc88",
    JSON.stringify({
      display_name: "PC-8801mkII SR",
      native_fps_num: 5542,
      native_fps_den: 100,
      displays: [
        {
          id: 0,
          max_width: 640,
          max_height: 400,
          par_num: 1,
          par_den: 1,
          aspect_num: 4,
          aspect_den: 3,
          touch_capable: false,
        },
      ],
      input_ports: [
        {
          port_id: 1,
          label: "PC-8801 Keyboard",
          kind: { type: "KeyboardMatrix", rows: 12, cols: 8, layouts: ["Intl", "Jis"] },
        },
      ],
      media_slots: [
        {
          slot_id: 0,
          name: "Floppy Drive 1",
          extensions: ["d88", "d77", "dsk"],
          writable: true,
          required: false,
          hot_swappable: true,
        },
        {
          slot_id: 2,
          name: "Cassette Tape",
          extensions: ["t88", "cmt"],
          writable: false,
          required: false,
          hot_swappable: true,
        },
      ],
      firmware_slots: [
        {
          slot_id: 0,
          id: "pc88-n88",
          display_name: "N88-BASIC Main ROM (32 KiB)",
          required: false,
          hle_available: true,
          expected_size: 32768,
        },
        {
          slot_id: 6,
          id: "pc88-kanji",
          display_name: "Kanji ROM Lv1+Lv2",
          required: false,
          hle_available: true,
          expected_size: 262144,
        },
      ],
    }),
  );
  assert.equal(normalized.id, SystemId.Pc88);
  assert.deepEqual(normalized.mediaSlots[0]!.extensions, [".d88", ".d77", ".dsk"]);
  assert.equal(normalized.mediaSlots[0]!.hotSwappable, true);
  assert.equal(normalized.firmwareSlots[0]!.category, "bios");
  assert.equal(normalized.firmwareSlots[1]!.category, "extension");

  const memory = new WebAssembly.Memory({ initial: 32, maximum: 40 });
  const profileCalls: Array<{ profile: string; mode: string; scanlines200: boolean }> = [];
  const mountedMedia: Array<{ slotId: number; len: number; writable: boolean }> = [];
  const mountedFw: string[] = [];
  const clearedFw: string[] = [];
  const casActions: string[] = [];
  let casBlock = 0;
  let dirtyFlag = false;
  const exportedDrive1 = new Uint8Array([0x50, 0x43, 0x38, 0x38, 0xaa]);

  const bridge = makeBasePc88Bridge({
    persistent_dirty: () => dirtyFlag,
    mount_media: (slotId, bytes, writable) => {
      mountedMedia.push({ slotId, len: bytes.byteLength, writable });
    },
    export_media: (slotId) => (slotId === 0 ? exportedDrive1 : new Uint8Array(0)),
    mount_firmware: (slotKey) => {
      mountedFw.push(slotKey);
    },
    clear_firmware: (slotKey) => {
      clearedFw.push(slotKey);
    },
    set_pc88_profile: (profile, mode, scanlines200) => {
      profileCalls.push({ profile, mode, scanlines200 });
    },
    cassette_rewind: () => {
      casActions.push("rewind");
      casBlock = 0;
    },
    cassette_fast_forward: () => {
      casActions.push("ff");
      casBlock++;
    },
    cassette_seek: (idx) => {
      casActions.push(`seek:${idx}`);
      casBlock = idx;
    },
    cassette_status_json: () =>
      JSON.stringify({
        loaded: true,
        name: "demo.t88",
        blockIndex: casBlock,
        blockCount: 4,
        byteOffset: casBlock * 256,
        byteLength: 1024,
        motorOn: true,
      }),
  });

  const hybrid = new WasmHybridCore("pc88", memory, bridge);

  // set_pc88_profile dispatch through pc88-control
  const res = dispatchPc88ControlMessage(hybrid, {
    type: "set-pc88-profile",
    profile: "ma",
    mode: "v2",
    scanlines200: true,
  });
  assert.equal(res.clearRewind, true);
  assert.deepEqual(profileCalls, [{ profile: "ma", mode: "v2", scanlines200: true }]);
  assert.equal(hybrid.descriptor.displayName, "PC-8801MA");
  assert.deepEqual(hybrid.getPc88Config(), { profile: "ma", mode: "v2", scanlines200: true });

  // Writable .d88 Drive 1 mount, dirty reporting & export_media
  hybrid.mountMedia(PC88_MEDIA_SLOT.DRIVE_1, "game.d88", new Uint8Array(688));
  assert.deepEqual(mountedMedia, [{ slotId: 0, len: 688, writable: true }]);
  dirtyFlag = true;
  assert.deepEqual(hybrid.consumeDirtyMediaSlots(), [PC88_MEDIA_SLOT.DRIVE_1]);
  assert.deepEqual(hybrid.getMediaBytes(PC88_MEDIA_SLOT.DRIVE_1), exportedDrive1);

  // Cassette rewind / fast-forward / seek forwarding
  assert.equal(hybrid.cassetteControl("fast-forward").blockIndex, 1);
  assert.equal(hybrid.cassetteControl("seek", 3).blockIndex, 3);
  assert.equal(hybrid.cassetteControl("rewind").blockIndex, 0);
  assert.deepEqual(casActions, ["ff", "seek:3", "rewind"]);

  // BYO firmware mount & clear forwarding
  for (const key of PC88_FIRMWARE_KEYS) {
    hybrid.mountFirmware(key, new Uint8Array(64));
  }
  hybrid.clearFirmware("pc88-n88");
  hybrid.clearFirmware("pc88-kanji");
  assert.deepEqual(mountedFw, [...PC88_FIRMWARE_KEYS]);
  assert.deepEqual(clearedFw, ["pc88-n88", "pc88-kanji"]);
});

test("MockCore('pc88') renders 640x400 analog palette + 200-line scanlines, SaveState/Rewind/WMOV, .d88 dirty flush & .t88/.cmt cassette", async () => {
  const core = new MockCore("pc88");
  const neutral = new Uint8Array(INPUT_FRAME_BYTES);

  // 1. 640x400 frame & 200-line scanline toggle
  core.runFrame(neutral);
  const surfNoScan = core.getVideoSurface();
  assert.equal(surfNoScan.width, 640);
  assert.equal(surfNoScan.height, 400);
  assert.equal(surfNoScan.pixels.byteLength, 640 * 400 * 4);
  // Top analog swatch bar (y = 20) renders non-zero RGB333 colors
  const topPixelOffset = (20 * 640 + 100) * 4;
  assert.ok(
    surfNoScan.pixels[topPixelOffset]! +
      surfNoScan.pixels[topPixelOffset + 1]! +
      surfNoScan.pixels[topPixelOffset + 2]! >
      0,
  );
  // Even & odd lines in 200-line viewport (y = 64 vs y = 65 at grid column x = 0) are non-black without scanlines
  const oddGridBefore = (65 * 640 + 0) * 4;
  const gridNonZeroBefore =
    surfNoScan.pixels[oddGridBefore]! +
    surfNoScan.pixels[oddGridBefore + 1]! +
    surfNoScan.pixels[oddGridBefore + 2]!;
  assert.ok(gridNonZeroBefore > 0, "Grid line at y=65 should be lit when scanlines200 is OFF");

  core.setPc88Profile("ma", "v2", true);
  core.runFrame(neutral);
  const surfScan = core.getVideoSurface();
  // Odd scanlines inside the 200-line graphics viewport (y = 57..339) must be pure dark (0,0,0,255)
  for (const oddY of [57, 65, 199, 339]) {
    const off = (oddY * 640 + 160) * 4;
    assert.deepEqual(
      [surfScan.pixels[off], surfScan.pixels[off + 1], surfScan.pixels[off + 2], surfScan.pixels[off + 3]],
      [0, 0, 0, 255],
      `Odd scanline y=${oddY} must be blanked when scanlines200=true`,
    );
  }
  // Even scanline y=64 on grid row stays lit
  const evenRow = (64 * 640 + 64) * 4;
  assert.ok(
    surfScan.pixels[evenRow]! + surfScan.pixels[evenRow + 1]! + surfScan.pixels[evenRow + 2]! > 0,
  );

  // 2. SaveState (WMLT SystemId.Pc88 = 10) + RewindBuffer + WMOV v2 round-trip
  const rw = new RewindBuffer(8, 1);
  const input = createEmptyInputFrame();
  input.padButtons[0] = PAD_BIT.RIGHT | PAD_BIT.A;
  input.keyboardMatrix[9] = 1 << 6; // Space
  const packed = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(input, packed);

  const states: Uint8Array[] = [];
  for (let i = 0; i < 6; i++) {
    core.runFrame(packed);
    const st = core.saveState();
    assert.equal(decodeWmlt(st).systemId, SystemId.Pc88);
    states.push(st);
    rw.push(st);
  }
  const popped = rw.pop(2);
  assert.deepEqual(popped, states[3]);
  core.loadState(popped!);

  const wmovBytes = encodeWmov({
    systemId: SystemId.Pc88,
    flags: 1,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: states[0]!,
    frames: [packed, packed, neutral],
  });
  const decodedMovie = decodeWmov(wmovBytes);
  assert.equal(decodedMovie.systemId, SystemId.Pc88);
  assert.equal(decodedMovie.frames.length, 3);
  assert.equal(unpackInputFrame(decodedMovie.frames[0]!).keyboardMatrix[9], 1 << 6);

  // 3. Drive 1 & Drive 2 .d88 hot-swap (no reset), dirty mutation, export & OPFS debounced flush
  const frameBeforeMount = core.runFrame(neutral).frameIndex;
  const d88Disk1 = new Uint8Array(1024);
  d88Disk1[0x1b] = 0x00; // 2D media type
  core.mountMedia(PC88_MEDIA_SLOT.DRIVE_1, "disk1.d88", d88Disk1, d88Disk1.byteLength, true);
  assert.equal(
    core.runFrame(neutral).frameIndex,
    frameBeforeMount + 1,
    "Hot-swapping PC-88 Drive 1 in MockCore must not wipe frame counter",
  );
  const d88Disk2 = new Uint8Array(1024);
  core.mountMedia(PC88_MEDIA_SLOT.DRIVE_2, "save.d88", d88Disk2, d88Disk2.byteLength, true);

  assert.equal(core.writeMediaSectorByte(PC88_MEDIA_SLOT.DRIVE_1, 0x2b0, 0x5a), true);
  assert.equal(core.writeMediaSectorByte(PC88_MEDIA_SLOT.DRIVE_2, 0x2b0, 0xc3), true);
  assert.deepEqual(core.consumeDirtyMediaSlots().sort(), [0, 1]);
  assert.deepEqual(core.consumeDirtyMediaSlots(), []);

  const exported1 = core.getMediaBytes(PC88_MEDIA_SLOT.DRIVE_1);
  const exported2 = core.getMediaBytes(PC88_MEDIA_SLOT.DRIVE_2);
  assert.equal(exported1?.[0x2b0], 0x5a);
  assert.equal(exported2?.[0x2b0], 0xc3);

  const store = new OpfsStore();
  await store.init();
  const flusher = new DebouncedFlushController(async () => {
    await store.writeFloppyImage("pc88-dsk-save.d88", exported2!);
  }, 40);
  flusher.markDirty();
  await new Promise((r) => setTimeout(r, 80));
  flusher.dispose();
  assert.deepEqual(await store.readFloppyImage("pc88-dsk-save.d88"), exported2);

  // 4. .t88 and .cmt cassette parsing & transport controls
  const t88 = makeSyntheticT88([16, 24, 32]);
  const t88Offsets = parsePc88TapeBlockOffsets(t88);
  assert.equal(t88Offsets.length, 3);
  core.mountMedia(PC88_MEDIA_SLOT.CASSETTE, "demo.t88", t88);
  assert.equal(core.getCassetteStatus().loaded, true);
  assert.equal(core.getCassetteStatus().blockCount, 3);
  assert.equal(core.cassetteControl("fast-forward").blockIndex, 1);
  assert.equal(core.cassetteControl("seek", 2).byteOffset, t88Offsets[2]);
  assert.equal(core.cassetteControl("rewind").blockIndex, 0);

  const cmt = new Uint8Array(64);
  cmt.fill(0xd3, 0, 10);
  cmt.fill(0xd3, 32, 42);
  assert.deepEqual(parsePc88TapeBlockOffsets(cmt), [0, 32]);
  core.mountMedia(PC88_MEDIA_SLOT.CASSETTE, "basic.cmt", cmt);
  assert.equal(core.getCassetteStatus().blockCount, 2);

  // 5. Shell policies: first Drive 1 load auto-resets, mid-game swap / Drive 2 / Cassette stay hot-swap
  assert.equal(shouldHardResetOnMediaMount("pc88", PC88_MEDIA_SLOT.DRIVE_1, new Set()), true);
  assert.equal(
    shouldHardResetOnMediaMount("pc88", PC88_MEDIA_SLOT.DRIVE_1, new Set([PC88_MEDIA_SLOT.DRIVE_1])),
    false,
  );
  assert.equal(shouldHardResetOnMediaMount("pc88", PC88_MEDIA_SLOT.DRIVE_2, new Set()), false);
  assert.equal(shouldHardResetOnMediaMount("pc88", PC88_MEDIA_SLOT.CASSETTE, new Set()), false);

  // Firmware status badges & OPFS config persistence
  const fwHle = formatPc88FirmwareStatus(new Set());
  assert.equal(fwHle.mode, "hle");
  assert.equal(fwHle.badgeText, PC88_HLE_DEFAULT_BADGE);
  assert.equal(formatPc88FirmwareStatus(new Set(["pc88-n88", "pc88-disk"])).mode, "byo-partial");
  assert.equal(formatPc88FirmwareStatus(new Set(PC88_FIRMWARE_KEYS)).mode, "byo-all");

  const desc = createSystemDescriptor("pc88");
  for (const slot of desc.firmwareSlots) {
    assert.equal(classifyFirmwareSlotStatus(slot, false).kind, "hle");
    assert.equal(classifyFirmwareSlotStatus(slot, true).kind, "loaded");
  }

  const savedCfg: Pc88RuntimeConfig = { profile: "ma", mode: "v1s", scanlines200: true };
  await store.saveJson(PC88_CONFIG_STORAGE_KEY, savedCfg);
  const loadedCfg = await store.loadJson<Pc88RuntimeConfig>(PC88_CONFIG_STORAGE_KEY);
  assert.deepEqual(resolvePc88RuntimeConfig(loadedCfg), savedCfg);

  // 6. Display calibration: 640x400 and 640x200 produce identical 4:3 DAR viewport
  const pc88Cal = createCalibrationForSystem("pc88");
  assert.equal(pc88Cal.parMode, "4:3");
  assert.equal(pc88Cal.overscanCrop, false);
  const vp400 = computeDisplayViewport(1280, 720, 640, 400, pc88Cal);
  const vp200 = computeDisplayViewport(1280, 720, 640, 200, pc88Cal);
  assert.deepEqual(vp400, vp200);
  assert.ok(Math.abs(vp400.width / vp400.height - 4 / 3) < 0.01);
});
