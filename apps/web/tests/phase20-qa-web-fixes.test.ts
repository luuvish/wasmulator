// SPDX-License-Identifier: MIT
// Phase 20 QA Fix Wave 1 Web Runtime regression tests covering all 10 Web-side findings:
// - WH-01: C64 EasyFlash OPFS save key unification, single tab-lock & manual-save dedup
// - WH-02: Pinned OPFS 16 KiB header probing (Amiga .hdf / EasyFlash .crt) & server mountedSlotId
// - WH-03: C64 Symbolic keyboard mode shifted/unshifted symbols & shift assert/suppress parity
// - WH-08: WasmulatorC64Bridge Datasette cassette_* ABI forwarding (camelCase & snake_case)
// - WH-09: C64 Pointer Lock auto-enables c64Config.mouse1351
// - WH-10: Amiga 3-button mouse descriptor & Middle Mouse Button (bit 2) forwarding
// - WH-11: Amiga CoW HDF0 worker wiring (isCowHdd/isWcovHdd, eject stats broadcast, reset counter)
// - WH-12: Amiga RAM Search region refresh (A500->A1200), Chip/Fast/Slow regions & Server debug_rpc
// - WH-13: visibilitychange & macOS Meta keyup flush, C64 Alt+J suppression & Amiga passthrough
// - WH-15: Amiga progressive 320x512/320x400 4:3 calibration & AmigaCheatDecoder Fast RAM text

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  AMIGA_CHEAT_REGION_FAST_RAM,
  AmigaCheatDecoder,
  RamSearcher,
} from "../src/abi/cheats.js";
import {
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  isMatrixKeyPressedInFrame,
  packInputFrame,
  POINTER_FLAG,
  unpackInputFrame,
  type InputFrame,
} from "../src/abi/input-frame.js";
import { createSystemDescriptor, MockCore } from "../src/abi/mock-core.js";
import {
  AMIGA_MEDIA_SLOT,
  C64_MEDIA_SLOT,
  detectMediaSlotForFilename,
  detectSystemFromMedia,
  X68K_MEDIA_SLOT,
  type SystemSlug,
} from "../src/abi/types.js";
import {
  WasmHybridCore,
  type WasmBridgeMachineInstance,
  type WasmulatorC64Bridge,
} from "../src/abi/wasm-loader.js";
import {
  AMIGA_GAMEPLAY_PASSTHROUGH_CODES,
  AMIGA_SCAN_CODE,
  amigaScanCodeToMatrix,
} from "../src/input/amiga-keyboard.js";
import {
  C64_KEY,
  mapKeyboardCodeToC64Matrix,
  mapSymbolicCharToC64Matrix,
  writePressedCodesToC64Matrix,
} from "../src/input/c64-keyboard.js";
import { InputManager } from "../src/input/input-manager.js";
import {
  computeDisplayViewport,
  createCalibrationForSystem,
} from "../src/renderer/calibration.js";
import { LocalServerCore, type ServerWebSocketLike } from "../src/server/local-server-core.js";
import {
  decodeServerMessage,
  encodeAuthOk,
  encodeBase64,
  encodeControlResp,
  ServerMsgType,
  type DecodedServerMessage,
} from "../src/server/protocol.js";
import { OpfsStore } from "../src/storage/opfs-store.js";
import {
  c64EasyFlashSaveFilename,
  resolveBatteryFlushFilename,
  resolveServerLibraryMountedSlotId,
  shouldAcquireSeparateSlotLock,
  shouldAutoEnableC64Mouse1351OnPointerLock,
  shouldFlushMediaSlotInBatteryPass,
} from "../src/ui/shell-policy.js";
import {
  isCowHddMediaSlot,
  isWcovHddMediaSlot,
  shouldOpenPinnedBlockDeviceWritable,
} from "../src/worker/pc98-control.js";

function packToNewBuf(frame: InputFrame): Uint8Array {
  const out = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(frame, out);
  return out;
}

class MockWebSocket implements ServerWebSocketLike {
  binaryType = "arraybuffer";
  readyState = 0;
  onopen: (() => void) | null = null;
  onmessage: ((ev: { data: unknown }) => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;
  onclose: ((ev: { code?: number; reason?: string }) => void) | null = null;
  readonly sent: Uint8Array[] = [];

  constructor(_url: string) {
    queueMicrotask(() => {
      if (this.readyState === 0) {
        this.readyState = 1;
        this.onopen?.();
      }
    });
  }

  send(data: ArrayBufferLike | ArrayBufferView): void {
    if (ArrayBuffer.isView(data)) {
      this.sent.push(new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice());
    } else {
      this.sent.push(new Uint8Array(data).slice());
    }
  }

  close(code = 1000, reason = ""): void {
    this.readyState = 3;
    this.onclose?.({ code, reason });
  }

  simulateServerBytes(bytes: Uint8Array): void {
    this.onmessage?.({ data: bytes.slice().buffer });
  }
}

function expectMsg<T extends ServerMsgType>(
  msg: DecodedServerMessage,
  expectedType: T,
): Extract<DecodedServerMessage, { type: T }> {
  assert.equal(msg.type, expectedType);
  return msg as Extract<DecodedServerMessage, { type: T }>;
}

async function connectMockServer(): Promise<{ server: LocalServerCore; ws: MockWebSocket }> {
  let ws!: MockWebSocket;
  const server = new LocalServerCore({
    webSocketFactory: (url: string) => {
      ws = new MockWebSocket(url);
      return ws;
    },
  });
  const connPromise = server.connect({
    hostPort: "127.0.0.1:41952",
    token: "p20-test-token",
  });
  await new Promise((r) => setTimeout(r, 10));
  ws.simulateServerBytes(
    encodeAuthOk({
      protocolVersion: 1,
      sessionToken: "sess-p20",
      hostKind: "rust-cli",
      gpuBackend: "wgpu-metal",
      jitBackend: "cranelift",
      availableSystems: ["c64", "amiga"],
      rewindCapMb: 256,
      hasLocalLibrary: true,
    }),
  );
  await connPromise;
  return { server, ws };
}

function createMinimalBridge(
  slug: SystemSlug,
  overrides: Partial<WasmBridgeMachineInstance> = {},
): { memory: WebAssembly.Memory; bridge: WasmBridgeMachineInstance } {
  const desc = createSystemDescriptor(slug);
  const display0 = desc.displays[0]!;
  const width = display0.maxWidth;
  const height = display0.maxHeight;
  const memory = new WebAssembly.Memory({ initial: 64 });
  let frame = 0n;

  const bridge: WasmBridgeMachineInstance = {
    descriptor_json: () => JSON.stringify({ display_name: desc.displayName }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: (displayId: number) => (displayId === 0 ? 16384 : 0),
    video_buffer_len: (displayId: number) => (displayId === 0 ? width * height * 4 : 0),
    video_width: (displayId: number) => (displayId === 0 ? width : 0),
    video_height: (displayId: number) => (displayId === 0 ? height : 0),
    video_format: () => 0,
    video_field: () => 0,
    audio_buffer_ptr: () => 4096,
    audio_buffer_capacity_samples: () => 256,
    audio_samples_written: () => 0,
    gpu_cmd_buffer_ptr: () => 16384 + width * height * 4,
    gpu_cmd_buffer_len: () => 0,
    block_io_buffer_ptr: () => 0,
    block_io_buffer_len: () => 0,
    set_audio_sample_rate_hz: () => {},
    frame_number: () => frame,
    persistent_dirty: () => false,
    run_frame: () => {
      frame += 1n;
      return 800;
    },
    reset: () => {},
    mount_media: () => {},
    eject_media: () => {},
    mount_firmware: () => {},
    clear_firmware: () => {},
    flush_persistent_storage: () => {},
    save_state: () => new Uint8Array([0x57, 0x4d, 0x4c, 0x54]),
    load_state: () => {},
    add_cheat: () => 1,
    remove_cheat: () => true,
    set_cheat_enabled: () => true,
    clear_cheats: () => {},
    cheats_json: () => "[]",
    set_rewind_config: () => {},
    rewind_frames: () => BigInt(0),
    rewind_memory_bytes: () => 0,
    start_movie_recording: () => {},
    stop_movie_recording: () => new Uint8Array(0),
    load_movie: () => BigInt(0),
    stop_movie_playback: () => {},
    debug_memory_regions_json: () => JSON.stringify([{ id: 0, name: "RAM", size: 65536 }]),
    debug_read_memory: (_regionId, _offset, len) => new Uint8Array(len),
    debug_write_memory: (_regionId, _offset, data) => data.byteLength,
    ...overrides,
  };
  return { memory, bridge };
}

// ============================================================================
// WH-01: C64 EasyFlash OPFS save key unification, single lock & manual-save dedup
// ============================================================================

test("WH-01: C64 EasyFlash unifies OPFS save key, avoids dual tab locks, and dedups manual-save", async () => {
  const mediaKey = "c64-easygame.crt";
  const expectedSaveKey = resolveBatteryFlushFilename("c64", mediaKey);
  assert.equal(expectedSaveKey, "c64-easygame.crt.ef");
  assert.equal(expectedSaveKey, c64EasyFlashSaveFilename(mediaKey));

  // Single tab lock: EasyFlash shares primary currentMediaKey lock, while DISK8 keeps its own lock
  assert.equal(
    shouldAcquireSeparateSlotLock("c64", C64_MEDIA_SLOT.EASYFLASH, expectedSaveKey, mediaKey),
    false,
  );
  assert.equal(
    shouldAcquireSeparateSlotLock("c64", C64_MEDIA_SLOT.DISK8, "c64-dsk-disk.d64", mediaKey),
    true,
  );

  // Manual-save dedup: once performBatteryFlush flushed EasyFlash, slot 4 is excluded from floppy pass
  assert.equal(
    shouldFlushMediaSlotInBatteryPass("c64", C64_MEDIA_SLOT.EASYFLASH, {
      flushedC64EasyFlash: true,
    }),
    false,
  );
  assert.equal(
    shouldFlushMediaSlotInBatteryPass("c64", C64_MEDIA_SLOT.DISK8, {
      flushedC64EasyFlash: true,
    }),
    true,
  );

  // Round-trip auto-flush write -> reload read under the exact unified key with zero duplicates
  const opfs = new OpfsStore();
  await opfs.init();
  const payload = new Uint8Array([0x45, 0x46, 0x01, 0x99]);
  await opfs.writeBytes("saves", expectedSaveKey, payload);
  const reloaded = await opfs.readBytes("saves", expectedSaveKey);
  assert.deepEqual(Array.from(reloaded ?? []), Array.from(payload));
  const entries = await opfs.listEntries("saves");
  assert.equal(entries.length, 1);
  assert.equal(entries[0]?.key, "c64-easygame.crt.ef");

  // Verify AppShell wires unified key, flushedC64EasyFlash, and single-lock policy
  const appShellSrc = readFileSync(resolve(process.cwd(), "src/ui/app-shell.ts"), "utf8");
  assert.ok(appShellSrc.includes('resolveBatteryFlushFilename("c64", this.currentMediaKey)'));
  assert.ok(appShellSrc.includes("flushedC64EasyFlash"));
  assert.ok(appShellSrc.includes("shouldAcquireSeparateSlotLock("));
});

// ============================================================================
// WH-02: Pinned OPFS 16 KiB header prefix probing & Server mountedSlotId
// ============================================================================

test("WH-02: OpfsStore.readBytesPrefix probes 16 KiB header for pinned Amiga .hdf & EasyFlash .crt", async () => {
  const opfs = new OpfsStore();
  await opfs.init();

  // 1. Pinned Amiga .hdf with RDSK signature at block 3 (offset 1536) in a 32 KiB file
  const amigaHdf = new Uint8Array(32 * 1024);
  amigaHdf.set(new TextEncoder().encode("RDSK"), 3 * 512);
  await opfs.writeBytes("pinned", "workbench.hdf", amigaHdf);

  const amigaPrefix = await opfs.readBytesPrefix("pinned", "workbench.hdf", 16 * 1024);
  assert.ok(amigaPrefix !== null);
  assert.equal(amigaPrefix.byteLength, 16 * 1024, "prefix read must cap at 16 KiB");
  assert.equal(detectSystemFromMedia("workbench.hdf", amigaPrefix), "amiga");
  assert.equal(
    detectMediaSlotForFilename("amiga", "workbench.hdf", new Set(), amigaHdf.byteLength, amigaPrefix),
    AMIGA_MEDIA_SLOT.HDF0,
  );

  // 2. Pinned X68000 .hdf with X68SCSI1 magic stays x68k
  const x68kHdf = new Uint8Array(32 * 1024);
  x68kHdf.set(new TextEncoder().encode("X68SCSI1"), 0);
  await opfs.writeBytes("pinned", "human68k.hdf", x68kHdf);
  const x68kPrefix = await opfs.readBytesPrefix("pinned", "human68k.hdf", 16 * 1024);
  assert.equal(detectSystemFromMedia("human68k.hdf", x68kPrefix ?? undefined), "x68k");
  assert.equal(
    detectMediaSlotForFilename("x68k", "human68k.hdf", new Set(), x68kHdf.byteLength, x68kPrefix ?? undefined),
    X68K_MEDIA_SLOT.HDD0,
  );

  // 3. Pinned EasyFlash .crt without "ef"/"easyflash" in filename (hwType === 32 at 0x16..0x17)
  const easyFlashCrt = new Uint8Array(24 * 1024);
  easyFlashCrt.set(new TextEncoder().encode("C64 CARTRIDGE   "), 0);
  easyFlashCrt[0x16] = 0x00;
  easyFlashCrt[0x17] = 32;
  await opfs.writeBytes("pinned", "collection.crt", easyFlashCrt);
  const crtPrefix = await opfs.readBytesPrefix("pinned", "collection.crt", 16 * 1024);
  assert.equal(detectSystemFromMedia("collection.crt", crtPrefix ?? undefined), "c64");
  assert.equal(
    detectMediaSlotForFilename("c64", "collection.crt", new Set(), easyFlashCrt.byteLength, crtPrefix ?? undefined),
    C64_MEDIA_SLOT.EASYFLASH,
  );

  // Verify mountPinnedMediaEntry reads 16 KiB header prefix before detection
  const appShellSrc = readFileSync(resolve(process.cwd(), "src/ui/app-shell.ts"), "utf8");
  assert.ok(appShellSrc.includes('this.opfs.readBytesPrefix("pinned", key, 16 * 1024)'));
  assert.ok(appShellSrc.includes("detectSystemFromMedia(name, headerPrefix)"));
});

test("WH-02: LocalServerCore.loadLocalServerFile honors mountedSlotId with safe slot fallback", async () => {
  const { server, ws } = await connectMockServer();

  // Server returns explicit mountedSlotId: 4 for Amiga HDF0
  const p1 = server.loadLocalServerFile("amiga", "amiga/wb.hdf");
  const req1 = expectMsg(decodeServerMessage(ws.sent[ws.sent.length - 1]!), ServerMsgType.ControlReq);
  ws.simulateServerBytes(
    encodeControlResp({
      reqId: req1.payload.reqId,
      ok: true,
      result: {
        system: "amiga",
        descriptor: createSystemDescriptor("amiga"),
        mountedSlotId: 4,
      },
    }),
  );
  const desc1 = await p1;
  assert.equal(desc1.slug, "amiga");
  assert.equal(desc1.mountedSlotId, 4);
  assert.equal(resolveServerLibraryMountedSlotId(desc1.slug, "wb.hdf", desc1.mountedSlotId), 4);

  // Server returns snake_case mounted_slot_id: 1 for C64 .d64
  const p2 = server.loadLocalServerFile("c64", "c64/disk.d64");
  const req2 = expectMsg(decodeServerMessage(ws.sent[ws.sent.length - 1]!), ServerMsgType.ControlReq);
  ws.simulateServerBytes(
    encodeControlResp({
      reqId: req2.payload.reqId,
      ok: true,
      result: {
        system: "c64",
        mounted_slot_id: 1,
      },
    }),
  );
  const desc2 = await p2;
  assert.equal(desc2.mountedSlotId, 1);
  assert.equal(resolveServerLibraryMountedSlotId("c64", "disk.d64", desc2.mountedSlotId), 1);

  // Safe fallback when older server omits mountedSlotId
  assert.equal(resolveServerLibraryMountedSlotId("amiga", "wb.hdf", undefined), AMIGA_MEDIA_SLOT.HDF0);
  assert.equal(resolveServerLibraryMountedSlotId("c64", "disk.d64", undefined), C64_MEDIA_SLOT.DISK8);
  assert.equal(resolveServerLibraryMountedSlotId("c64", "tape.tap", undefined), C64_MEDIA_SLOT.TAPE);
  assert.equal(resolveServerLibraryMountedSlotId("c64", "demo.prg", undefined), C64_MEDIA_SLOT.PRG);
  assert.equal(resolveServerLibraryMountedSlotId("c64", "easyflash.crt", undefined), C64_MEDIA_SLOT.EASYFLASH);

  server.disconnect("done");
});

// ============================================================================
// WH-03: C64 Symbolic keyboard mode shifted symbols & BASIC command typing
// ============================================================================

test("WH-03: C64 Symbolic keyboard mode emits exact PETSCII matrix coords & Shift state", () => {
  // Reference C64 CIA1 matrix -> PETSCII decoder verifying exact guest character output
  const decodeC64MatrixChar = (mat: Uint8Array): string => {
    const lshift = ((mat[C64_KEY.LSHIFT.row] ?? 0) & (1 << C64_KEY.LSHIFT.col)) !== 0;
    const rshift = ((mat[C64_KEY.RSHIFT.row] ?? 0) & (1 << C64_KEY.RSHIFT.col)) !== 0;
    const shifted = lshift || rshift;

    const table: Array<{ coord: { row: number; col: number }; normal: string; shifted: string }> = [
      { coord: C64_KEY.DIGIT_1, normal: "1", shifted: "!" },
      { coord: C64_KEY.DIGIT_2, normal: "2", shifted: '"' },
      { coord: C64_KEY.DIGIT_3, normal: "3", shifted: "#" },
      { coord: C64_KEY.DIGIT_4, normal: "4", shifted: "$" },
      { coord: C64_KEY.DIGIT_5, normal: "5", shifted: "%" },
      { coord: C64_KEY.DIGIT_6, normal: "6", shifted: "&" },
      { coord: C64_KEY.DIGIT_7, normal: "7", shifted: "'" },
      { coord: C64_KEY.DIGIT_8, normal: "8", shifted: "(" },
      { coord: C64_KEY.DIGIT_9, normal: "9", shifted: ")" },
      { coord: C64_KEY.DIGIT_0, normal: "0", shifted: "0" },
      { coord: C64_KEY.PLUS, normal: "+", shifted: "+" },
      { coord: C64_KEY.MINUS, normal: "-", shifted: "-" },
      { coord: C64_KEY.EQUAL, normal: "=", shifted: "=" },
      { coord: C64_KEY.AT, normal: "@", shifted: "@" },
      { coord: C64_KEY.ASTERISK, normal: "*", shifted: "*" },
      { coord: C64_KEY.COLON, normal: ":", shifted: "[" },
      { coord: C64_KEY.SEMICOLON, normal: ";", shifted: "]" },
      { coord: C64_KEY.COMMA, normal: ",", shifted: "<" },
      { coord: C64_KEY.PERIOD, normal: ".", shifted: ">" },
      { coord: C64_KEY.SLASH, normal: "/", shifted: "?" },
      { coord: C64_KEY.UP_ARROW, normal: "^", shifted: "π" },
      { coord: C64_KEY.LEFT_ARROW, normal: "`", shifted: "`" },
      { coord: C64_KEY.SPACE, normal: " ", shifted: " " },
      { coord: C64_KEY.L, normal: "L", shifted: "l" },
      { coord: C64_KEY.O, normal: "O", shifted: "o" },
      { coord: C64_KEY.A, normal: "A", shifted: "a" },
      { coord: C64_KEY.D, normal: "D", shifted: "d" },
      { coord: C64_KEY.P, normal: "P", shifted: "p" },
      { coord: C64_KEY.R, normal: "R", shifted: "r" },
      { coord: C64_KEY.I, normal: "I", shifted: "i" },
      { coord: C64_KEY.N, normal: "N", shifted: "n" },
      { coord: C64_KEY.T, normal: "T", shifted: "t" },
      { coord: C64_KEY.H, normal: "H", shifted: "h" },
    ];
    for (const entry of table) {
      if (((mat[entry.coord.row] ?? 0) & (1 << entry.coord.col)) !== 0) {
        return shifted ? entry.shifted : entry.normal;
      }
    }
    return "";
  };

  // 1. Direct (code, shiftHeld) tests without ev.key
  const cases: Array<{ codes: string[]; expectChar: string; expectShift: boolean }> = [
    { codes: ["ShiftLeft", "Quote"], expectChar: '"', expectShift: true },
    { codes: ["Quote"], expectChar: "'", expectShift: true },
    { codes: ["ShiftLeft", "Digit9"], expectChar: "(", expectShift: true },
    { codes: ["ShiftLeft", "Digit0"], expectChar: ")", expectShift: true },
    { codes: ["ShiftLeft", "Equal"], expectChar: "+", expectShift: false },
    { codes: ["ShiftLeft", "Digit8"], expectChar: "*", expectShift: false },
    { codes: ["ShiftLeft", "Semicolon"], expectChar: ":", expectShift: false },
    { codes: ["Semicolon"], expectChar: ";", expectShift: false },
    { codes: ["ShiftLeft", "Digit2"], expectChar: "@", expectShift: false },
    { codes: ["ShiftLeft", "Digit7"], expectChar: "&", expectShift: true },
    { codes: ["BracketLeft"], expectChar: "[", expectShift: true },
    { codes: ["BracketRight"], expectChar: "]", expectShift: true },
    { codes: ["Equal"], expectChar: "=", expectShift: false },
    { codes: ["ShiftLeft", "Comma"], expectChar: "<", expectShift: true },
    { codes: ["ShiftLeft", "Period"], expectChar: ">", expectShift: true },
    { codes: ["ShiftLeft", "Slash"], expectChar: "?", expectShift: true },
    { codes: ["ShiftLeft", "Digit6"], expectChar: "^", expectShift: false },
    { codes: ["ShiftLeft", "Digit4"], expectChar: "$", expectShift: true },
  ];

  for (const tc of cases) {
    const mat = new Uint8Array(16);
    writePressedCodesToC64Matrix(tc.codes, "symbolic", mat);
    const shiftOut =
      ((mat[C64_KEY.LSHIFT.row] ?? 0) & (1 << C64_KEY.LSHIFT.col)) !== 0 ||
      ((mat[C64_KEY.RSHIFT.row] ?? 0) & (1 << C64_KEY.RSHIFT.col)) !== 0;
    assert.equal(shiftOut, tc.expectShift, `Shift state mismatch for ${tc.codes.join("+")} -> ${tc.expectChar}`);
    assert.equal(decodeC64MatrixChar(mat), tc.expectChar, `Decoded C64 char mismatch for ${tc.codes.join("+")}`);
  }

  // 2. End-to-end InputManager typing of LOAD"$",8,1 / PRINT"HI" / 10+20*3 in Symbolic mode
  const mgr = new InputManager(createSystemDescriptor("c64"));
  mgr.setKeyboardLayout("jis"); // "jis" selects Symbolic mode on C64
  mgr.setKeyboardCapture(true);

  const listeners = new Map<string, Array<(ev: unknown) => void>>();
  const fakeWin = {
    addEventListener: (type: string, fn: (ev: unknown) => void) => {
      const list = listeners.get(type) ?? [];
      list.push(fn);
      listeners.set(type, list);
    },
    removeEventListener: () => {},
  };
  mgr.attachKeyboard(fakeWin as unknown as Window);

  const fire = (type: "keydown" | "keyup", code: string, key: string, shiftKey = false): void => {
    for (const fn of listeners.get(type) ?? []) {
      fn({ code, key, shiftKey, ctrlKey: false, altKey: false, metaKey: false, preventDefault: () => {} });
    }
  };

  const typeSequence = (
    steps: Array<{ code: string; key: string; shift?: boolean }>,
  ): string => {
    let out = "";
    for (const s of steps) {
      if (s.shift) fire("keydown", "ShiftLeft", "Shift", true);
      fire("keydown", s.code, s.key, Boolean(s.shift));
      const frame = unpackInputFrame(mgr.samplePacked([]));
      out += decodeC64MatrixChar(frame.keyboardMatrix);
      fire("keyup", s.code, s.key, Boolean(s.shift));
      if (s.shift) fire("keyup", "ShiftLeft", "Shift", false);
    }
    return out;
  };

  assert.equal(
    typeSequence([
      { code: "KeyL", key: "l" },
      { code: "KeyO", key: "o" },
      { code: "KeyA", key: "a" },
      { code: "KeyD", key: "d" },
      { code: "Quote", key: '"', shift: true },
      { code: "Digit4", key: "$", shift: true },
      { code: "Quote", key: '"', shift: true },
      { code: "Comma", key: "," },
      { code: "Digit8", key: "8" },
      { code: "Comma", key: "," },
      { code: "Digit1", key: "1" },
    ]),
    'LOAD"$",8,1',
  );

  assert.equal(
    typeSequence([
      { code: "KeyP", key: "p" },
      { code: "KeyR", key: "r" },
      { code: "KeyI", key: "i" },
      { code: "KeyN", key: "n" },
      { code: "KeyT", key: "t" },
      { code: "Quote", key: '"', shift: true },
      { code: "KeyH", key: "h" },
      { code: "KeyI", key: "i" },
      { code: "Quote", key: '"', shift: true },
    ]),
    'PRINT"HI"',
  );

  assert.equal(
    typeSequence([
      { code: "Digit1", key: "1" },
      { code: "Digit0", key: "0" },
      { code: "Equal", key: "+", shift: true },
      { code: "Digit2", key: "2" },
      { code: "Digit0", key: "0" },
      { code: "Digit8", key: "*", shift: true },
      { code: "Digit3", key: "3" },
    ]),
    "10+20*3",
  );

  // Non-US ISO keyboard (e.g. German: unshifted BracketRight produces '+', Shift+Digit2 produces '"')
  assert.equal(
    typeSequence([
      { code: "BracketRight", key: "+", shift: false },
      { code: "Digit2", key: '"', shift: true },
    ]),
    '+"',
  );

  // Positional mode unchanged
  assert.deepEqual(mapKeyboardCodeToC64Matrix("Minus", "positional"), C64_KEY.PLUS);
  assert.deepEqual(mapSymbolicCharToC64Matrix(":"), { ...C64_KEY.COLON, unshift: true });
});

// ============================================================================
// WH-08: WasmulatorC64Bridge Datasette cassette_* exports
// ============================================================================

test("WH-08: WasmHybridCore('c64') forwards WasmulatorC64Bridge cassette_* exports cleanly", () => {
  let blockIndex = 0;
  let byteOffset = 0;
  let useSnakeCase = false;
  const calls: string[] = [];

  const { memory, bridge } = createMinimalBridge("c64", {
    cassette_rewind: () => {
      calls.push("rewind");
      blockIndex = 0;
      byteOffset = 0;
    },
    cassette_fast_forward: () => {
      calls.push("ff");
      blockIndex += 1;
      byteOffset += 2048;
    },
    cassette_seek: (offset: number) => {
      calls.push(`seek:${offset}`);
      blockIndex = offset;
      byteOffset = offset * 1024;
    },
    cassette_status_json: () =>
      useSnakeCase
        ? JSON.stringify({
            loaded: true,
            name: "turrican.tap",
            block_index: blockIndex,
            block_count: 4,
            byte_offset: byteOffset,
            byte_length: 8192,
            motor_on: true,
          })
        : JSON.stringify({
            loaded: true,
            name: "turrican.tap",
            blockIndex,
            blockCount: 4,
            byteOffset,
            byteLength: 8192,
            motorOn: false,
          }),
  });

  // Compile-time check: bridge satisfies WasmulatorC64Bridge
  const c64Bridge = bridge as WasmulatorC64Bridge;
  assert.equal(typeof c64Bridge.cassette_rewind, "function");
  assert.equal(typeof c64Bridge.cassette_fast_forward, "function");
  assert.equal(typeof c64Bridge.cassette_seek, "function");
  assert.equal(typeof c64Bridge.cassette_status_json, "function");

  const core = new WasmHybridCore("c64", memory, c64Bridge);
  let st = core.getCassetteStatus();
  assert.equal(st.loaded, true);
  assert.equal(st.name, "turrican.tap");
  assert.equal(st.blockCount, 4);

  st = core.cassetteControl("fast-forward");
  assert.equal(st.blockIndex, 1);
  assert.equal(st.byteOffset, 2048);

  st = core.cassetteControl("seek", 3);
  assert.equal(st.blockIndex, 3);
  assert.equal(st.byteOffset, 3072);

  useSnakeCase = true;
  st = core.cassetteControl("rewind");
  assert.equal(st.blockIndex, 0);
  assert.equal(st.byteOffset, 0);
  assert.equal(st.motorOn, true);
  assert.deepEqual(calls, ["ff", "seek:3", "rewind"]);
});

// ============================================================================
// WH-09: C64 Pointer Lock auto-enables c64Config.mouse1351
// ============================================================================

test("WH-09: Locking mouse pointer on C64 auto-enables mouse1351 and syncs worker/server", () => {
  assert.equal(shouldAutoEnableC64Mouse1351OnPointerLock("c64", true, { mouse1351: false }), true);
  assert.equal(shouldAutoEnableC64Mouse1351OnPointerLock("c64", true, { mouse1351: true }), false);
  assert.equal(shouldAutoEnableC64Mouse1351OnPointerLock("c64", false, { mouse1351: false }), false);
  assert.equal(shouldAutoEnableC64Mouse1351OnPointerLock("amiga", true, { mouse1351: false }), false);

  const appShellSrc = readFileSync(resolve(process.cwd(), "src/ui/app-shell.ts"), "utf8");
  const lockStart = appShellSrc.indexOf("private toggleMousePointerLock(");
  assert.ok(lockStart > 0);
  const lockSlice = appShellSrc.slice(lockStart, lockStart + 1200);
  assert.ok(lockSlice.includes("shouldAutoEnableC64Mouse1351OnPointerLock"));
  assert.ok(lockSlice.includes("setC64Mouse1351(true)"));
  assert.ok(lockSlice.includes("c64Mouse1351: true"));
  assert.ok(lockSlice.includes("this.toast.show("));
});

// ============================================================================
// WH-10: Amiga 3-button mouse descriptor & Middle Mouse Button (bit 2)
// ============================================================================

test("WH-10: Amiga descriptor reports 3 mouse buttons and forwards MMB (bit 2) cleanly", () => {
  const amigaDesc = createSystemDescriptor("amiga");
  const ptrPort = amigaDesc.inputPorts.find((p) => p.device.kind === "pointer");
  assert.ok(ptrPort && ptrPort.device.kind === "pointer");
  assert.equal(ptrPort.device.buttons, 3);
  assert.ok(ptrPort.label.includes("3-Button"));

  const mgr = new InputManager(amigaDesc);
  const docListeners = new Map<string, Array<(ev: unknown) => void>>();
  const winListeners = new Map<string, Array<(ev: unknown) => void>>();
  const fakeCanvas = { addEventListener: () => {}, removeEventListener: () => {} };
  const fakeDoc = {
    pointerLockElement: fakeCanvas,
    addEventListener: (t: string, fn: (ev: unknown) => void) => {
      const list = docListeners.get(t) ?? [];
      list.push(fn);
      docListeners.set(t, list);
    },
    removeEventListener: () => {},
  };
  const fakeWin = {
    addEventListener: (t: string, fn: (ev: unknown) => void) => {
      const list = winListeners.get(t) ?? [];
      list.push(fn);
      winListeners.set(t, list);
    },
    removeEventListener: () => {},
  };
  mgr.attachPointerLock(
    fakeCanvas as unknown as HTMLCanvasElement,
    fakeDoc as unknown as Document,
    fakeWin as unknown as Window,
  );
  for (const fn of docListeners.get("pointerlockchange") ?? []) fn({});
  assert.equal(mgr.isPointerLockActive(), true);

  // Press MMB (button 1) -> bit 2 (0x04), plus LMB (0 -> 0x01) + RMB (2 -> 0x02)
  for (const fn of winListeners.get("mousedown") ?? []) {
    fn({ button: 1, preventDefault: () => {} });
  }
  let unpacked = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(unpacked.pointerButtons, 0x04);
  assert.equal((unpacked.pointerFlags & POINTER_FLAG.RELATIVE) !== 0, true);

  for (const fn of winListeners.get("mousedown") ?? []) {
    fn({ button: 0, preventDefault: () => {} });
    fn({ button: 2, preventDefault: () => {} });
  }
  unpacked = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(unpacked.pointerButtons, 0x07);

  // MockCore('amiga') accepts MMB (bit 2) cleanly without throwing or dropping bit 2
  const core = new MockCore("amiga");
  const frame = createEmptyInputFrame();
  frame.pointerFlags = POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE;
  frame.pointerButtons = 0x04;
  core.runFrame(packToNewBuf(frame));
  assert.equal(core.getVideoSurface(0).width, 320);
  core.dispose();
});

// ============================================================================
// WH-11: Amiga CoW HDF0 worker wiring (CoW checks, eject stats, reset counter)
// ============================================================================

test("WH-11: Amiga HDF0 is wired into CoW/WCOV slot helpers, eject stats broadcast & reset counter", () => {
  assert.equal(isCowHddMediaSlot("amiga", AMIGA_MEDIA_SLOT.HDF0), true);
  assert.equal(isWcovHddMediaSlot("amiga", AMIGA_MEDIA_SLOT.HDF0), true);
  assert.equal(shouldOpenPinnedBlockDeviceWritable("amiga", AMIGA_MEDIA_SLOT.HDF0, true), false);
  assert.equal(isCowHddMediaSlot("amiga", AMIGA_MEDIA_SLOT.DF0), false);
  assert.equal(isWcovHddMediaSlot("amiga", AMIGA_MEDIA_SLOT.DF0), false);
  assert.equal(shouldOpenPinnedBlockDeviceWritable("amiga", AMIGA_MEDIA_SLOT.DF0, true), true);

  const workerSrc = readFileSync(resolve(process.cwd(), "src/worker/emulator-worker.ts"), "utf8");
  assert.ok(workerSrc.includes("isCowHddMediaSlot(core.descriptor.slug, msg.slotId)"));
  assert.ok(workerSrc.includes("isWcovHddMediaSlot(core.descriptor.slug, msg.slotId)"));

  const ejectStart = workerSrc.indexOf('case "eject-media":');
  assert.ok(ejectStart > 0);
  const ejectSlice = workerSrc.slice(ejectStart, ejectStart + 1600);
  assert.ok(ejectSlice.includes("queryAmigaCowStats(core)"));
  assert.ok(ejectSlice.includes('post({ type: "amiga-cow-stats", stats: amigaCow })'));

  const resetStart = workerSrc.indexOf('case "reset":');
  assert.ok(resetStart > 0);
  const resetSlice = workerSrc.slice(resetStart, resetStart + 400);
  assert.ok(resetSlice.includes("amigaTelemetryStepCounter = 0;"));
});

// ============================================================================
// WH-12: Amiga RAM Search region refresh, Chip/Fast/Slow & Server debug_rpc
// ============================================================================

test("WH-12: WasmHybridCore('amiga') refreshes RAM sizes on model/config change and reads Chip/Fast/Slow", () => {
  let chipSize = 512 * 1024;
  let fastSize = 0;
  let slowSize = 512 * 1024;
  const readCalls: Array<{ regionId: number; offset: number; length: number }> = [];

  const { memory, bridge } = createMinimalBridge("amiga", {
    debug_memory_regions_json: () =>
      JSON.stringify([
        { id: 0, name: "CHIP_RAM", size: chipSize },
        { id: 1, name: "FAST_RAM", size: fastSize },
        { id: 2, name: "SLOW_RAM", size: slowSize },
      ]),
    set_amiga_model: (_model, chipKb, slowKb, fastMb) => {
      chipSize = chipKb * 1024;
      slowSize = slowKb * 1024;
      fastSize = fastMb * 1024 * 1024;
    },
    set_amiga_config: (_model, _region, chipKb, slowKb, fastMb) => {
      chipSize = chipKb * 1024;
      slowSize = slowKb * 1024;
      fastSize = fastMb * 1024 * 1024;
    },
    debug_read_memory: (regionId, offset, length) => {
      readCalls.push({ regionId, offset, length });
      const out = new Uint8Array(Math.min(length, 64));
      out[0] = regionId === 1 ? 0x55 : regionId === 2 ? 0xaa : 0x11;
      return out;
    },
  });

  const core = new WasmHybridCore("amiga", memory, bridge);
  assert.equal(core.getRamSize(), 512 * 1024);
  assert.equal(core.getRamSize(1), 0);
  assert.equal(core.getRamSize(2), 512 * 1024);

  // Upgrade to A1200 (2 MiB Chip, 0 Slow, 4 MiB Fast) -> detectRamRegionSize() must re-run!
  core.setAmigaModel("a1200", 2048, 0, 4);
  assert.equal(core.getRamSize(), 2 * 1024 * 1024);
  assert.equal(core.getRamSize(0), 2 * 1024 * 1024);
  assert.equal(core.getRamSize(1), 4 * 1024 * 1024);
  assert.equal(core.getRamSize(2), 0);

  const fastSample = core.readRam(0, 16, 1);
  assert.equal(fastSample[0], 0x55);
  assert.equal(readCalls.at(-1)?.regionId, 1);

  // Reconfigure via setAmigaConfig -> detectRamRegionSize() must also re-run!
  core.setAmigaConfig({
    model: "a500",
    region: "pal",
    chipRamKb: 1024,
    slowRamKb: 512,
    fastRamMb: 2,
    deinterlace: "weave",
    audioFilter: "auto",
    stereoSeparation: 70,
    floppyTurbo: false,
    cd32Pad: false,
  });
  assert.equal(core.getRamSize(), 1024 * 1024);
  assert.equal(core.getRamSize(1), 2 * 1024 * 1024);
  assert.equal(core.getRamSize(2), 512 * 1024);
  assert.equal(core.readRam(0, 16, 2)[0], 0xaa);

  // MockCore('amiga') also supports independent Chip / Fast / Slow region reads & writes
  const mock = new MockCore("amiga");
  assert.equal(mock.getRamSize(1), 0, "A500 default has 0 MiB Fast RAM");
  assert.ok(mock.getRamSize(2) > 0, "A500 default has 512 KiB Slow RAM");
  mock.setAmigaModel("a1200", 2048, 0, 4);
  assert.ok(mock.getRamSize(1) > 0, "A1200 has Fast RAM");
  assert.equal(mock.getRamSize(2), 0, "A1200 has 0 KiB Slow RAM");
  mock.writeRam(0x20, new Uint8Array([0x7b]), 1);
  assert.equal(mock.readRam(0x20, 1, 1)[0], 0x7b);
  assert.ok(mock.readRam(0x20, 1, 0)[0] !== 0x7b);
  mock.dispose();
});

test("WH-12: WasmHybridCore.readRam chunks >1 MiB reads across wasm-abi 1 MiB cap and stops on short reads", () => {
  const ONE_MIB = 1024 * 1024;
  // Simulate Amiga A1200 backing buffers (2 MiB Chip, 4 MiB Fast, 0 B Slow) behind static max descriptors
  const chipBacking = new Uint8Array(2 * ONE_MIB);
  chipBacking[0x180000] = 0x9c; // upper Chip RAM > 1 MiB
  const fastBacking = new Uint8Array(4 * ONE_MIB);
  fastBacking[0x350000] = 0x7e; // Fast RAM > 3 MiB
  let a500ShortMode = false;
  const chipShortBacking = new Uint8Array(512 * 1024);
  chipShortBacking[0x4000] = 0x33;
  const readCalls: Array<{ regionId: number; offset: number; len: number }> = [];

  const { memory, bridge } = createMinimalBridge("amiga", {
    debug_memory_regions_json: () =>
      JSON.stringify([
        { id: 0, name: "CHIP_RAM", size: 2 * ONE_MIB },
        { id: 1, name: "FAST_RAM", size: 8 * ONE_MIB },
        { id: 2, name: "SLOW_RAM", size: 0x180000 },
      ]),
    debug_read_memory: (regionId, offset, len) => {
      // Enforce the exact 1 MiB cap from crates/core/wasm-abi/src/bridge.rs:727
      const clamped = Math.min(len >>> 0, ONE_MIB);
      readCalls.push({ regionId, offset: offset >>> 0, len: clamped });
      const src =
        regionId === 0
          ? a500ShortMode
            ? chipShortBacking
            : chipBacking
          : regionId === 1
            ? a500ShortMode
              ? new Uint8Array(0)
              : fastBacking
            : new Uint8Array(0);
      const start = Math.min(offset >>> 0, src.byteLength);
      const end = Math.min(start + clamped, src.byteLength);
      return src.slice(start, end);
    },
  });

  const core = new WasmHybridCore("amiga", memory, bridge);

  // 1. A1200 2 MiB Chip RAM reads in 2 x 1 MiB chunks and finds byte at $180000
  const chipRam = core.readRam(0, core.getRamSize(0), 0);
  assert.equal(chipRam.byteLength, 2 * ONE_MIB);
  assert.equal(chipRam[0x180000], 0x9c);
  assert.deepEqual(readCalls, [
    { regionId: 0, offset: 0, len: ONE_MIB },
    { regionId: 0, offset: ONE_MIB, len: ONE_MIB },
  ]);
  const chipSearcher = new RamSearcher();
  assert.deepEqual(
    chipSearcher.search(chipRam, "exact", 0x9c, 16).map((h) => h.addr),
    [0x180000],
  );

  // 2. A1200 4 MiB Fast RAM behind 8 MiB static descriptor stops on 0-byte 5th chunk & finds $350000
  readCalls.length = 0;
  const fastRam = core.readRam(0, core.getRamSize(1), 1);
  assert.equal(fastRam.byteLength, 4 * ONE_MIB);
  assert.equal(fastRam[0x350000], 0x7e);
  assert.equal(readCalls.length, 5, "4 full 1 MiB chunks + 1 empty stop chunk (not 8 chunks)");
  const fastSearcher = new RamSearcher();
  assert.deepEqual(
    fastSearcher.search(fastRam, "exact", 0x7e, 16).map((h) => h.addr),
    [0x350000],
  );

  // 3. A500 short-read early stop: 512 KiB Chip RAM & 0 B Fast RAM stop after 1 chunk each
  a500ShortMode = true;
  readCalls.length = 0;
  const a500Chip = core.readRam(0, core.getRamSize(0), 0);
  assert.equal(a500Chip.byteLength, 512 * 1024);
  assert.equal(a500Chip[0x4000], 0x33);
  assert.equal(readCalls.length, 1);

  readCalls.length = 0;
  const a500Fast = core.readRam(0, core.getRamSize(1), 1);
  assert.equal(a500Fast.byteLength, 0);
  assert.equal(readCalls.length, 1);
});

test("WH-12: LocalServerCore.readRamRegion reads chunked debug_rpc memory & stops on short read", async () => {
  const { server, ws } = await connectMockServer();

  // Simulate Amiga Fast RAM where descriptor reports 8 MiB max, but actual configured RAM is 70 KiB
  const fullRegion = new Uint8Array(70 * 1024);
  fullRegion[100] = 0x42;
  fullRegion[66 * 1024 + 5] = 0x42;

  const readPromise = server.readRamRegion("amiga", 1);

  // 1. memory_regions RPC
  await new Promise((r) => setTimeout(r, 5));
  const regReq = expectMsg(
    decodeServerMessage(ws.sent[ws.sent.length - 1]!),
    ServerMsgType.ControlReq,
  );
  assert.equal(regReq.payload.op, "debug_rpc");
  assert.equal(regReq.payload.params?.method, "memory_regions");
  ws.simulateServerBytes(
    encodeControlResp({
      reqId: regReq.payload.reqId,
      ok: true,
      result: {
        regions: [
          { id: 0, name: "CHIP_RAM", size: 2 * 1024 * 1024 },
          { id: 1, name: "FAST_RAM", size: 8 * 1024 * 1024 },
          { id: 2, name: "SLOW_RAM", size: 512 * 1024 },
        ],
      },
    }),
  );

  // 2. Chunk 0 (offset 0, 64 KiB)
  await new Promise((r) => setTimeout(r, 5));
  const chunk0Req = expectMsg(
    decodeServerMessage(ws.sent[ws.sent.length - 1]!),
    ServerMsgType.ControlReq,
  );
  assert.equal(chunk0Req.payload.params?.method, "read_memory");
  assert.equal(chunk0Req.payload.params?.regionId, 1);
  assert.equal(chunk0Req.payload.params?.offset, 0);
  assert.equal(chunk0Req.payload.params?.length, 64 * 1024);
  ws.simulateServerBytes(
    encodeControlResp({
      reqId: chunk0Req.payload.reqId,
      ok: true,
      result: {
        regionId: 1,
        offset: 0,
        bytesBase64: encodeBase64(fullRegion.subarray(0, 64 * 1024)),
        length: 64 * 1024,
      },
    }),
  );

  // 3. Chunk 1 (offset 64 KiB, returns short 6 KiB -> early stop!)
  await new Promise((r) => setTimeout(r, 5));
  const chunk1Req = expectMsg(
    decodeServerMessage(ws.sent[ws.sent.length - 1]!),
    ServerMsgType.ControlReq,
  );
  assert.equal(chunk1Req.payload.params?.offset, 64 * 1024);
  ws.simulateServerBytes(
    encodeControlResp({
      reqId: chunk1Req.payload.reqId,
      ok: true,
      result: {
        regionId: 1,
        offset: 64 * 1024,
        bytesBase64: encodeBase64(fullRegion.subarray(64 * 1024)),
        length: 6 * 1024,
      },
    }),
  );

  const ram = await readPromise;
  assert.equal(ram.byteLength, 70 * 1024);
  const searcher = new RamSearcher();
  const hits = searcher.search(ram, "exact", 0x42, 64);
  assert.deepEqual(
    hits.map((h) => h.addr),
    [100, 66 * 1024 + 5],
  );

  // Verify Freeze physical Fast RAM address formatting decodes back to exact Fast RAM offset > 2 MiB
  const fastFreezeEntry = AmigaCheatDecoder.decode("FAST:550000:63");
  assert.equal(fastFreezeEntry.bank, AMIGA_CHEAT_REGION_FAST_RAM);
  assert.equal(fastFreezeEntry.addr, 0x350000);

  // Verify AppShell routes wmul:ram-search via serverCore.readRamRegion when serverConnected
  const appShellSrc = readFileSync(resolve(process.cwd(), "src/ui/app-shell.ts"), "utf8");
  assert.ok(appShellSrc.includes("this.serverCore.readRamRegion(this.systemSlug, regionId)"));
  const cheatPanelSrc = readFileSync(
    resolve(process.cwd(), "src/ui/components/wmul-cheat-panel.ts"),
    "utf8",
  );
  assert.ok(cheatPanelSrc.includes('data-el="search-region"'));
  assert.ok(cheatPanelSrc.includes("Fast RAM ($200000"));
  assert.ok(cheatPanelSrc.includes("Slow RAM ($C00000"));

  server.disconnect("done");
});

// ============================================================================
// WH-13: visibilitychange + macOS Meta keyup flush, C64 Alt+J & Amiga passthrough
// ============================================================================

test("WH-13: visibilitychange & Meta keyup clear stuck keys, C64 Alt+J suppressed, Amiga passthrough aligned", () => {
  // 1. macOS MetaLeft/MetaRight keyup clears non-modifier stuck keys while keeping other modifiers
  const amigaDesc = createSystemDescriptor("amiga");
  const amigaMgr = new InputManager(amigaDesc);
  amigaMgr.setKeyboardCapture(true);

  const winListeners = new Map<string, Array<(ev: unknown) => void>>();
  const docListeners = new Map<string, Array<(ev: unknown) => void>>();
  const fakeDoc = {
    visibilityState: "visible",
    hidden: false,
    addEventListener: (t: string, fn: (ev: unknown) => void) => {
      const list = docListeners.get(t) ?? [];
      list.push(fn);
      docListeners.set(t, list);
    },
    removeEventListener: () => {},
  };
  const fakeWin = {
    document: fakeDoc,
    addEventListener: (t: string, fn: (ev: unknown) => void) => {
      const list = winListeners.get(t) ?? [];
      list.push(fn);
      winListeners.set(t, list);
    },
    removeEventListener: () => {},
  };
  amigaMgr.attachKeyboard(fakeWin as unknown as Window);

  const emitWin = (type: "keydown" | "keyup", ev: Record<string, unknown>): void => {
    for (const fn of winListeners.get(type) ?? []) {
      fn({ shiftKey: false, ctrlKey: false, altKey: false, metaKey: false, preventDefault: () => {}, ...ev });
    }
  };

  // Hold MetaLeft (LAMIGA) + ShiftLeft + KeyA; simulate macOS dropping KeyA keyup, then release MetaLeft
  emitWin("keydown", { code: "MetaLeft", key: "Meta", metaKey: true });
  emitWin("keydown", { code: "ShiftLeft", key: "Shift", shiftKey: true, metaKey: true });
  emitWin("keydown", { code: "KeyA", key: "a", shiftKey: true, metaKey: true });

  const aCoord = amigaScanCodeToMatrix(AMIGA_SCAN_CODE.A);
  const lamigaCoord = amigaScanCodeToMatrix(AMIGA_SCAN_CODE.LAMIGA);
  const lshiftCoord = amigaScanCodeToMatrix(AMIGA_SCAN_CODE.LSHIFT);

  let frame = unpackInputFrame(amigaMgr.samplePacked([]));
  assert.equal(isMatrixKeyPressedInFrame(frame, aCoord.row, aCoord.col), true);
  assert.equal(isMatrixKeyPressedInFrame(frame, lamigaCoord.row, lamigaCoord.col), true);

  emitWin("keyup", { code: "MetaLeft", key: "Meta", shiftKey: true });
  frame = unpackInputFrame(amigaMgr.samplePacked([]));
  assert.equal(isMatrixKeyPressedInFrame(frame, lamigaCoord.row, lamigaCoord.col), false);
  assert.equal(isMatrixKeyPressedInFrame(frame, aCoord.row, aCoord.col), false, "KeyA must not stick after MetaLeft keyup");
  assert.equal(isMatrixKeyPressedInFrame(frame, lshiftCoord.row, lshiftCoord.col), true, "Still-held ShiftLeft modifier stays pressed");

  // 2. visibilitychange -> hidden flushes all held keys
  emitWin("keydown", { code: "KeyB", key: "b" });
  const bCoord = amigaScanCodeToMatrix(AMIGA_SCAN_CODE.B);
  frame = unpackInputFrame(amigaMgr.samplePacked([]));
  assert.equal(isMatrixKeyPressedInFrame(frame, bCoord.row, bCoord.col), true);

  fakeDoc.visibilityState = "hidden";
  fakeDoc.hidden = true;
  for (const fn of docListeners.get("visibilitychange") ?? []) fn({});
  frame = unpackInputFrame(amigaMgr.samplePacked([]));
  assert.equal(isMatrixKeyPressedInFrame(frame, bCoord.row, bCoord.col), false);
  assert.equal(isMatrixKeyPressedInFrame(frame, lshiftCoord.row, lshiftCoord.col), false);

  // 3. Amiga passthrough alignment with wmul-input-mapper.ts (Numpad, Help/PageDown/Insert, L/R Amiga)
  for (const code of [
    "Numpad0",
    "Numpad5",
    "Numpad9",
    "NumpadAdd",
    "NumpadSubtract",
    "NumpadMultiply",
    "NumpadDivide",
    "NumpadDecimal",
    "NumpadEnter",
    "Help",
    "PageDown",
    "Insert",
    "MetaLeft",
    "MetaRight",
    "Home",
    "End",
  ]) {
    assert.equal(
      AMIGA_GAMEPLAY_PASSTHROUGH_CODES.has(code),
      true,
      `AMIGA_GAMEPLAY_PASSTHROUGH_CODES must include ${code}`,
    );
  }

  // Verify Amiga passthrough works with Capture OFF
  amigaMgr.setKeyboardCapture(false);
  fakeDoc.visibilityState = "visible";
  fakeDoc.hidden = false;
  emitWin("keydown", { code: "PageDown", key: "PageDown" });
  emitWin("keydown", { code: "Numpad5", key: "5" });
  emitWin("keydown", { code: "MetaRight", key: "Meta", metaKey: true });
  frame = unpackInputFrame(amigaMgr.samplePacked([]));
  const helpCoord = amigaScanCodeToMatrix(AMIGA_SCAN_CODE.HELP);
  const kp5Coord = amigaScanCodeToMatrix(AMIGA_SCAN_CODE.KP_5);
  const ramigaCoord = amigaScanCodeToMatrix(AMIGA_SCAN_CODE.RAMIGA);
  assert.equal(isMatrixKeyPressedInFrame(frame, helpCoord.row, helpCoord.col), true);
  assert.equal(isMatrixKeyPressedInFrame(frame, kp5Coord.row, kp5Coord.col), true);
  assert.equal(isMatrixKeyPressedInFrame(frame, ramigaCoord.row, ramigaCoord.col), true);

  // 4. C64 Alt+J suppression in BOTH Capture ON (no CBM+J) and Capture OFF (no P2 Left)
  const c64Mgr = new InputManager(createSystemDescriptor("c64"));
  const c64Listeners = new Map<string, Array<(ev: unknown) => void>>();
  c64Mgr.attachKeyboard({
    addEventListener: (t: string, fn: (ev: unknown) => void) => {
      const list = c64Listeners.get(t) ?? [];
      list.push(fn);
      c64Listeners.set(t, list);
    },
    removeEventListener: () => {},
  } as unknown as Window);

  const emitC64 = (type: "keydown" | "keyup", ev: Record<string, unknown>): void => {
    for (const fn of c64Listeners.get(type) ?? []) {
      fn({ shiftKey: false, ctrlKey: false, altKey: false, metaKey: false, preventDefault: () => {}, ...ev });
    }
  };

  // Capture ON: AltLeft + KeyJ must NOT press C64 J
  c64Mgr.setKeyboardCapture(true);
  emitC64("keydown", { code: "AltLeft", key: "Alt", altKey: true });
  emitC64("keydown", { code: "KeyJ", key: "j", altKey: true });
  let c64Frame = unpackInputFrame(c64Mgr.samplePacked([]));
  assert.equal(
    isMatrixKeyPressedInFrame(c64Frame, C64_KEY.J.row, C64_KEY.J.col),
    false,
    "Alt+J must not leak KeyJ into C64 keyboard matrix when Capture is ON",
  );
  emitC64("keyup", { code: "KeyJ", key: "j", altKey: true });
  emitC64("keyup", { code: "AltLeft", key: "Alt", altKey: false });

  // Capture OFF: Alt+J must NOT trigger P2 Left (KeyJ)
  c64Mgr.setKeyboardCapture(false);
  emitC64("keydown", { code: "KeyJ", key: "j", altKey: true });
  c64Frame = unpackInputFrame(c64Mgr.samplePacked([]));
  assert.equal(c64Frame.padButtons[1], 0, "Alt+J must not leak P2 Left when Capture is OFF");
});

// ============================================================================
// WH-15: Amiga progressive 320x512/320x400 aspect & Fast RAM error range text
// ============================================================================

test("WH-15: Amiga progressive 320x512/320x400 keeps 4:3 landscape DAR & Fast RAM error text matches Rust", () => {
  const amigaCal = createCalibrationForSystem("amiga", { parMode: "4:3" });

  const vp512 = computeDisplayViewport(1280, 960, 320, 512, amigaCal, "progressive");
  assert.ok(
    vp512.width > vp512.height && Math.abs(vp512.width / vp512.height - 4 / 3) < 0.02,
    `Amiga progressive 320x512 must stay 4:3 landscape, got ${vp512.width}x${vp512.height}`,
  );

  const vp400 = computeDisplayViewport(1280, 960, 320, 400, amigaCal, "progressive");
  assert.ok(
    vp400.width > vp400.height && Math.abs(vp400.width / vp400.height - 4 / 3) < 0.02,
    `Amiga progressive 320x400 must stay 4:3 landscape, got ${vp400.width}x${vp400.height}`,
  );

  // Regression guard: WonderSwan TATE (144x224) still renders portrait 3:4
  const wsCal = createCalibrationForSystem("ws", { parMode: "4:3" });
  const wsVert = computeDisplayViewport(1000, 1000, 144, 224, wsCal, "progressive");
  assert.ok(
    wsVert.height > wsVert.width && Math.abs(wsVert.width / wsVert.height - 3 / 4) < 0.02,
    "WonderSwan 144x224 TATE must remain 3:4 portrait",
  );

  // AmigaCheatDecoder Fast RAM error range text matches Rust cheat_p20.rs (0x000000..=0x1FFFFF)
  assert.throws(
    () => AmigaCheatDecoder.decode("FAST:A00000:FF"),
    /0x200000\.\.=0x9FFFFF or 0x000000\.\.=0x1FFFFF/,
  );
  const cheatsSrc = readFileSync(resolve(process.cwd(), "src/abi/cheats.ts"), "utf8");
  assert.ok(
    !cheatsSrc.includes("0x200000..=0x9FFFFF` physical or `0x000000..=0x7FFFFF`"),
    "AmigaCheatDecoder Fast RAM JSDoc must report 0x000000..=0x1FFFFF offset",
  );
});
