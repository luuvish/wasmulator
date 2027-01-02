// SPDX-License-Identifier: MIT
// Comprehensive Phase 20 Wave 1 Web Runtime unit test suite:
// - Commodore 64 (`c64`, SystemId = 25, `WasmulatorC64`)
// - Commodore Amiga 500 / 1200 (`amiga`, SystemId = 26, `WasmulatorAmiga`)
// Covers locked contracts across MockCore, WasmHybridCore, and LocalServerCore parity:
// package.json (zero runtime deps + build:wasm:{c64,amiga}), SystemIds & descriptors,
// display calibration (C64 borders/no-borders + Amiga progressive/LoRes/HiRes interlaced),
// media auto-detection & .hdf disambiguation (zero X68k regression!), EasyFlash CRT routing,
// OPFS persistence (D64/G64/EasyFlash/ADF/WCOV HDF0) & BroadcastChannel multi-tab locks,
// BYO firmware validation & HLE badges, C64 8x8+RESTORE & Amiga CIAA keyboards, 1351/Bus Mouse,
// C64 Alt+J Port-Swap, Amiga CD32 7-btn pad, neutral MIT SVG touch pads, 1:1 Rust cheat parity,
// locked WASM ABI bindings, rewind sync on config/importCowOverlay, AppShell.dispose() hardening,
// SaveState/Rewind/WMOV, and LocalServerCore parity.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  AMIGA_CHEAT_REGION_CHIP_RAM,
  AMIGA_CHEAT_REGION_FAST_RAM,
  AMIGA_CHEAT_REGION_SLOW_RAM,
  AmigaCheatDecoder,
  C64_CHEAT_REGION_RAM,
  C64CheatDecoder,
  getCheatFormatHint,
  getCheatPlaceholder,
  parseCheatCode,
} from "../src/abi/cheats.js";
import {
  BUTTON_BITS,
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  isMatrixKeyPressedInFrame,
  packInputFrame,
  POINTER_FLAG,
  unpackInputFrame,
  type InputFrame,
} from "../src/abi/input-frame.js";
import {
  amigaProfileDisplayName,
  c64ProfileDisplayName,
  createSystemDescriptor,
  MockCore,
} from "../src/abi/mock-core.js";
import {
  decodeWmlt,
  decodeWmov,
  encodeWmov,
  RewindBuffer,
} from "../src/abi/rewind-and-containers.js";
import {
  AMIGA_CHIP_RAM_OPTIONS_KB,
  AMIGA_DISPLAY_MAX_HEIGHT,
  AMIGA_DISPLAY_MAX_WIDTH,
  AMIGA_FAST_RAM_OPTIONS_MB,
  AMIGA_FIRMWARE_KEYS,
  AMIGA_FIRMWARE_SIZES,
  AMIGA_MEDIA_SLOT,
  AMIGA_NTSC_FPS,
  AMIGA_PAL_FPS,
  AMIGA_SLOW_RAM_OPTIONS_KB,
  C64_DISPLAY_ACTIVE_HEIGHT,
  C64_DISPLAY_ACTIVE_WIDTH,
  C64_DISPLAY_NTSC_BORDERS_HEIGHT,
  C64_DISPLAY_PAL_BORDERS_HEIGHT,
  C64_DISPLAY_PAL_BORDERS_WIDTH,
  C64_FIRMWARE_KEYS,
  C64_FIRMWARE_SIZES,
  C64_MEDIA_SLOT,
  C64_NTSC_FPS,
  C64_PAL_FPS,
  DEFAULT_AMIGA_A1200_CONFIG,
  DEFAULT_AMIGA_A500_CONFIG,
  DEFAULT_AMIGA_RUNTIME_CONFIG,
  DEFAULT_C64_RUNTIME_CONFIG,
  DEFAULT_CPS_RUNTIME_CONFIG,
  DEFAULT_DC_RUNTIME_CONFIG,
  DEFAULT_GB_RUNTIME_CONFIG,
  DEFAULT_MCD_RUNTIME_CONFIG,
  DEFAULT_MD_RUNTIME_CONFIG,
  DEFAULT_N64_RUNTIME_CONFIG,
  DEFAULT_NDS_RUNTIME_CONFIG,
  DEFAULT_PSP_RUNTIME_CONFIG,
  DEFAULT_PSX_RUNTIME_CONFIG,
  DEFAULT_SATURN_RUNTIME_CONFIG,
  DEFAULT_SNES_RUNTIME_CONFIG,
  detectAmigaMediaSlot,
  detectC64MediaSlot,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  detectSystemFromMedia,
  SYSTEM_SLUGS,
  SystemId,
  systemIdFromSlug,
  systemSlugFromId,
  type AmigaRuntimeConfig,
  type C64RuntimeConfig,
} from "../src/abi/types.js";
import {
  WasmHybridCore,
  type WasmBridgeMachineInstance,
} from "../src/abi/wasm-loader.js";
import {
  AMIGA_GAMEPLAY_PASSTHROUGH_CODES,
  AMIGA_KEYBOARD_COLS,
  AMIGA_KEYBOARD_ROWS,
  AMIGA_SCAN_CODE,
  amigaMatrixToScanCode,
  amigaScanCodeToMatrix,
  getAmigaLayoutDisplayName,
  getAmigaLayoutHint,
  isAmigaMatrixKeyCode,
  mapKeyboardCodeToAmigaMatrix,
  writePressedCodesToAmigaMatrix,
} from "../src/input/amiga-keyboard.js";
import {
  C64_GAMEPLAY_PASSTHROUGH_CODES,
  C64_KEY,
  C64_KEYBOARD_COLS,
  C64_KEYBOARD_ROWS,
  C64_RESTORE_MATRIX_COL,
  C64_RESTORE_MATRIX_ROW,
  C64_SYSTEM_FLAG_RESTORE_NMI,
  getC64LayoutDisplayName,
  getC64LayoutHint,
  isC64MatrixKeyCode,
  mapKeyboardCodeToC64Matrix,
  normalizeC64KeyboardMode,
  writePressedCodesToC64Matrix,
} from "../src/input/c64-keyboard.js";
import { InputManager } from "../src/input/input-manager.js";
import {
  deriveVirtualPadLayout,
  renderVirtualPadSvgMarkup,
} from "../src/input/virtual-pad-svg.js";
import {
  computeDisplayViewport,
  createCalibrationForSystem,
  describeAmigaDisplayMode,
  describeC64DisplayMode,
  describeFramePresentation,
  resolveAmigaNativeFps,
  resolveC64DisplayDimensions,
  resolveC64NativeFps,
  resolveLogicalDisplaySize,
} from "../src/renderer/calibration.js";
import {
  LocalServerCore,
  type ServerWebSocketLike,
} from "../src/server/local-server-core.js";
import {
  decodeServerMessage,
  encodeAuthOk,
  encodeControlResp,
  ServerMsgType,
  type ServerControlReqPayload,
} from "../src/server/protocol.js";
import {
  CowOverlayPersistenceStore,
  isValidWcovOverlay,
} from "../src/storage/cow-overlay.js";
import {
  OpfsLockManager,
  type OpfsLockChannelLike,
} from "../src/storage/opfs-lock.js";
import {
  amigaCowOverlayKey,
  getAmigaFirmwareSlotHint,
  getC64FirmwareSlotHint,
  inspectAmigaMediaHeader,
  inspectC64MediaHeader,
  OpfsStore,
  validateAmigaFirmwareBytes,
  validateC64FirmwareBytes,
} from "../src/storage/opfs-store.js";
import {
  AMIGA_HLE_KICKSTART_BADGE,
  C64_HLE_KERNAL_BADGE,
  formatAmigaFirmwareStatus,
  formatC64FirmwareStatus,
  getAmigaFirmwareSlots,
  getC64FirmwareSlots,
  getFirmwareSlotSizeHint,
} from "../src/ui/firmware-registry.js";
import {
  AMIGA_CONFIG_STORAGE_KEY,
  buildAmigaServerConfigPayload,
  buildC64ServerConfigPayload,
  C64_CONFIG_STORAGE_KEY,
  c64EasyFlashSaveFilename,
  formatAmigaCowStatsSummary,
  getKeyboardCaptureReleaseHint,
  hasPrimaryMountedMedia,
  isDedicatedSaveNamespaceMediaSlot,
  resolveAmigaRuntimeConfig,
  resolveC64RuntimeConfig,
  resolveGlobalShortcut,
  resolveSystemCalibrationConfig,
  sanitizeLocalServerConfigPatch,
  shouldFlushMediaSlotInBatteryPass,
  shouldHardResetOnMediaMount,
  shouldKeepActiveSystemForSharedOpticalMedia,
  shouldResetAfterOpfsFirmwareAutoMount,
} from "../src/ui/shell-policy.js";
import {
  AMIGA_TELEMETRY_POLL_STRIDE,
  dispatchAmigaControlMessage,
  flushAmigaCowOverlayToOpfs,
  hasAmigaTelemetryChanged,
  recommendedAmigaRewindStride,
  resetAmigaCowOverlayInOpfs,
  restoreAmigaCowOverlayFromOpfs,
  shouldPollAmigaFrameTelemetry,
} from "../src/worker/amiga-control.js";
import {
  C64_REWIND_STRIDE_DEFAULT,
  dispatchC64ControlMessage,
  recommendedC64RewindStride,
} from "../src/worker/c64-control.js";
import {
  resolveActiveMediaBackingAfterEject,
  shouldOpenPinnedBlockDeviceWritable,
} from "../src/worker/pc98-control.js";
import { EmulatorWorkerClient } from "../src/worker/worker-client.js";
import type { WorkerToMainMessage } from "../src/worker/protocol.js";

const WEB_ROOT = resolve(process.cwd());

function packToNewBuf(frame: InputFrame): Uint8Array {
  const out = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(frame, out);
  return out;
}

function createMockBroadcastChannelPair(): {
  chA: OpfsLockChannelLike;
  chB: OpfsLockChannelLike;
} {
  const listenersA = new Set<(ev: MessageEvent) => void>();
  const listenersB = new Set<(ev: MessageEvent) => void>();
  const chA: OpfsLockChannelLike = {
    postMessage(msg: unknown) {
      const ev = { data: msg } as MessageEvent;
      for (const fn of Array.from(listenersB)) fn(ev);
    },
    addEventListener(_type, fn) {
      listenersA.add(fn);
    },
    removeEventListener(_type, fn) {
      listenersA.delete(fn);
    },
    close() {
      listenersA.clear();
    },
  };
  const chB: OpfsLockChannelLike = {
    postMessage(msg: unknown) {
      const ev = { data: msg } as MessageEvent;
      for (const fn of Array.from(listenersA)) fn(ev);
    },
    addEventListener(_type, fn) {
      listenersB.add(fn);
    },
    removeEventListener(_type, fn) {
      listenersB.delete(fn);
    },
    close() {
      listenersB.clear();
    },
  };
  return { chA, chB };
}

class FakeServerSocket implements ServerWebSocketLike {
  binaryType = "arraybuffer";
  readyState = 0;
  onopen: (() => void) | null = null;
  onclose: ((ev: { code?: number; reason?: string }) => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;
  onmessage: ((ev: { data: unknown }) => void) | null = null;
  readonly sentControls: ServerControlReqPayload[] = [];

  open(): void {
    this.readyState = 1;
    this.onopen?.();
  }

  send(data: ArrayBuffer | Uint8Array): void {
    const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
    const decoded = decodeServerMessage(bytes);
    if (decoded.type === ServerMsgType.Hello) {
      this.onmessage?.({
        data: encodeAuthOk({
          protocolVersion: 1,
          sessionToken: "sess-p20",
          hostKind: "rust-cli",
          gpuBackend: "wgpu-metal",
          jitBackend: "cranelift",
          availableSystems: ["c64", "amiga"],
          rewindCapMb: 256,
          hasLocalLibrary: false,
        }),
      });
    } else if (decoded.type === ServerMsgType.ControlReq) {
      this.sentControls.push(decoded.payload);
      this.onmessage?.({
        data: encodeControlResp({ reqId: decoded.payload.reqId, ok: true }),
      });
    }
  }

  close(code?: number, reason?: string): void {
    this.readyState = 3;
    this.onclose?.({ code, reason });
  }
}

function createMinimalWasmBridge(
  slug: "c64" | "amiga",
  overrides: Partial<WasmBridgeMachineInstance> = {},
): {
  bridge: WasmBridgeMachineInstance;
  memory: WebAssembly.Memory;
  calls: Array<{ method: string; args: unknown[] }>;
  setRewindMemBytes: (bytes: number) => void;
} {
  const desc = createSystemDescriptor(slug);
  const display0 = desc.displays[0]!;
  const width = display0.maxWidth;
  const height = display0.maxHeight;
  const memory = new WebAssembly.Memory({ initial: 64 });
  const calls: Array<{ method: string; args: unknown[] }> = [];
  const rec = (method: string, ...args: unknown[]): void => {
    calls.push({ method, args });
  };
  let frame = 0n;
  let rewindMemBytes = 0;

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
    set_audio_sample_rate_hz: (hz: number) => rec("set_audio_sample_rate_hz", hz),
    frame_number: () => frame,
    persistent_dirty: () => false,
    run_frame: (drcFillRatio: number, presentVideo: boolean) => {
      rec("run_frame", drcFillRatio, presentVideo);
      frame += 1n;
      rewindMemBytes += 4096;
      return 800;
    },
    reset: (hard: boolean) => {
      rec("reset", hard);
      rewindMemBytes = 0;
    },
    mount_media: (slotId: number, bytes: Uint8Array, writable: boolean) => {
      rec("mount_media", slotId, bytes.byteLength, writable);
      rewindMemBytes = 0;
    },
    eject_media: (slotId: number) => {
      rec("eject_media", slotId);
      rewindMemBytes = 0;
    },
    mount_firmware: (slotKey: string, bytes: Uint8Array) => {
      rec("mount_firmware", slotKey, bytes.byteLength);
      rewindMemBytes = 0;
    },
    clear_firmware: (slotKey: string) => {
      rec("clear_firmware", slotKey);
      rewindMemBytes = 0;
    },
    flush_persistent_storage: () => rec("flush_persistent_storage"),
    save_state: (compress: boolean) => {
      rec("save_state", compress);
      return new Uint8Array([0x57, 0x4d, 0x4c, 0x54]);
    },
    load_state: (bytes: Uint8Array, verifyFingerprint: boolean) =>
      rec("load_state", bytes.byteLength, verifyFingerprint),
    add_cheat: () => 1,
    remove_cheat: () => true,
    set_cheat_enabled: () => true,
    clear_cheats: () => {},
    cheats_json: () => "[]",
    set_rewind_config: (enabled: boolean, maxMb: number, stride: number) =>
      rec("set_rewind_config", enabled, maxMb, stride),
    rewind_frames: (count: number) => {
      rec("rewind_frames", count);
      return BigInt(0);
    },
    rewind_memory_bytes: () => rewindMemBytes,
    start_movie_recording: () => {},
    stop_movie_recording: () => new Uint8Array(0),
    load_movie: () => BigInt(0),
    stop_movie_playback: () => {},
    debug_memory_regions_json: () => JSON.stringify([{ id: 0, name: "RAM", size: 65536 }]),
    debug_read_memory: (_r: number, _off: number, len: number) => new Uint8Array(len),
    debug_write_memory: (_r: number, _off: number, data: Uint8Array) => data.byteLength,
    export_media: (slotId: number) => {
      rec("export_media", slotId);
      return new Uint8Array([0x45, 0x46, 0x01, 0x02]);
    },
    import_cow_overlay: (slotId: number, bytes: Uint8Array) => {
      rewindMemBytes = 0;
      rec("import_cow_overlay", slotId, bytes.byteLength);
    },
    export_cow_overlay: (slotId: number) => {
      rec("export_cow_overlay", slotId);
      return new Uint8Array([0x57, 0x43, 0x4f, 0x56, 1, 0, 0, 0]);
    },
    mount_host_media: (slotId: number, handle: number, byteLen: number, writable: boolean) =>
      rec("mount_host_media", slotId, handle, byteLen, writable),
    ...overrides,
  };
  return {
    bridge,
    memory,
    calls,
    setRewindMemBytes: (bytes: number) => {
      rewindMemBytes = bytes;
    },
  };
}

// ============================================================================
// 1. Package, SystemIds, Slugs, Descriptors & WASM Manifests
// ============================================================================

test("Phase 20: package.json zero runtime deps, build:wasm:{c64,amiga}, public/wasm/README & SystemIds 25/26", () => {
  const pkg = JSON.parse(readFileSync(resolve(WEB_ROOT, "package.json"), "utf8")) as {
    dependencies?: Record<string, string>;
    scripts?: Record<string, string>;
  };
  assert.deepEqual(
    pkg.dependencies ?? {},
    {},
    "apps/web must keep zero external runtime dependencies",
  );
  for (const slug of ["c64", "amiga"] as const) {
    const script = pkg.scripts?.[`build:wasm:${slug}`];
    assert.ok(script, `Missing build:wasm:${slug} script`);
    assert.ok(script.includes(`wasmulator-${slug}.wasm`));
    assert.ok(script.includes("wasm32-unknown-unknown"));
    assert.ok(script.includes("simd128"));
  }

  const wasmReadme = readFileSync(resolve(WEB_ROOT, "public/wasm/README.md"), "utf8");
  assert.ok(wasmReadme.includes("wasmulator-c64.wasm"), "README documents wasmulator-c64.wasm");
  assert.ok(wasmReadme.includes("wasmulator-amiga.wasm"), "README documents wasmulator-amiga.wasm");

  assert.equal(SystemId.C64, 25);
  assert.equal(SystemId.Amiga, 26);
  assert.ok(SYSTEM_SLUGS.includes("c64"));
  assert.ok(SYSTEM_SLUGS.includes("amiga"));
  assert.equal(systemIdFromSlug("c64"), SystemId.C64);
  assert.equal(systemIdFromSlug("amiga"), SystemId.Amiga);
  assert.equal(systemSlugFromId(25), "c64");
  assert.equal(systemSlugFromId(26), "amiga");

  const c64 = createSystemDescriptor("c64");
  assert.equal(c64.id, SystemId.C64);
  assert.equal(c64.slug, "c64");
  assert.equal(c64.displays[0]!.maxWidth, C64_DISPLAY_PAL_BORDERS_WIDTH);
  assert.equal(c64.displays[0]!.maxHeight, C64_DISPLAY_PAL_BORDERS_HEIGHT);
  assert.equal(c64.mediaSlots.length, 5);
  assert.deepEqual(
    c64.mediaSlots.map((s) => s.slotId),
    [
      C64_MEDIA_SLOT.CARTRIDGE,
      C64_MEDIA_SLOT.DISK8,
      C64_MEDIA_SLOT.TAPE,
      C64_MEDIA_SLOT.PRG,
      C64_MEDIA_SLOT.EASYFLASH,
    ],
  );
  assert.equal(c64.mediaSlots[C64_MEDIA_SLOT.DISK8]!.writable, true);
  assert.equal(c64.mediaSlots[C64_MEDIA_SLOT.DISK8]!.hotSwappable, true);
  assert.equal(c64.mediaSlots[C64_MEDIA_SLOT.EASYFLASH]!.writable, true);
  assert.deepEqual(
    c64.firmwareSlots.map((f) => f.key),
    [...C64_FIRMWARE_KEYS],
  );
  assert.ok(c64.firmwareSlots.every((f) => !f.required));
  assert.ok(c64.inputPorts.some((p) => p.device.kind === "keyboard-matrix"));
  assert.ok(c64.inputPorts.some((p) => p.device.kind === "pointer" && p.device.relative));

  const amiga = createSystemDescriptor("amiga");
  assert.equal(amiga.id, SystemId.Amiga);
  assert.equal(amiga.slug, "amiga");
  assert.equal(amiga.displays[0]!.maxWidth, AMIGA_DISPLAY_MAX_WIDTH);
  assert.equal(amiga.displays[0]!.maxHeight, AMIGA_DISPLAY_MAX_HEIGHT);
  assert.equal(amiga.mediaSlots.length, 5);
  assert.deepEqual(
    amiga.mediaSlots.map((s) => s.slotId),
    [
      AMIGA_MEDIA_SLOT.DF0,
      AMIGA_MEDIA_SLOT.DF1,
      AMIGA_MEDIA_SLOT.DF2,
      AMIGA_MEDIA_SLOT.DF3,
      AMIGA_MEDIA_SLOT.HDF0,
    ],
  );
  assert.ok(amiga.mediaSlots.every((s) => s.writable));
  assert.equal(amiga.mediaSlots[AMIGA_MEDIA_SLOT.DF0]!.hotSwappable, true);
  assert.equal(amiga.mediaSlots[AMIGA_MEDIA_SLOT.DF3]!.hotSwappable, true);
  assert.deepEqual(
    amiga.firmwareSlots.map((f) => f.key),
    [...AMIGA_FIRMWARE_KEYS],
  );
  assert.equal(amiga.firmwareSlots[0]!.required, false);
  assert.ok(amiga.inputPorts.some((p) => p.device.kind === "keyboard-matrix"));
  assert.ok(amiga.inputPorts.some((p) => p.device.kind === "pointer" && p.device.relative));
});

// ============================================================================
// 2. Locked WASM Bridge ABI Contracts (WasmulatorC64 & WasmulatorAmiga)
// ============================================================================

test("Phase 20: WasmHybridCore('c64') forwards locked WasmulatorC64 ABI methods, firmware & rewind sync", () => {
  let dirtyMask = 0;
  const { bridge, memory, calls, setRewindMemBytes } = createMinimalWasmBridge("c64", {
    set_c64_config: (
      region,
      sidModel,
      digiBoost,
      showBorders,
      joySwap,
      mouse1351,
      trueDrive1541,
    ) => {
      setRewindMemBytes(0);
      calls.push({
        method: "set_c64_config",
        args: [region, sidModel, digiBoost, showBorders, joySwap, mouse1351, trueDrive1541],
      });
    },
    set_c64_region: (region) => {
      setRewindMemBytes(0);
      calls.push({ method: "set_c64_region", args: [region] });
    },
    set_c64_sid: (sidModel, digiBoost) => {
      calls.push({ method: "set_c64_sid", args: [sidModel, digiBoost] });
    },
    set_c64_video_options: (showBorders) => {
      calls.push({ method: "set_c64_video_options", args: [showBorders] });
    },
    set_c64_joy_swap: (joySwap) => {
      calls.push({ method: "set_c64_joy_swap", args: [joySwap] });
    },
    set_c64_mouse_1351: (enabled) => {
      calls.push({ method: "set_c64_mouse_1351", args: [enabled] });
    },
    set_c64_true_drive_1541: (enabled) => {
      calls.push({ method: "set_c64_true_drive_1541", args: [enabled] });
    },
    c64_media_slot_dirty: (slotId) => (dirtyMask & (1 << slotId)) !== 0,
  });

  const core = new WasmHybridCore("c64", memory, bridge);
  core.setRewindConfig(true, 64, 1);
  core.runFrame(packToNewBuf(createEmptyInputFrame()));
  assert.ok(core.getRewindStats().bufferedFrames > 0);

  core.setC64Config({
    region: "ntsc",
    sidModel: "8580",
    digiBoost: true,
    showBorders: false,
    joySwap: true,
    mouse1351: true,
    trueDrive1541: true,
  });
  assert.deepEqual(calls.at(-1), {
    method: "set_c64_config",
    args: ["ntsc", "8580", true, false, true, true, true],
  });
  assert.equal(core.getC64Config().region, "ntsc");
  assert.equal(core.getC64Config().sidModel, "8580");
  assert.equal(core.getC64Config().digiBoost, true);
  assert.equal(core.getC64Config().showBorders, false);
  assert.equal(core.getC64Config().joySwap, true);
  assert.equal(core.getC64Config().mouse1351, true);
  assert.equal(core.getC64Config().trueDrive1541, true);
  assert.equal(core.getRewindStats().bufferedFrames, 0);

  core.setC64Region("pal");
  assert.deepEqual(calls.at(-1), { method: "set_c64_region", args: ["pal"] });

  core.setC64Sid("6581", false);
  assert.deepEqual(calls.at(-1), { method: "set_c64_sid", args: ["6581", false] });

  core.setC64VideoOptions(true);
  assert.deepEqual(calls.at(-1), { method: "set_c64_video_options", args: [true] });

  core.setC64JoySwap(false);
  assert.deepEqual(calls.at(-1), { method: "set_c64_joy_swap", args: [false] });

  core.setC64Mouse1351(false);
  assert.deepEqual(calls.at(-1), { method: "set_c64_mouse_1351", args: [false] });

  core.setC64TrueDrive1541(false);
  assert.deepEqual(calls.at(-1), { method: "set_c64_true_drive_1541", args: [false] });

  // Dirty slot polling uses c64_media_slot_dirty
  core.mountMedia(C64_MEDIA_SLOT.DISK8, "game.d64", new Uint8Array(174_848), 174_848, true);
  core.mountMedia(C64_MEDIA_SLOT.EASYFLASH, "ef.crt", new Uint8Array(8192), 8192, true);
  dirtyMask = (1 << C64_MEDIA_SLOT.DISK8) | (1 << C64_MEDIA_SLOT.EASYFLASH);
  assert.deepEqual(core.consumeDirtyMediaSlots(), [
    C64_MEDIA_SLOT.DISK8,
    C64_MEDIA_SLOT.EASYFLASH,
  ]);

  // EasyFlash battery RAM hooks
  assert.deepEqual(core.getBatteryRam(), new Uint8Array([0x45, 0x46, 0x01, 0x02]));
  core.loadBatteryRam(new Uint8Array([0xaa, 0xbb]));
  assert.ok(
    calls.some((c) => c.method === "mount_media" && c.args[0] === C64_MEDIA_SLOT.EASYFLASH),
  );

  // BYO firmware validation
  assert.throws(() => core.mountFirmware("c64-kernal", new Uint8Array(512)));
  core.mountFirmware("c64-kernal", new Uint8Array(C64_FIRMWARE_SIZES.KERNAL));
  core.mountFirmware("c64-basic", new Uint8Array(C64_FIRMWARE_SIZES.BASIC));
  core.mountFirmware("c64-chargen", new Uint8Array(C64_FIRMWARE_SIZES.CHARGEN));
  core.mountFirmware("c64-1541", new Uint8Array(C64_FIRMWARE_SIZES.DRIVE_1541));
  assert.ok(calls.some((c) => c.method === "mount_firmware" && c.args[0] === "c64-1541"));
});

test("Phase 20: WasmHybridCore('amiga') forwards locked WasmulatorAmiga ABI methods, CoW stats JSON & importCowOverlay rewind sync", () => {
  let cowStatsJson = JSON.stringify({
    mounted: true,
    dirty_blocks: 7,
    total_overlay_bytes: 28672,
    base_size_bytes: 20_971_520,
  });
  let dirtyMask = 0;

  const { bridge, memory, calls, setRewindMemBytes } = createMinimalWasmBridge("amiga", {
    set_amiga_config: (
      model,
      region,
      chipRamKb,
      slowRamKb,
      fastRamMb,
      deinterlaceBob,
      audioFilter,
      stereoSeparation,
      floppyTurbo,
      cd32Pad,
    ) => {
      setRewindMemBytes(0);
      calls.push({
        method: "set_amiga_config",
        args: [
          model,
          region,
          chipRamKb,
          slowRamKb,
          fastRamMb,
          deinterlaceBob,
          audioFilter,
          stereoSeparation,
          floppyTurbo,
          cd32Pad,
        ],
      });
    },
    set_amiga_model: (model, chipRamKb, slowRamKb, fastRamMb) => {
      setRewindMemBytes(0);
      calls.push({ method: "set_amiga_model", args: [model, chipRamKb, slowRamKb, fastRamMb] });
    },
    set_amiga_region: (region) => {
      setRewindMemBytes(0);
      calls.push({ method: "set_amiga_region", args: [region] });
    },
    set_amiga_video_options: (deinterlaceBob) => {
      calls.push({ method: "set_amiga_video_options", args: [deinterlaceBob] });
    },
    set_amiga_audio_options: (audioFilter, stereoSeparation) => {
      calls.push({ method: "set_amiga_audio_options", args: [audioFilter, stereoSeparation] });
    },
    set_amiga_floppy_turbo: (enabled) => {
      calls.push({ method: "set_amiga_floppy_turbo", args: [enabled] });
    },
    set_amiga_cd32_pad: (enabled) => {
      calls.push({ method: "set_amiga_cd32_pad", args: [enabled] });
    },
    amiga_media_slot_dirty: (slotId) => (dirtyMask & (1 << slotId)) !== 0,
    amiga_cow_stats_json: () => cowStatsJson,
  });

  const core = new WasmHybridCore("amiga", memory, bridge);
  core.setRewindConfig(true, 64, 1);
  core.runFrame(packToNewBuf(createEmptyInputFrame()));
  assert.ok(core.getRewindStats().bufferedFrames > 0);

  core.setAmigaConfig({
    model: "a1200",
    region: "ntsc",
    chipRamKb: 2048,
    slowRamKb: 0,
    fastRamMb: 4,
    deinterlace: "bob",
    audioFilter: "off",
    stereoSeparation: 55,
    floppyTurbo: true,
    cd32Pad: true,
  });
  assert.ok(
    calls.some(
      (c) =>
        c.method === "set_amiga_config" &&
        c.args[0] === "a1200" &&
        c.args[1] === "ntsc" &&
        c.args[2] === 2048 &&
        c.args[3] === 0 &&
        c.args[4] === 4 &&
        c.args[5] === true &&
        c.args[6] === "off" &&
        c.args[7] === 55 &&
        c.args[8] === true &&
        c.args[9] === true,
    ),
    "setAmigaConfig must forward all 10 arguments to set_amiga_config",
  );
  assert.ok(
    calls.some((c) => c.method === "set_rewind_config" && c.args[2] === 5),
    "setAmigaConfig must update adaptive rewind stride for A1200 2M+4M -> 5",
  );
  assert.equal(core.getRewindStats().bufferedFrames, 0);

  core.setAmigaModel("a500", 1024, 512, 2);
  assert.ok(
    calls.some(
      (c) =>
        c.method === "set_amiga_model" &&
        c.args[0] === "a500" &&
        c.args[1] === 1024 &&
        c.args[2] === 512 &&
        c.args[3] === 2,
    ),
  );

  core.setAmigaRegion("pal");
  assert.deepEqual(calls.at(-1), { method: "set_amiga_region", args: ["pal"] });

  core.setAmigaVideoOptions("weave");
  assert.deepEqual(calls.at(-1), { method: "set_amiga_video_options", args: [false] });

  core.setAmigaAudioOptions("on", 85);
  assert.deepEqual(calls.at(-1), { method: "set_amiga_audio_options", args: ["on", 85] });

  core.setAmigaFloppyTurbo(false);
  assert.deepEqual(calls.at(-1), { method: "set_amiga_floppy_turbo", args: [false] });

  core.setAmigaCd32Pad(false);
  assert.deepEqual(calls.at(-1), { method: "set_amiga_cd32_pad", args: [false] });

  // CoW stats JSON (snake_case & camelCase compatibility)
  assert.deepEqual(core.getAmigaCowStats(), {
    mounted: true,
    dirtyBlocks: 7,
    totalOverlayBytes: 28672,
    baseSizeBytes: 20_971_520,
  });
  cowStatsJson = JSON.stringify({
    mounted: true,
    dirtyBlocks: 3,
    totalOverlayBytes: 12288,
    baseSizeBytes: 10_485_760,
  });
  assert.deepEqual(core.getAmigaCowStats(), {
    mounted: true,
    dirtyBlocks: 3,
    totalOverlayBytes: 12288,
    baseSizeBytes: 10_485_760,
  });

  // Phase 19 QA hardening: importCowOverlay MUST sync rewind buffered frames after native reset
  core.runFrame(packToNewBuf(createEmptyInputFrame()));
  assert.ok(core.getRewindStats().bufferedFrames > 0);
  const fakeWcov = new Uint8Array([0x57, 0x43, 0x4f, 0x56, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
  core.importCowOverlay(AMIGA_MEDIA_SLOT.HDF0, fakeWcov);
  assert.equal(
    core.getRewindStats().bufferedFrames,
    0,
    "importCowOverlay must sync cleared rewind frames",
  );

  const exported = core.exportCowOverlay(AMIGA_MEDIA_SLOT.HDF0);
  assert.ok(exported && exported.byteLength === 8);
  assert.equal(core.mountHostMedia(AMIGA_MEDIA_SLOT.HDF0, "dh0.hdf", 11, 20_971_520, true), true);

  core.mountMedia(AMIGA_MEDIA_SLOT.DF0, "wb.adf", new Uint8Array(4096), 4096, true);
  core.mountMedia(AMIGA_MEDIA_SLOT.DF2, "data.adf", new Uint8Array(4096), 4096, true);
  core.mountMedia(AMIGA_MEDIA_SLOT.HDF0, "dh0.hdf", new Uint8Array(4096), 4096, true);
  dirtyMask =
    (1 << AMIGA_MEDIA_SLOT.DF0) | (1 << AMIGA_MEDIA_SLOT.DF2) | (1 << AMIGA_MEDIA_SLOT.HDF0);
  assert.deepEqual(core.consumeDirtyMediaSlots().sort((a, b) => a - b), [
    AMIGA_MEDIA_SLOT.DF0,
    AMIGA_MEDIA_SLOT.DF2,
    AMIGA_MEDIA_SLOT.HDF0,
  ]);

  // BYO Kickstart validation (256 KiB / 512 KiB only)
  assert.throws(() => core.mountFirmware("amiga-kickstart", new Uint8Array(65536)));
  core.mountFirmware("amiga-kickstart", new Uint8Array(AMIGA_FIRMWARE_SIZES.KICKSTART_256K));
  core.mountFirmware("amiga-kickstart", new Uint8Array(AMIGA_FIRMWARE_SIZES.KICKSTART_512K));
  assert.ok(calls.some((c) => c.method === "mount_firmware" && c.args[0] === "amiga-kickstart"));
});

// ============================================================================
// 3. Worker Control Dispatchers (c64-control.ts & amiga-control.ts) + Rewind Sync
// ============================================================================

test("Phase 20: c64-control.ts & amiga-control.ts dispatch, defaults, strides, CoW helpers & WorkerClient rewind sync", async () => {
  // C64 controller
  assert.equal(recommendedC64RewindStride(), C64_REWIND_STRIDE_DEFAULT);
  const c64Core = new MockCore("c64");
  const c64CfgRes = dispatchC64ControlMessage(c64Core, {
    type: "set-c64-config",
    config: {
      region: "ntsc",
      sidModel: "8580",
      digiBoost: true,
      showBorders: false,
      joySwap: true,
      mouse1351: true,
      trueDrive1541: true,
    },
  });
  assert.equal(c64CfgRes.clearRewind, true);
  assert.equal(c64CfgRes.recommendedRewindStride, 1);
  assert.equal(c64CfgRes.response?.type, "c64-config-updated");
  if (c64CfgRes.response?.type === "c64-config-updated") {
    assert.equal(c64CfgRes.response.nativeFpsNum, C64_NTSC_FPS.num);
    assert.equal(c64CfgRes.response.nativeFpsDen, C64_NTSC_FPS.den);
    assert.equal(c64CfgRes.response.config.sidModel, "8580");
    assert.equal(c64CfgRes.response.displayName, c64ProfileDisplayName("ntsc", "8580"));
  }

  const c64RegRes = dispatchC64ControlMessage(c64Core, { type: "set-c64-region", region: "pal" });
  assert.equal(c64RegRes.clearRewind, true);
  assert.equal(c64RegRes.response?.type, "c64-region-updated");
  if (c64RegRes.response?.type === "c64-region-updated") {
    assert.equal(c64RegRes.response.nativeFpsNum, C64_PAL_FPS.num);
    assert.equal(c64RegRes.response.nativeFpsDen, C64_PAL_FPS.den);
  }

  assert.equal(
    dispatchC64ControlMessage(c64Core, { type: "set-c64-sid", sidModel: "6581", digiBoost: false })
      .response?.type,
    "c64-sid-updated",
  );
  assert.equal(
    dispatchC64ControlMessage(c64Core, { type: "set-c64-video-options", showBorders: true })
      .response?.type,
    "c64-video-options-updated",
  );
  assert.equal(
    dispatchC64ControlMessage(c64Core, { type: "set-c64-joy-swap", joySwap: false }).response?.type,
    "c64-joy-swap-updated",
  );
  assert.equal(
    dispatchC64ControlMessage(c64Core, { type: "set-c64-mouse-1351", enabled: false }).response
      ?.type,
    "c64-mouse-1351-updated",
  );
  assert.equal(
    dispatchC64ControlMessage(c64Core, { type: "set-c64-true-drive-1541", enabled: false }).response
      ?.type,
    "c64-true-drive-1541-updated",
  );

  // Amiga controller & RAM defaults
  assert.deepEqual(DEFAULT_AMIGA_RUNTIME_CONFIG, DEFAULT_AMIGA_A500_CONFIG);
  assert.equal(DEFAULT_AMIGA_A500_CONFIG.chipRamKb, 512);
  assert.equal(DEFAULT_AMIGA_A500_CONFIG.slowRamKb, 512);
  assert.equal(DEFAULT_AMIGA_A500_CONFIG.fastRamMb, 0);
  assert.equal(DEFAULT_AMIGA_A1200_CONFIG.chipRamKb, 2048);
  assert.equal(DEFAULT_AMIGA_A1200_CONFIG.slowRamKb, 0);
  assert.equal(DEFAULT_AMIGA_A1200_CONFIG.fastRamMb, 4);

  assert.equal(recommendedAmigaRewindStride("a500", 512, 512, 0), 1);
  assert.equal(recommendedAmigaRewindStride("a500", 1024, 512, 4), 3);
  assert.equal(recommendedAmigaRewindStride("a1200", 2048, 0, 4), 5);
  assert.equal(recommendedAmigaRewindStride("a1200", 2048, 0, 8), 6);

  const amigaCore = new MockCore("amiga");
  const amigaCfgRes = dispatchAmigaControlMessage(amigaCore, {
    type: "set-amiga-config",
    config: {
      model: "a1200",
      region: "ntsc",
      chipRamKb: 2048,
      slowRamKb: 0,
      fastRamMb: 4,
      deinterlace: "bob",
      audioFilter: "off",
      stereoSeparation: 40,
      floppyTurbo: true,
      cd32Pad: true,
    },
  });
  assert.equal(amigaCfgRes.clearRewind, true);
  assert.equal(amigaCfgRes.recommendedRewindStride, 5);
  assert.equal(amigaCfgRes.response?.type, "amiga-config-updated");
  if (amigaCfgRes.response?.type === "amiga-config-updated") {
    assert.equal(amigaCfgRes.response.nativeFpsNum, AMIGA_NTSC_FPS.num);
    assert.equal(amigaCfgRes.response.nativeFpsDen, AMIGA_NTSC_FPS.den);
    assert.equal(amigaCfgRes.response.displayName, amigaProfileDisplayName("a1200"));
  }

  const amigaModRes = dispatchAmigaControlMessage(amigaCore, {
    type: "set-amiga-model",
    model: "a500",
    chipRamKb: 512,
    slowRamKb: 512,
    fastRamMb: 0,
  });
  assert.equal(amigaModRes.clearRewind, true);
  assert.equal(amigaModRes.recommendedRewindStride, 1);

  assert.equal(
    dispatchAmigaControlMessage(amigaCore, { type: "set-amiga-region", region: "pal" }).response
      ?.type,
    "amiga-region-updated",
  );
  assert.equal(
    dispatchAmigaControlMessage(amigaCore, { type: "set-amiga-video-options", deinterlace: "weave" })
      .response?.type,
    "amiga-video-options-updated",
  );
  assert.equal(
    dispatchAmigaControlMessage(amigaCore, {
      type: "set-amiga-audio-options",
      audioFilter: "auto",
      stereoSeparation: 70,
    }).response?.type,
    "amiga-audio-options-updated",
  );
  assert.equal(
    dispatchAmigaControlMessage(amigaCore, { type: "set-amiga-floppy-turbo", enabled: false })
      .response?.type,
    "amiga-floppy-turbo-updated",
  );
  assert.equal(
    dispatchAmigaControlMessage(amigaCore, { type: "set-amiga-cd32-pad", enabled: false }).response
      ?.type,
    "amiga-cd32-pad-updated",
  );

  // Amiga CoW telemetry cadence & change detector
  assert.equal(
    shouldPollAmigaFrameTelemetry(AMIGA_TELEMETRY_POLL_STRIDE, false, true).pollCow,
    true,
  );
  assert.equal(shouldPollAmigaFrameTelemetry(1, false, true).pollCow, false);
  assert.equal(shouldPollAmigaFrameTelemetry(1, true, false).pollCow, true);
  assert.equal(
    hasAmigaTelemetryChanged(
      { mounted: true, dirtyBlocks: 1, totalOverlayBytes: 4096, baseSizeBytes: 1024 * 1024 },
      { mounted: true, dirtyBlocks: 2, totalOverlayBytes: 8192, baseSizeBytes: 1024 * 1024 },
    ),
    true,
  );

  // Amiga CoW OPFS restore/flush/reset helpers with read-only guard
  const opfs = new OpfsStore();
  await opfs.init();
  const baseHdf = new Uint8Array(64 * 1024);
  baseHdf.set(new TextEncoder().encode("RDSK"), 0);
  amigaCore.mountMedia(AMIGA_MEDIA_SLOT.HDF0, "dh0.hdf", baseHdf, baseHdf.byteLength, true);
  assert.equal(amigaCore.writeMediaSectorByte(AMIGA_MEDIA_SLOT.HDF0, 512, 0x42), true);
  amigaCore.runFrame(new Uint8Array(INPUT_FRAME_BYTES));

  const blockedFlush = await flushAmigaCowOverlayToOpfs(amigaCore, opfs, "dh0.hdf", true);
  assert.equal(blockedFlush.readOnlyBlocked, true);
  assert.equal(blockedFlush.flushed, false);

  const okFlush = await flushAmigaCowOverlayToOpfs(amigaCore, opfs, "dh0.hdf", false);
  assert.equal(okFlush.flushed, true);
  assert.ok(okFlush.bytesWritten > 0);
  assert.equal(okFlush.key, amigaCowOverlayKey("dh0.hdf"));

  const freshAmiga = new MockCore("amiga");
  freshAmiga.mountMedia(AMIGA_MEDIA_SLOT.HDF0, "dh0.hdf", baseHdf, baseHdf.byteLength, true);
  const restored = await restoreAmigaCowOverlayFromOpfs(freshAmiga, opfs, "dh0.hdf");
  assert.equal(restored.restored, true);
  assert.ok(restored.overlayBytes > 0);

  const blockedReset = await resetAmigaCowOverlayInOpfs(freshAmiga, opfs, "dh0.hdf", true);
  assert.equal(blockedReset.readOnlyBlocked, true);
  const okReset = await resetAmigaCowOverlayInOpfs(freshAmiga, opfs, "dh0.hdf", false);
  assert.equal(okReset.reset, true);
  assert.equal(okReset.stats?.dirtyBlocks, 0);

  // WorkerClient forwards rewindStats on all Phase 20 config & CoW events
  const fakeWorker = {
    onmessage: null as ((ev: MessageEvent<WorkerToMainMessage>) => void) | null,
    onerror: null as ((ev: ErrorEvent) => void) | null,
    postMessage: () => {},
    terminate: () => {},
  };
  const syncedRewindEvents: number[] = [];
  const client = new EmulatorWorkerClient(
    {
      onReady: () => {},
      onFrame: () => {},
      onShaderResult: () => {},
      onOpfsLockError: () => {},
      onNotice: () => {},
      onRewindStatsUpdated: (stats) => syncedRewindEvents.push(stats.bufferedFrames),
      onC64ConfigUpdated: () => {},
      onC64RegionUpdated: () => {},
      onAmigaConfigUpdated: () => {},
      onAmigaRegionUpdated: () => {},
      onAmigaCowStats: () => {},
    },
    fakeWorker as unknown as Worker,
  );
  const emit = (data: WorkerToMainMessage): void => {
    fakeWorker.onmessage?.({ data } as MessageEvent<WorkerToMainMessage>);
  };
  const zeroStats = {
    enabled: true,
    bufferedFrames: 0,
    usedBytes: 0,
    maxBytes: 64 * 1024 * 1024,
    stride: 1,
  };
  emit({
    type: "c64-config-updated",
    config: { ...DEFAULT_C64_RUNTIME_CONFIG },
    displayName: "Commodore 64 (PAL · 6581)",
    nativeFpsNum: C64_PAL_FPS.num,
    nativeFpsDen: C64_PAL_FPS.den,
    recommendedRewindStride: 1,
    rewindStats: zeroStats,
  });
  emit({
    type: "c64-region-updated",
    region: "ntsc",
    nativeFpsNum: C64_NTSC_FPS.num,
    nativeFpsDen: C64_NTSC_FPS.den,
    rewindStats: zeroStats,
  });
  emit({
    type: "amiga-config-updated",
    config: { ...DEFAULT_AMIGA_RUNTIME_CONFIG },
    displayName: "Amiga 500 (PAL)",
    nativeFpsNum: AMIGA_PAL_FPS.num,
    nativeFpsDen: AMIGA_PAL_FPS.den,
    recommendedRewindStride: 1,
    rewindStats: zeroStats,
  });
  emit({
    type: "amiga-region-updated",
    region: "ntsc",
    nativeFpsNum: AMIGA_NTSC_FPS.num,
    nativeFpsDen: AMIGA_NTSC_FPS.den,
    rewindStats: zeroStats,
  });
  emit({
    type: "amiga-cow-stats",
    stats: { mounted: true, dirtyBlocks: 0, totalOverlayBytes: 0, baseSizeBytes: 65536 },
    rewindStats: zeroStats,
  });
  assert.deepEqual(
    syncedRewindEvents,
    [0, 0, 0, 0, 0],
    "All 5 Phase 20 config/CoW events must sync rewindStats into HUD & Movie panel",
  );
  client.dispose();
  c64Core.dispose();
  amigaCore.dispose();
  freshAmiga.dispose();
});

// ============================================================================
// 4. Media Auto-Detection, .hdf Disambiguation & Slot Routing
// ============================================================================

test("Phase 20: Media auto-detect (.prg/.crt/.d64/.g64/.t64/.tap -> c64, .adf/.hdf -> amiga w/ X68k non-regression)", () => {
  // C64 extensions
  for (const name of ["demo.prg", "cart.crt", "disk.d64", "nib.g64", "tape.t64", "raw.tap"]) {
    assert.equal(detectSystemFromFilename(name), "c64", `${name} -> c64`);
    assert.equal(detectSystemFromMedia(name), "c64", `${name} media -> c64`);
  }

  // Amiga .adf extension
  assert.equal(detectSystemFromFilename("workbench.adf"), "amiga");
  assert.equal(detectSystemFromMedia("workbench.adf"), "amiga");

  // X68000 .hdf non-regression: headerless .hdf and X68SCSI1 .hdf MUST stay "x68k"!
  assert.equal(detectSystemFromFilename("sasi.hdf"), "x68k");
  assert.equal(detectSystemFromMedia("sasi.hdf"), "x68k");
  const x68kHdf = new Uint8Array(4096);
  x68kHdf.set(new TextEncoder().encode("X68SCSI1"), 0);
  assert.equal(detectSystemFromMedia("scsi0.hdf", x68kHdf), "x68k");

  // Amiga .hdf disambiguation by header (RDSK at block 0 or block 3, DOS\0..7, SFS\0)
  const rdskBlock0 = new Uint8Array(4096);
  rdskBlock0.set(new TextEncoder().encode("RDSK"), 0);
  assert.equal(detectSystemFromMedia("dh0.hdf", rdskBlock0), "amiga");

  const rdskBlock3 = new Uint8Array(4096);
  rdskBlock3.set(new TextEncoder().encode("RDSK"), 3 * 512);
  assert.equal(detectSystemFromMedia("rdb.hdf", rdskBlock3), "amiga");

  const dos0Hdf = new Uint8Array(1024);
  dos0Hdf.set([0x44, 0x4f, 0x53, 0x00], 0); // "DOS\0"
  assert.equal(detectSystemFromMedia("wb.hdf", dos0Hdf), "amiga");

  const dos3Hdf = new Uint8Array(1024);
  dos3Hdf.set([0x44, 0x4f, 0x53, 0x03], 0); // "DOS\3" FFS International
  assert.equal(detectSystemFromMedia("wb_ffs.hdf", dos3Hdf), "amiga");

  const sfsHdf = new Uint8Array(1024);
  sfsHdf.set([0x53, 0x46, 0x53, 0x00], 0); // "SFS\0"
  assert.equal(detectSystemFromMedia("sfs.hdf", sfsHdf), "amiga");

  // Active Amiga session keeps headerless .hdf on Amiga, but switches to X68k if X68SCSI1 magic is present
  assert.equal(
    shouldKeepActiveSystemForSharedOpticalMedia("amiga", "x68k", "blank.hdf"),
    true,
  );
  assert.equal(
    shouldKeepActiveSystemForSharedOpticalMedia("amiga", "x68k", "scsi0.hdf", x68kHdf),
    false,
  );

  // C64 EasyFlash CRT (hwType = 32 at offset 0x16..0x17) auto-routes to slot 4 (EASYFLASH)
  const normalCrt = new Uint8Array(64);
  normalCrt.set(new TextEncoder().encode("C64 CARTRIDGE   "), 0);
  normalCrt[0x16] = 0x00;
  normalCrt[0x17] = 0x00;
  assert.equal(detectC64MediaSlot("game.crt", normalCrt), C64_MEDIA_SLOT.CARTRIDGE);
  assert.equal(
    detectMediaSlotForFilename("c64", "game.crt", new Set(), normalCrt.byteLength, normalCrt),
    C64_MEDIA_SLOT.CARTRIDGE,
  );

  const easyFlashCrt = new Uint8Array(64);
  easyFlashCrt.set(new TextEncoder().encode("C64 CARTRIDGE   "), 0);
  easyFlashCrt[0x16] = 0x00;
  easyFlashCrt[0x17] = 0x20; // hwType 32 = EasyFlash
  assert.equal(detectC64MediaSlot("collection.crt", easyFlashCrt), C64_MEDIA_SLOT.EASYFLASH);
  assert.equal(
    detectMediaSlotForFilename(
      "c64",
      "collection.crt",
      new Set(),
      easyFlashCrt.byteLength,
      easyFlashCrt,
    ),
    C64_MEDIA_SLOT.EASYFLASH,
  );

  assert.equal(detectC64MediaSlot("disk.d64"), C64_MEDIA_SLOT.DISK8);
  assert.equal(detectC64MediaSlot("disk.g64"), C64_MEDIA_SLOT.DISK8);
  assert.equal(detectC64MediaSlot("tape.t64"), C64_MEDIA_SLOT.TAPE);
  assert.equal(detectC64MediaSlot("tape.tap"), C64_MEDIA_SLOT.TAPE);
  assert.equal(detectC64MediaSlot("demo.prg"), C64_MEDIA_SLOT.PRG);
  assert.equal(detectC64MediaSlot("save.ef"), C64_MEDIA_SLOT.EASYFLASH);

  // Header inspectors
  const crtInfo = inspectC64MediaHeader("collection.crt", easyFlashCrt);
  assert.equal(crtInfo.format, "easyflash");
  assert.equal(crtInfo.isEasyFlash, true);
  assert.equal(inspectC64MediaHeader("disk.d64", new Uint8Array(174_848)).format, "d64");
  assert.equal(inspectAmigaMediaHeader("dh0.hdf", rdskBlock0).format, "hdf-rdb");
  assert.equal(inspectAmigaMediaHeader("wb.hdf", dos0Hdf).format, "hdf-ofs-ffs");
  assert.equal(inspectAmigaMediaHeader("wb.adf", new Uint8Array(901_120)).format, "adf-dd");

  // Amiga 4-drive DF0..DF3 auto-fill + HDF0 routing
  assert.equal(detectAmigaMediaSlot("disk1.adf", new Set()), AMIGA_MEDIA_SLOT.DF0);
  assert.equal(
    detectAmigaMediaSlot("disk2.adf", new Set([AMIGA_MEDIA_SLOT.DF0])),
    AMIGA_MEDIA_SLOT.DF1,
  );
  assert.equal(
    detectAmigaMediaSlot("disk3.adf", new Set([AMIGA_MEDIA_SLOT.DF0, AMIGA_MEDIA_SLOT.DF1])),
    AMIGA_MEDIA_SLOT.DF2,
  );
  assert.equal(
    detectAmigaMediaSlot(
      "disk4.adf",
      new Set([AMIGA_MEDIA_SLOT.DF0, AMIGA_MEDIA_SLOT.DF1, AMIGA_MEDIA_SLOT.DF2]),
    ),
    AMIGA_MEDIA_SLOT.DF3,
  );
  assert.equal(detectAmigaMediaSlot("dh0.hdf", new Set()), AMIGA_MEDIA_SLOT.HDF0);
  assert.equal(shouldOpenPinnedBlockDeviceWritable("amiga", AMIGA_MEDIA_SLOT.HDF0, true), false);
  assert.equal(shouldOpenPinnedBlockDeviceWritable("amiga", AMIGA_MEDIA_SLOT.DF0, true), true);
});

// ============================================================================
// 5. Display Calibration (C64 Borders/No-Borders & Amiga Progressive/Interlaced)
// ============================================================================

test("Phase 20: Display calibration preserves C64 320x200/384x272/384x242 & Amiga progressive/interlaced modes cleanly", () => {
  // C64 FPS & dimensions
  assert.deepEqual(resolveC64NativeFps("pal"), C64_PAL_FPS);
  assert.deepEqual(resolveC64NativeFps("ntsc"), C64_NTSC_FPS);
  assert.deepEqual(resolveC64DisplayDimensions("pal", true), {
    width: C64_DISPLAY_PAL_BORDERS_WIDTH,
    height: C64_DISPLAY_PAL_BORDERS_HEIGHT,
  });
  assert.deepEqual(resolveC64DisplayDimensions("ntsc", true), {
    width: C64_DISPLAY_PAL_BORDERS_WIDTH,
    height: C64_DISPLAY_NTSC_BORDERS_HEIGHT,
  });
  assert.deepEqual(resolveC64DisplayDimensions("pal", false), {
    width: C64_DISPLAY_ACTIVE_WIDTH,
    height: C64_DISPLAY_ACTIVE_HEIGHT,
  });
  assert.ok(describeC64DisplayMode({ region: "pal", showBorders: true }).label.includes("PAL"));
  assert.ok(describeC64DisplayMode({ region: "ntsc", showBorders: true }).label.includes("NTSC"));
  assert.equal(describeC64DisplayMode({ region: "pal", showBorders: false }).width, 320);
  assert.equal(describeC64DisplayMode({ region: "pal", showBorders: false }).height, 200);

  // C64 logical size never halved
  for (const [w, h] of [
    [320, 200],
    [384, 272],
    [384, 242],
  ] as const) {
    const res = resolveLogicalDisplaySize(w, h, { systemSlug: "c64" });
    assert.equal(res.logicalWidth, w);
    assert.equal(res.logicalHeight, h);
    assert.equal(res.isHiRes, false);
    assert.equal(res.isInterlacedHeight, false);
  }

  // Amiga FPS & mode labels
  assert.deepEqual(resolveAmigaNativeFps("pal"), AMIGA_PAL_FPS);
  assert.deepEqual(resolveAmigaNativeFps("ntsc"), AMIGA_NTSC_FPS);
  const amigaLoResDesc = describeAmigaDisplayMode(320, 256, {
    region: "pal",
    deinterlace: "weave",
  });
  assert.equal(amigaLoResDesc.isHiRes, false);
  assert.equal(amigaLoResDesc.interlaced, false);
  const amigaHiResDesc = describeAmigaDisplayMode(640, 512, {
    model: "a1200",
    region: "pal",
    deinterlace: "bob",
  });
  assert.equal(amigaHiResDesc.isHiRes, true);
  assert.equal(amigaHiResDesc.interlaced, true);
  assert.ok(amigaHiResDesc.label.includes("HiRes") && amigaHiResDesc.label.includes("Bob"));

  // Amiga progressive modes MUST NOT be halved
  for (const [w, h] of [
    [320, 256],
    [320, 200],
    [640, 256],
    [640, 200],
    [640, 400],
    [640, 512],
    [320, 400],
  ] as const) {
    const res = resolveLogicalDisplaySize(w, h, {
      systemSlug: "amiga",
      interlacedField: "progressive",
    });
    assert.equal(res.logicalWidth, w, `Amiga progressive ${w}x${h} width preserved`);
    assert.equal(res.logicalHeight, h, `Amiga progressive ${w}x${h} height preserved`);
    assert.equal(res.isInterlacedHeight, false);
  }

  // Amiga HiRes interlaced 640x512 & 640x400 stay full 640x512 / 640x400 (no accidental halving)
  const amigaHiRes512i = resolveLogicalDisplaySize(640, 512, {
    systemSlug: "amiga",
    interlacedField: "even",
  });
  assert.equal(amigaHiRes512i.logicalWidth, 640);
  assert.equal(amigaHiRes512i.logicalHeight, 512);
  assert.equal(amigaHiRes512i.isInterlacedHeight, false);

  // Amiga LoRes interlaced 320x512i halves height cleanly to 320x256
  const amigaLoRes512i = resolveLogicalDisplaySize(320, 512, {
    systemSlug: "amiga",
    interlacedField: "odd",
  });
  assert.equal(amigaLoRes512i.logicalWidth, 320);
  assert.equal(amigaLoRes512i.logicalHeight, 256);
  assert.equal(amigaLoRes512i.isInterlacedHeight, true);

  // Amiga 1:1 PAR viewport on 640x512 preserves 5:4 aspect
  const amigaCal11 = createCalibrationForSystem("amiga", { parMode: "1:1" });
  const amigaVp = computeDisplayViewport(1280, 1024, 640, 512, amigaCal11, "progressive");
  assert.ok(Math.abs(amigaVp.width / amigaVp.height - 640 / 512) < 0.02);

  // describeFramePresentation & resolveSystemCalibrationConfig stamp systemSlug & deinterlace
  const pres = describeFramePresentation(
    {
      displayId: 0,
      width: 384,
      height: 272,
      strideBytes: 384 * 4,
      format: "rgba8888",
      pixels: new Uint8Array(0),
      interlacedField: "progressive",
    },
    "c64",
  );
  assert.equal(pres.logicalWidth, 384);
  assert.equal(pres.logicalHeight, 272);

  const calAmiga = resolveSystemCalibrationConfig(
    "amiga",
    { parMode: "4:3", overscanCrop: false, integerScale: false },
    {
      snesConfig: DEFAULT_SNES_RUNTIME_CONFIG,
      ndsConfig: DEFAULT_NDS_RUNTIME_CONFIG,
      pspConfig: DEFAULT_PSP_RUNTIME_CONFIG,
      gbConfig: DEFAULT_GB_RUNTIME_CONFIG,
      psxConfig: DEFAULT_PSX_RUNTIME_CONFIG,
      mdConfig: DEFAULT_MD_RUNTIME_CONFIG,
      n64Config: DEFAULT_N64_RUNTIME_CONFIG,
      dcConfig: DEFAULT_DC_RUNTIME_CONFIG,
      saturnConfig: DEFAULT_SATURN_RUNTIME_CONFIG,
      cpsConfig: DEFAULT_CPS_RUNTIME_CONFIG,
      mcdConfig: DEFAULT_MCD_RUNTIME_CONFIG,
      amigaConfig: { ...DEFAULT_AMIGA_RUNTIME_CONFIG, deinterlace: "bob" },
    },
  );
  assert.equal(calAmiga.systemSlug, "amiga");
  assert.equal(calAmiga.deinterlace, "bob");
});

// ============================================================================
// 6. C64 & Amiga Keyboards, Mice, Port-Swap, CD32 Pad & Neutral MIT SVG Touch Pads
// ============================================================================

test("Phase 20: C64 8x8 CIA1 matrix + RESTORE NMI, Alt+J Port-Swap, 1351 mouse & neutral SVG touch pad", () => {
  assert.equal(C64_KEYBOARD_ROWS, 8);
  assert.equal(C64_KEYBOARD_COLS, 8);
  assert.equal(normalizeC64KeyboardMode("intl"), "positional");
  assert.equal(normalizeC64KeyboardMode("jis"), "symbolic");
  assert.ok(getC64LayoutDisplayName("intl").includes("Positional"));
  assert.ok(getC64LayoutDisplayName("jis").includes("Symbolic"));
  assert.ok(getC64LayoutHint("intl").includes("RESTORE"));

  // Key mappings & RSHIFT synthesis for ArrowUp / ArrowLeft / F2
  assert.deepEqual(mapKeyboardCodeToC64Matrix("KeyA", "positional"), C64_KEY.A);
  assert.equal(mapKeyboardCodeToC64Matrix("ArrowUp", "positional")?.shift, true);
  assert.equal(mapKeyboardCodeToC64Matrix("F2", "positional")?.shift, true);
  assert.equal(isC64MatrixKeyCode("PageUp", "positional"), true);
  assert.ok(C64_GAMEPLAY_PASSTHROUGH_CODES.has("PageUp"));

  const mat = new Uint8Array(16);
  const restore = writePressedCodesToC64Matrix(["KeyA", "ArrowUp", "PageUp"], "positional", mat);
  assert.equal(restore, true);
  assert.equal((mat[C64_KEY.A.row]! & (1 << C64_KEY.A.col)) !== 0, true);
  assert.equal((mat[C64_KEY.CRSR_UD.row]! & (1 << C64_KEY.CRSR_UD.col)) !== 0, true);
  assert.equal((mat[C64_KEY.RSHIFT.row]! & (1 << C64_KEY.RSHIFT.col)) !== 0, true);
  assert.equal((mat[C64_RESTORE_MATRIX_ROW]! & (1 << C64_RESTORE_MATRIX_COL)) !== 0, true);

  // InputManager sets RESTORE NMI systemFlag + relative 1351 mouse + Shift+Esc capture release
  const c64Desc = createSystemDescriptor("c64");
  const mgr = new InputManager(c64Desc);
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
  mgr.setKeyboardCapture(true);
  for (const fn of listeners.get("keydown") ?? []) {
    fn({ code: "PageUp", shiftKey: false, ctrlKey: false, altKey: false, preventDefault: () => {} });
  }
  const packed = mgr.samplePacked([]);
  const unpacked = unpackInputFrame(packed);
  assert.equal((unpacked.systemFlags & C64_SYSTEM_FLAG_RESTORE_NMI) !== 0, true);
  assert.equal(
    isMatrixKeyPressedInFrame(unpacked, C64_RESTORE_MATRIX_ROW, C64_RESTORE_MATRIX_COL),
    true,
  );
  // Shift+Esc releases keyboard capture (plain Esc sends RUN/STOP to C64)
  for (const fn of listeners.get("keydown") ?? []) {
    fn({ code: "Escape", shiftKey: false, ctrlKey: false, altKey: false, preventDefault: () => {} });
  }
  assert.equal(mgr.isKeyboardCaptured(), true, "Plain Esc must stay captured for C64 RUN/STOP");
  for (const fn of listeners.get("keydown") ?? []) {
    fn({ code: "Escape", shiftKey: true, ctrlKey: false, altKey: false, preventDefault: () => {} });
  }
  assert.equal(mgr.isKeyboardCaptured(), false, "Shift+Esc must release C64 keyboard capture");

  // Global shortcuts: Alt+J -> c64-joy-swap (even while keyboard captured!), F6 -> quick-save, F5 -> pass-through
  assert.equal(resolveGlobalShortcut("KeyJ", true, false, "c64", true), "c64-joy-swap");
  assert.equal(resolveGlobalShortcut("KeyJ", true, true, "c64", true), "c64-joy-swap");
  assert.equal(resolveGlobalShortcut("KeyJ", true, false, "c64", false), null);
  assert.equal(resolveGlobalShortcut("F5", true, false, "c64"), null);
  assert.equal(resolveGlobalShortcut("F6", true, false, "c64"), "quick-save");
  assert.equal(getKeyboardCaptureReleaseHint("c64"), "Shift+Esc or Ctrl+Shift+K");

  // Neutral MIT SVG virtual touch pad for C64
  const c64Svg = renderVirtualPadSvgMarkup(c64Desc);
  assert.ok(c64Svg.includes("<svg"));
  assert.ok(c64Svg.includes("FIRE"));
});

test("Phase 20: Amiga CIAA rawkey scan codes ($00..$67), Bus Mouse, CD32 7-button SVG touch pad & F6/Shift+Esc", () => {
  assert.equal(AMIGA_KEYBOARD_ROWS, 13);
  assert.equal(AMIGA_KEYBOARD_COLS, 8);
  assert.ok(getAmigaLayoutDisplayName("intl").includes("Amiga"));
  assert.ok(getAmigaLayoutHint("intl").includes("Help"));
  assert.ok(AMIGA_GAMEPLAY_PASSTHROUGH_CODES.has("Delete"));

  // Round-trip scan code <-> matrix coord for Help ($5F), Del ($46), L/R Amiga ($66/$67), NumPad
  for (const sc of [
    AMIGA_SCAN_CODE.A,
    AMIGA_SCAN_CODE.ESC,
    AMIGA_SCAN_CODE.DEL,
    AMIGA_SCAN_CODE.HELP,
    AMIGA_SCAN_CODE.LAMIGA,
    AMIGA_SCAN_CODE.RAMIGA,
    AMIGA_SCAN_CODE.KP_ENTER,
    AMIGA_SCAN_CODE.KP_0,
  ]) {
    const coord = amigaScanCodeToMatrix(sc);
    assert.equal(amigaMatrixToScanCode(coord.row, coord.col), sc);
  }

  assert.equal(isAmigaMatrixKeyCode("Delete"), true);
  assert.equal(mapKeyboardCodeToAmigaMatrix("Delete")?.scanCode, AMIGA_SCAN_CODE.DEL);
  assert.equal(mapKeyboardCodeToAmigaMatrix("PageDown")?.scanCode, AMIGA_SCAN_CODE.HELP);
  assert.equal(mapKeyboardCodeToAmigaMatrix("MetaLeft")?.scanCode, AMIGA_SCAN_CODE.LAMIGA);
  assert.equal(mapKeyboardCodeToAmigaMatrix("MetaRight")?.scanCode, AMIGA_SCAN_CODE.RAMIGA);

  const mat = new Uint8Array(16);
  writePressedCodesToAmigaMatrix(["Delete", "PageDown", "MetaLeft", "NumpadEnter"], "intl", mat);
  for (const sc of [
    AMIGA_SCAN_CODE.DEL,
    AMIGA_SCAN_CODE.HELP,
    AMIGA_SCAN_CODE.LAMIGA,
    AMIGA_SCAN_CODE.KP_ENTER,
  ]) {
    const c = amigaScanCodeToMatrix(sc);
    assert.equal((mat[c.row]! & (1 << c.col)) !== 0, true);
  }

  // Relative 2-button Bus Mouse via InputFrame
  const frame = createEmptyInputFrame();
  frame.pointerFlags = POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE;
  frame.pointerX = 12;
  frame.pointerY = -8;
  frame.pointerButtons = 0x03;
  const unpacked = unpackInputFrame(packToNewBuf(frame));
  assert.equal(unpacked.pointerX, 12);
  assert.equal(unpacked.pointerY, -8);
  assert.equal(unpacked.pointerButtons, 0x03);

  // Shortcuts & capture release
  assert.equal(resolveGlobalShortcut("F5", true, false, "amiga"), null);
  assert.equal(resolveGlobalShortcut("F6", true, false, "amiga"), "quick-save");
  assert.equal(getKeyboardCaptureReleaseHint("amiga"), "Shift+Esc or Ctrl+Shift+K");

  // Neutral MIT SVG virtual pad: standard Amiga joystick vs CD32 7-button pad
  const amigaDesc = createSystemDescriptor("amiga");
  const stdLayout = deriveVirtualPadLayout(amigaDesc, { amigaCd32Pad: false });
  const cd32Layout = deriveVirtualPadLayout(amigaDesc, { amigaCd32Pad: true });
  assert.ok(cd32Layout.actionButtons.length >= 4, "CD32 layout exposes Red/Blue/Green/Yellow");
  assert.equal(cd32Layout.hasShoulders, true, "CD32 layout exposes Rew/Fwd shoulders");
  assert.ok(stdLayout.actionButtons.length <= cd32Layout.actionButtons.length);
  const cd32Svg = renderVirtualPadSvgMarkup(amigaDesc, { amigaCd32Pad: true });
  assert.ok(
    cd32Svg.includes("RED") &&
      cd32Svg.includes("BLU") &&
      cd32Svg.includes("GRN") &&
      cd32Svg.includes("YEL"),
  );
});

// ============================================================================
// 7. Cheats: C64CheatDecoder & AmigaCheatDecoder (1:1 Rust p20-tier0 Parity)
// ============================================================================

test("Phase 20: C64CheatDecoder matches Rust p20-tier0 1:1 (POKE, 6-hex AR, RAM/0/Raw formats & rejections)", () => {
  // POKE <dec_addr>,<dec_val>
  const poke = C64CheatDecoder.decode("POKE 53280, 0");
  assert.equal(poke.bank, C64_CHEAT_REGION_RAM);
  assert.equal(poke.addr, 53280);
  assert.equal(poke.size, 1);
  assert.equal(poke.value, 0);

  const pokeLower = parseCheatCode("poke 1024,65", "Screen A", "c64");
  assert.equal(pokeLower.addr, 1024);
  assert.equal(pokeLower.value, 65);
  assert.equal(pokeLower.name, "Screen A");

  // 6-hex Action Replay AAAAVV
  const ar6 = C64CheatDecoder.decode("0400FF");
  assert.equal(ar6.bank, 0);
  assert.equal(ar6.addr, 0x0400);
  assert.equal(ar6.size, 1);
  assert.equal(ar6.value, 0xff);

  // RAM:, 0:, raw colon / equals / dash / compare / explicit widths
  const ramTag = C64CheatDecoder.decode("RAM:C000:EA");
  assert.equal(ramTag.bank, 0);
  assert.equal(ramTag.addr, 0xc000);
  assert.equal(ramTag.value, 0xea);

  const reg3 = C64CheatDecoder.decode("0:0400:FF");
  assert.equal(reg3.bank, 0);
  assert.equal(reg3.addr, 0x0400);
  assert.equal(reg3.size, 1);
  assert.equal(reg3.value, 0xff);

  const reg3Cmp = C64CheatDecoder.decode("0:0400:FF=01");
  assert.equal(reg3Cmp.bank, 0);
  assert.equal(reg3Cmp.addr, 0x0400);
  assert.equal(reg3Cmp.value, 0xff);
  assert.equal(reg3Cmp.compare, 0x01);

  const reg4 = C64CheatDecoder.decode("0:0400:2:1234=5678");
  assert.equal(reg4.bank, 0);
  assert.equal(reg4.addr, 0x0400);
  assert.equal(reg4.size, 2);
  assert.equal(reg4.value, 0x1234);
  assert.equal(reg4.compare, 0x5678);

  assert.equal(C64CheatDecoder.decode("0400=99").value, 0x99);
  assert.equal(C64CheatDecoder.decode("0400-77").value, 0x77);
  const colonCmp = C64CheatDecoder.decode("0400:99:03");
  assert.equal(colonCmp.addr, 0x0400);
  assert.equal(colonCmp.value, 0x99);
  assert.equal(colonCmp.compare, 0x03);
  assert.equal(C64CheatDecoder.decode("$D020:00").addr, 0xd020);
  assert.equal(C64CheatDecoder.decode("0xD021:06").value, 0x06);

  // Rejections
  for (const bad of [
    "",
    "POKE 65536,0",
    "POKE 0,256",
    "POKE 100",
    "10000:FF",
    "1:0400:1:FF",
    "000400FF",
    "INVALID",
  ]) {
    assert.throws(() => C64CheatDecoder.decode(bad), `C64CheatDecoder must reject '${bad}'`);
  }

  assert.ok(getCheatFormatHint("c64").includes("POKE"));
  assert.ok(getCheatPlaceholder("c64").includes("POKE"));
});

test("Phase 20: AmigaCheatDecoder matches Rust p20-tier0 1:1 (Chip/Fast/Slow regions, 24-bit AR, tags & rejections)", () => {
  // Region 0: Chip RAM (0x000000..=0x1FFFFF)
  const chipAr16 = AmigaCheatDecoder.decode("001000:1234");
  assert.equal(chipAr16.bank, AMIGA_CHEAT_REGION_CHIP_RAM);
  assert.equal(chipAr16.addr, 0x001000);
  assert.equal(chipAr16.size, 2);
  assert.equal(chipAr16.value, 0x1234);

  const chipTag = AmigaCheatDecoder.decode("CHIP:000400:FF=01");
  assert.equal(chipTag.bank, 0);
  assert.equal(chipTag.addr, 0x000400);
  assert.equal(chipTag.value, 0xff);
  assert.equal(chipTag.compare, 0x01);

  const chip8Hex = AmigaCheatDecoder.decode("001020AB");
  assert.equal(chip8Hex.bank, 0);
  assert.equal(chip8Hex.addr, 0x001020);
  assert.equal(chip8Hex.size, 1);
  assert.equal(chip8Hex.value, 0xab);

  // Region 1: Fast RAM (0x200000..=0x9FFFFF -> 0-based 0x000000..=0x7FFFFF; explicit FAST:/1: also 0-based)
  const fastBus = parseCheatCode("200010:FF", undefined, "amiga");
  assert.equal(fastBus.bank, AMIGA_CHEAT_REGION_FAST_RAM);
  assert.equal(fastBus.addr, 0x000010);
  assert.equal(fastBus.size, 1);
  assert.equal(fastBus.value, 0xff);

  const fastEnd = AmigaCheatDecoder.decode("9FFFFF:AA");
  assert.equal(fastEnd.bank, 1);
  assert.equal(fastEnd.addr, 0x7fffff);

  const fastTagPhys = AmigaCheatDecoder.decode("FAST:201000:4:DEADBEEF");
  assert.equal(fastTagPhys.bank, 1);
  assert.equal(fastTagPhys.addr, 0x001000);
  assert.equal(fastTagPhys.size, 4);
  assert.equal(fastTagPhys.value, 0xdeadbeef);

  const fastTagRel = AmigaCheatDecoder.decode("FAST:001000:FF");
  assert.equal(fastTagRel.bank, 1);
  assert.equal(fastTagRel.addr, 0x001000);

  const fastNum3 = AmigaCheatDecoder.decode("1:000200:55=44");
  assert.equal(fastNum3.bank, 1);
  assert.equal(fastNum3.addr, 0x000200);
  assert.equal(fastNum3.value, 0x55);
  assert.equal(fastNum3.compare, 0x44);

  // Region 2: Slow RAM (0xC00000..=0xD7FFFF -> 0-based 0x000000..=0x17FFFF; explicit SLOW:/2: also 0-based)
  const slowBus = AmigaCheatDecoder.decode("C00020:BEEF");
  assert.equal(slowBus.bank, AMIGA_CHEAT_REGION_SLOW_RAM);
  assert.equal(slowBus.addr, 0x000020);
  assert.equal(slowBus.size, 2);
  assert.equal(slowBus.value, 0xbeef);

  const slowTagRel = AmigaCheatDecoder.decode("SLOW:001000:77");
  assert.equal(slowTagRel.bank, 2);
  assert.equal(slowTagRel.addr, 0x001000);
  assert.equal(slowTagRel.value, 0x77);

  const slowNum4 = AmigaCheatDecoder.decode("2:C00100:2:1234=5678");
  assert.equal(slowNum4.bank, 2);
  assert.equal(slowNum4.addr, 0x000100);
  assert.equal(slowNum4.size, 2);
  assert.equal(slowNum4.value, 0x1234);
  assert.equal(slowNum4.compare, 0x5678);

  // RAM:, ADDR=VAL, ADDR-VAL, ADDR:VAL:CMP
  assert.equal(AmigaCheatDecoder.decode("RAM:C00010=99").bank, 2);
  assert.equal(AmigaCheatDecoder.decode("200040=1234").bank, 1);
  assert.equal(AmigaCheatDecoder.decode("000040-AA").bank, 0);
  const cmp3 = AmigaCheatDecoder.decode("001000:FF:01");
  assert.equal(cmp3.bank, 0);
  assert.equal(cmp3.compare, 0x01);

  // Rejections (non-RAM ranges 0xA00000..=0xBFFFFF, >= 0xD80000, invalid regions)
  for (const bad of [
    "",
    "A00000:FF",
    "BFFFFF:FF",
    "D80000:FF",
    "FFFFFF:FF",
    "CHIP:200000:FF",
    "FAST:A00000:FF",
    "SLOW:180000:FF",
    "SLOW:D80000:FF",
    "3:000000:1:FF",
  ]) {
    assert.throws(() => AmigaCheatDecoder.decode(bad), `AmigaCheatDecoder must reject '${bad}'`);
  }

  assert.ok(getCheatFormatHint("amiga").includes("CHIP"));
  assert.ok(getCheatPlaceholder("amiga").includes("CHIP"));
});

// ============================================================================
// 8. BYO Firmware Validation, OPFS / CoW / Multi-Tab Locks & AppShell Hardening
// ============================================================================

test("Phase 20: Optional BYO firmware validation, HLE badges, OPFS CoW + BroadcastChannel locks & AppShell hardening", async () => {
  // C64 BYO firmware slots (8 KiB KERNAL, 8 KiB BASIC, 4 KiB CharGen, 16 KiB 1541)
  assert.equal(getC64FirmwareSlots().length, 4);
  assert.equal(formatC64FirmwareStatus(new Set()).badgeText, C64_HLE_KERNAL_BADGE);
  assert.equal(formatC64FirmwareStatus(new Set(["c64-kernal"])).mode, "byo-partial");
  assert.equal(formatC64FirmwareStatus(new Set(C64_FIRMWARE_KEYS)).mode, "byo-all");
  assert.equal(
    validateC64FirmwareBytes("c64-kernal", new Uint8Array(C64_FIRMWARE_SIZES.KERNAL)).ok,
    true,
  );
  assert.equal(
    validateC64FirmwareBytes("c64-basic", new Uint8Array(C64_FIRMWARE_SIZES.BASIC)).ok,
    true,
  );
  assert.equal(
    validateC64FirmwareBytes("c64-chargen", new Uint8Array(C64_FIRMWARE_SIZES.CHARGEN)).ok,
    true,
  );
  assert.equal(
    validateC64FirmwareBytes("c64-1541", new Uint8Array(C64_FIRMWARE_SIZES.DRIVE_1541)).ok,
    true,
  );
  assert.equal(validateC64FirmwareBytes("c64-kernal", new Uint8Array(1024)).ok, false);
  assert.ok(getC64FirmwareSlotHint("c64-1541")?.includes("16 KiB"));
  assert.ok(getFirmwareSlotSizeHint("c64", "c64-chargen")?.includes("4 KiB"));

  // Amiga BYO Kickstart slot (256 KiB / 512 KiB)
  assert.equal(getAmigaFirmwareSlots().length, 1);
  assert.equal(formatAmigaFirmwareStatus(new Set()).badgeText, AMIGA_HLE_KICKSTART_BADGE);
  assert.equal(formatAmigaFirmwareStatus(new Set(["amiga-kickstart"])).mode, "byo");
  assert.equal(
    validateAmigaFirmwareBytes("amiga-kickstart", new Uint8Array(AMIGA_FIRMWARE_SIZES.KICKSTART_256K))
      .ok,
    true,
  );
  assert.equal(
    validateAmigaFirmwareBytes("amiga-kickstart", new Uint8Array(AMIGA_FIRMWARE_SIZES.KICKSTART_512K))
      .ok,
    true,
  );
  assert.equal(validateAmigaFirmwareBytes("amiga-kickstart", new Uint8Array(128 * 1024)).ok, false);
  assert.ok(getAmigaFirmwareSlotHint("amiga-kickstart")?.includes("256 KiB"));
  assert.ok(getFirmwareSlotSizeHint("amiga", "amiga-kickstart")?.includes("512 KiB"));

  // Shell policies
  assert.equal(C64_CONFIG_STORAGE_KEY, "wasmulator.c64.config.v1");
  assert.equal(AMIGA_CONFIG_STORAGE_KEY, "wasmulator.amiga.config.v1");
  assert.equal(isDedicatedSaveNamespaceMediaSlot("c64", C64_MEDIA_SLOT.EASYFLASH), true);
  assert.equal(isDedicatedSaveNamespaceMediaSlot("c64", C64_MEDIA_SLOT.DISK8), false);
  assert.equal(shouldFlushMediaSlotInBatteryPass("amiga", AMIGA_MEDIA_SLOT.HDF0), false);
  assert.equal(shouldFlushMediaSlotInBatteryPass("amiga", AMIGA_MEDIA_SLOT.DF0), true);
  assert.equal(shouldHardResetOnMediaMount("c64", C64_MEDIA_SLOT.PRG, new Set()), true);
  assert.equal(
    shouldHardResetOnMediaMount("c64", C64_MEDIA_SLOT.DISK8, new Set([C64_MEDIA_SLOT.DISK8])),
    false,
  );
  assert.equal(shouldHardResetOnMediaMount("amiga", AMIGA_MEDIA_SLOT.DF0, new Set()), true);
  assert.equal(
    shouldHardResetOnMediaMount("amiga", AMIGA_MEDIA_SLOT.DF1, new Set([AMIGA_MEDIA_SLOT.DF0])),
    false,
  );
  assert.equal(shouldResetAfterOpfsFirmwareAutoMount("c64", 1), true);
  assert.equal(shouldResetAfterOpfsFirmwareAutoMount("amiga", 1), true);
  assert.equal(c64EasyFlashSaveFilename("c64-game.crt"), "c64-game.crt.ef");
  assert.ok(
    formatAmigaCowStatsSummary({
      mounted: true,
      dirtyBlocks: 4,
      totalOverlayBytes: 16384,
      baseSizeBytes: 10 * 1024 * 1024,
    }).includes("4 dirty"),
  );
  assert.equal(hasPrimaryMountedMedia("c64", new Set([C64_MEDIA_SLOT.DISK8])), true);
  assert.equal(hasPrimaryMountedMedia("amiga", new Set([AMIGA_MEDIA_SLOT.HDF0])), true);
  assert.equal(resolveC64RuntimeConfig({ sidModel: "8580", digiBoost: true }).sidModel, "8580");
  assert.equal(resolveAmigaRuntimeConfig({ model: "a1200" }).chipRamKb, 2048);

  // Multi-tab BroadcastChannel lock conflict for Amiga CoW HDF0 & writable D64/ADF slots
  const { chA, chB } = createMockBroadcastChannelPair();
  const opfsA = new OpfsStore();
  const opfsB = new OpfsStore();
  await opfsA.init();
  await opfsB.init();
  const locksA = new OpfsLockManager(() => chA, "p20-tab-a");
  const locksB = new OpfsLockManager(() => chB, "p20-tab-b");

  const cowA = new CowOverlayPersistenceStore(
    opfsA,
    locksA,
    { exportOverlayBytes: async () => new Uint8Array([0x57, 0x43, 0x4f, 0x56, 1, 0, 0, 0]) },
    2000,
  );
  const cowB = new CowOverlayPersistenceStore(
    opfsB,
    locksB,
    { exportOverlayBytes: async () => new Uint8Array([0x57, 0x43, 0x4f, 0x56, 1, 0, 0, 0]) },
    2000,
  );

  const key = amigaCowOverlayKey("workbench.hdf");
  const resA = await cowA.attach(key);
  assert.equal(resA.lockState.status, "owned");
  const resB = await cowB.attach(key);
  assert.equal(resB.lockState.status, "read-only-conflict");
  assert.equal(cowB.isReadOnly(), true);

  // Writable C64 D64 & Amiga ADF multi-tab lock check
  const d64LockA = await locksA.acquire("c64-dsk-saves.d64", 20);
  assert.equal(d64LockA.status, "owned");
  const d64LockB = await locksB.acquire("c64-dsk-saves.d64", 20);
  assert.equal(d64LockB.status, "read-only-conflict");

  const adfLockA = await locksA.acquire("amiga-dsk-wb.adf", 20);
  assert.equal(adfLockA.status, "owned");
  const adfLockB = await locksB.acquire("amiga-dsk-wb.adf", 20);
  assert.equal(adfLockB.status, "read-only-conflict");

  cowA.dispose();
  cowB.dispose();
  locksA.dispose();
  locksB.dispose();

  // Backing resolution after eject
  const fakeBridge = {
    get: (slot: number) =>
      slot === C64_MEDIA_SLOT.DISK8 || slot === AMIGA_MEDIA_SLOT.HDF0
        ? { kind: "memory" as const }
        : undefined,
  } as unknown as Parameters<typeof resolveActiveMediaBackingAfterEject>[2];
  assert.equal(
    resolveActiveMediaBackingAfterEject("c64", C64_MEDIA_SLOT.CARTRIDGE, fakeBridge, "memory"),
    "memory",
  );
  assert.equal(
    resolveActiveMediaBackingAfterEject("amiga", AMIGA_MEDIA_SLOT.DF0, fakeBridge, "memory"),
    "memory",
  );

  // Structural AppShell Phase 19/20 QA hardening verification
  const appShellSrc = readFileSync(resolve(WEB_ROOT, "src/ui/app-shell.ts"), "utf8");
  assert.ok(
    appShellSrc.includes("this.amigaCow.dispose();"),
    "Phase 20 QA hardening: AppShell.dispose() must call this.amigaCow.dispose()",
  );
  assert.ok(
    appShellSrc.includes('action === "c64-joy-swap"'),
    "AppShell handles Alt+J instant C64 Port-Swap hotkey",
  );
  assert.ok(
    appShellSrc.includes("buildC64ServerConfigPayload(") &&
      appShellSrc.includes("buildAmigaServerConfigPayload("),
    "AppShell forwards C64 & Amiga LocalServer configs",
  );
  assert.ok(
    appShellSrc.includes(".prg,.crt,.d64,.g64,.t64,.tap,.ef,.adf"),
    "rom-input accept list includes all C64 & Amiga extensions",
  );
});

// ============================================================================
// 9. LocalServerCore Parity (Exact 7 C64 Keys & 10 Amiga Keys)
// ============================================================================

test("Phase 20: LocalServerCore forwards all 7 C64 and all 10 Amiga set_config keys accurately", async () => {
  const c64Payload = buildC64ServerConfigPayload({
    region: "ntsc",
    sidModel: "8580",
    digiBoost: true,
    showBorders: false,
    joySwap: true,
    mouse1351: true,
    trueDrive1541: true,
  });
  assert.deepEqual(Object.keys(c64Payload).sort(), [
    "c64DigiBoost",
    "c64JoySwap",
    "c64Mouse1351",
    "c64Region",
    "c64ShowBorders",
    "c64SidModel",
    "c64TrueDrive1541",
  ]);
  assert.deepEqual(sanitizeLocalServerConfigPatch(c64Payload), c64Payload);

  const amigaPayload = buildAmigaServerConfigPayload({
    model: "a1200",
    region: "ntsc",
    chipRamKb: 2048,
    slowRamKb: 0,
    fastRamMb: 4,
    deinterlace: "bob",
    audioFilter: "off",
    stereoSeparation: 65,
    floppyTurbo: true,
    cd32Pad: true,
  });
  assert.deepEqual(Object.keys(amigaPayload).sort(), [
    "amigaAudioFilter",
    "amigaCd32Pad",
    "amigaChipRamKb",
    "amigaDeinterlace",
    "amigaFastRamMb",
    "amigaFloppyTurbo",
    "amigaModel",
    "amigaRegion",
    "amigaSlowRamKb",
    "amigaStereoSep",
  ]);
  assert.equal(amigaPayload.amigaStereoSep, 65);
  assert.deepEqual(sanitizeLocalServerConfigPatch(amigaPayload), amigaPayload);

  const socket = new FakeServerSocket();
  const server = new LocalServerCore({
    webSocketFactory: () => {
      setTimeout(() => socket.open(), 0);
      return socket;
    },
  });
  await server.connect({ hostPort: "127.0.0.1:4123", token: "phase20-token" });
  await server.setConfig(c64Payload);
  await server.setConfig(amigaPayload);

  const configReqs = socket.sentControls.filter((c) => c.op === "set_config");
  assert.equal(configReqs.length, 2);
  assert.deepEqual(configReqs[0]!.params, c64Payload);
  assert.deepEqual(configReqs[1]!.params, amigaPayload);
  server.disconnect("done");
});

// ============================================================================
// 10. MockCore Full Lifecycle (C64 & Amiga: Video, WMLT, WMOV v2, Rewind, Cheats, Media/CoW)
// ============================================================================

test("Phase 20: MockCore('c64') & MockCore('amiga') full lifecycle (video, WMLT, Rewind, WMOV v2, cheats, tape/CoW)", () => {
  // --- C64 MockCore ---
  const c64 = new MockCore("c64");
  const c64Input = createEmptyInputFrame();
  c64Input.padButtons[0] = BUTTON_BITS.A;
  const c64Packed = packToNewBuf(c64Input);

  // PAL with borders (384x272) vs borders off (320x200) vs NTSC borders (384x242)
  c64.runFrame(c64Packed);
  let frame = c64.getVideoSurface(0);
  assert.equal(frame.width, 384);
  assert.equal(frame.height, 272);
  c64.setC64VideoOptions(false);
  c64.runFrame(c64Packed);
  frame = c64.getVideoSurface(0);
  assert.equal(frame.width, 320);
  assert.equal(frame.height, 200);
  c64.setC64Region("ntsc");
  c64.setC64VideoOptions(true);
  c64.runFrame(c64Packed);
  frame = c64.getVideoSurface(0);
  assert.equal(frame.width, 384);
  assert.equal(frame.height, 242);

  // Writable DISK8, TAPE cassette controls & EASYFLASH
  c64.mountMedia(C64_MEDIA_SLOT.DISK8, "game.d64", new Uint8Array(174_848), 174_848, true);
  c64.mountMedia(C64_MEDIA_SLOT.TAPE, "game.tap", new Uint8Array(4096), 4096, false);
  assert.equal(c64.getCassetteStatus()?.loaded, true);
  c64.cassetteControl("fast-forward");
  c64.cassetteControl("rewind");

  // Cheats, WMLT SaveState, RewindBuffer & WMOV v2
  c64.syncCheats([C64CheatDecoder.decode("POKE 16,99")]);
  c64.runFrame(c64Packed);
  assert.equal(c64.readRam(16, 1)[0], 99);

  const c64State = c64.saveState();
  const decodedC64Wmlt = decodeWmlt(c64State);
  assert.equal(decodedC64Wmlt.systemId, SystemId.C64);
  c64.runFrame(c64Packed);
  c64.loadState(c64State);

  const c64Rewind = new RewindBuffer(16, 1);
  c64Rewind.push(c64.saveState());
  c64.runFrame(c64Packed);
  c64Rewind.push(c64.saveState());
  assert.equal(c64Rewind.getStats().bufferedFrames, 2);
  const poppedC64 = c64Rewind.pop();
  assert.ok(poppedC64);
  c64.loadState(poppedC64);

  const c64Wmov = encodeWmov({
    systemId: SystemId.C64,
    flags: 1,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: c64State,
    frames: [c64Packed, c64Packed],
  });
  const decodedC64Wmov = decodeWmov(c64Wmov);
  assert.equal(decodedC64Wmov.systemId, SystemId.C64);
  assert.equal(decodedC64Wmov.frames.length, 2);
  c64.dispose();

  // --- Amiga MockCore ---
  const amiga = new MockCore("amiga");
  const amigaInput = createEmptyInputFrame();
  amigaInput.padButtons[0] = BUTTON_BITS.A | BUTTON_BITS.B;
  const amigaPacked = packToNewBuf(amigaInput);

  amiga.runFrame(amigaPacked);
  let aFrame = amiga.getVideoSurface(0);
  assert.equal(aFrame.width, 320);
  assert.equal(aFrame.height, 256);

  amiga.setAmigaModel("a1200", 2048, 0, 4);
  amiga.setAmigaRegion("ntsc");
  amiga.runFrame(amigaPacked);
  aFrame = amiga.getVideoSurface(0);
  assert.equal(aFrame.width, 320);
  assert.equal(aFrame.height, 200);

  // Writable DF0 + HDF0 CoW WCOV export/import
  amiga.mountMedia(AMIGA_MEDIA_SLOT.DF0, "wb.adf", new Uint8Array(901_120), 901_120, true);
  amiga.mountMedia(AMIGA_MEDIA_SLOT.HDF0, "dh0.hdf", new Uint8Array(65536), 65536, true);
  assert.equal(amiga.writeMediaSectorByte(AMIGA_MEDIA_SLOT.HDF0, 512, 0x77), true);
  amiga.runFrame(amigaPacked);
  const amigaWcov = amiga.exportCowOverlay(AMIGA_MEDIA_SLOT.HDF0);
  assert.ok(amigaWcov && isValidWcovOverlay(amigaWcov));
  amiga.importCowOverlay(AMIGA_MEDIA_SLOT.HDF0, amigaWcov);
  assert.equal(amiga.getAmigaCowStats()?.mounted, true);

  // Cheats, WMLT SaveState, RewindBuffer & WMOV v2
  amiga.syncCheats([AmigaCheatDecoder.decode("CHIP:000010:AB")]);
  amiga.runFrame(amigaPacked);
  assert.equal(amiga.readRam(0x10, 1)[0], 0xab);

  const amigaState = amiga.saveState();
  const decodedAmigaWmlt = decodeWmlt(amigaState);
  assert.equal(decodedAmigaWmlt.systemId, SystemId.Amiga);
  amiga.runFrame(amigaPacked);
  amiga.loadState(amigaState);

  const amigaWmov = encodeWmov({
    systemId: SystemId.Amiga,
    flags: 1,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: amigaState,
    frames: [amigaPacked],
  });
  const decodedAmigaWmov = decodeWmov(amigaWmov);
  assert.equal(decodedAmigaWmov.systemId, SystemId.Amiga);
  assert.equal(decodedAmigaWmov.frames.length, 1);
  amiga.dispose();

  // Verify config option constants are exported cleanly
  assert.deepEqual([...AMIGA_CHIP_RAM_OPTIONS_KB], [512, 1024, 2048]);
  assert.deepEqual([...AMIGA_SLOW_RAM_OPTIONS_KB], [0, 512]);
  assert.deepEqual([...AMIGA_FAST_RAM_OPTIONS_MB], [0, 2, 4, 8]);
  const c64Def: C64RuntimeConfig = { ...DEFAULT_C64_RUNTIME_CONFIG };
  const amigaDef: AmigaRuntimeConfig = { ...DEFAULT_AMIGA_RUNTIME_CONFIG };
  assert.equal(c64Def.region, "pal");
  assert.equal(amigaDef.model, "a500");
});
