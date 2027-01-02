// SPDX-License-Identifier: MIT
// Comprehensive Phase 19 Wave 1 Web Runtime unit test suite:
// - IBM PC / MS-DOS (`dos`, SystemId = 23, `WasmulatorDos`)
// - Fujitsu FM Towns (`fmtowns`, SystemId = 24, `WasmulatorFmTowns`)
// - Sega Mega-CD / Sega CD (`mcd`, SystemId = 31, `WasmulatorMcd`)
// Covers locked contracts across MockCore, WasmHybridCore, and LocalServerCore parity:
// package.json (zero runtime deps + build:wasm:{dos,fmtowns,mcd}), SystemIds & descriptors,
// display calibration & NTSC/PAL/scanline modes, size-aware storage routing & .cue+.bin
// multi-file drop-in, CoW OPFS HDD (WCOV) w/ multi-tab lock & telemetry, dedicated OPFS
// CMOS/BRAM persistence, optional BYO firmware validation & HLE badges, 16x8 XT/AT & FM Towns
// keyboard matrices + mouse + joysticks + 3/6-button pads + neutral MIT SVG touch controls,
// cheats, worker controllers, locked WASM ABI bindings, SaveState/Rewind/WMOV, and LocalServerCore.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  DosCheatDecoder,
  FmTownsCheatDecoder,
  getCheatFormatHint,
  getCheatPlaceholder,
  McdCheatDecoder,
  parseCheatCode,
} from "../src/abi/cheats.js";
import {
  BUTTON_BITS,
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  isMatrixKeyPressedInFrame,
  packInputFrame,
  PAD_BIT,
  POINTER_FLAG,
  unpackInputFrame,
  type InputFrame,
} from "../src/abi/input-frame.js";
import {
  createSystemDescriptor,
  fmtownsProfileDisplayName,
  MockCore,
} from "../src/abi/mock-core.js";
import {
  decodeWmlt,
  decodeWmov,
  encodeWmov,
  RewindBuffer,
} from "../src/abi/rewind-and-containers.js";
import {
  DEFAULT_CPS_RUNTIME_CONFIG,
  DEFAULT_DC_RUNTIME_CONFIG,
  DEFAULT_DOS_RUNTIME_CONFIG,
  DEFAULT_FMTOWNS_RUNTIME_CONFIG,
  DEFAULT_GB_RUNTIME_CONFIG,
  DEFAULT_MCD_RUNTIME_CONFIG,
  DEFAULT_MD_RUNTIME_CONFIG,
  DEFAULT_N64_RUNTIME_CONFIG,
  DEFAULT_NDS_RUNTIME_CONFIG,
  DEFAULT_PSP_RUNTIME_CONFIG,
  DEFAULT_PSX_RUNTIME_CONFIG,
  DEFAULT_SATURN_RUNTIME_CONFIG,
  DEFAULT_SNES_RUNTIME_CONFIG,
  detectDosMediaSlot,
  detectFmTownsMediaSlot,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  detectSystemFromMedia,
  DOS_DISPLAY_MAX_HEIGHT,
  DOS_DISPLAY_MAX_WIDTH,
  DOS_FIRMWARE_KEYS,
  DOS_FIRMWARE_SIZES,
  DOS_MEDIA_SLOT,
  FMTOWNS_CMOS_SIZE_BYTES,
  FMTOWNS_DISPLAY_HEIGHT,
  FMTOWNS_DISPLAY_WIDTH,
  FMTOWNS_FIRMWARE_KEYS,
  FMTOWNS_FIRMWARE_SIZES,
  FMTOWNS_MEDIA_SLOT,
  MCD_BIOS_SIZE_BYTES,
  MCD_BRAM_CART_SIZE_BYTES,
  MCD_BRAM_INT_SIZE_BYTES,
  MCD_DISPLAY_MAX_HEIGHT,
  MCD_DISPLAY_WIDTH,
  MCD_FIRMWARE_KEYS,
  MCD_MEDIA_SLOT,
  MCD_NTSC_FPS,
  MCD_PAL_FPS,
  SYSTEM_SLUGS,
  SystemId,
  systemIdFromSlug,
  systemSlugFromId,
  type DosRuntimeConfig,
  type FmTownsRuntimeConfig,
  type McdRuntimeConfig,
} from "../src/abi/types.js";
import {
  WasmHybridCore,
  type WasmBridgeMachineInstance,
} from "../src/abi/wasm-loader.js";
import {
  DOS_KEYBOARD_COLS,
  DOS_KEYBOARD_ROWS,
  DOS_SCAN_CODE,
  getDosLayoutDisplayName,
  getDosLayoutHint,
  isDosMatrixKeyCode,
  mapKeyboardCodeToDosMatrix,
  writePressedCodesToDosMatrix,
} from "../src/input/dos-keyboard.js";
import {
  FMTOWNS_KEYBOARD_COLS,
  FMTOWNS_KEYBOARD_ROWS,
  FMTOWNS_SCAN_CODE,
  getFmTownsLayoutDisplayName,
  getFmTownsLayoutHint,
  isFmTownsMatrixKeyCode,
  mapKeyboardCodeToFmTownsMatrix,
  writePressedCodesToFmTownsMatrix,
} from "../src/input/fmtowns-keyboard.js";
import { InputManager } from "../src/input/input-manager.js";
import {
  deriveVirtualPadLayout,
  renderVirtualPadSvgMarkup,
} from "../src/input/virtual-pad-svg.js";
import {
  computeDisplayViewport,
  createCalibrationForSystem,
  describeDosDisplayMode,
  describeFmTownsDisplayMode,
  describeFramePresentation,
  describeMcdDisplayMode,
  FMTOWNS_SCANLINE_15KHZ_PARAMS,
  FMTOWNS_SCANLINE_31KHZ_PARAMS,
  resolveLogicalDisplaySize,
  resolveMcdNativeFps,
} from "../src/renderer/calibration.js";
import {
  LocalServerCore,
  SERVER_INLINE_MEDIA_LIMIT_BYTES,
  type ServerWebSocketLike,
} from "../src/server/local-server-core.js";
import {
  decodeServerMessage,
  encodeAuthOk,
  encodeControlResp,
  ServerMsgType,
  type ServerControlReqPayload,
} from "../src/server/protocol.js";
import { WorkerBlockStorageBridge } from "../src/storage/block-storage.js";
import {
  CowOverlayPersistenceStore,
  isValidWcovOverlay,
} from "../src/storage/cow-overlay.js";
import {
  OpfsLockManager,
  type OpfsLockChannelLike,
} from "../src/storage/opfs-lock.js";
import {
  createFormattedFmTownsCmos,
  createFormattedMcdBram,
  dosCowOverlayKey,
  fmtownsCowOverlayKey,
  getDosFirmwareSlotHint,
  getFmTownsFirmwareSlotHint,
  getMcdFirmwareSlotHint,
  inspectDosMediaHeader,
  inspectFmTownsMediaHeader,
  inspectMcdMediaHeader,
  MCD_BRAM_FORMAT_MAGIC,
  OpfsStore,
  validateDosFirmwareBytes,
  validateFmTownsFirmwareBytes,
  validateMcdFirmwareBytes,
} from "../src/storage/opfs-store.js";
import {
  DOS_HLE_BIOS_BADGE,
  FMTOWNS_HLE_BIOS_BADGE,
  formatDosFirmwareStatus,
  formatFmTownsFirmwareStatus,
  formatMcdFirmwareStatus,
  getDosFirmwareSlots,
  getFirmwareSlotSizeHint,
  getFmTownsFirmwareSlots,
  getMcdFirmwareSlots,
  MCD_HLE_BIOS_BADGE,
} from "../src/ui/firmware-registry.js";
import {
  buildDosServerConfigPayload,
  buildFmTownsServerConfigPayload,
  buildMcdServerConfigPayload,
  createInitialFmTownsCmosSlotEntry,
  createInitialMcdBramSlotEntries,
  DOS_CONFIG_STORAGE_KEY,
  FMTOWNS_CMOS_LOCK_KEY,
  FMTOWNS_CONFIG_STORAGE_KEY,
  fmtownsCmosFilename,
  formatDosCowStatsSummary,
  formatFmTownsCowStatsSummary,
  getGlobalSystemSaveLockKey,
  getKeyboardCaptureReleaseHint,
  isDedicatedSaveNamespaceMediaSlot,
  MCD_BRAM_LOCK_KEY,
  MCD_CONFIG_STORAGE_KEY,
  mcdCartBramFilename,
  mcdInternalBramFilename,
  resolveBatteryFlushFilename,
  resolveDosRuntimeConfig,
  resolveFmTownsRuntimeConfig,
  resolveGlobalShortcut,
  resolveLocalServerDiscSwapSlot,
  resolveMcdRuntimeConfig,
  resolveSystemCalibrationConfig,
  sanitizeLocalServerConfigPatch,
  shouldAllowPinningMediaFile,
  shouldFlushMediaSlotInBatteryPass,
  shouldHardResetOnMediaMount,
  shouldKeepActiveSystemForSharedOpticalMedia,
  shouldLoadPerGameBatteryFileOnMediaMount,
  shouldResetAfterOpfsFirmwareAutoMount,
} from "../src/ui/shell-policy.js";
import { partitionDroppedMediaFiles } from "../src/worker/dc-control.js";
import {
  dispatchDosControlMessage,
  flushDosCowOverlayToOpfs,
  hasDosTelemetryChanged,
  mountDosCueBundle,
  recommendedDosRewindStride,
  resetDosCowOverlayInOpfs,
  restoreDosCowOverlayFromOpfs,
  shouldPollDosFrameTelemetry,
  swapDosDiscBytes,
} from "../src/worker/dos-control.js";
import {
  dispatchFmTownsControlMessage,
  flushFmTownsCowOverlayToOpfs,
  hasFmTownsTelemetryChanged,
  mountFmTownsCueBundle,
  recommendedFmTownsRewindStride,
  resetFmTownsCowOverlayInOpfs,
  restoreFmTownsCowOverlayFromOpfs,
  shouldPollFmTownsFrameTelemetry,
  swapFmTownsDiscBytes,
} from "../src/worker/fmtowns-control.js";
import {
  dispatchMcdControlMessage,
  mountMcdCueBundle,
  recommendedMcdRewindStride,
  swapMcdDiscBytes,
} from "../src/worker/mcd-control.js";
import { shouldOpenPinnedBlockDeviceWritable } from "../src/worker/pc98-control.js";
import { matchCueTrackFiles } from "../src/worker/saturn-control.js";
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
          sessionToken: "sess-p19",
          hostKind: "rust-cli",
          gpuBackend: "wgpu-metal",
          jitBackend: "cranelift",
          availableSystems: ["dos", "fmtowns", "mcd"],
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

function createFakeFile(name: string, content: Uint8Array | string): File {
  const bytes =
    typeof content === "string" ? new TextEncoder().encode(content) : content;
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return {
    name,
    size: copy.byteLength,
    type: "application/octet-stream",
    lastModified: Date.now(),
    arrayBuffer: async () => copy.buffer,
    text: async () => new TextDecoder().decode(copy),
    slice: (start = 0, end = copy.byteLength) =>
      createFakeFile(name, copy.subarray(start, end)) as unknown as Blob,
  } as unknown as File;
}

function createMinimalWasmBridge(
  slug: "dos" | "fmtowns" | "mcd",
  overrides: Partial<WasmBridgeMachineInstance> = {},
): {
  bridge: WasmBridgeMachineInstance;
  memory: WebAssembly.Memory;
  calls: Array<{ method: string; args: unknown[] }>;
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
      return new Uint8Array([1, 2, 3, 4]);
    },
    import_cow_overlay: (slotId: number, bytes: Uint8Array) =>
      rec("import_cow_overlay", slotId, bytes.byteLength),
    export_cow_overlay: (slotId: number) => {
      rec("export_cow_overlay", slotId);
      return new Uint8Array([0x57, 0x43, 0x4f, 0x56, 1, 0, 0, 0]);
    },
    mount_host_media: (slotId: number, handle: number, byteLen: number, writable: boolean) =>
      rec("mount_host_media", slotId, handle, byteLen, writable),
    mount_cue_track: (name: string, bytes: Uint8Array) =>
      rec("mount_cue_track", name, bytes.byteLength),
    load_cue_manifest: (cueText: string) => rec("load_cue_manifest", cueText),
    swap_disc: (bytes: Uint8Array, writable?: boolean) =>
      rec("swap_disc", bytes.byteLength, writable),
    swap_host_disc: (handle: number, byteLen: number) =>
      rec("swap_host_disc", handle, byteLen),
    set_use_wasm_jit: (enabled: boolean) => rec("set_use_wasm_jit", enabled),
    ...overrides,
  };
  return { bridge, memory, calls };
}

// ============================================================================
// 1. Package.json, WASM README, Locked SystemIds & SystemDescriptors
// ============================================================================

test("Phase 19 package.json enforces zero runtime dependencies, build:wasm:{dos,fmtowns,mcd} & README entries", () => {
  const pkg = JSON.parse(readFileSync(resolve(WEB_ROOT, "package.json"), "utf8")) as {
    dependencies?: Record<string, string>;
    scripts?: Record<string, string>;
  };
  assert.deepEqual(pkg.dependencies ?? {}, {});
  for (const slug of ["dos", "fmtowns", "mcd"] as const) {
    const script = pkg.scripts?.[`build:wasm:${slug}`];
    assert.ok(script, `Missing build:wasm:${slug} script`);
    assert.ok(script.includes(`wasmulator-${slug}.wasm`));
    assert.ok(script.includes("wasm32-unknown-unknown"));
    assert.ok(script.includes("simd128"));
  }

  const readme = readFileSync(resolve(WEB_ROOT, "public/wasm/README.md"), "utf8");
  assert.ok(readme.includes("wasmulator-dos.wasm"));
  assert.ok(readme.includes("wasmulator-fmtowns.wasm"));
  assert.ok(readme.includes("wasmulator-mcd.wasm"));

  // Ensure app-shell rom-input preserves PC-98 substring while adding Phase 19 extensions
  const appShellSrc = readFileSync(resolve(WEB_ROOT, "src/ui/app-shell.ts"), "utf8");
  assert.ok(
    appShellSrc.includes(".d98,.fdi,.hdm,.nfd,.xdf,.flp,.hdi,.nhd,.thd"),
    "rom-input accept must preserve existing PC-98 substring",
  );
  assert.ok(
    appShellSrc.includes(",.exe,.com,.ima,.img,.vhd,.hd0,.cmos,.brm"),
    "rom-input accept must append Phase 19 extensions",
  );
});

test("Locked Phase 19 SystemIds (dos=23, fmtowns=24, mcd=31), SYSTEM_SLUGS & SystemDescriptors", () => {
  assert.equal(SystemId.Dos, 23);
  assert.equal(SystemId.FmTowns, 24);
  assert.equal(SystemId.Mcd, 31);
  assert.equal(systemIdFromSlug("dos"), 23);
  assert.equal(systemIdFromSlug("fmtowns"), 24);
  assert.equal(systemIdFromSlug("mcd"), 31);
  assert.equal(systemSlugFromId(23), "dos");
  assert.equal(systemSlugFromId(24), "fmtowns");
  assert.equal(systemSlugFromId(31), "mcd");
  assert.ok(SYSTEM_SLUGS.includes("dos"));
  assert.ok(SYSTEM_SLUGS.includes("fmtowns"));
  assert.ok(SYSTEM_SLUGS.includes("mcd"));

  // Default WASM JIT MUST be false per project policy
  assert.equal(DEFAULT_DOS_RUNTIME_CONFIG.useWasmJit, false);
  assert.equal(DEFAULT_FMTOWNS_RUNTIME_CONFIG.useWasmJit, false);
  assert.equal(resolveDosRuntimeConfig(null).useWasmJit, false);
  assert.equal(resolveFmTownsRuntimeConfig(null).useWasmJit, false);
  assert.equal(resolveMcdRuntimeConfig(null).bramCartEnabled, true);

  const dosDesc = createSystemDescriptor("dos");
  assert.equal(dosDesc.id, SystemId.Dos);
  assert.equal(dosDesc.supportsGpu3d, false);
  assert.equal(dosDesc.displays[0]!.maxWidth, DOS_DISPLAY_MAX_WIDTH);
  assert.equal(dosDesc.displays[0]!.maxHeight, DOS_DISPLAY_MAX_HEIGHT);
  assert.equal(dosDesc.mediaSlots.length, 5);
  assert.equal(dosDesc.firmwareSlots.length, 2);
  assert.ok(dosDesc.firmwareSlots.every((f) => !f.required));
  assert.ok(dosDesc.inputPorts.some((p) => p.device.kind === "keyboard-matrix"));
  assert.ok(dosDesc.inputPorts.some((p) => p.device.kind === "pointer"));
  assert.ok(dosDesc.inputPorts.some((p) => p.device.kind === "gamepad"));

  const fmDesc = createSystemDescriptor("fmtowns");
  assert.equal(fmDesc.id, SystemId.FmTowns);
  assert.equal(fmDesc.supportsGpu3d, false);
  assert.equal(fmDesc.displays[0]!.maxWidth, FMTOWNS_DISPLAY_WIDTH);
  assert.equal(fmDesc.displays[0]!.maxHeight, FMTOWNS_DISPLAY_HEIGHT);
  assert.equal(fmDesc.mediaSlots.length, 5);
  assert.equal(fmDesc.firmwareSlots.length, 4);
  assert.ok(fmDesc.firmwareSlots.every((f) => !f.required));
  assert.ok(fmDesc.inputPorts.some((p) => p.device.kind === "keyboard-matrix"));
  assert.ok(fmDesc.inputPorts.some((p) => p.device.kind === "pointer"));
  assert.ok(fmDesc.inputPorts.some((p) => p.device.kind === "gamepad"));

  const mcdDesc = createSystemDescriptor("mcd");
  assert.equal(mcdDesc.id, SystemId.Mcd);
  assert.equal(mcdDesc.supportsGpu3d, false);
  assert.equal(mcdDesc.displays[0]!.maxWidth, MCD_DISPLAY_WIDTH);
  assert.equal(mcdDesc.displays[0]!.maxHeight, MCD_DISPLAY_MAX_HEIGHT);
  assert.equal(mcdDesc.mediaSlots.length, 3);
  assert.equal(mcdDesc.firmwareSlots.length, 3);
  assert.ok(mcdDesc.firmwareSlots.every((f) => !f.required));
  assert.equal(mcdDesc.inputPorts.filter((p) => p.device.kind === "gamepad").length, 4);
});

// ============================================================================
// 2. Display Calibration, Scanlines & NTSC/PAL Timing
// ============================================================================

test("Phase 19 display calibration (4:3 DAR), FM Towns 15/31 kHz scanlines & MCD NTSC/PAL timing", () => {
  const dosCal = createCalibrationForSystem("dos");
  assert.equal(dosCal.parMode, "4:3");
  assert.equal(dosCal.overscanCrop, false);
  const dosVp320 = computeDisplayViewport(320, 200, 1280, 960, dosCal);
  assert.ok(Math.abs(dosVp320.width / dosVp320.height - 4 / 3) < 0.02);
  assert.ok(
    /CGA/i.test(describeDosDisplayMode(320, 200, { profile: "pcxt8086", cgaComposite: true }).label),
  );
  assert.ok(
    /640×480/i.test(
      describeDosDisplayMode(640, 480, { profile: "pc386dx", cgaComposite: false }).label,
    ),
  );

  const fmCal = createCalibrationForSystem("fmtowns");
  assert.equal(fmCal.parMode, "4:3");
  assert.equal(FMTOWNS_SCANLINE_15KHZ_PARAMS.length, 4);
  assert.equal(FMTOWNS_SCANLINE_31KHZ_PARAMS.length, 4);
  assert.ok(FMTOWNS_SCANLINE_15KHZ_PARAMS[1] > FMTOWNS_SCANLINE_31KHZ_PARAMS[1]);
  assert.ok(
    /31 kHz/i.test(describeFmTownsDisplayMode(640, 480, { scanlineMode: "31khz" }).label),
  );
  assert.ok(
    /15 kHz/i.test(describeFmTownsDisplayMode(320, 240, { scanlineMode: "15khz" }).label),
  );

  const mcdCal = createCalibrationForSystem("mcd");
  assert.equal(mcdCal.parMode, "4:3");
  assert.equal(mcdCal.deinterlace, "weave");
  assert.deepEqual(resolveMcdNativeFps("auto"), MCD_NTSC_FPS);
  assert.deepEqual(resolveMcdNativeFps("jp"), MCD_NTSC_FPS);
  assert.deepEqual(resolveMcdNativeFps("us"), MCD_NTSC_FPS);
  assert.deepEqual(resolveMcdNativeFps("eu"), MCD_PAL_FPS);
  assert.ok(
    /Bob/i.test(
      describeMcdDisplayMode(320, 448, { deinterlace: "bob", compositeBlend: true }).label,
    ),
  );
  assert.ok(
    /Composite Blend/i.test(
      describeMcdDisplayMode(320, 224, { deinterlace: "weave", compositeBlend: true }).label,
    ),
  );

  const resolvedMcdCal = resolveSystemCalibrationConfig("mcd", null, {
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
    mcdConfig: {
      ...DEFAULT_MCD_RUNTIME_CONFIG,
      videoOptions: { deinterlace: "bob", compositeBlend: true },
    },
  });
  assert.equal(resolvedMcdCal.deinterlace, "bob");
});

// ============================================================================
// 3. Media Detection, Size-Aware Slot Routing & Multi-File .cue+.bin Guard
// ============================================================================

test("Media auto-detection, header inspection, size-aware slot routing & .cue+.bin multi-file drop-in", () => {
  // MCD disc header at offset 0 and raw Mode 1 offset 0x10
  const mcdIso = new Uint8Array(512);
  mcdIso.set(new TextEncoder().encode("SEGADISCSYSTEM  "), 0);
  mcdIso.set(new TextEncoder().encode("SONIC CD TEST                                   "), 0x120);
  mcdIso.set(new TextEncoder().encode("U               "), 0x1f0);
  assert.equal(detectSystemFromMedia("sonic.iso", mcdIso), "mcd");
  const mcdIsoInfo = inspectMcdMediaHeader("sonic.iso", mcdIso);
  assert.equal(mcdIsoInfo.hasSegaDiscHeader, true);
  assert.equal(mcdIsoInfo.format, "cdrom");
  assert.equal(mcdIsoInfo.regionHint, "us");

  const mcdRawBin = new Uint8Array(512);
  mcdRawBin.set(new TextEncoder().encode("SEGABOOTDISC    "), 16);
  assert.equal(detectSystemFromMedia("track01.bin", mcdRawBin), "mcd");
  assert.equal(inspectMcdMediaHeader("track01.bin", mcdRawBin).hasSegaDiscHeader, true);

  // FM Towns ISO9660 PVD at sector 16 (offset 0x8000)
  const fmIso = new Uint8Array(0x8200);
  fmIso[0x8000] = 0x01;
  fmIso.set(new TextEncoder().encode("CD001"), 0x8001);
  fmIso.set(new TextEncoder().encode("FM TOWNS SYSTEM"), 0x8008);
  fmIso.set(new TextEncoder().encode("TOWNS_TEST_VOL"), 0x8028);
  assert.equal(detectSystemFromMedia("game.iso", fmIso), "fmtowns");
  const fmInfo = inspectFmTownsMediaHeader("game.iso", fmIso);
  assert.equal(fmInfo.format, "cdrom");
  assert.equal(fmInfo.hasIso9660Pvd, true);

  // DOS MZ .exe and VHD conectix header
  const dosExe = new Uint8Array(256);
  dosExe[0] = 0x4d; // 'M'
  dosExe[1] = 0x5a; // 'Z'
  assert.equal(detectSystemFromMedia("demo.exe", dosExe), "dos");
  assert.equal(detectSystemFromFilename("prog.com"), "dos");
  assert.equal(detectSystemFromFilename("boot.ima"), "dos");
  assert.equal(detectSystemFromFilename("diskc.vhd"), "dos");
  assert.equal(inspectDosMediaHeader("demo.exe", dosExe).format, "exe");
  assert.equal(inspectDosMediaHeader("demo.exe", dosExe).hasMzHeader, true);

  const vhdHeader = new Uint8Array(512);
  vhdHeader.set(new TextEncoder().encode("conectix"), 0);
  assert.equal(detectSystemFromMedia("drivec.img", vhdHeader), "dos");
  assert.equal(inspectDosMediaHeader("drivec.vhd", vhdHeader).format, "hdd");
  assert.equal(inspectDosMediaHeader("drivec.vhd", vhdHeader).hasVhdSignature, true);

  // FM Towns .hd0 extension
  assert.equal(detectSystemFromFilename("scsi.hd0"), "fmtowns");

  // Size-aware DOS slot routing: <=4 MiB .img -> FDD_A/B; >4 MiB .img -> HDD_C
  assert.equal(
    detectMediaSlotForFilename("dos", "disk1.img", new Set(), 1_474_560),
    DOS_MEDIA_SLOT.FDD_A,
  );
  assert.equal(
    detectMediaSlotForFilename("dos", "disk2.img", new Set([DOS_MEDIA_SLOT.FDD_A]), 1_474_560),
    DOS_MEDIA_SLOT.FDD_B,
  );
  assert.equal(
    detectMediaSlotForFilename("dos", "harddrive.img", new Set(), 20 * 1024 * 1024),
    DOS_MEDIA_SLOT.HDD_C,
  );
  assert.equal(detectDosMediaSlot("dos_c.vhd"), DOS_MEDIA_SLOT.HDD_C);
  assert.equal(detectDosMediaSlot("doom.exe"), DOS_MEDIA_SLOT.EXEC);
  assert.equal(detectDosMediaSlot("disc.cue"), DOS_MEDIA_SLOT.CDROM);

  // Size-aware FM Towns slot routing: <=2 MiB .bin -> FDD0/FDD1; >2 MiB .bin -> CDROM
  assert.equal(
    detectMediaSlotForFilename("fmtowns", "boot.bin", new Set(), 1_261_568),
    FMTOWNS_MEDIA_SLOT.FDD0,
  );
  assert.equal(
    detectMediaSlotForFilename(
      "fmtowns",
      "disk2.bin",
      new Set([FMTOWNS_MEDIA_SLOT.FDD0]),
      1_261_568,
    ),
    FMTOWNS_MEDIA_SLOT.FDD1,
  );
  assert.equal(
    detectMediaSlotForFilename("fmtowns", "game_track01.bin", new Set(), 32 * 1024 * 1024),
    FMTOWNS_MEDIA_SLOT.CDROM,
  );
  assert.equal(detectFmTownsMediaSlot("system.hdi"), FMTOWNS_MEDIA_SLOT.HDD0);
  assert.equal(detectFmTownsMediaSlot("towns.cmos"), FMTOWNS_MEDIA_SLOT.CMOS);

  // Mega-CD slot routing
  assert.equal(detectMediaSlotForFilename("mcd", "game.cue"), MCD_MEDIA_SLOT.DISC);
  assert.equal(detectMediaSlotForFilename("mcd", "game.chd"), MCD_MEDIA_SLOT.DISC);
  assert.equal(detectMediaSlotForFilename("mcd", "game.m3u"), MCD_MEDIA_SLOT.DISC);
  assert.equal(detectMediaSlotForFilename("mcd", "mcd-bram-int.brm"), MCD_MEDIA_SLOT.BRAM_INTERNAL);
  assert.equal(detectMediaSlotForFilename("mcd", "mcd-bram-cart.brm"), MCD_MEDIA_SLOT.BRAM_CART);

  // Shared optical media guard keeps active Phase 19 system on generic .cue/.chd/.iso
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("dos", "psx", "cdrom.cue"), true);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("fmtowns", "psx", "towns.chd"), true);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("mcd", "psx", "mcd.cue"), true);
  // Explicit MCD signature switches away from another system
  assert.equal(
    shouldKeepActiveSystemForSharedOpticalMedia("fmtowns", "mcd", "sonic.iso", mcdIso),
    false,
  );

  // Multi-file .cue + .bin partitioning for dos, fmtowns, mcd
  const cueFile = createFakeFile(
    "disc.cue",
    'FILE "track01.bin" BINARY\n  TRACK 01 MODE1/2352\n    INDEX 01 00:00:00\n',
  );
  const binFile = createFakeFile("track01.bin", new Uint8Array(2352));
  assert.equal(partitionDroppedMediaFiles([cueFile, binFile], "dos")?.kind, "dos-cue-bundle");
  assert.equal(
    partitionDroppedMediaFiles([cueFile, binFile], "fmtowns")?.kind,
    "fmtowns-cue-bundle",
  );
  assert.equal(partitionDroppedMediaFiles([cueFile, binFile], "mcd")?.kind, "mcd-cue-bundle");

  // Standalone .cue without companion tracks is flagged as missing required track
  const standaloneMatch = matchCueTrackFiles(
    'FILE "track01.bin" BINARY\n  TRACK 01 MODE1/2352\n    INDEX 01 00:00:00\n',
    [],
  );
  assert.deepEqual(standaloneMatch.missingRequired, ["track01.bin"]);
  assert.equal(standaloneMatch.matched.length, 0);
});

// ============================================================================
// 4. Input Matrices, Mouse, Joysticks, Pads, Shortcuts & Neutral MIT SVGs
// ============================================================================

test("DOS 128-key XT/AT matrix + 3-btn mouse + 2P Gameport, FM Towns JIS matrix + Towns Pad + Bus Mouse, MCD 3/6-btn pads & neutral SVGs", () => {
  // DOS keyboard matrix (16x8 XT/AT Set 1)
  assert.equal(DOS_KEYBOARD_ROWS, 16);
  assert.equal(DOS_KEYBOARD_COLS, 8);
  assert.equal(isDosMatrixKeyCode("KeyA", "intl"), true);
  assert.equal(isDosMatrixKeyCode("F5", "intl"), true);
  assert.equal(isDosMatrixKeyCode("IntlRo", "jis"), true);
  assert.ok(getDosLayoutDisplayName("intl").length > 0);
  assert.ok(getDosLayoutHint("jis").length > 0);

  const dosMatrix = new Uint8Array(16);
  writePressedCodesToDosMatrix(["KeyA", "Enter", "Space", "F10"], "intl", dosMatrix);
  const keyAPos = mapKeyboardCodeToDosMatrix("KeyA", "intl")!;
  assert.equal(keyAPos.scanCode, DOS_SCAN_CODE.A);
  assert.ok((dosMatrix[keyAPos.row]! & (1 << keyAPos.col)) !== 0);

  // DOS InputManager: capture, Shift+Esc exit, F5 passthrough, F6 quick-save, 3-btn mouse, Gameport
  const dosInput = new InputManager(createSystemDescriptor("dos"));
  assert.equal(dosInput.hasKeyboardMatrix(), true);
  assert.equal(dosInput.hasRelativePointer(), true);
  assert.ok(getKeyboardCaptureReleaseHint("dos").includes("Shift+Esc"));
  assert.equal(resolveGlobalShortcut("F5", true, false, "dos"), null);
  assert.equal(resolveGlobalShortcut("F6", true, false, "dos"), "quick-save");
  assert.equal(resolveGlobalShortcut("F7", true, false, "dos"), "quick-load");

  dosInput.setKeyboardCapture(true);
  dosInput.setPointerLockActive(true);
  dosInput.setVirtualButton("A", true);
  dosInput.setVirtualAnalog(0.5, -0.5);
  const dosPacked = dosInput.samplePacked();
  assert.equal(dosPacked.byteLength, INPUT_FRAME_BYTES);
  const dosUnpacked = unpackInputFrame(dosPacked);
  assert.ok((dosUnpacked.padButtons[0]! & PAD_BIT.A) !== 0);
  assert.ok(dosUnpacked.padAxes[0]![0]! > 0);
  assert.ok(dosUnpacked.padAxes[0]![1]! < 0);
  assert.ok((dosUnpacked.pointerFlags & POINTER_FLAG.ACTIVE) !== 0);
  assert.ok((dosUnpacked.pointerFlags & POINTER_FLAG.RELATIVE) !== 0);

  // FM Towns keyboard matrix (16x8 JIS/Intl, PF1..PF20, Kana/Kanji)
  assert.equal(FMTOWNS_KEYBOARD_ROWS, 16);
  assert.equal(FMTOWNS_KEYBOARD_COLS, 8);
  assert.equal(isFmTownsMatrixKeyCode("KeyA", "jis"), true);
  assert.equal(isFmTownsMatrixKeyCode("F10", "jis"), true);
  assert.equal(isFmTownsMatrixKeyCode("KanaMode", "jis"), true);
  assert.ok(getFmTownsLayoutDisplayName("jis").length > 0);
  assert.ok(getFmTownsLayoutHint("intl").length > 0);
  assert.ok(getKeyboardCaptureReleaseHint("fmtowns").includes("Shift+Esc"));
  assert.equal(resolveGlobalShortcut("F5", true, false, "fmtowns"), null);
  assert.equal(resolveGlobalShortcut("F6", true, false, "fmtowns"), "quick-save");

  const fmMatrix = new Uint8Array(16);
  writePressedCodesToFmTownsMatrix(["KeyZ", "Enter", "F1", "KanaMode"], "jis", fmMatrix);
  const fmKeyZ = mapKeyboardCodeToFmTownsMatrix("KeyZ", "jis")!;
  assert.equal(fmKeyZ.scanCode, FMTOWNS_SCAN_CODE.Z);
  assert.ok((fmMatrix[fmKeyZ.row]! & (1 << fmKeyZ.col)) !== 0);

  // Verify frame keyboard matrix bit round-trip
  const frame = createEmptyInputFrame();
  frame.keyboardMatrix.set(fmMatrix);
  const unpacked = unpackInputFrame(packToNewBuf(frame));
  assert.equal(isMatrixKeyPressedInFrame(unpacked, fmKeyZ.row, fmKeyZ.col), true);

  // Neutral MIT SVG virtual touch pads for dos, fmtowns, mcd (3-btn & 6-btn)
  const forbiddenTrademarks = /microsoft|ibm|fujitsu|sega|genesis|nintendo|sony/i;
  for (const [slug, opts] of [
    ["dos", {}],
    ["fmtowns", {}],
    ["mcd", { mcdPadMode: "3button" as const }],
    ["mcd", { mcdPadMode: "6button" as const }],
  ] as const) {
    const desc = createSystemDescriptor(slug);
    const layout = deriveVirtualPadLayout(desc, opts);
    assert.ok(layout.actionButtons.length >= 2);
    const svg = renderVirtualPadSvgMarkup(desc, opts);
    assert.ok(/<svg\b/.test(svg));
    assert.ok(
      !forbiddenTrademarks.test(svg),
      `Virtual pad SVG for ${slug} must not contain proprietary trademarks`,
    );
  }
  const mcd3 = deriveVirtualPadLayout(createSystemDescriptor("mcd"), { mcdPadMode: "3button" });
  const mcd6 = deriveVirtualPadLayout(createSystemDescriptor("mcd"), { mcdPadMode: "6button" });
  assert.equal(mcd3.actionButtons.length, 3);
  assert.equal(mcd6.actionButtons.length, 6);
});

// ============================================================================
// 5. CoW OPFS HDD (WCOV) Persistence, Multi-Tab Lock Guard & Telemetry
// ============================================================================

test("DOS HDD_C & FM Towns HDD0 CoW OPFS (WCOV) save/restore/reset, corrupt fallback, multi-tab lock & immutable base guard", async () => {
  // Pinned base HDDs MUST remain strictly read-only for both dos and fmtowns
  assert.equal(shouldOpenPinnedBlockDeviceWritable("dos", DOS_MEDIA_SLOT.HDD_C, true), false);
  assert.equal(
    shouldOpenPinnedBlockDeviceWritable("fmtowns", FMTOWNS_MEDIA_SLOT.HDD0, true),
    false,
  );
  assert.equal(shouldOpenPinnedBlockDeviceWritable("dos", DOS_MEDIA_SLOT.FDD_A, true), true);
  assert.equal(shouldOpenPinnedBlockDeviceWritable("fmtowns", FMTOWNS_MEDIA_SLOT.FDD0, true), true);

  // --- MS-DOS CoW HDD C: round-trip ---
  const dosOpfs = new OpfsStore();
  await dosOpfs.init();
  const dosCore = new MockCore("dos");
  const baseHdd = new Uint8Array(64 * 1024);
  baseHdd.fill(0x55);
  dosCore.mountMedia(DOS_MEDIA_SLOT.HDD_C, "msdos622.img", baseHdd, baseHdd.byteLength, true);
  assert.equal(dosCore.writeMediaSectorByte(DOS_MEDIA_SLOT.HDD_C, 512, 0xaa), true);
  assert.equal(dosCore.writeMediaSectorByte(DOS_MEDIA_SLOT.HDD_C, 4096 + 16, 0xbb), true);

  const dosOverlay = dosCore.exportCowOverlay(DOS_MEDIA_SLOT.HDD_C);
  assert.ok(dosOverlay && isValidWcovOverlay(dosOverlay), "DOS exportCowOverlay must emit WCOV");

  const dosFlush = await flushDosCowOverlayToOpfs(dosCore, dosOpfs, "msdos622.img", false);
  assert.equal(dosFlush.flushed, true);
  assert.equal(dosFlush.key, dosCowOverlayKey("msdos622.img"));
  assert.ok(dosFlush.bytesWritten > 0);

  // Read-only conflict blocks flush and reset
  const dosBlockedFlush = await flushDosCowOverlayToOpfs(dosCore, dosOpfs, "msdos622.img", true);
  assert.equal(dosBlockedFlush.flushed, false);
  assert.equal(dosBlockedFlush.readOnlyBlocked, true);
  const dosBlockedReset = await resetDosCowOverlayInOpfs(dosCore, dosOpfs, "msdos622.img", true);
  assert.equal(dosBlockedReset.reset, false);
  assert.equal(dosBlockedReset.readOnlyBlocked, true);

  // Restore into a fresh core instance
  const dosCore2 = new MockCore("dos");
  dosCore2.mountMedia(DOS_MEDIA_SLOT.HDD_C, "msdos622.img", baseHdd, baseHdd.byteLength, true);
  const dosRestore = await restoreDosCowOverlayFromOpfs(dosCore2, dosOpfs, "msdos622.img");
  assert.equal(dosRestore.restored, true);
  assert.ok((dosRestore.stats?.dirtyBlocks ?? 0) >= 1);
  assert.ok(/dirty blk/i.test(formatDosCowStatsSummary(dosRestore.stats)));

  // Corrupt WCOV gracefully falls back with warning
  await dosOpfs.writeCowOverlay(dosCowOverlayKey("corrupt.vhd"), new Uint8Array([0, 1, 2, 3]));
  const dosCorrupt = await restoreDosCowOverlayFromOpfs(dosCore2, dosOpfs, "corrupt.vhd");
  assert.equal(dosCorrupt.restored, false);
  assert.ok(dosCorrupt.warning && dosCorrupt.warning.length > 0);

  // Reset clears OPFS overlay
  const dosReset = await resetDosCowOverlayInOpfs(dosCore2, dosOpfs, "msdos622.img", false);
  assert.equal(dosReset.reset, true);
  assert.equal(await dosOpfs.readCowOverlay(dosCowOverlayKey("msdos622.img")), null);

  // Telemetry cadence helpers
  assert.deepEqual(shouldPollDosFrameTelemetry(15, false, true), { pollCow: true, pollJit: true });
  assert.deepEqual(shouldPollDosFrameTelemetry(15, false, false), { pollCow: false, pollJit: false });
  assert.deepEqual(shouldPollDosFrameTelemetry(7, true, false), { pollCow: true, pollJit: false });
  assert.equal(
    hasDosTelemetryChanged(
      { mounted: true, dirtyBlocks: 0, totalOverlayBytes: 0, baseSizeBytes: 65536 },
      { mounted: true, dirtyBlocks: 1, totalOverlayBytes: 4128, baseSizeBytes: 65536 },
      null,
      null,
    ),
    true,
  );

  // --- FM Towns CoW SCSI HDD0 round-trip + BroadcastChannel multi-tab lock ---
  const fmOpfs = new OpfsStore();
  await fmOpfs.init();
  const fmCore = new MockCore("fmtowns");
  fmCore.mountMedia(FMTOWNS_MEDIA_SLOT.HDD0, "townsos.hdi", baseHdd, baseHdd.byteLength, true);
  assert.equal(fmCore.writeMediaSectorByte(FMTOWNS_MEDIA_SLOT.HDD0, 0, 0xcc), true);
  assert.equal(fmCore.writeMediaSectorByte(FMTOWNS_MEDIA_SLOT.HDD0, 8192 + 4, 0xdd), true);

  const fmFlush = await flushFmTownsCowOverlayToOpfs(fmCore, fmOpfs, "townsos.hdi", false);
  assert.equal(fmFlush.flushed, true);
  assert.equal(fmFlush.key, fmtownsCowOverlayKey("townsos.hdi"));

  const fmCore2 = new MockCore("fmtowns");
  fmCore2.mountMedia(FMTOWNS_MEDIA_SLOT.HDD0, "townsos.hdi", baseHdd, baseHdd.byteLength, true);
  const fmRestore = await restoreFmTownsCowOverlayFromOpfs(fmCore2, fmOpfs, "townsos.hdi");
  assert.equal(fmRestore.restored, true);
  assert.ok(/dirty blk/i.test(formatFmTownsCowStatsSummary(fmRestore.stats)));

  // Multi-tab BroadcastChannel lock conflict prevents second tab from overwriting CoW overlay
  const { chA, chB } = createMockBroadcastChannelPair();
  const locksA = new OpfsLockManager(() => chA, "tab-a");
  const locksB = new OpfsLockManager(() => chB, "tab-b");
  const cowA = new CowOverlayPersistenceStore(
    fmOpfs,
    locksA,
    { exportOverlayBytes: async () => fmCore.exportCowOverlay(FMTOWNS_MEDIA_SLOT.HDD0) },
    50,
  );
  const cowB = new CowOverlayPersistenceStore(
    fmOpfs,
    locksB,
    { exportOverlayBytes: async () => fmCore2.exportCowOverlay(FMTOWNS_MEDIA_SLOT.HDD0) },
    50,
  );
  const attA = await cowA.attach(fmtownsCowOverlayKey("townsos.hdi"));
  const attB = await cowB.attach(fmtownsCowOverlayKey("townsos.hdi"));
  assert.equal(attA.lockState.status, "owned");
  assert.equal(attB.lockState.status, "read-only-conflict");
  assert.equal(cowB.isReadOnly(), true);
  assert.equal(await cowB.flushNow("manual-save"), false);
  await cowA.detach("eject");
  await cowB.detach("eject");

  const fmReset = await resetFmTownsCowOverlayInOpfs(fmCore2, fmOpfs, "townsos.hdi", false);
  assert.equal(fmReset.reset, true);
  assert.equal(await fmOpfs.readCowOverlay(fmtownsCowOverlayKey("townsos.hdi")), null);

  assert.deepEqual(shouldPollFmTownsFrameTelemetry(15, false, true), {
    pollCow: true,
    pollJit: true,
  });
  assert.deepEqual(shouldPollFmTownsFrameTelemetry(7, true, false), {
    pollCow: true,
    pollJit: false,
  });
  assert.equal(
    hasFmTownsTelemetryChanged(
      null,
      { mounted: true, dirtyBlocks: 2, totalOverlayBytes: 8224, baseSizeBytes: 65536 },
      null,
      null,
    ),
    true,
  );
});

// ============================================================================
// 6. Dedicated OPFS CMOS & BRAM Save Persistence Policies
// ============================================================================

test("FM Towns 8 KiB CMOS & Mega-CD 8 KiB + 128 KiB Cart BRAM OPFS persistence & split-brain guards", () => {
  const cmos = createFormattedFmTownsCmos();
  assert.equal(cmos.byteLength, FMTOWNS_CMOS_SIZE_BYTES);
  assert.equal(fmtownsCmosFilename(), "fmtowns-cmos.sav");
  assert.equal(resolveBatteryFlushFilename("fmtowns", "fmtowns-game"), "fmtowns-cmos.sav");
  const cmosSlot = createInitialFmTownsCmosSlotEntry();
  assert.equal(cmosSlot.slotId, FMTOWNS_MEDIA_SLOT.CMOS);
  assert.equal(cmosSlot.opfsKey, "fmtowns-cmos.sav");

  const intBram = createFormattedMcdBram(MCD_BRAM_INT_SIZE_BYTES);
  const cartBram = createFormattedMcdBram(MCD_BRAM_CART_SIZE_BYTES);
  assert.equal(intBram.byteLength, MCD_BRAM_INT_SIZE_BYTES);
  assert.equal(cartBram.byteLength, MCD_BRAM_CART_SIZE_BYTES);
  assert.ok(new TextDecoder().decode(intBram).includes(MCD_BRAM_FORMAT_MAGIC));
  assert.ok(new TextDecoder().decode(cartBram).includes(MCD_BRAM_FORMAT_MAGIC));
  assert.equal(mcdInternalBramFilename(), "mcd-bram-int.brm");
  assert.equal(mcdCartBramFilename(), "mcd-bram-cart.brm");
  assert.equal(resolveBatteryFlushFilename("mcd", "mcd-sonic"), "mcd-bram-int.brm");
  const mcdSlots = createInitialMcdBramSlotEntries();
  assert.equal(mcdSlots.length, 2);
  assert.equal(mcdSlots[0]!.slotId, MCD_MEDIA_SLOT.BRAM_INTERNAL);
  assert.equal(mcdSlots[1]!.slotId, MCD_MEDIA_SLOT.BRAM_CART);

  // Dedicated save namespace guards & no double-flush into floppies
  assert.equal(isDedicatedSaveNamespaceMediaSlot("fmtowns", FMTOWNS_MEDIA_SLOT.CMOS), true);
  assert.equal(isDedicatedSaveNamespaceMediaSlot("mcd", MCD_MEDIA_SLOT.BRAM_INTERNAL), true);
  assert.equal(isDedicatedSaveNamespaceMediaSlot("mcd", MCD_MEDIA_SLOT.BRAM_CART), true);
  assert.equal(shouldLoadPerGameBatteryFileOnMediaMount("dos"), false);
  assert.equal(shouldLoadPerGameBatteryFileOnMediaMount("fmtowns"), false);
  assert.equal(shouldLoadPerGameBatteryFileOnMediaMount("mcd"), false);

  // CoW HDD slots are handled by CowOverlayPersistenceStore, never battery pass
  assert.equal(shouldFlushMediaSlotInBatteryPass("dos", DOS_MEDIA_SLOT.HDD_C, {}), false);
  assert.equal(shouldFlushMediaSlotInBatteryPass("fmtowns", FMTOWNS_MEDIA_SLOT.HDD0, {}), false);
  assert.equal(
    shouldFlushMediaSlotInBatteryPass("fmtowns", FMTOWNS_MEDIA_SLOT.CMOS, {
      flushedFmTownsCmos: true,
    }),
    false,
  );
  assert.equal(
    shouldFlushMediaSlotInBatteryPass("mcd", MCD_MEDIA_SLOT.BRAM_INTERNAL, {
      flushedMcdBramInt: true,
    }),
    false,
  );
  assert.equal(
    shouldFlushMediaSlotInBatteryPass("mcd", MCD_MEDIA_SLOT.BRAM_CART, {
      flushedMcdBramInt: true,
    }),
    true,
  );

  // Pinning & boot reset policies
  assert.equal(shouldAllowPinningMediaFile("dos", DOS_MEDIA_SLOT.CDROM, true), true);
  assert.equal(shouldAllowPinningMediaFile("fmtowns", FMTOWNS_MEDIA_SLOT.CDROM, true), true);
  assert.equal(shouldAllowPinningMediaFile("mcd", MCD_MEDIA_SLOT.DISC, true), true);
  assert.equal(shouldHardResetOnMediaMount("dos", DOS_MEDIA_SLOT.FDD_A, new Set()), true);
  assert.equal(
    shouldHardResetOnMediaMount("dos", DOS_MEDIA_SLOT.FDD_B, new Set([DOS_MEDIA_SLOT.FDD_A])),
    false,
  );
  assert.equal(shouldResetAfterOpfsFirmwareAutoMount("dos", 1), true);
  assert.equal(shouldResetAfterOpfsFirmwareAutoMount("fmtowns", 1), true);
});

// ============================================================================
// 7. Optional BYO Firmware Validation & HLE Badges
// ============================================================================

test("Optional BYO firmware validation & Clean-Room HLE badges for dos, fmtowns & mcd", () => {
  // DOS BYO slots: dos-bios (64/128 KiB), dos-vgabios (32/64 KiB)
  assert.deepEqual([...DOS_FIRMWARE_KEYS], ["dos-bios", "dos-vgabios"]);
  assert.equal(getDosFirmwareSlots().length, 2);
  assert.ok(DOS_HLE_BIOS_BADGE.length > 0);
  assert.ok(getDosFirmwareSlotHint("dos-bios"));
  assert.ok(getFirmwareSlotSizeHint("dos", "dos-vgabios"));
  assert.equal(
    validateDosFirmwareBytes("dos-bios", new Uint8Array(DOS_FIRMWARE_SIZES.BIOS_64K)).ok,
    true,
  );
  assert.equal(
    validateDosFirmwareBytes("dos-bios", new Uint8Array(DOS_FIRMWARE_SIZES.BIOS_128K)).ok,
    true,
  );
  assert.equal(validateDosFirmwareBytes("dos-bios", new Uint8Array(1024)).ok, false);
  assert.equal(
    validateDosFirmwareBytes("dos-vgabios", new Uint8Array(DOS_FIRMWARE_SIZES.VGABIOS_32K)).ok,
    true,
  );
  assert.equal(validateDosFirmwareBytes("dos-vgabios", new Uint8Array(1234)).ok, false);
  assert.equal(formatDosFirmwareStatus(new Set()).mode, "hle");
  assert.equal(formatDosFirmwareStatus(new Set(["dos-bios"])).mode, "byo-partial");
  assert.equal(formatDosFirmwareStatus(new Set(["dos-bios", "dos-vgabios"])).mode, "byo-all");

  // FM Towns BYO slots: fmtowns-sys (256 KiB), fmtowns-dos (512 KiB), fmtowns-f20 (512 KiB), fmtowns-fnt (256 KiB)
  assert.deepEqual([...FMTOWNS_FIRMWARE_KEYS], [
    "fmtowns-sys",
    "fmtowns-dos",
    "fmtowns-f20",
    "fmtowns-fnt",
  ]);
  assert.equal(getFmTownsFirmwareSlots().length, 4);
  assert.ok(FMTOWNS_HLE_BIOS_BADGE.length > 0);
  assert.ok(getFmTownsFirmwareSlotHint("fmtowns-sys"));
  assert.equal(
    validateFmTownsFirmwareBytes("fmtowns-sys", new Uint8Array(FMTOWNS_FIRMWARE_SIZES.SYS)).ok,
    true,
  );
  assert.equal(
    validateFmTownsFirmwareBytes("fmtowns-dos", new Uint8Array(FMTOWNS_FIRMWARE_SIZES.DOS)).ok,
    true,
  );
  assert.equal(
    validateFmTownsFirmwareBytes("fmtowns-f20", new Uint8Array(FMTOWNS_FIRMWARE_SIZES.F20)).ok,
    true,
  );
  assert.equal(
    validateFmTownsFirmwareBytes("fmtowns-fnt", new Uint8Array(FMTOWNS_FIRMWARE_SIZES.FNT)).ok,
    true,
  );
  assert.equal(validateFmTownsFirmwareBytes("fmtowns-sys", new Uint8Array(4096)).ok, false);
  assert.equal(formatFmTownsFirmwareStatus(new Set()).mode, "hle");
  assert.equal(formatFmTownsFirmwareStatus(new Set(["fmtowns-sys"])).mode, "byo-partial");

  // Mega-CD BYO slots: mcd-bios-jp/us/eu (128 KiB each)
  assert.deepEqual([...MCD_FIRMWARE_KEYS], ["mcd-bios-jp", "mcd-bios-us", "mcd-bios-eu"]);
  assert.equal(getMcdFirmwareSlots().length, 3);
  assert.ok(MCD_HLE_BIOS_BADGE.length > 0);
  assert.ok(getMcdFirmwareSlotHint("mcd-bios-us"));
  for (const key of MCD_FIRMWARE_KEYS) {
    assert.equal(validateMcdFirmwareBytes(key, new Uint8Array(MCD_BIOS_SIZE_BYTES)).ok, true);
    assert.equal(validateMcdFirmwareBytes(key, new Uint8Array(16384)).ok, false);
  }
  assert.equal(formatMcdFirmwareStatus(new Set()).mode, "hle");
  assert.equal(formatMcdFirmwareStatus(new Set(["mcd-bios-jp"])).mode, "byo-partial");
});

// ============================================================================
// 8. Cheats (DOS, FM Towns, Mega-CD)
// ============================================================================

test("Phase 19 cheat decoders match Rust cheat_p19.rs 1:1 (DOS, FM Towns, MCD PAR/AR/Raw)", () => {
  // --- DOS cheats (Region 0 Main RAM 0x00000000..=0x03FFFFFF only) ---
  assert.equal(DosCheatDecoder.realModeLinear(0x0040, 0x0010), 0x0410);
  const dosRaw = parseCheatCode("012345:AB", "DOS Lives", "dos");
  assert.equal(dosRaw.addr, 0x012345);
  assert.equal(dosRaw.value, 0xab);
  assert.equal(dosRaw.size, 1);
  assert.equal(dosRaw.bank, 0);

  const dosRamTag = DosCheatDecoder.decode("RAM:00100:2:03E7");
  assert.equal(dosRamTag.addr, 0x00100);
  assert.equal(dosRamTag.size, 2);
  assert.equal(dosRamTag.value, 0x03e7);
  assert.equal(dosRamTag.bank, 0);

  const dosRegion0 = DosCheatDecoder.decode("0:00200:4:0000FFFF=00000001");
  assert.equal(dosRegion0.addr, 0x00200);
  assert.equal(dosRegion0.size, 4);
  assert.equal(dosRegion0.value, 0x0000ffff);
  assert.equal(dosRegion0.compare, 1);
  assert.equal(dosRegion0.bank, 0);

  const dosEq = DosCheatDecoder.decode("00100=99");
  assert.equal(dosEq.addr, 0x00100);
  assert.equal(dosEq.value, 0x99);
  const dosDash = DosCheatDecoder.decode("00100-77");
  assert.equal(dosDash.addr, 0x00100);
  assert.equal(dosDash.value, 0x77);
  const dosShort8 = DosCheatDecoder.decode("001000AB");
  assert.equal(dosShort8.addr, 0x001000);
  assert.equal(dosShort8.value, 0xab);

  // Reject unsupported VRAM / region 1 / out-of-range
  assert.throws(() => DosCheatDecoder.decode("VRAM:00100:55"));
  assert.throws(() => DosCheatDecoder.decode("1:00100:1:55"));
  assert.throws(() => DosCheatDecoder.decode("04000000:FF"));
  assert.throws(() => DosCheatDecoder.decode("INVALID_CODE"));
  assert.ok(!getCheatFormatHint("dos").includes("VRAM:"));
  assert.ok(getCheatPlaceholder("dos").includes("RAM:"));

  // --- FM Towns cheats (Region 0 Main RAM 0x00000000..=0x01FFFFFF only) ---
  const fmRaw = parseCheatCode("001020:FF:01", "Towns HP", "fmtowns");
  assert.equal(fmRaw.addr, 0x001020);
  assert.equal(fmRaw.value, 0xff);
  assert.equal(fmRaw.compare, 0x01);
  assert.equal(fmRaw.bank, 0);

  const fmRamTag = FmTownsCheatDecoder.decode("RAM:00010000:2:03E7");
  assert.equal(fmRamTag.addr, 0x00010000);
  assert.equal(fmRamTag.size, 2);
  assert.equal(fmRamTag.value, 0x03e7);
  assert.equal(fmRamTag.bank, 0);

  const fmRegion0 = FmTownsCheatDecoder.decode("0:000200:1:5A");
  assert.equal(fmRegion0.addr, 0x000200);
  assert.equal(fmRegion0.value, 0x5a);
  assert.equal(fmRegion0.bank, 0);

  const fmEq = FmTownsCheatDecoder.decode("00100=42");
  assert.equal(fmEq.addr, 0x00100);
  assert.equal(fmEq.value, 0x42);

  // Reject unsupported VRAM / region 1 / out-of-range
  assert.throws(() => FmTownsCheatDecoder.decode("VRAM:000200:77"));
  assert.throws(() => FmTownsCheatDecoder.decode("1:000200:1:77"));
  assert.throws(() => FmTownsCheatDecoder.decode("02000000:FF"));
  assert.throws(() => FmTownsCheatDecoder.decode("NOT-A-CHEAT"));
  assert.ok(!getCheatFormatHint("fmtowns").includes("VRAM:"));
  assert.ok(!getCheatPlaceholder("fmtowns").includes("VRAM:"));

  // --- Mega-CD cheats (strictly regions 0=MAIN/WRAM, 1=PRG, 2=WORD; PAR + 12-hex AR + Raw) ---
  // Region tags: MAIN: & WRAM: -> Region 0; PRG: -> Region 1; WORD: -> Region 2
  const mcdMainTag = McdCheatDecoder.decode("MAIN:0020:09");
  assert.equal(mcdMainTag.bank, 0);
  assert.equal(mcdMainTag.addr, 0x0020);
  assert.equal(mcdMainTag.value, 0x09);

  const mcdWramTag = McdCheatDecoder.decode("WRAM:FF0020:09");
  assert.equal(mcdWramTag.bank, 0);
  assert.equal(mcdWramTag.addr, 0x0020);
  assert.equal(mcdWramTag.value, 0x09);

  const mcdPrgTag = McdCheatDecoder.decode("PRG:001234:5A");
  assert.equal(mcdPrgTag.bank, 1);
  assert.equal(mcdPrgTag.addr, 0x001234);
  assert.equal(mcdPrgTag.value, 0x5a);

  const mcdWord2m = McdCheatDecoder.decode("WORD:200040:CAFE");
  assert.equal(mcdWord2m.bank, 2);
  assert.equal(mcdWord2m.addr, 0x000040);
  assert.equal(mcdWord2m.size, 2);
  assert.equal(mcdWord2m.value, 0xcafe);

  const mcdWordSub2m = McdCheatDecoder.decode("WORD:080100:A5");
  assert.equal(mcdWordSub2m.bank, 2);
  assert.equal(mcdWordSub2m.addr, 0x000100);
  assert.equal(mcdWordSub2m.value, 0xa5);

  // Sub 68k 1M Word RAM window (0x0C0000..=0x0DFFFF) masks to 128 KiB (& 0x1FFFF)
  const mcdWord1m = McdCheatDecoder.decode("WORD:0C0100:55");
  assert.equal(mcdWord1m.bank, 2);
  assert.equal(mcdWord1m.addr, 0x000100);
  assert.equal(mcdWord1m.value, 0x55);

  // 6-hex PAR resolves 24-bit bus addresses to RAM writes across all 3 regions (never MD ROM patch!)
  const mcdParMain = McdCheatDecoder.decode("FF1234:0063");
  assert.equal(mcdParMain.kind, "ram-write");
  assert.equal(mcdParMain.bank, 0);
  assert.equal(mcdParMain.addr, 0x1234);
  assert.equal(mcdParMain.size, 2);
  assert.equal(mcdParMain.value, 0x0063);

  const mcdParPrg = McdCheatDecoder.decode("006010:4E71");
  assert.equal(mcdParPrg.kind, "ram-write");
  assert.equal(mcdParPrg.bank, 1);
  assert.equal(mcdParPrg.addr, 0x6010);
  assert.equal(mcdParPrg.size, 2);
  assert.equal(mcdParPrg.value, 0x4e71);

  const mcdParWord = McdCheatDecoder.decode("200040:CAFE");
  assert.equal(mcdParWord.kind, "ram-write");
  assert.equal(mcdParWord.bank, 2);
  assert.equal(mcdParWord.addr, 0x0040);
  assert.equal(mcdParWord.size, 2);
  assert.equal(mcdParWord.value, 0xcafe);

  // 12-hex Action Replay: 10/00/30 bus, 11/01/31 PRG, 12/02/32 Word, D0..D3/E0/E1 conditionals + Big-Endian applyToRam
  const arCondEntry = parseCheatCode("D0200040 0007\n12000042 CAFE", "WordCond", "mcd");
  assert.equal(arCondEntry.kind, "ram-write");
  assert.equal(arCondEntry.bank, 2);
  assert.equal(arCondEntry.addr, 0x0042);
  assert.equal(arCondEntry.value, 0xcafe);

  const mainWram = new Uint8Array(0x100);
  const prgRam = new Uint8Array(0x8000);
  const wordRam = new Uint8Array(0x100);
  wordRam[0x40] = 0x00;
  wordRam[0x41] = 0x07;
  const fullArProg = McdCheatDecoder.decodeProgram(
    "30FF0020 0009\n10FF0022 03E7\n11006010 4E71\nD0200040 0007\n12000042 CAFE\nE0FF0020 0009\n31006012 00AB",
  );
  assert.equal(McdCheatDecoder.applyToRam(fullArProg, mainWram, prgRam, wordRam), 5);
  assert.equal(mainWram[0x20], 0x09);
  assert.equal(mainWram[0x22], 0x03); // Big-Endian hi
  assert.equal(mainWram[0x23], 0xe7); // Big-Endian lo
  assert.equal(prgRam[0x6010], 0x4e);
  assert.equal(prgRam[0x6011], 0x71);
  assert.equal(prgRam[0x6012], 0xab);
  assert.equal(wordRam[0x42], 0xca);
  assert.equal(wordRam[0x43], 0xfe);

  // Reject unsupported formats/regions/opcodes matching Rust cheat_p19.rs
  assert.throws(() => McdCheatDecoder.decode("ATBT-AA32")); // MD Game Genie unsupported
  assert.throws(() => McdCheatDecoder.decode("REBT-A6XJ")); // MD Game Genie unsupported
  assert.throws(() => McdCheatDecoder.decode("Z80:0100:42")); // Region 3 unsupported
  assert.throws(() => McdCheatDecoder.decode("3:0010:8:FF")); // Region 3 unsupported
  assert.throws(() => McdCheatDecoder.decode("400000:1234")); // Out of MCD RAM bus ranges
  assert.throws(() => McdCheatDecoder.decode("PRG:080000:FF")); // Exceeds 512 KiB PRG-RAM
  assert.throws(() => McdCheatDecoder.decode("WORD:240000:FF")); // Exceeds 256 KiB Word RAM
  assert.throws(() => McdCheatDecoder.decode("D0FF0010 0001")); // Trailing conditional
  assert.throws(() => McdCheatDecoder.decode("99FF0010 0001")); // Unknown AR opcode
  assert.throws(() => McdCheatDecoder.decode("BAD!CODE"));
  assert.ok(!getCheatFormatHint("mcd").includes("Game Genie"));
  assert.ok(!getCheatFormatHint("mcd").includes("Z80"));
  assert.ok(getCheatPlaceholder("mcd").includes("WORD:"));
});

// ============================================================================
// 9. Worker Control Dispatchers & .cue+.bin Bundle Mounters
// ============================================================================

test("Worker controllers (dos-control, fmtowns-control, mcd-control) & .cue+.bin bundle mounting + hot-swap", () => {
  const blockStorage = new WorkerBlockStorageBridge();
  const cueText = 'FILE "track01.bin" BINARY\n  TRACK 01 MODE1/2352\n    INDEX 01 00:00:00\n';

  // --- DOS control ---
  const dosCore = new MockCore("dos");
  const dosCfgRes = dispatchDosControlMessage(dosCore, {
    type: "set-dos-config",
    config: { profile: "pcxt8086", ramMb: 16, cgaComposite: true, useWasmJit: false },
  });
  assert.equal(dosCfgRes.response?.type, "dos-config-updated");
  // pcxt8086 clamps RAM to 1 MiB
  assert.equal(dosCore.getDosConfig().profile, "pcxt8086");
  assert.equal(dosCore.getDosConfig().ramMb, 1);
  assert.equal(dosCore.getDosConfig().cgaComposite, true);
  assert.equal(recommendedDosRewindStride("pc386dx", 64), 8);
  assert.equal(recommendedDosRewindStride("pcxt8086", 1), 4);

  const dosJitRes = dispatchDosControlMessage(dosCore, {
    type: "set-dos-wasm-jit",
    enabled: true,
  });
  assert.equal(dosJitRes.response?.type, "dos-wasm-jit-updated");
  assert.equal(dosCore.getDosConfig().useWasmJit, true);

  const dosSwap = swapDosDiscBytes(dosCore, blockStorage, "cd1.iso", new Uint8Array(4096));
  assert.equal(dosSwap.name, "cd1.iso");
  assert.equal(dosSwap.byteLength, 4096);

  const dosCue = mountDosCueBundle(dosCore, "doscd.cue", cueText, [
    { name: "track01.bin", bytes: new Uint8Array(2352) },
  ]);
  assert.equal(dosCue.ok, true);
  assert.equal(dosCue.tracksMounted, 1);
  const dosCueMissing = mountDosCueBundle(dosCore, "doscd.cue", cueText, []);
  assert.equal(dosCueMissing.ok, false);

  // --- FM Towns control ---
  const fmCore = new MockCore("fmtowns");
  const fmCfgRes = dispatchFmTownsControlMessage(fmCore, {
    type: "set-fmtowns-config",
    config: { profile: "fmtowns16", ramMb: 32, scanlineMode: "15khz", useWasmJit: false },
  });
  assert.equal(fmCfgRes.response?.type, "fmtowns-config-updated");
  // fmtowns16 clamps RAM to 6 MiB
  assert.equal(fmCore.getFmTownsConfig().profile, "fmtowns16");
  assert.equal(fmCore.getFmTownsConfig().ramMb, 6);
  assert.equal(fmCore.getFmTownsConfig().scanlineMode, "15khz");
  assert.equal(recommendedFmTownsRewindStride("fmtowns33", 32), 8);

  const fmSwap = swapFmTownsDiscBytes(fmCore, blockStorage, "townscd.iso", new Uint8Array(4096));
  assert.equal(fmSwap.name, "townscd.iso");
  assert.equal(fmSwap.byteLength, 4096);
  const fmCue = mountFmTownsCueBundle(fmCore, "towns.cue", cueText, [
    { name: "track01.bin", bytes: new Uint8Array(2352) },
  ]);
  assert.equal(fmCue.ok, true);
  assert.equal(mountFmTownsCueBundle(fmCore, "towns.cue", cueText, []).ok, false);

  // --- Mega-CD control ---
  const mcdCore = new MockCore("mcd");
  const mcdRegRes = dispatchMcdControlMessage(mcdCore, {
    type: "set-mcd-region",
    region: "eu",
  });
  assert.equal(mcdRegRes.response?.type, "mcd-region-updated");
  assert.equal(mcdCore.getMcdConfig().region, "eu");
  assert.equal(mcdCore.descriptor.nativeFpsNum, MCD_PAL_FPS.num);

  dispatchMcdControlMessage(mcdCore, { type: "set-mcd-pad-mode", mode: "3button" });
  assert.equal(mcdCore.getMcdConfig().padMode, "3button");

  dispatchMcdControlMessage(mcdCore, {
    type: "set-mcd-bram-cart-enabled",
    enabled: false,
  });
  assert.equal(mcdCore.getMcdConfig().bramCartEnabled, false);
  assert.equal(recommendedMcdRewindStride(false), 1);
  assert.equal(recommendedMcdRewindStride(true), 2);

  const mcdSwap = swapMcdDiscBytes(mcdCore, blockStorage, "mcd.iso", new Uint8Array(4096));
  assert.equal(mcdSwap.name, "mcd.iso");
  assert.equal(mcdSwap.byteLength, 4096);
  const mcdCue = mountMcdCueBundle(mcdCore, "sonic.cue", cueText, [
    { name: "track01.bin", bytes: new Uint8Array(2352) },
  ]);
  assert.equal(mcdCue.ok, true);
  assert.equal(mountMcdCueBundle(mcdCore, "sonic.cue", cueText, []).ok, false);
});

// ============================================================================
// 10. Locked WasmHybridCore ABI Contracts (WasmulatorDos, WasmulatorFmTowns, WasmulatorMcd)
// ============================================================================

test("WasmHybridCore('dos') locked WasmulatorDos ABI contract, stats JSON parsing, CoW & .cue/.bin methods", () => {
  const { bridge, memory, calls } = createMinimalWasmBridge("dos", {
    set_dos_config: (profile, ramMb, cgaComposite, useWasmJit) => {
      calls.push({ method: "set_dos_config", args: [profile, ramMb, cgaComposite, useWasmJit] });
    },
    set_dos_profile: (profile, ramMb) => {
      calls.push({ method: "set_dos_profile", args: [profile, ramMb] });
    },
    set_dos_video_options: (cgaComposite) => {
      calls.push({ method: "set_dos_video_options", args: [cgaComposite] });
    },
    dos_media_slot_dirty: (slotId) => slotId === DOS_MEDIA_SLOT.HDD_C,
    dos_cow_stats_json: () =>
      JSON.stringify({
        mounted: true,
        dirty_blocks: 3,
        total_overlay_bytes: 12384,
        base_size_bytes: 20_971_520,
      }),
    dos_jit_stats_json: () =>
      JSON.stringify({
        enabled: true,
        blocks_compiled: 42,
        blocks_executed: 9001,
        smc_invalidations: 2,
        bailouts: 1,
      }),
  });

  const core = new WasmHybridCore("dos", memory, bridge);
  assert.equal(core.getDosConfig().useWasmJit, false);

  const cfg: DosRuntimeConfig = {
    profile: "pcat286",
    ramMb: 4,
    cgaComposite: true,
    useWasmJit: false,
  };
  core.setDosConfig(cfg);
  assert.ok(
    calls.some(
      (c) =>
        c.method === "set_dos_config" &&
        c.args[0] === "pcat286" &&
        c.args[1] === 4 &&
        c.args[2] === true &&
        c.args[3] === false,
    ),
  );

  core.setDosProfile("pc386dx", 16);
  assert.ok(
    calls.some((c) => c.method === "set_dos_profile" && c.args[0] === "pc386dx" && c.args[1] === 16),
  );
  core.setDosVideoOptions(false);
  assert.ok(calls.some((c) => c.method === "set_dos_video_options" && c.args[0] === false));
  core.setDosUseWasmJit(true);
  assert.ok(calls.some((c) => c.method === "set_use_wasm_jit" && c.args[0] === true));

  const cowStats = core.getDosCowStats();
  assert.deepEqual(cowStats, {
    mounted: true,
    dirtyBlocks: 3,
    totalOverlayBytes: 12384,
    baseSizeBytes: 20_971_520,
  });
  const jitStats = core.getDosJitStats();
  assert.deepEqual(jitStats, {
    enabled: true,
    blocksCompiled: 42,
    blocksExecuted: 9001,
    smcInvalidations: 2,
    bailouts: 1,
  });

  // Dirty slot polling uses dos_media_slot_dirty
  core.mountMedia(DOS_MEDIA_SLOT.HDD_C, "c.vhd", new Uint8Array(4096), 4096, true);
  assert.deepEqual(core.consumeDirtyMediaSlots(), [DOS_MEDIA_SLOT.HDD_C]);

  // CoW import/export, host media, cue track/manifest, disc swap
  core.importCowOverlay(DOS_MEDIA_SLOT.HDD_C, new Uint8Array([0x57, 0x43, 0x4f, 0x56]));
  assert.ok(core.exportCowOverlay(DOS_MEDIA_SLOT.HDD_C));
  assert.equal(core.mountHostMedia(DOS_MEDIA_SLOT.HDD_C, "big.vhd", 7, 100_000_000, true), true);
  assert.equal(core.mountDosCueTrack("track01.bin", new Uint8Array(2352)), true);
  assert.equal(core.loadDosCueManifest('FILE "track01.bin" BINARY'), true);
  core.swapDosDisc("cd2.iso", new Uint8Array(2048));
  assert.equal(core.swapDosHostDisc("bigcd.iso", 8, 650_000_000), true);

  // Firmware validation
  assert.throws(() => core.mountFirmware("dos-bios", new Uint8Array(512)));
  core.mountFirmware("dos-bios", new Uint8Array(DOS_FIRMWARE_SIZES.BIOS_64K));
  assert.ok(calls.some((c) => c.method === "mount_firmware" && c.args[0] === "dos-bios"));
});

test("WasmHybridCore('fmtowns') locked WasmulatorFmTowns ABI contract, stats JSON parsing, CoW & CMOS", () => {
  const { bridge, memory, calls } = createMinimalWasmBridge("fmtowns", {
    set_fmtowns_config: (profile, ramMb, scanlineMode, useWasmJit) => {
      calls.push({
        method: "set_fmtowns_config",
        args: [profile, ramMb, scanlineMode, useWasmJit],
      });
    },
    set_fmtowns_profile: (profile, ramMb) => {
      calls.push({ method: "set_fmtowns_profile", args: [profile, ramMb] });
    },
    set_fmtowns_video_options: (scanlineMode) => {
      calls.push({ method: "set_fmtowns_video_options", args: [scanlineMode] });
    },
    fmtowns_media_slot_dirty: (slotId) => slotId === FMTOWNS_MEDIA_SLOT.HDD0,
    fmtowns_cow_stats_json: () =>
      JSON.stringify({
        mounted: true,
        dirtyBlocks: 5,
        totalOverlayBytes: 20512,
        baseSizeBytes: 41_943_040,
      }),
    fmtowns_jit_stats_json: () =>
      JSON.stringify({
        enabled: false,
        blocksCompiled: 0,
        blocksExecuted: 0,
        smcInvalidations: 0,
        bailouts: 0,
      }),
  });

  const core = new WasmHybridCore("fmtowns", memory, bridge);
  assert.equal(core.getFmTownsConfig().useWasmJit, false);

  const cfg: FmTownsRuntimeConfig = {
    profile: "fmtowns20",
    ramMb: 8,
    scanlineMode: "31khz",
    useWasmJit: false,
  };
  core.setFmTownsConfig(cfg);
  assert.ok(
    calls.some(
      (c) =>
        c.method === "set_fmtowns_config" &&
        c.args[0] === "fmtowns20" &&
        c.args[1] === 8 &&
        c.args[2] === "31khz" &&
        c.args[3] === false,
    ),
  );

  core.setFmTownsProfile("fmtowns33", 16);
  core.setFmTownsVideoOptions("15khz");
  core.setFmTownsUseWasmJit(true);
  assert.ok(calls.some((c) => c.method === "set_fmtowns_profile" && c.args[0] === "fmtowns33"));
  assert.ok(calls.some((c) => c.method === "set_fmtowns_video_options" && c.args[0] === "15khz"));
  assert.ok(calls.some((c) => c.method === "set_use_wasm_jit" && c.args[0] === true));

  assert.equal(core.getFmTownsCowStats()?.dirtyBlocks, 5);
  assert.equal(core.getFmTownsJitStats()?.enabled, false);

  core.mountMedia(FMTOWNS_MEDIA_SLOT.HDD0, "towns.hdi", new Uint8Array(4096), 4096, true);
  assert.deepEqual(core.consumeDirtyMediaSlots(), [FMTOWNS_MEDIA_SLOT.HDD0]);
  assert.equal(core.mountFmTownsCueTrack("track01.bin", new Uint8Array(2352)), true);
  assert.equal(core.loadFmTownsCueManifest('FILE "track01.bin" BINARY'), true);
  core.swapFmTownsDisc("disc2.iso", new Uint8Array(2048));
  assert.equal(core.swapFmTownsHostDisc("big.iso", 9, 500_000_000), true);

  // BYO firmware validation
  assert.throws(() => core.mountFirmware("fmtowns-sys", new Uint8Array(1024)));
  core.mountFirmware("fmtowns-sys", new Uint8Array(FMTOWNS_FIRMWARE_SIZES.SYS));
  assert.ok(calls.some((c) => c.method === "mount_firmware" && c.args[0] === "fmtowns-sys"));
});

test("WasmHybridCore('mcd') locked WasmulatorMcd ABI contract, region/pad/video/BRAM Cart & .cue/.bin", () => {
  const { bridge, memory, calls } = createMinimalWasmBridge("mcd", {
    set_mcd_config: (region, sixButton, deinterlaceBob, compositeBlend, bramCartEnabled) => {
      calls.push({
        method: "set_mcd_config",
        args: [region, sixButton, deinterlaceBob, compositeBlend, bramCartEnabled],
      });
    },
    set_region: (region) => calls.push({ method: "set_region", args: [region] }),
    set_pad_mode: (sixButton) => calls.push({ method: "set_pad_mode", args: [sixButton] }),
    set_mcd_video_options: (deinterlaceBob, compositeBlend) => {
      calls.push({
        method: "set_mcd_video_options",
        args: [deinterlaceBob, compositeBlend],
      });
    },
    set_mcd_bram_cart_enabled: (enabled) => {
      calls.push({ method: "set_mcd_bram_cart_enabled", args: [enabled] });
    },
  });

  const core = new WasmHybridCore("mcd", memory, bridge);
  const cfg: McdRuntimeConfig = {
    region: "eu",
    padMode: "6button",
    videoOptions: { deinterlace: "bob", compositeBlend: true },
    bramCartEnabled: true,
  };
  core.setMcdConfig(cfg);
  assert.ok(
    calls.some(
      (c) =>
        c.method === "set_mcd_config" &&
        c.args[0] === "eu" &&
        c.args[1] === true &&
        c.args[2] === true &&
        c.args[3] === true &&
        c.args[4] === true,
    ),
  );
  assert.equal(core.descriptor.nativeFpsNum, MCD_PAL_FPS.num);

  core.setMcdRegion("us");
  core.setMcdPadMode("3button");
  core.setMcdVideoOptions({ deinterlace: "weave", compositeBlend: false });
  core.setMcdBramCartEnabled(false);
  assert.ok(calls.some((c) => c.method === "set_region" && c.args[0] === "us"));
  assert.ok(calls.some((c) => c.method === "set_pad_mode" && c.args[0] === false));
  assert.ok(
    calls.some(
      (c) => c.method === "set_mcd_video_options" && c.args[0] === false && c.args[1] === false,
    ),
  );
  assert.ok(calls.some((c) => c.method === "set_mcd_bram_cart_enabled" && c.args[0] === false));

  assert.equal(core.mountMcdCueTrack("track01.bin", new Uint8Array(2352)), true);
  assert.equal(core.loadMcdCueManifest('FILE "track01.bin" BINARY'), true);
  core.swapMcdDisc("disc2.iso", new Uint8Array(2048));
  assert.equal(core.swapMcdHostDisc("big.iso", 10, 600_000_000), true);

  assert.throws(() => core.mountFirmware("mcd-bios-us", new Uint8Array(1024)));
  core.mountFirmware("mcd-bios-us", new Uint8Array(MCD_BIOS_SIZE_BYTES));
  assert.ok(calls.some((c) => c.method === "mount_firmware" && c.args[0] === "mcd-bios-us"));
});

// ============================================================================
// 11. MockCore Full Lifecycles (Rendering, WMLT SaveState, Rewind, WMOV v2)
// ============================================================================

test("MockCore full lifecycles (frame rendering, WMLT SaveState, Rewind, WMOV v2) for dos, fmtowns & mcd", () => {
  const inputBuf = packToNewBuf(createEmptyInputFrame());
  for (const [slug, expectedId] of [
    ["dos", SystemId.Dos],
    ["fmtowns", SystemId.FmTowns],
    ["mcd", SystemId.Mcd],
  ] as const) {
    const core = new MockCore(slug);
    assert.equal(core.descriptor.id, expectedId);

    // Step frames and verify non-blank RGBA framebuffer
    for (let i = 0; i < 3; i++) {
      core.runFrame(inputBuf);
    }
    const surf = core.getVideoSurface(0);
    assert.ok(surf.width > 0 && surf.height > 0);
    let nonZeroAlpha = 0;
    for (let i = 3; i < surf.pixels.byteLength; i += 64) {
      if (surf.pixels[i] === 255) nonZeroAlpha++;
    }
    assert.ok(nonZeroAlpha > 0, `${slug} framebuffer should be rendered`);

    // SaveState WMLT round-trip
    const state = core.saveState();
    const parsed = decodeWmlt(state);
    assert.equal(parsed.systemId, expectedId);

    const rewind = new RewindBuffer(16, 1);
    rewind.push(state);
    for (let i = 0; i < 5; i++) {
      core.runFrame(inputBuf);
    }
    const popped = rewind.pop();
    assert.ok(popped);
    core.loadState(popped);

    // WMOV v2 round-trip
    const wmov = encodeWmov({
      systemId: expectedId,
      flags: 1,
      mediaFingerprint: new Uint8Array(32),
      firmwareFingerprint: new Uint8Array(32),
      cheatHash: new Uint8Array(32),
      initialState: state,
      frames: [inputBuf, inputBuf],
    });
    const decodedWmov = decodeWmov(wmov);
    assert.equal(decodedWmov.systemId, expectedId);
    assert.equal(decodedWmov.frames.length, 2);
    core.dispose();
  }
});

// ============================================================================
// 12. LocalServerCore Config Payload & Firmware Parity
// ============================================================================

test("LocalServerCore forwards Phase 19 config payloads & BYO firmware for dos, fmtowns & mcd", async () => {
  const socket = new FakeServerSocket();
  const server = new LocalServerCore({
    webSocketFactory: () => {
      setTimeout(() => socket.open(), 0);
      return socket;
    },
  });
  await server.connect({ hostPort: "127.0.0.1:4123", token: "test-token" });

  // Verify storage keys and server config builders
  assert.equal(DOS_CONFIG_STORAGE_KEY, "wasmulator.dos.config.v1");
  assert.equal(FMTOWNS_CONFIG_STORAGE_KEY, "wasmulator.fmtowns.config.v1");
  assert.equal(MCD_CONFIG_STORAGE_KEY, "wasmulator.mcd.config.v1");

  const dosPayload = buildDosServerConfigPayload({
    profile: "pc386dx",
    ramMb: 16,
    cgaComposite: true,
    useWasmJit: true,
  });
  assert.deepEqual(dosPayload, {
    dosProfile: "pc386dx",
    dosRamMb: 16,
    dosCgaComposite: true,
  });
  assert.equal("useWasmJit" in dosPayload, false);
  await server.setConfig(dosPayload);

  const fmPayload = buildFmTownsServerConfigPayload({
    profile: "fmtowns33",
    ramMb: 16,
    scanlineMode: "15khz",
    useWasmJit: true,
  });
  assert.deepEqual(fmPayload, {
    fmtownsProfile: "fmtowns33",
    fmtownsRamMb: 16,
    fmtownsScanlineMode: "15khz",
  });
  assert.equal("useWasmJit" in fmPayload, false);
  await server.setConfig(fmPayload);

  const mcdPayload = buildMcdServerConfigPayload({
    region: "jp",
    padMode: "6button",
    videoOptions: { deinterlace: "bob", compositeBlend: true },
    bramCartEnabled: true,
  });
  assert.deepEqual(mcdPayload, {
    mcdRegion: "jp",
    mcdPadMode: "6button",
    mcdDeinterlace: "bob",
    mcdCompositeBlend: true,
    mcdBramCartEnabled: true,
  });
  await server.setConfig(mcdPayload);

  // Forward BYO firmware to LocalServerCore
  await server.mountFirmware("dos-bios", new Uint8Array(16));
  await server.mountFirmware("fmtowns-sys", new Uint8Array(16));
  await server.mountFirmware("mcd-bios-jp", new Uint8Array(16));

  const setConfigReqs = socket.sentControls.filter((c) => c.op === "set_config");
  assert.equal(setConfigReqs.length, 3);
  const fwReqs = socket.sentControls.filter((c) => c.op === "mount_firmware");
  assert.equal(fwReqs.length, 3);
  assert.deepEqual(
    fwReqs.map((r) => (r.params as Record<string, unknown>)?.slotKey),
    ["dos-bios", "fmtowns-sys", "mcd-bios-jp"],
  );

  server.disconnect("done");
});

// ============================================================================
// 13. Phase 19 Real-Hardware QA Regression Tests (WH-02..WH-17, MCD-06, FMT-22)
// ============================================================================

test("WH-02 + MCD-06: createFormattedMcdBram emits exact 64-byte Sega Mega-CD BRAM footer for 8 KiB & 128 KiB", () => {
  const asciiBytes = (s: string): number[] => Array.from(s, (c) => c.charCodeAt(0));
  const expectedHeader = [...asciiBytes("___________"), 0x00, 0x00, 0x00, 0x00, 0x40];
  const expectedMagicA = [...asciiBytes("SEGA_CD_ROM"), 0x00, 0x01, 0x00, 0x00, 0x00];
  const expectedMagicB = asciiBytes("RAM_CARTRIDGE___");

  for (const [byteLen, freeBlocks] of [
    [MCD_BRAM_INT_SIZE_BYTES, 0x007f],
    [MCD_BRAM_CART_SIZE_BYTES, 0x07ff],
  ] as const) {
    const bram = createFormattedMcdBram(byteLen);
    assert.equal(bram.byteLength, byteLen);

    // All bytes preceding the 64-byte footer must be zeroed
    const footerOff = byteLen - 64;
    for (let i = 0; i < footerOff; i++) {
      assert.equal(bram[i], 0, `expected zero byte at offset ${i} for ${byteLen}B BRAM`);
    }

    const footer = bram.subarray(footerOff, byteLen);
    assert.equal(footer.byteLength, 64);

    // +0x00..+0x10: "___________\0\0\0\0\x40"
    assert.deepEqual(Array.from(footer.subarray(0x00, 0x10)), expectedHeader);

    // +0x10..+0x18: 4x 16-bit big-endian copies of freeBlocks = (byteLen / 64) - 1
    const hi = (freeBlocks >>> 8) & 0xff;
    const lo = freeBlocks & 0xff;
    assert.deepEqual(Array.from(footer.subarray(0x10, 0x18)), [hi, lo, hi, lo, hi, lo, hi, lo]);

    // +0x18..+0x20: 4x 16-bit big-endian copies of fileCount = 0
    assert.deepEqual(Array.from(footer.subarray(0x18, 0x20)), [0, 0, 0, 0, 0, 0, 0, 0]);

    // +0x20..+0x30: "SEGA_CD_ROM\x00\x01\x00\x00\x00"
    assert.deepEqual(Array.from(footer.subarray(0x20, 0x30)), expectedMagicA);

    // +0x30..+0x40: "RAM_CARTRIDGE___"
    assert.deepEqual(Array.from(footer.subarray(0x30, 0x40)), expectedMagicB);
  }
});

test("WH-04c/d: WasmHybridCore.importCowOverlay syncs rewind reset & worker/client sync rewindStats on Phase 19 config updates", () => {
  // WH-04c: WasmHybridCore::importCowOverlay calls syncRewindFramesAfterReset()
  let rewindMemBytes = 4096;
  const { bridge, memory } = createMinimalWasmBridge("dos", {
    rewind_memory_bytes: () => rewindMemBytes,
    import_cow_overlay: () => {
      rewindMemBytes = 0;
    },
  });
  const hybrid = new WasmHybridCore("dos", memory, bridge);
  hybrid.setRewindConfig(true, 64, 1);
  const inputBuf = packToNewBuf(createEmptyInputFrame());
  hybrid.runFrame(inputBuf);
  hybrid.runFrame(inputBuf);
  assert.ok(hybrid.getRewindStats().bufferedFrames > 0);

  hybrid.importCowOverlay(DOS_MEDIA_SLOT.HDD_C, new Uint8Array([0x57, 0x43, 0x4f, 0x56]));
  assert.equal(
    hybrid.getRewindStats().bufferedFrames,
    0,
    "importCowOverlay must zero rewindBufferedFrames when WASM clears rewind",
  );

  // WH-04d: EmulatorWorkerClient syncs rewindStats on dos/fmtowns/mcd config updates
  const fakeWorker = {
    onmessage: null as ((ev: MessageEvent<WorkerToMainMessage>) => void) | null,
    onerror: null as ((ev: ErrorEvent) => void) | null,
    postMessage(_msg: unknown): void {},
    terminate(): void {},
  };
  const receivedRewindUpdates: Array<{ source: string; frames: number }> = [];
  const client = new EmulatorWorkerClient(
    {
      onReady() {},
      onFrame() {},
      onShaderResult() {},
      onOpfsLockError() {},
      onNotice() {},
      onDosConfigUpdated(ev) {
        receivedRewindUpdates.push({
          source: "dos-config",
          frames: ev.rewindStats?.bufferedFrames ?? -1,
        });
      },
      onFmTownsConfigUpdated(ev) {
        receivedRewindUpdates.push({
          source: "fmtowns-config",
          frames: ev.rewindStats?.bufferedFrames ?? -1,
        });
      },
      onMcdConfigUpdated(ev) {
        receivedRewindUpdates.push({
          source: "mcd-config",
          frames: ev.rewindStats?.bufferedFrames ?? -1,
        });
      },
      onMcdRegionUpdated(ev) {
        receivedRewindUpdates.push({
          source: "mcd-region",
          frames: ev.rewindStats?.bufferedFrames ?? -1,
        });
      },
      onMcdBramCartUpdated(ev) {
        receivedRewindUpdates.push({
          source: "mcd-bram-cart",
          frames: ev.rewindStats?.bufferedFrames ?? -1,
        });
      },
      onRewindStatsUpdated(stats) {
        receivedRewindUpdates.push({
          source: "global-rewind",
          frames: stats.bufferedFrames,
        });
      },
    },
    fakeWorker as unknown as Worker,
  );

  const emit = (data: WorkerToMainMessage): void => {
    fakeWorker.onmessage?.({ data } as MessageEvent<WorkerToMainMessage>);
  };
  const zeroStats = {
    enabled: true,
    usedBytes: 0,
    maxBytes: 64 * 1024 * 1024,
    bufferedFrames: 0,
    stride: 6,
  };

  emit({
    type: "dos-config-updated",
    config: DEFAULT_DOS_RUNTIME_CONFIG,
    displayName: "IBM PC 386DX (MS-DOS)",
    nativeFpsNum: 70086,
    nativeFpsDen: 1000,
    recommendedRewindStride: 6,
    rewindStats: zeroStats,
  });
  emit({
    type: "fmtowns-config-updated",
    config: DEFAULT_FMTOWNS_RUNTIME_CONFIG,
    displayName: "FM Towns II (33 MHz 386DX)",
    nativeFpsNum: 60,
    nativeFpsDen: 1,
    recommendedRewindStride: 8,
    rewindStats: { ...zeroStats, stride: 8 },
  });
  emit({
    type: "mcd-config-updated",
    config: DEFAULT_MCD_RUNTIME_CONFIG,
    nativeFpsNum: MCD_NTSC_FPS.num,
    nativeFpsDen: MCD_NTSC_FPS.den,
    recommendedRewindStride: 2,
    rewindStats: { ...zeroStats, stride: 2 },
  });
  emit({
    type: "mcd-region-updated",
    region: "eu",
    nativeFpsNum: MCD_PAL_FPS.num,
    nativeFpsDen: MCD_PAL_FPS.den,
    rewindStats: { ...zeroStats, stride: 2 },
  });
  emit({
    type: "mcd-pad-mode-updated",
    mode: "3button",
    rewindStats: { ...zeroStats, bufferedFrames: 5, stride: 2 },
  });
  emit({
    type: "mcd-video-options-updated",
    options: { deinterlace: "bob", compositeBlend: true },
    rewindStats: { ...zeroStats, bufferedFrames: 5, stride: 2 },
  });
  emit({
    type: "mcd-bram-cart-updated",
    enabled: false,
    recommendedRewindStride: 1,
    rewindStats: { ...zeroStats, bufferedFrames: 0, stride: 1 },
  });

  assert.equal(client.getLastRewindStats()?.bufferedFrames, 0);
  assert.equal(client.getLastRewindStats()?.stride, 1);
  assert.ok(receivedRewindUpdates.some((e) => e.source === "dos-config" && e.frames === 0));
  assert.ok(receivedRewindUpdates.some((e) => e.source === "fmtowns-config" && e.frames === 0));
  assert.ok(receivedRewindUpdates.some((e) => e.source === "mcd-config" && e.frames === 0));
  assert.ok(receivedRewindUpdates.some((e) => e.source === "mcd-region" && e.frames === 0));
  assert.ok(receivedRewindUpdates.some((e) => e.source === "mcd-bram-cart" && e.frames === 0));
  assert.equal(
    receivedRewindUpdates.filter((e) => e.source === "global-rewind").length,
    7,
  );
  client.dispose();
});

test("WH-05: multi-disc .cue+.bin swap invokes swap_cue_manifest without hard-resetting rewind, falling back to load_cue_manifest if absent", () => {
  const cueText = 'FILE "disc2.bin" BINARY\n  TRACK 01 MODE1/2352\n    INDEX 01 00:00:00\n';
  const trackData = new Uint8Array(2352);

  for (const [slug, mountFn] of [
    ["dos", mountDosCueBundle],
    ["fmtowns", mountFmTownsCueBundle],
    ["mcd", mountMcdCueBundle],
  ] as const) {
    // 1. Bridge WITH swap_cue_manifest: swap=true calls swap_cue_manifest (preserving rewind)
    let rewindMem = 4096;
    const { bridge: swapBridge, memory: swapMem, calls: swapCalls } = createMinimalWasmBridge(
      slug,
      {
        rewind_memory_bytes: () => rewindMem,
        swap_cue_manifest: (text: string) => {
          swapCalls.push({ method: "swap_cue_manifest", args: [text] });
        },
      },
    );
    const hybridSwap = new WasmHybridCore(slug, swapMem, swapBridge);
    hybridSwap.setRewindConfig(true, 64, 1);
    hybridSwap.runFrame(packToNewBuf(createEmptyInputFrame()));
    assert.ok(hybridSwap.getRewindStats().bufferedFrames > 0);

    const swapRes = mountFn(hybridSwap, "disc2.cue", cueText, [{ name: "disc2.bin", bytes: trackData }], true);
    assert.equal(swapRes.ok, true);
    assert.ok(
      swapCalls.some((c) => c.method === "swap_cue_manifest" && c.args[0] === cueText),
      `${slug}: swap=true must invoke swap_cue_manifest`,
    );
    assert.ok(
      !swapCalls.some((c) => c.method === "load_cue_manifest"),
      `${slug}: swap=true must NOT invoke load_cue_manifest when swap_cue_manifest exists`,
    );
    assert.ok(
      hybridSwap.getRewindStats().bufferedFrames > 0,
      `${slug}: hot-swap via swap_cue_manifest must preserve rewind buffer`,
    );

    // 2. Bridge WITHOUT swap_cue_manifest: swap=true cleanly falls back to load_cue_manifest
    const { bridge: legacyBridge, memory: legacyMem, calls: legacyCalls } =
      createMinimalWasmBridge(slug);
    const hybridLegacy = new WasmHybridCore(slug, legacyMem, legacyBridge);
    const legacyRes = mountFn(
      hybridLegacy,
      "disc2.cue",
      cueText,
      [{ name: "disc2.bin", bytes: trackData }],
      true,
    );
    assert.equal(legacyRes.ok, true);
    assert.ok(
      legacyCalls.some((c) => c.method === "load_cue_manifest" && c.args[0] === cueText),
      `${slug}: must fall back to load_cue_manifest when swap_cue_manifest is absent`,
    );

    // 3. MockCore swap increments disc swap count without resetting state
    const mock = new MockCore(slug);
    const mockSwapRes = mountFn(mock, "disc2.cue", cueText, [{ name: "disc2.bin", bytes: trackData }], true);
    assert.equal(mockSwapRes.ok, true);
    if (slug === "dos") assert.equal(mock.getDosDiscSwapCount(), 1);
    if (slug === "fmtowns") assert.equal(mock.getFmTownsDiscSwapCount(), 1);
    if (slug === "mcd") assert.equal(mock.getMcdDiscSwapCount(), 1);
    mock.dispose();
  }
});

test("WH-06: multi-tab BroadcastChannel locks (mcd-bram, fmtowns-cmos) force Read-Only mode across different titles", async () => {
  assert.equal(MCD_BRAM_LOCK_KEY, "mcd-bram");
  assert.equal(FMTOWNS_CMOS_LOCK_KEY, "fmtowns-cmos");
  assert.equal(getGlobalSystemSaveLockKey("mcd"), "mcd-bram");
  assert.equal(getGlobalSystemSaveLockKey("fmtowns"), "fmtowns-cmos");
  assert.equal(getGlobalSystemSaveLockKey("dos"), null);

  for (const [slug, titleA, titleB, expectedGlobalKey] of [
    ["mcd", "mcd-SonicCD.chd", "mcd-Lunar.chd", "mcd-bram"],
    ["fmtowns", "fmtowns-ZakMcKracken.iso", "fmtowns-TatsujinOh.iso", "fmtowns-cmos"],
  ] as const) {
    const { chA, chB } = createMockBroadcastChannelPair();
    const tabA = new OpfsLockManager(() => chA, `${slug}-tab-a`);
    const tabB = new OpfsLockManager(() => chB, `${slug}-tab-b`);

    // Tab A opens Title A and acquires both per-disc key and global BRAM/CMOS lock
    const globalKey = getGlobalSystemSaveLockKey(slug)!;
    assert.equal(globalKey, expectedGlobalKey);
    assert.equal((await tabA.acquire(globalKey, 20)).status, "owned");
    assert.equal((await tabA.acquire(titleA, 20)).status, "owned");

    // Tab B opens a DIFFERENT Title B: per-disc key succeeds, but global BRAM/CMOS lock conflicts!
    const tabBGlobal = await tabB.acquire(globalKey, 20);
    assert.equal(tabBGlobal.status, "read-only-conflict");
    const tabBDisc = await tabB.acquire(titleB, 20);
    assert.equal(tabBDisc.status, "owned");

    // Even after acquiring per-disc lock for Title B, Tab B MUST remain in Read-Only Conflict mode
    assert.equal(tabB.isReadOnly(globalKey), true);
    assert.equal(tabB.hasAnyConflict(), true);
    assert.equal(tabB.getFirstConflict()?.resourceKey, globalKey);

    // When Tab A switches away / disposes and releases globalKey, Tab B can reclaim it
    tabA.release(globalKey);
    const reclaimed = await tabB.acquire(globalKey, 20);
    assert.equal(reclaimed.status, "owned");
    assert.equal(tabB.hasAnyConflict(), false);

    tabA.dispose();
    tabB.dispose();
  }
});

test("WH-08: detectSystemFromMedia inspects ISO9660 PVD before raw 2352-byte CD sync PSX fallback", () => {
  const makeRaw2352CdImage = (
    pvdSectorByteOffset: 16 | 24,
    systemId: string,
    volumeId = "",
  ): Uint8Array => {
    const buf = new Uint8Array(17 * 2352);
    // Standard 12-byte CD-ROM raw sync header (00 FF*10 00) at sector 0
    buf[0] = 0x00;
    for (let i = 1; i <= 10; i++) buf[i] = 0xff;
    buf[11] = 0x00;
    // ISO9660 Primary Volume Descriptor at LBA 16
    const pvd = 16 * 2352 + pvdSectorByteOffset;
    buf[pvd] = 0x01;
    for (let i = 0; i < 5; i++) buf[pvd + 1 + i] = "CD001".charCodeAt(i);
    for (let i = 0; i < systemId.length; i++) buf[pvd + 8 + i] = systemId.charCodeAt(i);
    for (let i = 0; i < volumeId.length; i++) buf[pvd + 40 + i] = volumeId.charCodeAt(i);
    return buf;
  };

  // Raw 2352-byte Mode 1 (16*2352 + 16) FM Towns .bin image
  assert.equal(
    detectSystemFromMedia("track01.bin", makeRaw2352CdImage(16, "FM TOWNS")),
    "fmtowns",
  );
  // Raw 2352-byte Mode 2 Form 1 (16*2352 + 24) FM Towns .bin image via Volume ID
  assert.equal(
    detectSystemFromMedia("disc.bin", makeRaw2352CdImage(24, "", "FM-TOWNS GAME")),
    "fmtowns",
  );
  // Raw 2352-byte PVD-only Mega-CD / Sega CD .bin images (without sector-0 IP.BIN header)
  assert.equal(
    detectSystemFromMedia("track01.bin", makeRaw2352CdImage(16, "SEGA MEGA-CD")),
    "mcd",
  );
  assert.equal(
    detectSystemFromMedia("track01.bin", makeRaw2352CdImage(24, "SEGA CD")),
    "mcd",
  );
  // Raw 2352-byte Saturn & PSP PVD images also beat generic PSX fallback
  assert.equal(
    detectSystemFromMedia("track01.bin", makeRaw2352CdImage(16, "SEGA SEGASATURN")),
    "saturn",
  );
  assert.equal(
    detectSystemFromMedia("track01.bin", makeRaw2352CdImage(16, "PSP GAME")),
    "psp",
  );
  // Unidentified raw 2352-byte CD sync image still falls back cleanly to PSX
  const genericRawCd = new Uint8Array(2352);
  genericRawCd[0] = 0x00;
  for (let i = 1; i <= 10; i++) genericRawCd[i] = 0xff;
  genericRawCd[11] = 0x00;
  assert.equal(detectSystemFromMedia("track01.bin", genericRawCd), "psx");
});

test("WH-10: FM Towns W3C Gamepad L1/LB triggers Z ONLY (clears BUTTON_BITS.L) and R1/RB triggers R (C) ONLY", () => {
  const fmDesc = createSystemDescriptor("fmtowns");
  const mgr = new InputManager(fmDesc);
  const makeGamepad = (pressedIndices: number[]): Gamepad => {
    const buttons = Array.from({ length: 16 }, (_, idx) => ({
      pressed: pressedIndices.includes(idx),
      touched: pressedIndices.includes(idx),
      value: pressedIndices.includes(idx) ? 1 : 0,
    }));
    return {
      id: "Standard W3C Gamepad",
      index: 0,
      connected: true,
      timestamp: 0,
      mapping: "standard",
      axes: [0, 0, 0, 0],
      buttons,
    } as unknown as Gamepad;
  };

  // L1/LB (buttons[4]) must set BUTTON_BITS.Z ONLY and clear BUTTON_BITS.L so C is never fired
  const l1State = unpackInputFrame(mgr.samplePacked([makeGamepad([4])]));
  const l1Mask = l1State.padButtons[0]!;
  assert.equal((l1Mask & BUTTON_BITS.Z) !== 0, true, "L1/LB must assert Z on FM Towns");
  assert.equal((l1Mask & BUTTON_BITS.L) !== 0, false, "L1/LB must clear L bit on FM Towns");
  assert.equal((l1Mask & BUTTON_BITS.R) !== 0, false, "L1/LB must not assert R bit on FM Towns");

  // R1/RB (buttons[5]) must set BUTTON_BITS.R (C) ONLY and never assert Z or L
  const r1State = unpackInputFrame(mgr.samplePacked([makeGamepad([5])]));
  const r1Mask = r1State.padButtons[0]!;
  assert.equal((r1Mask & BUTTON_BITS.R) !== 0, true, "R1/RB must assert R (C) on FM Towns");
  assert.equal((r1Mask & BUTTON_BITS.Z) !== 0, false, "R1/RB must not assert Z on FM Towns");
  assert.equal((r1Mask & BUTTON_BITS.L) !== 0, false, "R1/RB must not assert L on FM Towns");
});

test("WH-16: MCD_DISPLAY_MAX_HEIGHT === 480 and resolveLogicalDisplaySize preserves progressive DOS/FM Towns while keeping PAL 480i MCD & legacy consoles", () => {
  assert.equal(MCD_DISPLAY_MAX_HEIGHT, 480);
  assert.equal(createSystemDescriptor("mcd").displays[0]!.maxHeight, 480);

  // Progressive DOS Mode X (320x400 / 320x480) must NOT be halved
  const dos320x400 = resolveLogicalDisplaySize(320, 400, {
    systemSlug: "dos",
    interlacedField: "progressive",
  });
  assert.equal(dos320x400.logicalWidth, 320);
  assert.equal(dos320x400.logicalHeight, 400);
  assert.equal(dos320x400.isInterlacedHeight, false);

  const dos320x480 = resolveLogicalDisplaySize(320, 480, {
    systemSlug: "dos",
    interlacedField: "progressive",
  });
  assert.equal(dos320x480.logicalWidth, 320);
  assert.equal(dos320x480.logicalHeight, 480);
  assert.equal(dos320x480.isInterlacedHeight, false);

  const dosCal11 = createCalibrationForSystem("dos", { parMode: "1:1" });
  const dosVp11 = computeDisplayViewport(1000, 1000, 320, 400, dosCal11, "progressive");
  assert.ok(
    Math.abs(dosVp11.width / dosVp11.height - 320 / 400) < 0.02,
    "DOS 320x400 under 1:1 PAR must preserve 320:400 aspect (not halved to 320:200)",
  );
  const dosVpInt = computeDisplayViewport(
    960,
    960,
    320,
    400,
    { ...dosCal11, integerScale: true },
    "progressive",
  );
  assert.equal(dosVpInt.height, 800, "DOS 320x400 integer scale 2x height must be 800 (not 4x 200)");

  // Progressive FM Towns 512x240 and 512x480 must NOT be halved horizontally or vertically
  const fm512x240 = resolveLogicalDisplaySize(512, 240, {
    systemSlug: "fmtowns",
    interlacedField: "progressive",
  });
  assert.equal(fm512x240.logicalWidth, 512);
  assert.equal(fm512x240.logicalHeight, 240);
  assert.equal(fm512x240.isHiRes, false);
  assert.equal(fm512x240.isInterlacedHeight, false);

  const fm512x480 = resolveLogicalDisplaySize(512, 480, {
    systemSlug: "fmtowns",
    interlacedField: "progressive",
  });
  assert.equal(fm512x480.logicalWidth, 512);
  assert.equal(fm512x480.logicalHeight, 480);
  assert.equal(fm512x480.isHiRes, false);
  assert.equal(fm512x480.isInterlacedHeight, false);

  const fmCal11 = createCalibrationForSystem("fmtowns", { parMode: "1:1" });
  const fmVp512x480 = computeDisplayViewport(1024, 960, 512, 480, fmCal11, "progressive");
  assert.ok(
    Math.abs(fmVp512x480.width / fmVp512x480.height - 512 / 480) < 0.02,
    "FM Towns 512x480 under 1:1 PAR must preserve 512:480 aspect",
  );

  // Explicit progressive without slug also avoids halving 320x400
  const genericProg = resolveLogicalDisplaySize(320, 400, { interlacedField: "progressive" });
  assert.equal(genericProg.logicalHeight, 400);
  assert.equal(genericProg.isInterlacedHeight, false);

  // PAL Mega-CD 480i (320x480 interlaced) resolves cleanly to 320x240 logical interlaced
  const mcd480i = describeFramePresentation(
    {
      displayId: 0,
      width: 320,
      height: 480,
      strideBytes: 320 * 4,
      format: "rgba8888",
      pixels: new Uint8Array(0),
      interlacedField: "odd",
    },
    "mcd",
  );
  assert.equal(mcd480i.logicalWidth, 320);
  assert.equal(mcd480i.logicalHeight, 240);
  assert.equal(mcd480i.isInterlaced, true);
  assert.equal(describeMcdDisplayMode(320, 480, { region: "eu", deinterlace: "weave" }).interlaced, true);

  // Saved OPFS calibration without systemSlug still gets systemSlug stamped by resolveSystemCalibrationConfig
  const resolvedDos = resolveSystemCalibrationConfig(
    "dos",
    { parMode: "1:1", overscanCrop: false, integerScale: false },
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
    },
  );
  assert.equal(resolvedDos.systemSlug, "dos");
});

test("WH-11b + WH-13a + WH-15 + WH-17: LocalServerCore disc swap, mountCueBundle, useWasmJit isolation & AppShell wiring", async () => {
  // WH-11b: disc-swap slot mapping & mountDragFile routing
  assert.equal(resolveLocalServerDiscSwapSlot("dos"), DOS_MEDIA_SLOT.CDROM);
  assert.equal(resolveLocalServerDiscSwapSlot("fmtowns"), FMTOWNS_MEDIA_SLOT.CDROM);
  assert.equal(resolveLocalServerDiscSwapSlot("mcd"), MCD_MEDIA_SLOT.DISC);

  // WH-13a: sanitizeLocalServerConfigPatch strips browser-only useWasmJit
  assert.deepEqual(
    sanitizeLocalServerConfigPatch({
      dosProfile: "pc386dx",
      dosRamMb: 16,
      useWasmJit: true,
    }),
    { dosProfile: "pc386dx", dosRamMb: 16 },
  );
  assert.deepEqual(sanitizeLocalServerConfigPatch({ useWasmJit: true }), {});

  const socket = new FakeServerSocket();
  const server = new LocalServerCore({
    webSocketFactory: () => {
      setTimeout(() => socket.open(), 0);
      return socket;
    },
  });
  await server.connect({ hostPort: "127.0.0.1:4123", token: "test-token" });

  // WH-11b: swap single-file discs over LocalServerCore.mountDragFile for dos, fmtowns & mcd
  const makeFakeFile = (name: string, bytes: Uint8Array) => ({
    name,
    size: bytes.byteLength,
    async arrayBuffer(): Promise<ArrayBuffer> {
      return new Uint8Array(bytes).buffer as ArrayBuffer;
    },
    slice(start?: number, end?: number) {
      const sub = bytes.subarray(start ?? 0, end ?? bytes.byteLength);
      return {
        async arrayBuffer(): Promise<ArrayBuffer> {
          return new Uint8Array(sub).buffer as ArrayBuffer;
        },
      };
    },
  });

  for (const slug of ["dos", "fmtowns", "mcd"] as const) {
    const slotId = resolveLocalServerDiscSwapSlot(slug);
    const mode = await server.mountDragFile(
      slotId,
      makeFakeFile(`${slug}_disc2.iso`, new Uint8Array(2048)),
      slug,
    );
    assert.equal(mode, "inline");
  }

  // WH-17: mountCueBundle stages tracks via cue-track + finalizes via cue-manifest
  const cueText =
    'FILE "track01.bin" BINARY\n  TRACK 01 MODE1/2352\n    INDEX 01 00:00:00\nFILE "track02.bin" BINARY\n  TRACK 02 AUDIO\n    INDEX 01 00:00:00\n';
  const stagedRes = await server.mountCueBundle(
    cueText,
    [
      { name: "track01.bin", bytes: new Uint8Array(2352).fill(0x11) },
      { name: "track02.bin", file: makeFakeFile("track02.bin", new Uint8Array(2352).fill(0x22)) },
    ],
    { systemSlug: "mcd", slotId: MCD_MEDIA_SLOT.DISC, swap: true },
  );
  assert.equal(stagedRes.mode, "cue-track+cue-manifest");
  assert.equal(stagedRes.tracksMounted, 2);
  assert.equal(stagedRes.totalBytes, new TextEncoder().encode(cueText).byteLength + 2352 * 2);

  const cueReqs = socket.sentControls.filter(
    (c) =>
      c.op === "mount_drag_media" &&
      ((c.params as Record<string, unknown>)?.mode === "cue-track" ||
        (c.params as Record<string, unknown>)?.mode === "cue-manifest"),
  );
  assert.equal(cueReqs.length, 3);
  assert.equal((cueReqs[0]!.params as Record<string, unknown>).mode, "cue-track");
  assert.equal((cueReqs[0]!.params as Record<string, unknown>).fileName, "track01.bin");
  assert.equal((cueReqs[0]!.params as Record<string, unknown>).system, "mcd");
  assert.equal((cueReqs[1]!.params as Record<string, unknown>).mode, "cue-track");
  assert.equal((cueReqs[1]!.params as Record<string, unknown>).fileName, "track02.bin");
  assert.equal((cueReqs[2]!.params as Record<string, unknown>).mode, "cue-manifest");
  assert.equal((cueReqs[2]!.params as Record<string, unknown>).cueText, cueText);
  assert.equal((cueReqs[2]!.params as Record<string, unknown>).swap, true);

  // WH-17: optional single-RPC cue-bundle mode & >64 MiB track guard
  const bundleRes = await server.mountCueBundle(
    cueText,
    [{ name: "track01.bin", bytes: new Uint8Array(2352) }],
    { systemSlug: "fmtowns", slotId: FMTOWNS_MEDIA_SLOT.CDROM, useSingleBundleRpc: true },
  );
  assert.equal(bundleRes.mode, "cue-bundle");
  assert.equal(bundleRes.tracksMounted, 1);

  let oversizeErr = "";
  try {
    await server.mountCueBundle(cueText, [
      { name: "huge.bin", bytes: new Uint8Array(SERVER_INLINE_MEDIA_LIMIT_BYTES + 1) },
    ]);
  } catch (err) {
    oversizeErr = err instanceof Error ? err.message : String(err);
  }
  assert.ok(/64 MiB/.test(oversizeErr), "Expected >64 MiB cue track rejection error");

  // Structural AppShell wiring verification (WH-06, WH-11b, WH-13a, WH-15, WH-17)
  const appShellSrc = readFileSync(resolve(WEB_ROOT, "src/ui/app-shell.ts"), "utf8");
  assert.ok(appShellSrc.includes("this.dosCow.dispose();"), "WH-15: AppShell.dispose disposes dosCow");
  assert.ok(
    appShellSrc.includes("this.fmtownsCow.dispose();"),
    "WH-15: AppShell.dispose disposes fmtownsCow",
  );
  assert.ok(
    appShellSrc.includes('resolveLocalServerDiscSwapSlot("dos")') &&
      appShellSrc.includes('resolveLocalServerDiscSwapSlot("fmtowns")') &&
      appShellSrc.includes('resolveLocalServerDiscSwapSlot("mcd")'),
    "WH-11b: AppShell routes dos/fmtowns/mcd disc swaps to LocalServerCore.mountDragFile",
  );
  assert.ok(
    appShellSrc.includes("this.serverCore.mountCueBundle("),
    "WH-17: AppShell routes handle{Dos,FmTowns,Mcd}CueBundle to serverCore.mountCueBundle",
  );
  assert.ok(
    appShellSrc.includes("sanitizeLocalServerConfigPatch("),
    "WH-13a: AppShell strips browser-only useWasmJit before forwarding to Local Native Server",
  );
  assert.ok(
    appShellSrc.includes("getGlobalSystemSaveLockKey("),
    "WH-06: AppShell acquires global mcd-bram / fmtowns-cmos BroadcastChannel locks",
  );

  server.disconnect("done");
});

test("FMT-22: FmTowns33 display label accurately reports 33 MHz 386DX across MockCore & UI panels", () => {
  assert.equal(fmtownsProfileDisplayName("fmtowns33"), "FM Towns II (33 MHz 386DX)");
  assert.equal(createSystemDescriptor("fmtowns").displayName, "FM Towns II (33 MHz 386DX)");

  const storagePanelSrc = readFileSync(
    resolve(WEB_ROOT, "src/ui/components/wmul-storage-panel.ts"),
    "utf8",
  );
  const displayPanelSrc = readFileSync(
    resolve(WEB_ROOT, "src/ui/components/wmul-display-panel.ts"),
    "utf8",
  );
  assert.equal(storagePanelSrc.includes("486DX"), false);
  assert.equal(displayPanelSrc.includes("486DX"), false);
  assert.ok(storagePanelSrc.includes("FM Towns II (33 MHz 386DX)"));
  assert.ok(displayPanelSrc.includes("33 MHz 386DX"));
});
