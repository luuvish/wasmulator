// SPDX-License-Identifier: MIT
// Comprehensive Phase 21 Wave 2 Web Runtime unit & integration test suite:
// - ColecoVision (`coleco`, SystemId = 27, `WasmulatorColeco`)
// - Atari 2600 (VCS) & Atari 7800 (ProSystem) (`atari`, SystemId = 28, `WasmulatorAtari`)
// - Atari Lynx (I / II) (`lynx`, SystemId = 29, `WasmulatorLynx`)
// Covers locked ABI contracts across MockCore, WasmHybridCore, and LocalServerCore parity:
// package.json (zero runtime deps + build:wasm:{coleco,atari,lynx}), SystemIds & descriptors,
// locked WASM exports (#22/#23/#24), worker control dispatchers & rewind sync, media auto-detect
// & .lnx byte 58/59/60 header inspection (zero regression on MSX/PSX/X68k), display calibration,
// 20-bit Coleco keypad + Roller, Atari ProLine/Paddles/6-bit console switches, Lynx TATE rotation
// + Alt+R + zero double-rotation, neutral MIT SVG touch pads, 1:1 Rust cheat_p21.rs parity,
// OPFS EEPROM/HSC/SaveKey persistence + BroadcastChannel multi-tab locks, BYO firmware & HLE badges,
// MockCore lifecycles (SaveState WMLT / Rewind / WMOV v2), and LocalServerCore parity.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  ATARI_CHEAT_REGION_CART_RAM,
  ATARI_CHEAT_REGION_RAM,
  AtariCheatDecoder,
  COLECO_CHEAT_REGION_RAM,
  ColecoCheatDecoder,
  getCheatFormatHint,
  getCheatPlaceholder,
  LYNX_CHEAT_REGION_RAM,
  LynxCheatDecoder,
  parseCheatCode,
} from "../src/abi/cheats.js";
import {
  ATARI_BUTTON_BITS,
  ATARI_SYSTEM_FLAGS,
  COLECO_BUTTON_BITS,
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  LYNX_BUTTON_BITS,
  LYNX_SCREEN_FLIP_COMBO,
  packInputFrame,
  padButtonBit,
  POINTER_FLAG,
  unpackInputFrame,
  type InputFrame,
} from "../src/abi/input-frame.js";
import {
  atariProfileDisplayName,
  colecoProfileDisplayName,
  createSystemDescriptor,
  lynxProfileDisplayName,
  MockCore,
} from "../src/abi/mock-core.js";
import {
  decodeWmlt,
  decodeWmov,
  encodeWmov,
  RewindBuffer,
} from "../src/abi/rewind-and-containers.js";
import {
  ATARI_2600_DISPLAY_WIDTH,
  ATARI_2600_NTSC_HEIGHT,
  ATARI_2600_PAL_HEIGHT,
  ATARI_7800_BIOS_NTSC_SIZE_BYTES,
  ATARI_7800_BIOS_PAL_SIZE_BYTES,
  ATARI_7800_DISPLAY_HEIGHT,
  ATARI_7800_HIGH_WIDTH,
  ATARI_DISPLAY_MAX_HEIGHT,
  ATARI_DISPLAY_MAX_WIDTH,
  ATARI_FIRMWARE_KEYS,
  ATARI_HSC_NVRAM_SIZE_BYTES,
  ATARI_MEDIA_SLOT,
  ATARI_NTSC_FPS,
  ATARI_PAL_FPS,
  ATARI_SAVEKEY_EEPROM_SIZE_BYTES,
  COLECO_BIOS_SIZE_BYTES,
  COLECO_DISPLAY_HEIGHT,
  COLECO_DISPLAY_OVERSCAN_HEIGHT,
  COLECO_DISPLAY_OVERSCAN_WIDTH,
  COLECO_DISPLAY_WIDTH,
  COLECO_EEPROM_DEFAULT_SIZE_BYTES,
  COLECO_FIRMWARE_KEYS,
  COLECO_MEDIA_SLOT,
  COLECO_NTSC_FPS,
  COLECO_PAL_FPS,
  DEFAULT_AMIGA_RUNTIME_CONFIG,
  DEFAULT_ATARI_RUNTIME_CONFIG,
  DEFAULT_COLECO_RUNTIME_CONFIG,
  DEFAULT_CPS_RUNTIME_CONFIG,
  DEFAULT_DC_RUNTIME_CONFIG,
  DEFAULT_GB_RUNTIME_CONFIG,
  DEFAULT_LYNX_RUNTIME_CONFIG,
  DEFAULT_MCD_RUNTIME_CONFIG,
  DEFAULT_MD_RUNTIME_CONFIG,
  DEFAULT_N64_RUNTIME_CONFIG,
  DEFAULT_NDS_RUNTIME_CONFIG,
  DEFAULT_PSP_RUNTIME_CONFIG,
  DEFAULT_PSX_RUNTIME_CONFIG,
  DEFAULT_SATURN_RUNTIME_CONFIG,
  DEFAULT_SNES_RUNTIME_CONFIG,
  detectAtariMediaSlot,
  detectColecoMediaSlot,
  detectLynxMediaSlot,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  detectSystemFromMedia,
  LYNX_BOOT_ROM_SIZE_BYTES,
  LYNX_DISPLAY_HEIGHT,
  LYNX_DISPLAY_MAX_HEIGHT,
  LYNX_DISPLAY_MAX_WIDTH,
  LYNX_DISPLAY_WIDTH,
  LYNX_EEPROM_DEFAULT_SIZE_BYTES,
  LYNX_FIRMWARE_KEYS,
  LYNX_FPS,
  LYNX_MEDIA_SLOT,
  SYSTEM_SLUGS,
  SystemId,
  systemIdFromSlug,
  systemSlugFromId,
} from "../src/abi/types.js";
import {
  WasmHybridCore,
  type WasmBridgeMachineInstance,
} from "../src/abi/wasm-loader.js";
import { InputManager } from "../src/input/input-manager.js";
import {
  deriveVirtualPadLayout,
  renderVirtualPadSvgMarkup,
} from "../src/input/virtual-pad-svg.js";
import {
  computeDisplayViewport,
  createCalibrationForSystem,
  describeAtariDisplayMode,
  describeColecoDisplayMode,
  describeLynxDisplayMode,
  resolveAtariDisplayDimensions,
  resolveAtariNativeFps,
  resolveColecoDisplayDimensions,
  resolveColecoNativeFps,
  resolveLynxDisplayDimensions,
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
  OpfsLockManager,
  type OpfsLockChannelLike,
} from "../src/storage/opfs-lock.js";
import {
  ATARI_HSC_LOCK_KEY,
  createFormattedAtariHscNvram,
  createFormattedAtariSaveKeyEeprom,
  createFormattedColecoEeprom,
  createFormattedLynxEeprom,
  getAtariFirmwareSlotHint,
  getColecoFirmwareSlotHint,
  getLynxFirmwareSlotHint,
  inspectAtariMediaHeader,
  inspectColecoMediaHeader,
  inspectLynxMediaHeader,
  OpfsStore,
  validateAtariFirmwareBytes,
  validateColecoFirmwareBytes,
  validateLynxFirmwareBytes,
} from "../src/storage/opfs-store.js";
import {
  ATARI_DIRECT_BOOT_BADGE,
  COLECO_HLE_OS7_BADGE,
  formatAtariFirmwareStatus,
  formatColecoFirmwareStatus,
  formatLynxFirmwareStatus,
  getAtariFirmwareSlots,
  getColecoFirmwareSlots,
  getFirmwareSlotSizeHint,
  getLynxFirmwareSlots,
  LYNX_HLE_BOOT_BADGE,
} from "../src/ui/firmware-registry.js";
import {
  ATARI_CONFIG_STORAGE_KEY,
  atariHscNvramFilename,
  atariSaveKeyEepromFilename,
  buildAtariServerConfigPayload,
  buildColecoServerConfigPayload,
  buildLynxServerConfigPayload,
  COLECO_CONFIG_STORAGE_KEY,
  colecoSaveFilename,
  createInitialAtariHscSlotEntry,
  createInitialAtariSaveKeySlotEntry,
  getGlobalSystemSaveLockKey,
  hasPrimaryMountedMedia,
  isDedicatedSaveNamespaceMediaSlot,
  LYNX_CONFIG_STORAGE_KEY,
  lynxEepromFilename,
  resolveAtariRuntimeConfig,
  resolveBatteryFlushFilename,
  resolveColecoRuntimeConfig,
  resolveGlobalShortcut,
  resolveLynxRuntimeConfig,
  resolveSystemCalibrationConfig,
  shouldFlushMediaSlotInBatteryPass,
  shouldKeepActiveSystemForSharedOpticalMedia,
  shouldLoadPerGameBatteryFileOnMediaMount,
} from "../src/ui/shell-policy.js";
import {
  ATARI_REWIND_STRIDE_DEFAULT,
  dispatchAtariControlMessage,
  recommendedAtariRewindStride,
} from "../src/worker/atari-control.js";
import {
  COLECO_REWIND_STRIDE_DEFAULT,
  dispatchColecoControlMessage,
  recommendedColecoRewindStride,
} from "../src/worker/coleco-control.js";
import {
  cycleLynxOrientation,
  dispatchLynxControlMessage,
  LYNX_REWIND_STRIDE_DEFAULT,
  recommendedLynxRewindStride,
  resolveLynxEffectiveOrientation,
  rotateLynxInputBits,
} from "../src/worker/lynx-control.js";
import type { WorkerToMainMessage } from "../src/worker/protocol.js";
import { EmulatorWorkerClient } from "../src/worker/worker-client.js";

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
          sessionToken: "sess-p21",
          hostKind: "rust-cli",
          gpuBackend: "wgpu-metal",
          jitBackend: "cranelift",
          availableSystems: ["coleco", "atari", "lynx"],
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
  slug: "coleco" | "atari" | "lynx",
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
      return new Uint8Array([0xee, 0x50, slotId & 0xff, 0x01]);
    },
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

function buildLnxRom(rotationByte58: number, audinByte59 = 0, eepromByte60 = 0): Uint8Array {
  const rom = new Uint8Array(64 + 256);
  rom.set(new TextEncoder().encode("LYNX"), 0);
  rom[4] = 0x01; // page size bank 0
  rom[8] = 0x01; // version 1
  rom[58] = rotationByte58 & 0xff;
  rom[59] = audinByte59 & 0xff;
  rom[60] = eepromByte60 & 0xff;
  return rom;
}

function buildA78Rom(pokeyFlags = 0x01): Uint8Array {
  const rom = new Uint8Array(128 + 16384);
  rom[0] = 3; // version
  rom.set(new TextEncoder().encode("ATARI7800"), 1);
  rom[53] = 0x00;
  rom[54] = pokeyFlags;
  rom[57] = 0x00; // NTSC
  return rom;
}

// ============================================================================
// 1. Package, SystemIds (27/28/29), Slugs, Descriptors & WASM Manifests
// ============================================================================

test("Phase 21: package.json zero runtime deps, build:wasm:{coleco,atari,lynx}, public/wasm/README & SystemIds 27/28/29", () => {
  const pkg = JSON.parse(readFileSync(resolve(WEB_ROOT, "package.json"), "utf8")) as {
    dependencies?: Record<string, string>;
    scripts?: Record<string, string>;
  };
  assert.deepEqual(
    pkg.dependencies ?? {},
    {},
    "apps/web must keep zero external runtime dependencies",
  );
  for (const slug of ["coleco", "atari", "lynx"] as const) {
    const script = pkg.scripts?.[`build:wasm:${slug}`];
    assert.ok(script, `Missing build:wasm:${slug} script`);
    assert.ok(script.includes(`wasmulator-${slug}.wasm`));
    assert.ok(script.includes("wasm32-unknown-unknown"));
    assert.ok(script.includes("simd128"));
  }

  const wasmReadme = readFileSync(resolve(WEB_ROOT, "public/wasm/README.md"), "utf8");
  assert.ok(wasmReadme.includes("wasmulator-coleco.wasm"));
  assert.ok(wasmReadme.includes("wasmulator-atari.wasm"));
  assert.ok(wasmReadme.includes("wasmulator-lynx.wasm"));

  assert.equal(SystemId.Coleco, 27);
  assert.equal(SystemId.Atari, 28);
  assert.equal(SystemId.Lynx, 29);
  assert.ok(SYSTEM_SLUGS.includes("coleco"));
  assert.ok(SYSTEM_SLUGS.includes("atari"));
  assert.ok(SYSTEM_SLUGS.includes("lynx"));
  assert.equal(systemIdFromSlug("coleco"), SystemId.Coleco);
  assert.equal(systemIdFromSlug("atari"), SystemId.Atari);
  assert.equal(systemIdFromSlug("lynx"), SystemId.Lynx);
  assert.equal(systemSlugFromId(27), "coleco");
  assert.equal(systemSlugFromId(28), "atari");
  assert.equal(systemSlugFromId(29), "lynx");

  // ColecoVision descriptor
  const coleco = createSystemDescriptor("coleco");
  assert.equal(coleco.id, SystemId.Coleco);
  assert.equal(coleco.slug, "coleco");
  assert.equal(coleco.displays[0]!.maxWidth, COLECO_DISPLAY_OVERSCAN_WIDTH);
  assert.equal(coleco.displays[0]!.maxHeight, COLECO_DISPLAY_OVERSCAN_HEIGHT);
  assert.equal(coleco.defaultRewindStride, 1);
  assert.deepEqual(
    coleco.mediaSlots.map((s) => s.slotId),
    [COLECO_MEDIA_SLOT.CARTRIDGE, COLECO_MEDIA_SLOT.SAVE],
  );
  assert.equal(coleco.mediaSlots[COLECO_MEDIA_SLOT.SAVE]!.writable, true);
  assert.deepEqual(
    coleco.firmwareSlots.map((f) => f.key),
    [...COLECO_FIRMWARE_KEYS],
  );
  assert.equal(coleco.firmwareSlots[0]!.required, false);
  assert.ok(coleco.inputPorts.some((p) => p.device.kind === "pointer" && p.device.relative));

  // Atari 2600/7800 descriptor
  const atari = createSystemDescriptor("atari");
  assert.equal(atari.id, SystemId.Atari);
  assert.equal(atari.slug, "atari");
  assert.equal(atari.displays[0]!.maxWidth, ATARI_DISPLAY_MAX_WIDTH);
  assert.equal(atari.displays[0]!.maxHeight, ATARI_DISPLAY_MAX_HEIGHT);
  assert.equal(atari.defaultRewindStride, 1);
  assert.deepEqual(
    atari.mediaSlots.map((s) => s.slotId),
    [ATARI_MEDIA_SLOT.CARTRIDGE, ATARI_MEDIA_SLOT.HSC_NVRAM, ATARI_MEDIA_SLOT.SAVEKEY_EEPROM],
  );
  assert.equal(atari.mediaSlots[ATARI_MEDIA_SLOT.HSC_NVRAM]!.writable, true);
  assert.equal(atari.mediaSlots[ATARI_MEDIA_SLOT.SAVEKEY_EEPROM]!.writable, true);
  assert.deepEqual(
    atari.firmwareSlots.map((f) => f.key),
    [...ATARI_FIRMWARE_KEYS],
  );
  assert.equal(atari.firmwareSlots[0]!.required, false);
  assert.ok(atari.inputPorts.some((p) => p.device.kind === "pointer" && p.device.relative));

  // Atari Lynx descriptor
  const lynx = createSystemDescriptor("lynx");
  assert.equal(lynx.id, SystemId.Lynx);
  assert.equal(lynx.slug, "lynx");
  assert.equal(lynx.displays[0]!.maxWidth, LYNX_DISPLAY_MAX_WIDTH);
  assert.equal(lynx.displays[0]!.maxHeight, LYNX_DISPLAY_MAX_HEIGHT);
  assert.equal(lynx.defaultRewindStride, 1);
  assert.deepEqual(
    lynx.mediaSlots.map((s) => s.slotId),
    [LYNX_MEDIA_SLOT.CART, LYNX_MEDIA_SLOT.EEPROM],
  );
  assert.equal(lynx.mediaSlots[LYNX_MEDIA_SLOT.EEPROM]!.writable, true);
  assert.deepEqual(
    lynx.firmwareSlots.map((f) => f.key),
    [...LYNX_FIRMWARE_KEYS],
  );
  assert.equal(lynx.firmwareSlots[0]!.required, false);
});

// ============================================================================
// 2. Locked WASM Bridge ABI Contracts (WasmulatorColeco/Atari/Lynx)
// ============================================================================

test("Phase 21: WasmHybridCore('coleco') forwards locked WasmulatorColeco ABI exports, dirty slots & BYO validation", () => {
  let dirtyMask = 0;
  const { bridge, memory, calls, setRewindMemBytes } = createMinimalWasmBridge("coleco", {
    set_coleco_config: (region, sgm, spriteLimit, overscanBorder, biosMode, controller) => {
      setRewindMemBytes(0);
      calls.push({
        method: "set_coleco_config",
        args: [region, sgm, spriteLimit, overscanBorder, biosMode, controller],
      });
    },
    set_coleco_region: (region) => {
      setRewindMemBytes(0);
      calls.push({ method: "set_coleco_region", args: [region] });
    },
    set_coleco_sgm: (enabled) => {
      calls.push({ method: "set_coleco_sgm", args: [enabled] });
    },
    set_coleco_video_options: (spriteLimit, overscanBorder) => {
      calls.push({ method: "set_coleco_video_options", args: [spriteLimit, overscanBorder] });
    },
    set_coleco_bios_mode: (biosMode) => {
      calls.push({ method: "set_coleco_bios_mode", args: [biosMode] });
    },
    set_coleco_controller: (controller) => {
      calls.push({ method: "set_coleco_controller", args: [controller] });
    },
    coleco_media_slot_dirty: (slotId) => (dirtyMask & (1 << slotId)) !== 0,
  });

  const core = new WasmHybridCore("coleco", memory, bridge);
  core.setRewindConfig(true, 64, 1);
  core.runFrame(packToNewBuf(createEmptyInputFrame()));
  assert.ok(core.getRewindStats().bufferedFrames > 0);

  core.setColecoConfig({
    region: "pal",
    sgm: true,
    spriteLimit: false,
    overscanBorder: true,
    biosMode: "hle",
    controller: "super-action",
  });
  assert.deepEqual(calls.at(-1), {
    method: "set_coleco_config",
    args: ["pal", true, false, true, "hle", "super-action"],
  });
  assert.equal(core.getColecoConfig().region, "pal");
  assert.equal(core.getColecoConfig().sgm, true);
  assert.equal(core.getColecoConfig().spriteLimit, false);
  assert.equal(core.getColecoConfig().overscanBorder, true);
  assert.equal(core.getColecoConfig().biosMode, "hle");
  assert.equal(core.getColecoConfig().controller, "super-action");
  assert.equal(core.getRewindStats().bufferedFrames, 0);

  core.setColecoRegion("ntsc");
  assert.deepEqual(calls.at(-1), { method: "set_coleco_region", args: ["ntsc"] });
  core.setColecoSgm(false);
  assert.deepEqual(calls.at(-1), { method: "set_coleco_sgm", args: [false] });
  core.setColecoVideoOptions(true, false);
  assert.deepEqual(calls.at(-1), { method: "set_coleco_video_options", args: [true, false] });
  core.setColecoBiosMode("bios");
  assert.deepEqual(calls.at(-1), { method: "set_coleco_bios_mode", args: ["bios"] });
  core.setColecoController("roller");
  assert.deepEqual(calls.at(-1), { method: "set_coleco_controller", args: ["roller"] });

  core.mountMedia(COLECO_MEDIA_SLOT.SAVE, "save.eep", new Uint8Array(1024), 1024, true);
  dirtyMask = 1 << COLECO_MEDIA_SLOT.SAVE;
  assert.deepEqual(core.consumeDirtyMediaSlots(), [COLECO_MEDIA_SLOT.SAVE]);
  assert.deepEqual(core.getBatteryRam(), new Uint8Array([0xee, 0x50, 1, 0x01]));
  core.loadBatteryRam(new Uint8Array([0x11, 0x22]));
  assert.ok(calls.some((c) => c.method === "mount_media" && c.args[0] === COLECO_MEDIA_SLOT.SAVE));

  assert.throws(() => core.mountFirmware("coleco-bios", new Uint8Array(4096)));
  core.mountFirmware("coleco-bios", new Uint8Array(COLECO_BIOS_SIZE_BYTES));
  assert.ok(calls.some((c) => c.method === "mount_firmware" && c.args[0] === "coleco-bios"));
});

test("Phase 21: WasmHybridCore('atari') forwards locked WasmulatorAtari ABI exports, active model & HSC/SaveKey", () => {
  let dirtyMask = 0;
  let activeModel = "atari2600";
  const { bridge, memory, calls, setRewindMemBytes } = createMinimalWasmBridge("atari", {
    set_atari_config: (model, region, phosphor, artifact, controller, pokey, hsc) => {
      setRewindMemBytes(0);
      if (model === "atari7800") activeModel = "atari7800";
      calls.push({
        method: "set_atari_config",
        args: [model, region, phosphor, artifact, controller, pokey, hsc],
      });
    },
    set_atari_model: (model) => {
      setRewindMemBytes(0);
      activeModel = model === "atari7800" ? "atari7800" : "atari2600";
      calls.push({ method: "set_atari_model", args: [model] });
    },
    set_atari_region: (region) => {
      setRewindMemBytes(0);
      calls.push({ method: "set_atari_region", args: [region] });
    },
    set_atari_video_options: (phosphor, artifact) => {
      calls.push({ method: "set_atari_video_options", args: [phosphor, artifact] });
    },
    set_atari_controller: (controller) => {
      calls.push({ method: "set_atari_controller", args: [controller] });
    },
    set_atari_pokey: (pokey) => {
      calls.push({ method: "set_atari_pokey", args: [pokey] });
    },
    set_atari_hsc_enabled: (enabled) => {
      calls.push({ method: "set_atari_hsc_enabled", args: [enabled] });
    },
    atari_active_model: () => activeModel,
    atari_media_slot_dirty: (slotId) => (dirtyMask & (1 << slotId)) !== 0,
  });

  const core = new WasmHybridCore("atari", memory, bridge);
  core.setAtariConfig({
    model: "atari7800",
    region: "pal",
    phosphorBlend: true,
    artifactColors: true,
    controller: "proline",
    pokey: "4000",
    hscEnabled: true,
  });
  assert.deepEqual(calls.at(-1), {
    method: "set_atari_config",
    args: ["atari7800", "pal", true, true, "proline", "4000", true],
  });
  assert.equal(core.getAtariActiveModel(), "atari7800");

  core.setAtariModel("atari2600");
  assert.equal(core.getAtariActiveModel(), "atari2600");
  core.setAtariRegion("ntsc");
  assert.deepEqual(calls.at(-1), { method: "set_atari_region", args: ["ntsc"] });
  core.setAtariVideoOptions(true, false);
  assert.deepEqual(calls.at(-1), { method: "set_atari_video_options", args: [true, false] });
  core.setAtariController("paddle");
  assert.deepEqual(calls.at(-1), { method: "set_atari_controller", args: ["paddle"] });
  core.setAtariPokey("0450");
  assert.deepEqual(calls.at(-1), { method: "set_atari_pokey", args: ["0450"] });
  core.setAtariHscEnabled(false);
  assert.deepEqual(calls.at(-1), { method: "set_atari_hsc_enabled", args: [false] });

  core.mountMedia(ATARI_MEDIA_SLOT.HSC_NVRAM, "atari-hsc.nv", new Uint8Array(4096), 4096, true);
  core.mountMedia(ATARI_MEDIA_SLOT.SAVEKEY_EEPROM, "save.eep", new Uint8Array(32768), 32768, true);
  dirtyMask = (1 << ATARI_MEDIA_SLOT.HSC_NVRAM) | (1 << ATARI_MEDIA_SLOT.SAVEKEY_EEPROM);
  assert.deepEqual(core.consumeDirtyMediaSlots().sort((a, b) => a - b), [
    ATARI_MEDIA_SLOT.HSC_NVRAM,
    ATARI_MEDIA_SLOT.SAVEKEY_EEPROM,
  ]);
  assert.deepEqual(core.getBatteryRam(), new Uint8Array([0xee, 0x50, ATARI_MEDIA_SLOT.HSC_NVRAM, 0x01]));

  assert.throws(() => core.mountFirmware("a7800-bios", new Uint8Array(2048)));
  core.mountFirmware("a7800-bios", new Uint8Array(ATARI_7800_BIOS_NTSC_SIZE_BYTES));
  core.mountFirmware("a7800-bios", new Uint8Array(ATARI_7800_BIOS_PAL_SIZE_BYTES));
  assert.ok(calls.some((c) => c.method === "mount_firmware" && c.args[0] === "a7800-bios"));
});

test("Phase 21: WasmHybridCore('lynx') forwards locked WasmulatorLynx ABI exports & live orientation preserves rewind", () => {
  let dirtyMask = 0;
  const { bridge, memory, calls, setRewindMemBytes } = createMinimalWasmBridge("lynx", {
    set_lynx_config: (model, orientation, autoRotate, lcdCc, lcdGrid, biosMode) => {
      setRewindMemBytes(0);
      calls.push({
        method: "set_lynx_config",
        args: [model, orientation, autoRotate, lcdCc, lcdGrid, biosMode],
      });
    },
    set_lynx_model: (model) => {
      calls.push({ method: "set_lynx_model", args: [model] });
    },
    set_lynx_orientation: (orientation, autoRotate) => {
      calls.push({ method: "set_lynx_orientation", args: [orientation, autoRotate] });
    },
    set_lynx_video_options: (lcdCc, lcdGrid) => {
      calls.push({ method: "set_lynx_video_options", args: [lcdCc, lcdGrid] });
    },
    set_lynx_bios_mode: (biosMode) => {
      calls.push({ method: "set_lynx_bios_mode", args: [biosMode] });
    },
    lynx_media_slot_dirty: (slotId) => (dirtyMask & (1 << slotId)) !== 0,
  });

  const core = new WasmHybridCore("lynx", memory, bridge);
  core.setRewindConfig(true, 64, 1);
  core.runFrame(packToNewBuf(createEmptyInputFrame()));
  core.runFrame(packToNewBuf(createEmptyInputFrame()));
  const beforeFrames = core.getRewindStats().bufferedFrames;
  assert.ok(beforeFrames >= 2);

  // Live orientation & video options MUST NOT wipe rewind history
  core.setLynxOrientation("left-90", true);
  assert.deepEqual(calls.at(-1), { method: "set_lynx_orientation", args: ["left-90", true] });
  assert.equal(core.getRewindStats().bufferedFrames, beforeFrames);

  core.setLynxVideoOptions(false, true);
  assert.deepEqual(calls.at(-1), { method: "set_lynx_video_options", args: [false, true] });
  assert.equal(core.getRewindStats().bufferedFrames, beforeFrames);

  core.setLynxModel("lynx1");
  assert.deepEqual(calls.at(-1), { method: "set_lynx_model", args: ["lynx1"] });
  core.setLynxBiosMode("hle");
  assert.deepEqual(calls.at(-1), { method: "set_lynx_bios_mode", args: ["hle"] });

  core.setLynxConfig({
    model: "lynx2",
    orientation: "right-90",
    autoRotateControls: false,
    lcdColorCorrection: true,
    lcdGrid: true,
    biosMode: "auto",
  });
  assert.deepEqual(calls.at(-1), {
    method: "set_lynx_config",
    args: ["lynx2", "right-90", false, true, true, "auto"],
  });
  assert.equal(core.getRewindStats().bufferedFrames, 0);

  core.mountMedia(LYNX_MEDIA_SLOT.EEPROM, "save.eep", new Uint8Array(128), 128, true);
  dirtyMask = 1 << LYNX_MEDIA_SLOT.EEPROM;
  assert.deepEqual(core.consumeDirtyMediaSlots(), [LYNX_MEDIA_SLOT.EEPROM]);
  assert.deepEqual(core.getBatteryRam(), new Uint8Array([0xee, 0x50, LYNX_MEDIA_SLOT.EEPROM, 0x01]));

  assert.throws(() => core.mountFirmware("lynx-boot", new Uint8Array(256)));
  core.mountFirmware("lynx-boot", new Uint8Array(LYNX_BOOT_ROM_SIZE_BYTES));
  assert.ok(calls.some((c) => c.method === "mount_firmware" && c.args[0] === "lynx-boot"));
});

// ============================================================================
// 3. Worker Control Dispatchers & WorkerClient Rewind Sync
// ============================================================================

test("Phase 21: coleco-control, atari-control & lynx-control dispatchers, TATE helpers & WorkerClient rewind sync", () => {
  // Coleco control
  assert.equal(recommendedColecoRewindStride(), COLECO_REWIND_STRIDE_DEFAULT);
  const colecoCore = new MockCore("coleco");
  const colecoCfg = dispatchColecoControlMessage(colecoCore, {
    type: "set-coleco-config",
    config: {
      region: "pal",
      sgm: true,
      spriteLimit: false,
      overscanBorder: true,
      biosMode: "auto",
      controller: "super-action",
    },
  });
  assert.equal(colecoCfg.clearRewind, true);
  assert.equal(colecoCfg.recommendedRewindStride, 1);
  assert.equal(colecoCfg.response?.type, "coleco-config-updated");
  if (colecoCfg.response?.type === "coleco-config-updated") {
    assert.equal(colecoCfg.response.nativeFpsNum, COLECO_PAL_FPS.num);
    assert.equal(colecoCfg.response.nativeFpsDen, COLECO_PAL_FPS.den);
    assert.equal(colecoCfg.response.displayName, colecoProfileDisplayName("pal", true));
  }
  assert.equal(
    dispatchColecoControlMessage(colecoCore, { type: "set-coleco-region", region: "ntsc" }).clearRewind,
    true,
  );
  assert.equal(
    Boolean(
      dispatchColecoControlMessage(colecoCore, {
        type: "set-coleco-video-options",
        spriteLimit: true,
        overscanBorder: false,
      }).clearRewind,
    ),
    false,
  );
  assert.equal(
    dispatchColecoControlMessage(colecoCore, { type: "set-coleco-sgm", enabled: false }).response?.type,
    "coleco-sgm-updated",
  );
  assert.equal(
    dispatchColecoControlMessage(colecoCore, { type: "set-coleco-bios-mode", biosMode: "hle" }).response
      ?.type,
    "coleco-bios-mode-updated",
  );
  assert.equal(
    dispatchColecoControlMessage(colecoCore, {
      type: "set-coleco-controller",
      controller: "roller",
    }).response?.type,
    "coleco-controller-updated",
  );

  // Atari control
  assert.equal(recommendedAtariRewindStride(), ATARI_REWIND_STRIDE_DEFAULT);
  const atariCore = new MockCore("atari");
  const atariCfg = dispatchAtariControlMessage(atariCore, {
    type: "set-atari-config",
    config: {
      model: "atari7800",
      region: "pal",
      phosphorBlend: true,
      artifactColors: true,
      controller: "proline",
      pokey: "4000",
      hscEnabled: true,
    },
  });
  assert.equal(atariCfg.clearRewind, true);
  assert.equal(atariCfg.recommendedRewindStride, 1);
  assert.equal(atariCfg.response?.type, "atari-config-updated");
  if (atariCfg.response?.type === "atari-config-updated") {
    assert.equal(atariCfg.response.activeModel, "atari7800");
    assert.equal(atariCfg.response.nativeFpsNum, ATARI_PAL_FPS.num);
    assert.equal(atariCfg.response.nativeFpsDen, ATARI_PAL_FPS.den);
    assert.equal(atariCfg.response.displayName, atariProfileDisplayName("atari7800", "pal"));
  }
  assert.equal(
    dispatchAtariControlMessage(atariCore, { type: "set-atari-model", model: "atari2600" }).clearRewind,
    true,
  );
  assert.equal(
    Boolean(
      dispatchAtariControlMessage(atariCore, {
        type: "set-atari-video-options",
        phosphorBlend: false,
        artifactColors: false,
      }).clearRewind,
    ),
    false,
  );
  assert.equal(
    dispatchAtariControlMessage(atariCore, { type: "set-atari-controller", controller: "paddle" })
      .response?.type,
    "atari-controller-updated",
  );
  assert.equal(
    dispatchAtariControlMessage(atariCore, { type: "set-atari-pokey", pokey: "0450" }).response?.type,
    "atari-pokey-updated",
  );
  assert.equal(
    dispatchAtariControlMessage(atariCore, { type: "set-atari-hsc-enabled", enabled: false }).response
      ?.type,
    "atari-hsc-enabled-updated",
  );

  // Lynx control & TATE helpers
  assert.equal(recommendedLynxRewindStride(), LYNX_REWIND_STRIDE_DEFAULT);
  assert.equal(resolveLynxEffectiveOrientation("auto", "left-90"), "left-90");
  assert.equal(resolveLynxEffectiveOrientation("right-90", "left-90"), "right-90");
  assert.equal(cycleLynxOrientation("normal"), "left-90");
  assert.equal(cycleLynxOrientation("left-90"), "right-90");
  assert.equal(cycleLynxOrientation("right-90"), "normal");

  // Lynx TATE D-Pad remapping (exact contract from #19)
  assert.equal(
    rotateLynxInputBits(LYNX_BUTTON_BITS.UP | LYNX_BUTTON_BITS.A, "left-90", true),
    LYNX_BUTTON_BITS.RIGHT | LYNX_BUTTON_BITS.A,
  );
  assert.equal(rotateLynxInputBits(LYNX_BUTTON_BITS.DOWN, "left-90", true), LYNX_BUTTON_BITS.LEFT);
  assert.equal(rotateLynxInputBits(LYNX_BUTTON_BITS.LEFT, "left-90", true), LYNX_BUTTON_BITS.UP);
  assert.equal(rotateLynxInputBits(LYNX_BUTTON_BITS.RIGHT, "left-90", true), LYNX_BUTTON_BITS.DOWN);
  assert.equal(rotateLynxInputBits(LYNX_BUTTON_BITS.UP, "right-90", true), LYNX_BUTTON_BITS.LEFT);
  assert.equal(rotateLynxInputBits(LYNX_BUTTON_BITS.DOWN, "right-90", true), LYNX_BUTTON_BITS.RIGHT);
  assert.equal(rotateLynxInputBits(LYNX_BUTTON_BITS.LEFT, "right-90", true), LYNX_BUTTON_BITS.DOWN);
  assert.equal(rotateLynxInputBits(LYNX_BUTTON_BITS.RIGHT, "right-90", true), LYNX_BUTTON_BITS.UP);
  assert.equal(rotateLynxInputBits(LYNX_SCREEN_FLIP_COMBO, "left-90", true), LYNX_SCREEN_FLIP_COMBO);
  assert.equal(rotateLynxInputBits(LYNX_BUTTON_BITS.UP, "left-90", false), LYNX_BUTTON_BITS.UP);

  const lynxCore = new MockCore("lynx");
  const lynxOri = dispatchLynxControlMessage(lynxCore, {
    type: "set-lynx-orientation",
    orientation: "left-90",
    autoRotateControls: true,
  });
  assert.equal(Boolean(lynxOri.clearRewind), false, "Live Lynx TATE orientation must not clear rewind");
  assert.equal(lynxOri.response?.type, "lynx-orientation-updated");

  const lynxVid = dispatchLynxControlMessage(lynxCore, {
    type: "set-lynx-video-options",
    lcdColorCorrection: true,
    lcdGrid: true,
  });
  assert.equal(Boolean(lynxVid.clearRewind), false);
  assert.equal(lynxVid.response?.type, "lynx-video-options-updated");

  const lynxCfg = dispatchLynxControlMessage(lynxCore, {
    type: "set-lynx-config",
    config: {
      model: "lynx1",
      orientation: "right-90",
      autoRotateControls: true,
      lcdColorCorrection: true,
      lcdGrid: false,
      biosMode: "hle",
    },
  });
  assert.equal(lynxCfg.clearRewind, true);
  assert.equal(lynxCfg.response?.type, "lynx-config-updated");
  if (lynxCfg.response?.type === "lynx-config-updated") {
    assert.equal(lynxCfg.response.displayName, lynxProfileDisplayName("lynx1"));
    assert.equal(lynxCfg.response.nativeFpsNum, LYNX_FPS.num);
    assert.equal(lynxCfg.response.nativeFpsDen, LYNX_FPS.den);
  }

  // WorkerClient rewindStats sync across Phase 21 config events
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
      onColecoConfigUpdated: () => {},
      onColecoRegionUpdated: () => {},
      onAtariConfigUpdated: () => {},
      onAtariModelUpdated: () => {},
      onAtariRegionUpdated: () => {},
      onLynxConfigUpdated: () => {},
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
    type: "coleco-config-updated",
    config: { ...DEFAULT_COLECO_RUNTIME_CONFIG },
    displayName: colecoProfileDisplayName("ntsc", false),
    nativeFpsNum: COLECO_NTSC_FPS.num,
    nativeFpsDen: COLECO_NTSC_FPS.den,
    recommendedRewindStride: 1,
    rewindStats: zeroStats,
  });
  emit({
    type: "coleco-region-updated",
    region: "pal",
    displayName: colecoProfileDisplayName("pal", false),
    nativeFpsNum: COLECO_PAL_FPS.num,
    nativeFpsDen: COLECO_PAL_FPS.den,
    rewindStats: zeroStats,
  });
  emit({
    type: "atari-config-updated",
    config: { ...DEFAULT_ATARI_RUNTIME_CONFIG },
    activeModel: "atari2600",
    displayName: atariProfileDisplayName("atari2600", "ntsc"),
    nativeFpsNum: ATARI_NTSC_FPS.num,
    nativeFpsDen: ATARI_NTSC_FPS.den,
    recommendedRewindStride: 1,
    rewindStats: zeroStats,
  });
  emit({
    type: "atari-model-updated",
    model: "atari7800",
    activeModel: "atari7800",
    displayName: atariProfileDisplayName("atari7800", "ntsc"),
    rewindStats: zeroStats,
  });
  emit({
    type: "atari-region-updated",
    region: "pal",
    displayName: atariProfileDisplayName("atari7800", "pal"),
    nativeFpsNum: ATARI_PAL_FPS.num,
    nativeFpsDen: ATARI_PAL_FPS.den,
    rewindStats: zeroStats,
  });
  emit({
    type: "lynx-config-updated",
    config: { ...DEFAULT_LYNX_RUNTIME_CONFIG },
    displayName: lynxProfileDisplayName("lynx2"),
    nativeFpsNum: LYNX_FPS.num,
    nativeFpsDen: LYNX_FPS.den,
    recommendedRewindStride: 1,
    rewindStats: zeroStats,
  });
  assert.deepEqual(syncedRewindEvents, [0, 0, 0, 0, 0, 0]);
  client.dispose();
  colecoCore.dispose();
  atariCore.dispose();
  lynxCore.dispose();
});

// ============================================================================
// 4. Media Auto-Detection, Header Inspection (.lnx Byte 58/59/60) & Slot Routing
// ============================================================================

test("Phase 21: Media auto-detect (.col, .a26/.a78, .lnx/.lyx/.o), header inspection & zero regressions", () => {
  // Primary extensions
  assert.equal(detectSystemFromFilename("demo.col"), "coleco");
  assert.equal(detectSystemFromMedia("demo.col"), "coleco");
  assert.equal(detectSystemFromFilename("vcs.a26"), "atari");
  assert.equal(detectSystemFromFilename("pro.a78"), "atari");
  assert.equal(detectSystemFromMedia("pro.a78", buildA78Rom()), "atari");
  assert.equal(detectSystemFromFilename("handheld.lnx"), "lynx");
  assert.equal(detectSystemFromFilename("handheld.lyx"), "lynx");
  assert.equal(detectSystemFromFilename("homebrew.o"), "lynx");

  // Header-based detection on generic .bin / .rom
  const a78Bin = buildA78Rom();
  assert.equal(detectSystemFromMedia("mystery.bin", a78Bin), "atari");
  const lnxBin = buildLnxRom(1, 1, 2);
  assert.equal(detectSystemFromMedia("mystery.bin", lnxBin), "lynx");
  const bllBin = new Uint8Array([0x80, 0x08, 0x02, 0x00, 0x01, 0x00, 0x42, 0x53, 0x39, 0x33]);
  assert.equal(detectSystemFromMedia("demo.o", bllBin), "lynx");

  // Non-regression: headerless .rom stays MSX and headerless .bin stays ambiguous (null)
  assert.equal(detectSystemFromFilename("cart.rom"), "msx");
  assert.equal(detectSystemFromFilename("disc.bin"), null);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("coleco", "msx", "cart.rom"), true);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("coleco", "psx", "cart.bin"), true);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("atari", "psx", "vcs.bin"), true);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("lynx", "msx", "raw.rom"), true);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("lynx", "psx", "raw.bin"), true);
  const psxExe = new Uint8Array(64);
  psxExe.set(new TextEncoder().encode("PS-X EXE"), 0);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("coleco", "psx", "demo.bin", psxExe), false);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("atari", "psx", "demo.bin", psxExe), false);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("lynx", "psx", "demo.bin", psxExe), false);

  // Slot routing
  assert.equal(detectColecoMediaSlot("game.col"), COLECO_MEDIA_SLOT.CARTRIDGE);
  assert.equal(detectColecoMediaSlot("save.eep"), COLECO_MEDIA_SLOT.SAVE);
  assert.equal(detectMediaSlotForFilename("coleco", "save.sav"), COLECO_MEDIA_SLOT.SAVE);

  assert.equal(detectAtariMediaSlot("vcs.a26"), ATARI_MEDIA_SLOT.CARTRIDGE);
  assert.equal(detectAtariMediaSlot("pro.a78"), ATARI_MEDIA_SLOT.CARTRIDGE);
  assert.equal(detectAtariMediaSlot("atari-hsc.nv"), ATARI_MEDIA_SLOT.HSC_NVRAM);
  assert.equal(detectAtariMediaSlot("scores.hsc"), ATARI_MEDIA_SLOT.HSC_NVRAM);
  assert.equal(detectAtariMediaSlot("savekey.eep"), ATARI_MEDIA_SLOT.SAVEKEY_EEPROM);
  assert.equal(detectMediaSlotForFilename("atari", "savekey.eep"), ATARI_MEDIA_SLOT.SAVEKEY_EEPROM);

  assert.equal(detectLynxMediaSlot("game.lnx"), LYNX_MEDIA_SLOT.CART);
  assert.equal(detectLynxMediaSlot("game.o"), LYNX_MEDIA_SLOT.CART);
  assert.equal(detectLynxMediaSlot("game.eep"), LYNX_MEDIA_SLOT.EEPROM);
  assert.equal(detectMediaSlotForFilename("lynx", "game.eep"), LYNX_MEDIA_SLOT.EEPROM);

  // Header inspectors (including verified .lnx byte 58/59/60 offsets from @sys-lynx #22!)
  const colecoStd = new Uint8Array(16384);
  colecoStd[0] = 0xaa;
  colecoStd[1] = 0x55;
  const cInfo = inspectColecoMediaHeader("std.col", colecoStd);
  assert.equal(cInfo.hasOs7Header, true);
  assert.equal(cInfo.skipBiosTitleScreen, false);
  assert.equal(cInfo.isMegaCart, false);

  const colecoMega = new Uint8Array(131072);
  colecoMega[0] = 0x55;
  colecoMega[1] = 0xaa;
  const cMega = inspectColecoMediaHeader("mega.col", colecoMega);
  assert.equal(cMega.hasOs7Header, true);
  assert.equal(cMega.skipBiosTitleScreen, true);
  assert.equal(cMega.isMegaCart, true);

  const a78Info = inspectAtariMediaHeader("pro.a78", buildA78Rom(0x01));
  assert.equal(a78Info.detectedModel, "atari7800");
  assert.equal(a78Info.hasA78Header, true);
  assert.equal(a78Info.hasPokey4000, true);
  assert.equal(a78Info.tvRegionHint, "ntsc");

  const a26Info = inspectAtariMediaHeader("vcs.a26", new Uint8Array(4096));
  assert.equal(a26Info.detectedModel, "atari2600");
  assert.equal(a26Info.hasA78Header, false);

  const lnxLeft = inspectLynxMediaHeader("tate.lnx", buildLnxRom(1, 1, 3));
  assert.equal(lnxLeft.format, "lnx");
  assert.equal(lnxLeft.hasLnxHeader, true);
  assert.equal(lnxLeft.headerOrientation, "left-90");
  assert.equal(lnxLeft.audinBankswitch, true);
  assert.equal(lnxLeft.eepromType, 3);

  const lnxRight = inspectLynxMediaHeader("tate2.lnx", buildLnxRom(2, 0, 0));
  assert.equal(lnxRight.headerOrientation, "right-90");
  assert.equal(lnxRight.audinBankswitch, false);

  const bllInfo = inspectLynxMediaHeader("demo.o", bllBin);
  assert.equal(bllInfo.format, "o-bll");
});

// ============================================================================
// 5. Display Calibration (Coleco, Atari 2600/7800, Lynx Normal/TATE 1:1)
// ============================================================================

test("Phase 21: Display calibration (Coleco 256x192/288x216, Atari 2600/7800, Lynx 160x102 & 102x160 TATE)", () => {
  // ColecoVision
  assert.deepEqual(resolveColecoNativeFps("ntsc"), COLECO_NTSC_FPS);
  assert.deepEqual(resolveColecoNativeFps("pal"), COLECO_PAL_FPS);
  assert.deepEqual(resolveColecoDisplayDimensions(false), {
    width: COLECO_DISPLAY_WIDTH,
    height: COLECO_DISPLAY_HEIGHT,
  });
  assert.deepEqual(resolveColecoDisplayDimensions(true), {
    width: COLECO_DISPLAY_OVERSCAN_WIDTH,
    height: COLECO_DISPLAY_OVERSCAN_HEIGHT,
  });
  assert.ok(describeColecoDisplayMode({ region: "ntsc", overscanBorder: true }).label.includes("Overscan"));
  assert.equal(createCalibrationForSystem("coleco").parMode, "4:3");

  // Atari 2600 / 7800
  assert.deepEqual(resolveAtariNativeFps("ntsc"), ATARI_NTSC_FPS);
  assert.deepEqual(resolveAtariNativeFps("pal"), ATARI_PAL_FPS);
  assert.deepEqual(resolveAtariDisplayDimensions("atari2600", "ntsc"), {
    width: ATARI_2600_DISPLAY_WIDTH,
    height: ATARI_2600_NTSC_HEIGHT,
  });
  assert.deepEqual(resolveAtariDisplayDimensions("atari2600", "pal"), {
    width: ATARI_2600_DISPLAY_WIDTH,
    height: ATARI_2600_PAL_HEIGHT,
  });
  assert.deepEqual(resolveAtariDisplayDimensions("atari7800", "ntsc", true), {
    width: ATARI_7800_HIGH_WIDTH,
    height: ATARI_7800_DISPLAY_HEIGHT,
  });
  assert.ok(
    describeAtariDisplayMode({
      model: "atari7800",
      region: "ntsc",
      artifactColors: true,
    }).label.includes("Artifact"),
  );
  assert.equal(createCalibrationForSystem("atari").parMode, "4:3");

  // Atari Lynx (1:1 PAR, native core LCD color calibration -> shader lcdColorCorrection MUST be false)
  assert.deepEqual(resolveLynxDisplayDimensions("normal"), {
    width: LYNX_DISPLAY_WIDTH,
    height: LYNX_DISPLAY_HEIGHT,
    aspectLabel: "80:51",
    effectiveOrientation: "normal",
    isVertical: false,
  });
  assert.deepEqual(resolveLynxDisplayDimensions("left-90"), {
    width: LYNX_DISPLAY_HEIGHT,
    height: LYNX_DISPLAY_WIDTH,
    aspectLabel: "51:80",
    effectiveOrientation: "left-90",
    isVertical: true,
  });
  assert.deepEqual(resolveLynxDisplayDimensions("auto", "right-90"), {
    width: LYNX_DISPLAY_HEIGHT,
    height: LYNX_DISPLAY_WIDTH,
    aspectLabel: "51:80",
    effectiveOrientation: "right-90",
    isVertical: true,
  });
  assert.ok(
    describeLynxDisplayMode({ orientation: "left-90", lcdGrid: true }).label.includes("TATE Left-90"),
  );
  const lynxCal = createCalibrationForSystem("lynx");
  assert.equal(lynxCal.parMode, "1:1");
  assert.equal(lynxCal.lcdColorCorrection, false);

  const vpNormal = computeDisplayViewport(800, 600, 160, 102, lynxCal, "progressive");
  assert.ok(Math.abs(vpNormal.width / vpNormal.height - 160 / 102) < 0.02);
  const vpTate = computeDisplayViewport(800, 600, 102, 160, lynxCal, "progressive");
  assert.ok(Math.abs(vpTate.width / vpTate.height - 102 / 160) < 0.02);

  // resolveSystemCalibrationConfig strips leaked flags and keeps lcdColorCorrection=false for lynx
  const calCfgInputs = {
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
    amigaConfig: DEFAULT_AMIGA_RUNTIME_CONFIG,
  };
  for (const slug of ["coleco", "atari", "lynx"] as const) {
    const resolved = resolveSystemCalibrationConfig(
      slug,
      { lcdColorCorrection: true, widescreen16x9: true, tateRotation: "tate-cw" },
      calCfgInputs,
    );
    assert.equal(resolved.systemSlug, slug);
    assert.equal(resolved.lcdColorCorrection, false);
    assert.equal(resolved.widescreen16x9, undefined);
    assert.equal(resolved.tateRotation, undefined);
  }
});

// ============================================================================
// 6. Inputs, Atari Switches, Lynx Alt+R & Neutral MIT SVG Virtual Touch Pads
// ============================================================================

test("Phase 21: Coleco 20-bit keypad + Roller, Atari ProLine/Paddles/Switches, Lynx Alt+R & neutral MIT SVG pads", () => {
  // ColecoVision button bits & padButtonBit aliases
  assert.equal(padButtonBit("FIRE_L", "coleco"), COLECO_BUTTON_BITS.FIRE_L);
  assert.equal(padButtonBit("FIRE_R", "coleco"), COLECO_BUTTON_BITS.FIRE_R);
  assert.equal(padButtonBit("FIRE_PURPLE", "coleco"), COLECO_BUTTON_BITS.FIRE_PURPLE);
  assert.equal(padButtonBit("FIRE_BLUE", "coleco"), COLECO_BUTTON_BITS.FIRE_BLUE);
  assert.equal(padButtonBit("KEY_0", "coleco"), COLECO_BUTTON_BITS.KEY_0);
  assert.equal(padButtonBit("KEY_9", "coleco"), COLECO_BUTTON_BITS.KEY_9);
  assert.equal(padButtonBit("KEY_STAR", "coleco"), COLECO_BUTTON_BITS.KEY_STAR);
  assert.equal(padButtonBit("KEY_HASH", "coleco"), COLECO_BUTTON_BITS.KEY_HASH);

  // Coleco Roller relative pointer packing
  const rollerFrame = createEmptyInputFrame();
  rollerFrame.padButtons[0] = COLECO_BUTTON_BITS.FIRE_L | COLECO_BUTTON_BITS.KEY_1;
  rollerFrame.pointerFlags = POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE;
  rollerFrame.pointerX = 18;
  rollerFrame.pointerY = -9;
  const unpackedRoller = unpackInputFrame(packToNewBuf(rollerFrame));
  assert.equal(unpackedRoller.padButtons[0], COLECO_BUTTON_BITS.FIRE_L | COLECO_BUTTON_BITS.KEY_1);
  assert.equal(unpackedRoller.pointerX, 18);
  assert.equal(unpackedRoller.pointerY, -9);

  // Coleco neutral SVG virtual pad + toggleable compact 12-key keypad drawer
  const colecoDesc = createSystemDescriptor("coleco");
  const colecoStdSvg = renderVirtualPadSvgMarkup(colecoDesc, { colecoController: "standard" });
  assert.ok(colecoStdSvg.includes('data-vpad-toggle="coleco-keypad"'));
  assert.ok(colecoStdSvg.includes('data-btn="KEY_1"'));
  assert.ok(colecoStdSvg.includes('data-btn="KEY_STAR"'));
  assert.ok(colecoStdSvg.includes('data-btn="KEY_HASH"'));
  const colecoSaLayout = deriveVirtualPadLayout(colecoDesc, { colecoController: "super-action" });
  assert.equal(colecoSaLayout.actionButtons.length, 4);

  // Atari 2600/7800 button bits, console switches & analog paddles
  assert.equal(padButtonBit("A", "atari"), ATARI_BUTTON_BITS.A);
  assert.equal(padButtonBit("B", "atari"), ATARI_BUTTON_BITS.B);
  assert.equal(padButtonBit("SELECT", "atari"), ATARI_BUTTON_BITS.SELECT);
  assert.equal(padButtonBit("START", "atari"), ATARI_BUTTON_BITS.START);

  const atariDesc = createSystemDescriptor("atari");
  const atariMgr = new InputManager(atariDesc);
  atariMgr.setAtariConsoleSwitches({
    bwMode: true,
    leftDifficultyA: true,
    rightDifficultyA: false,
  });
  atariMgr.setAtariMomentarySwitch("reset", true);
  atariMgr.setAtariMomentarySwitch("pause7800", true);
  atariMgr.setVirtualAnalog(0.5, -0.5);
  const atariPacked = unpackInputFrame(atariMgr.samplePacked([]));
  assert.equal(
    atariPacked.systemFlags,
    ATARI_SYSTEM_FLAGS.RESET |
      ATARI_SYSTEM_FLAGS.BW_MODE |
      ATARI_SYSTEM_FLAGS.LEFT_DIFF_A |
      ATARI_SYSTEM_FLAGS.PAUSE_7800,
  );
  assert.ok(atariPacked.padAxes[0]![0]! > 12000, "Paddle 0 axis should propagate from virtual analog");
  atariMgr.setAtariMomentarySwitch("reset", false);
  atariMgr.setAtariMomentarySwitch("pause7800", false);
  const atariAfterRelease = unpackInputFrame(atariMgr.samplePacked([]));
  assert.equal(
    atariAfterRelease.systemFlags,
    ATARI_SYSTEM_FLAGS.BW_MODE | ATARI_SYSTEM_FLAGS.LEFT_DIFF_A,
  );

  // Atari SVG virtual touch pads adapt cleanly across joystick / proline / paddle
  const atariJoyLayout = deriveVirtualPadLayout(atariDesc, { atariController: "joystick" });
  const atariProLayout = deriveVirtualPadLayout(atariDesc, { atariController: "proline" });
  const atariPadLayout = deriveVirtualPadLayout(atariDesc, { atariController: "paddle" });
  assert.equal(atariJoyLayout.actionButtons.length, 1);
  assert.equal(atariProLayout.actionButtons.length, 2);
  assert.equal(atariPadLayout.hasAnalogStick, true);
  const atariProSvg = renderVirtualPadSvgMarkup(atariDesc, { atariController: "proline" });
  assert.ok(atariProSvg.includes("L-F") && atariProSvg.includes("R-F"));

  // Atari Lynx buttons, screen-flip combo, Alt+R hotkey & responsive TATE SVG pads
  assert.equal(padButtonBit("OPT1", "lynx"), LYNX_BUTTON_BITS.OPT1);
  assert.equal(padButtonBit("OPT2", "lynx"), LYNX_BUTTON_BITS.OPT2);
  assert.equal(padButtonBit("PAUSE", "lynx"), LYNX_BUTTON_BITS.PAUSE);
  assert.equal(LYNX_BUTTON_BITS.OPT2 | LYNX_BUTTON_BITS.PAUSE, LYNX_SCREEN_FLIP_COMBO);

  // Global shortcut: Alt+R cycles Lynx TATE orientation
  assert.equal(resolveGlobalShortcut("KeyR", false, false, "lynx", true), "lynx-rotate-tate");
  assert.equal(resolveGlobalShortcut("KeyR", false, false, "lynx", false), null);
  assert.equal(resolveGlobalShortcut("KeyR", false, false, "coleco", true), null);

  // InputManager does NOT pre-rotate Lynx D-Pad (prevents double-rotation against sys-lynx!)
  const lynxDesc = createSystemDescriptor("lynx");
  const lynxMgr = new InputManager(lynxDesc);
  lynxMgr.setVirtualButton("UP", true);
  const lynxFrame = unpackInputFrame(lynxMgr.samplePacked([]));
  assert.equal(lynxFrame.padButtons[0], LYNX_BUTTON_BITS.UP);

  const lynxNormalSvg = renderVirtualPadSvgMarkup(lynxDesc, { lynxOrientation: "normal" });
  const lynxLeftSvg = renderVirtualPadSvgMarkup(lynxDesc, { lynxOrientation: "left-90" });
  const lynxRightSvg = renderVirtualPadSvgMarkup(lynxDesc, { lynxOrientation: "right-90" });
  assert.ok(lynxNormalSvg.includes("vpad-lynx--normal") && lynxNormalSvg.includes("OPT1"));
  assert.ok(lynxLeftSvg.includes("vpad-lynx--left90"));
  assert.ok(lynxRightSvg.includes("vpad-lynx--right90"));
});

// ============================================================================
// 7. Cheats: ColecoCheatDecoder, AtariCheatDecoder & LynxCheatDecoder (1:1 Rust Parity)
// ============================================================================

test("Phase 21: ColecoCheatDecoder matches crates/core/runtime/src/cheat_p21.rs 1:1", () => {
  // Base 1 KiB RAM ($6000..$7FFF) & SGM 32 KiB RAM ($0000..$7FFF)
  const raw = ColecoCheatDecoder.decode("7024:09");
  assert.equal(raw.bank, COLECO_CHEAT_REGION_RAM);
  assert.equal(raw.addr, 0x7024);
  assert.equal(raw.size, 1);
  assert.equal(raw.value, 0x09);

  const ar6 = ColecoCheatDecoder.decode("7024FF");
  assert.equal(ar6.addr, 0x7024);
  assert.equal(ar6.value, 0xff);

  const sgmTagged = parseCheatCode("SGM:2040:09", "Lives", "coleco");
  assert.equal(sgmTagged.bank, COLECO_CHEAT_REGION_RAM);
  assert.equal(sgmTagged.addr, 0x2040);
  assert.equal(sgmTagged.value, 0x09);
  assert.equal(sgmTagged.name, "Lives");

  const sgmRam = ColecoCheatDecoder.decode("RAM:2000:1234=5678");
  assert.equal(sgmRam.bank, COLECO_CHEAT_REGION_RAM);
  assert.equal(sgmRam.addr, 0x2000);
  assert.equal(sgmRam.size, 2);
  assert.equal(sgmRam.value, 0x1234);
  assert.equal(sgmRam.compare, 0x5678);

  const romPatch = ColecoCheatDecoder.decode("ROM:8123:00=3D");
  assert.equal(romPatch.addr, 0x8123);
  assert.equal(romPatch.value, 0x00);
  assert.equal(romPatch.compare, 0x3d);

  const romColonCmp = ColecoCheatDecoder.decode("ROM:8123:00:3D");
  assert.equal(romColonCmp.addr, 0x8123);
  assert.equal(romColonCmp.compare, 0x3d);

  for (const bad of ["", "8000:FF", "POKE 32768,0", "ROM:8000:2:1234", "INVALID"]) {
    assert.throws(() => ColecoCheatDecoder.decode(bad), `Coleco must reject '${bad}'`);
  }
  assert.ok(getCheatFormatHint("coleco").includes("SGM"));
  assert.ok(getCheatPlaceholder("coleco").includes("7020"));
});

test("Phase 21: AtariCheatDecoder matches crates/core/runtime/src/cheat_p21.rs 1:1", () => {
  // 2600 RIOT 4-hex shorthand ($80..$FF)
  const riot4 = AtariCheatDecoder.decode("A205");
  assert.equal(riot4.bank, ATARI_CHEAT_REGION_RAM);
  assert.equal(riot4.addr, 0x00a2);
  assert.equal(riot4.value, 0x05);

  // RIOT tag normalizes 0-based ($22 -> $A2) and stack mirror ($01A2 -> $A2)
  assert.equal(AtariCheatDecoder.decode("RIOT:22:09").addr, 0x00a2);
  assert.equal(AtariCheatDecoder.decode("RIOT:01A2:09").addr, 0x00a2);

  // 7800 4 KiB Work RAM ($1800..$27FF)
  const work7800 = parseCheatCode("1804:FF=01", "Shield", "atari");
  assert.equal(work7800.bank, ATARI_CHEAT_REGION_RAM);
  assert.equal(work7800.addr, 0x1804);
  assert.equal(work7800.value, 0xff);
  assert.equal(work7800.compare, 0x01);

  // 7800 Cart EXRAM ($4000..$7FFF -> region 1, 0-based offset)
  const exramBus = AtariCheatDecoder.decode("4100:42");
  assert.equal(exramBus.bank, ATARI_CHEAT_REGION_CART_RAM);
  assert.equal(exramBus.addr, 0x0100);
  assert.equal(exramBus.value, 0x42);

  const exramTag = AtariCheatDecoder.decode("CART:0100:42");
  assert.equal(exramTag.bank, ATARI_CHEAT_REGION_CART_RAM);
  assert.equal(exramTag.addr, 0x0100);

  const romPatch = AtariCheatDecoder.decode("ROM:0F10:EA=CE");
  assert.equal(romPatch.addr, 0x0f10);
  assert.equal(romPatch.value, 0xea);
  assert.equal(romPatch.compare, 0xce);

  for (const bad of ["", "7F05", "3000:FF", "8000:FF", "RIOT:0200:01", "ROM:80000:EA", "INVALID"]) {
    assert.throws(() => AtariCheatDecoder.decode(bad), `Atari must reject '${bad}'`);
  }
  assert.ok(getCheatFormatHint("atari").includes("RIOT"));
  assert.ok(getCheatPlaceholder("atari").includes("EXRAM"));
});

test("Phase 21: LynxCheatDecoder matches crates/core/runtime/src/cheat_p21.rs 1:1", () => {
  const ram = LynxCheatDecoder.decode("0240:63");
  assert.equal(ram.bank, LYNX_CHEAT_REGION_RAM);
  assert.equal(ram.addr, 0x0240);
  assert.equal(ram.size, 1);
  assert.equal(ram.value, 0x63);

  const ar6 = LynxCheatDecoder.decode("0240FF");
  assert.equal(ar6.addr, 0x0240);
  assert.equal(ar6.value, 0xff);

  const ramTagged = parseCheatCode("RAM:0240:63", "Energy", "lynx");
  assert.equal(ramTagged.addr, 0x0240);
  assert.equal(ramTagged.value, 0x63);
  assert.equal(ramTagged.name, "Energy");

  const w16 = LynxCheatDecoder.decode("0:0240:2:1234=5678");
  assert.equal(w16.size, 2);
  assert.equal(w16.value, 0x1234);
  assert.equal(w16.compare, 0x5678);

  const romPatch = LynxCheatDecoder.decode("ROM:012345:EA=AD");
  assert.equal(romPatch.addr, 0x012345);
  assert.equal(romPatch.value, 0xea);
  assert.equal(romPatch.compare, 0xad);

  for (const bad of ["", "10000:FF", "POKE 65536,0", "1:0240:1:FF", "ROM:200000:EA", "INVALID"]) {
    assert.throws(() => LynxCheatDecoder.decode(bad), `Lynx must reject '${bad}'`);
  }
  assert.ok(getCheatFormatHint("lynx").includes("64 KiB"));
  assert.ok(getCheatPlaceholder("lynx").includes("020009"));
});

// ============================================================================
// 8. OPFS Persistence, Multi-Tab Locks & BYO Firmware / HLE Badges
// ============================================================================

test("Phase 21: OPFS save policies, HSC multi-tab lock & BYO firmware validation / HLE badges", async () => {
  // Storage keys & save filenames
  assert.equal(COLECO_CONFIG_STORAGE_KEY, "wasmulator.coleco.config.v1");
  assert.equal(ATARI_CONFIG_STORAGE_KEY, "wasmulator.atari.config.v1");
  assert.equal(LYNX_CONFIG_STORAGE_KEY, "wasmulator.lynx.config.v1");
  assert.equal(colecoSaveFilename("game-1"), "game-1.eep");
  assert.equal(atariHscNvramFilename(), "atari-hsc.nv");
  assert.equal(atariSaveKeyEepromFilename("game-2"), "game-2.eep");
  assert.equal(lynxEepromFilename("game-3"), "game-3.eep");

  // Battery flush filenames & namespace separation
  assert.equal(resolveBatteryFlushFilename("coleco", "m1"), "m1.eep");
  assert.equal(resolveBatteryFlushFilename("atari", "m2"), "atari-hsc.nv");
  assert.equal(resolveBatteryFlushFilename("lynx", "m3"), "m3.eep");
  assert.equal(shouldLoadPerGameBatteryFileOnMediaMount("coleco"), true);
  assert.equal(shouldLoadPerGameBatteryFileOnMediaMount("atari"), false);
  assert.equal(shouldLoadPerGameBatteryFileOnMediaMount("lynx"), true);
  assert.equal(shouldFlushMediaSlotInBatteryPass("coleco", COLECO_MEDIA_SLOT.SAVE), false);
  assert.equal(shouldFlushMediaSlotInBatteryPass("lynx", LYNX_MEDIA_SLOT.EEPROM), false);
  assert.equal(
    shouldFlushMediaSlotInBatteryPass("atari", ATARI_MEDIA_SLOT.HSC_NVRAM, { flushedAtariHsc: true }),
    false,
  );
  assert.equal(
    shouldFlushMediaSlotInBatteryPass("atari", ATARI_MEDIA_SLOT.SAVEKEY_EEPROM, {
      flushedAtariHsc: true,
    }),
    true,
  );
  assert.equal(isDedicatedSaveNamespaceMediaSlot("coleco", COLECO_MEDIA_SLOT.SAVE), true);
  assert.equal(isDedicatedSaveNamespaceMediaSlot("atari", ATARI_MEDIA_SLOT.HSC_NVRAM), true);
  assert.equal(isDedicatedSaveNamespaceMediaSlot("atari", ATARI_MEDIA_SLOT.SAVEKEY_EEPROM), true);
  assert.equal(isDedicatedSaveNamespaceMediaSlot("lynx", LYNX_MEDIA_SLOT.EEPROM), true);

  // Primary mounted media checks
  assert.equal(hasPrimaryMountedMedia("coleco", new Set([COLECO_MEDIA_SLOT.SAVE])), false);
  assert.equal(hasPrimaryMountedMedia("coleco", new Set([COLECO_MEDIA_SLOT.CARTRIDGE])), true);
  assert.equal(hasPrimaryMountedMedia("atari", new Set([ATARI_MEDIA_SLOT.HSC_NVRAM])), false);
  assert.equal(hasPrimaryMountedMedia("atari", new Set([ATARI_MEDIA_SLOT.CARTRIDGE])), true);
  assert.equal(hasPrimaryMountedMedia("lynx", new Set([LYNX_MEDIA_SLOT.EEPROM])), false);
  assert.equal(hasPrimaryMountedMedia("lynx", new Set([LYNX_MEDIA_SLOT.CART])), true);

  // Formatted clean-room save helpers & initial Atari slot entries
  assert.equal(createFormattedColecoEeprom().byteLength, COLECO_EEPROM_DEFAULT_SIZE_BYTES);
  assert.equal(createFormattedAtariHscNvram().byteLength, ATARI_HSC_NVRAM_SIZE_BYTES);
  assert.equal(createFormattedAtariSaveKeyEeprom().byteLength, ATARI_SAVEKEY_EEPROM_SIZE_BYTES);
  assert.equal(createFormattedLynxEeprom().byteLength, LYNX_EEPROM_DEFAULT_SIZE_BYTES);
  assert.equal(createInitialAtariHscSlotEntry().opfsKey, "atari-hsc.nv");
  assert.equal(createInitialAtariSaveKeySlotEntry("vcs").opfsKey, "vcs.eep");

  // Multi-tab BroadcastChannel OPFS lock for Atari HSC global NVRAM
  assert.equal(getGlobalSystemSaveLockKey("atari"), ATARI_HSC_LOCK_KEY);
  assert.equal(getGlobalSystemSaveLockKey("coleco"), null);
  assert.equal(getGlobalSystemSaveLockKey("lynx"), null);
  const { chA, chB } = createMockBroadcastChannelPair();
  const lockA = new OpfsLockManager(() => chA, "tab-a");
  const lockB = new OpfsLockManager(() => chB, "tab-b");
  assert.equal((await lockA.acquire(ATARI_HSC_LOCK_KEY, 20)).status, "owned");
  assert.equal((await lockB.acquire(ATARI_HSC_LOCK_KEY, 20)).status, "read-only-conflict");
  lockA.dispose();
  lockB.dispose();

  // OPFS round-trip persistence
  const opfs = new OpfsStore();
  await opfs.init();
  const hscBuf = createFormattedAtariHscNvram();
  hscBuf[0] = 0x5a;
  await opfs.writeBytes("saves", atariHscNvramFilename(), hscBuf);
  const hscRead = await opfs.readBytes("saves", atariHscNvramFilename());
  assert.equal(hscRead?.[0], 0x5a);

  // BYO Firmware validators, hints & HLE/Direct-Boot badges
  assert.equal(getColecoFirmwareSlots().length, 1);
  assert.equal(getAtariFirmwareSlots().length, 1);
  assert.equal(getLynxFirmwareSlots().length, 1);
  assert.ok(getColecoFirmwareSlotHint("coleco-bios")?.includes("8 KiB"));
  assert.ok(getAtariFirmwareSlotHint("a7800-bios")?.includes("4 KiB"));
  assert.ok(getLynxFirmwareSlotHint("lynx-boot")?.includes("512 B"));
  assert.ok(getFirmwareSlotSizeHint("coleco", "coleco-bios")?.includes("8 KiB"));
  assert.ok(getFirmwareSlotSizeHint("atari", "a7800-bios")?.includes("16 KiB"));
  assert.ok(getFirmwareSlotSizeHint("lynx", "lynx-boot")?.includes("512 B"));

  assert.equal(validateColecoFirmwareBytes("coleco-bios", new Uint8Array(8192)).ok, true);
  assert.equal(validateColecoFirmwareBytes("coleco-bios", new Uint8Array(4096)).ok, false);
  assert.equal(validateAtariFirmwareBytes("a7800-bios", new Uint8Array(4096)).ok, true);
  assert.equal(validateAtariFirmwareBytes("a7800-bios", new Uint8Array(16384)).ok, true);
  assert.equal(validateAtariFirmwareBytes("a7800-bios", new Uint8Array(8192)).ok, false);
  assert.equal(validateLynxFirmwareBytes("lynx-boot", new Uint8Array(512)).ok, true);
  assert.equal(validateLynxFirmwareBytes("lynx-boot", new Uint8Array(1024)).ok, false);

  assert.equal(formatColecoFirmwareStatus(new Set()).badgeText, COLECO_HLE_OS7_BADGE);
  assert.equal(formatColecoFirmwareStatus(new Set(["coleco-bios"])).mode, "byo");
  assert.equal(formatAtariFirmwareStatus(new Set()).badgeText, ATARI_DIRECT_BOOT_BADGE);
  assert.equal(formatAtariFirmwareStatus(new Set(["a7800-bios"])).mode, "byo");
  assert.equal(formatLynxFirmwareStatus(new Set()).badgeText, LYNX_HLE_BOOT_BADGE);
  assert.equal(formatLynxFirmwareStatus(new Set(["lynx-boot"])).mode, "byo");
});

// ============================================================================
// 9. MockCore Full Lifecycles (Coleco, Atari 2600/7800, Lynx TATE, WMLT/Rewind/WMOV)
// ============================================================================

test("Phase 21: MockCore('coleco', 'atari', 'lynx') full lifecycles (rendering, TATE, switches, WMLT, Rewind, WMOV v2)", () => {
  const emptyPacked = packToNewBuf(createEmptyInputFrame());

  // 1) ColecoVision MockCore
  const coleco = new MockCore("coleco");
  coleco.setColecoVideoOptions(false, true);
  coleco.runFrame(emptyPacked);
  let frame = coleco.getVideoSurface(0);
  assert.equal(frame.width, COLECO_DISPLAY_OVERSCAN_WIDTH);
  assert.equal(frame.height, COLECO_DISPLAY_OVERSCAN_HEIGHT);
  coleco.setColecoVideoOptions(true, false);
  coleco.runFrame(emptyPacked);
  frame = coleco.getVideoSurface(0);
  assert.equal(frame.width, COLECO_DISPLAY_WIDTH);
  assert.equal(frame.height, COLECO_DISPLAY_HEIGHT);

  coleco.syncCheats([ColecoCheatDecoder.decode("0010:4D")]);
  coleco.runFrame(emptyPacked);
  assert.equal(coleco.readRam(0x10, 1)[0], 0x4d);

  const colecoState = coleco.saveState();
  assert.equal(decodeWmlt(colecoState).systemId, SystemId.Coleco);
  const rewindC = new RewindBuffer(4, 1);
  rewindC.push(colecoState);
  assert.ok(rewindC.pop());
  const wmovC = encodeWmov({
    systemId: SystemId.Coleco,
    flags: 1,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: colecoState,
    frames: [emptyPacked],
  });
  assert.equal(decodeWmov(wmovC).systemId, SystemId.Coleco);

  // 2) Atari 2600/7800 MockCore (auto-detects .a78 -> 7800, respects console switches & HSC/SaveKey)
  const atari = new MockCore("atari");
  assert.equal(atari.getAtariActiveModel(), "atari2600");
  atari.mountMedia(ATARI_MEDIA_SLOT.CARTRIDGE, "demo.a78", buildA78Rom(), 128 + 16384, false);
  assert.equal(atari.getAtariActiveModel(), "atari7800");
  const atariInp = createEmptyInputFrame();
  atariInp.systemFlags = ATARI_SYSTEM_FLAGS.BW_MODE;
  atari.runFrame(packToNewBuf(atariInp));
  const atariFrame = atari.getVideoSurface(0);
  assert.equal(atariFrame.width, ATARI_7800_HIGH_WIDTH);
  assert.equal(atariFrame.height, ATARI_7800_DISPLAY_HEIGHT);
  // B&W mode produces grayscale pixels (R == G == B)
  assert.equal(atariFrame.pixels[0], atariFrame.pixels[1]);
  assert.equal(atariFrame.pixels[1], atariFrame.pixels[2]);
  assert.equal(decodeWmlt(atari.saveState()).systemId, SystemId.Atari);

  // 3) Atari Lynx MockCore (.lnx byte 58 auto-TATE + rotateLynxInputBits D-Pad remap)
  const lynx = new MockCore("lynx");
  lynx.mountMedia(LYNX_MEDIA_SLOT.CART, "tate.lnx", buildLnxRom(1), 64 + 256, false);
  lynx.runFrame(emptyPacked);
  const lynxFrame0 = lynx.getVideoSurface(0);
  assert.equal(lynxFrame0.width, LYNX_DISPLAY_HEIGHT); // 102
  assert.equal(lynxFrame0.height, LYNX_DISPLAY_WIDTH); // 160

  // Verify TATE Left-90 D-Pad remap rotates hardware input UP -> RIGHT while screen-space dot moves visually UP (-2 px Y), matching real sys-lynx WASM 1:1 (P21HW-09)
  const xBefore = lynx.readRam(0, 1)[0]!;
  const yBefore = lynx.readRam(1, 1)[0]!;
  const upInp = createEmptyInputFrame();
  upInp.padButtons[0] = LYNX_BUTTON_BITS.UP;
  const upPacked = packToNewBuf(upInp);
  lynx.runFrame(upPacked);
  const xAfter = lynx.readRam(0, 1)[0]!;
  const yAfter = lynx.readRam(1, 1)[0]!;
  assert.equal(
    lynx.getLynxEffectiveButtons(),
    LYNX_BUTTON_BITS.RIGHT,
    "Left-90 TATE hardware D-Pad telemetry must rotate UP -> RIGHT",
  );
  assert.equal(xAfter, xBefore, "Left-90 TATE visual UP must not skew X");
  assert.equal(
    yAfter,
    (yBefore - 2 + LYNX_DISPLAY_WIDTH) % LYNX_DISPLAY_WIDTH,
    "Left-90 TATE visual UP should move dot visually UP (-2 px Y)",
  );

  const lynxState = lynx.saveState();
  assert.equal(decodeWmlt(lynxState).systemId, SystemId.Lynx);
  const wmovL = encodeWmov({
    systemId: SystemId.Lynx,
    flags: 1,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: lynxState,
    frames: [upPacked],
  });
  assert.equal(decodeWmov(wmovL).systemId, SystemId.Lynx);

  coleco.dispose();
  atari.dispose();
  lynx.dispose();
});

// ============================================================================
// 10. LocalServerCore Parity & Config Payload Normalization
// ============================================================================

test("Phase 21: LocalServerCore forwards locked camelCase Coleco, Atari & Lynx config payloads cleanly", async () => {
  const colecoPayload = buildColecoServerConfigPayload(
    resolveColecoRuntimeConfig({
      region: "pal",
      sgm: true,
      spriteLimit: false,
      overscanBorder: true,
      biosMode: "hle",
      controller: "roller",
    }),
  );
  assert.deepEqual(colecoPayload, {
    colecoRegion: "pal",
    colecoSgm: true,
    colecoSpriteLimit: false,
    colecoOverscanBorder: true,
    colecoBiosMode: "hle",
    colecoController: "roller",
  });

  const atariPayload = buildAtariServerConfigPayload(
    resolveAtariRuntimeConfig({
      model: "atari7800",
      region: "pal",
      phosphorBlend: true,
      artifactColors: true,
      controller: "proline",
      pokey: "4000",
      hscEnabled: true,
    }),
  );
  assert.deepEqual(atariPayload, {
    atariModel: "atari7800",
    atariRegion: "pal",
    atariPhosphorBlend: true,
    atariArtifactColors: true,
    atariController: "proline",
    atariPokey: "4000",
    atariHsc: true,
  });

  const lynxPayload = buildLynxServerConfigPayload(
    resolveLynxRuntimeConfig({
      model: "lynx1",
      orientation: "left-90",
      autoRotateControls: true,
      lcdColorCorrection: true,
      lcdGrid: true,
      biosMode: "auto",
    }),
  );
  assert.deepEqual(lynxPayload, {
    lynxModel: "lynx1",
    lynxOrientation: "left-90",
    lynxAutoRotateControls: true,
    lynxLcdColorCorrection: true,
    lynxLcdGrid: true,
    lynxBiosMode: "auto",
  });

  // Exercise LocalServerCore websocket round-trip for all 3 Phase 21 payloads
  const sock = new FakeServerSocket();
  const serverCore = new LocalServerCore({
    webSocketFactory: () => {
      setTimeout(() => sock.open(), 0);
      return sock;
    },
  });
  await serverCore.connect({
    hostPort: "127.0.0.1:4242",
    token: "p21-tok",
    allowNonLoopback: false,
  });
  await serverCore.loadSystem("coleco");
  await serverCore.setConfig(colecoPayload);
  await serverCore.loadSystem("atari");
  await serverCore.setConfig(atariPayload);
  await serverCore.loadSystem("lynx");
  await serverCore.setConfig(lynxPayload);

  const setConfigs = sock.sentControls.filter((c) => c.op === "set_config");
  assert.equal(setConfigs.length, 3);
  assert.deepEqual(setConfigs[0]!.params, colecoPayload);
  assert.deepEqual(setConfigs[1]!.params, atariPayload);
  assert.deepEqual(setConfigs[2]!.params, lynxPayload);
  serverCore.disconnect("done");
});
