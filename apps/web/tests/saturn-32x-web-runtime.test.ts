// SPDX-License-Identifier: MIT
// Comprehensive Phase 16 Sega Saturn (`saturn`, SystemId = 17) & Sega 32X (`32x`, SystemId = 30)
// Web Runtime unit test suite:
// - SystemId.Saturn = 17, SystemId.Sega32x = 30, SYSTEM_SLUGS, SystemDescriptors, package.json
//   (dependencies: {}, build:wasm:saturn, build:wasm:32x) & public/wasm/README.md
// - Media auto-detection & routing (SEGA SEGASATURN IP.BIN / ISO9660 PVD, SEGA 32X / MARS CHECK MODE,
//   .32x extension, shared optical media policy, BUP_INTERNAL / BUP_CART / 32X SAVE slots)
// - Calibration (4:3 DAR default, NTSC/PAL FPS) & OPFS Backup RAM / SRAM persistence
//   (`saturn-bup-int.sav` 32 KiB, `saturn-bup-cart.sav` 512 KiB/4 MiB, 32X `.srm`)
// - BYO Firmware validation (`saturn-bios` 512 KiB, `32x-g` 256 B, `32x-m` 2 KiB, `32x-s` 1 KiB) & HLE badges
// - WasmHybridCore + saturn-control.ts & sega32x-control.ts RPC forwarding & multi-disc hot-swap
// - 13-button Saturn Control Pad (`0x00C0_0BFF`, `C -> C_RIGHT` distinct from `R`) + 3D Control Pad
//   128B `InputFrame` (`LX/LY/LT/RT`), 4P 32X 3/6-button (`0x0180_0AFF`) & neutral MIT SVG touch overlays
// - Saturn Action Replay & 32X cheats
// - LocalServerCore `set_config` forwarding for all Saturn & 32X config keys
// - End-to-end MockCore("saturn") & MockCore("32x") smoke (SHADER_SATURN_VDP1, SaveState, Rewind, WMOV v2).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  getCheatFormatHint,
  getCheatPlaceholder,
  parseCheatCode,
  SaturnActionReplayDecoder,
} from "../src/abi/cheats.js";
import {
  AXIS_INDEX,
  BUTTON_BITS,
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  packInputFrame,
  PAD_BIT,
  padButtonBit,
  unpackInputFrame,
} from "../src/abi/input-frame.js";
import { createSystemDescriptor, MockCore } from "../src/abi/mock-core.js";
import { decodeWmov, encodeWmov, RewindBuffer } from "../src/abi/rewind-and-containers.js";
import {
  DEFAULT_SATURN_RUNTIME_CONFIG,
  DEFAULT_SEGA32X_RUNTIME_CONFIG,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  detectSystemFromMedia,
  SATURN_BIOS_SIZE_BYTES,
  SATURN_BUP_CART_512K_BYTES,
  SATURN_BUP_INT_SIZE_BYTES,
  SATURN_DISPLAY_HEIGHT,
  SATURN_DISPLAY_MAX_HEIGHT,
  SATURN_DISPLAY_MAX_WIDTH,
  SATURN_DISPLAY_WIDTH,
  SATURN_MEDIA_SLOT,
  SATURN_NTSC_FPS,
  SATURN_PAL_FPS,
  SEGA32X_BOOT_G_SIZE_BYTES,
  SEGA32X_BOOT_M_SIZE_BYTES,
  SEGA32X_BOOT_S_SIZE_BYTES,
  SEGA32X_DISPLAY_HEIGHT,
  SEGA32X_DISPLAY_WIDTH,
  SEGA32X_MEDIA_SLOT,
  SEGA32X_NTSC_FPS,
  SEGA32X_PAL_FPS,
  SYSTEM_SLUGS,
  SystemId,
  systemIdFromSlug,
  systemSlugFromId,
  type SaturnRuntimeConfig,
  type Sega32xRuntimeConfig,
} from "../src/abi/types.js";
import { WasmHybridCore, type WasmBridgeMachineInstance } from "../src/abi/wasm-loader.js";
import {
  analogAxisToSaturnU8,
  analogTriggerToSaturnU8,
  InputManager,
  type GamepadLike,
} from "../src/input/input-manager.js";
import {
  deriveVirtualPadLayout,
  renderVirtualPadSvgMarkup,
} from "../src/input/virtual-pad-svg.js";
import {
  computeDisplayViewport,
  createCalibrationForSystem,
  describeSaturnDisplayMode,
  resolveSaturnNativeFps,
  resolveSega32xNativeFps,
} from "../src/renderer/calibration.js";
import {
  detectGpuStreamPipeline,
  executeSaturnVdp1CpuReference,
} from "../src/renderer/gpu-command-decoder.js";
import { ShaderPipelineId } from "../src/renderer/types.js";
import {
  LocalServerCore,
  type ServerWebSocketLike,
} from "../src/server/local-server-core.js";
import {
  decodeServerMessage,
  encodeAuthOk,
  encodeControlResp,
  ServerMsgType,
} from "../src/server/protocol.js";
import { MemoryBlockDevice, WorkerBlockStorageBridge } from "../src/storage/block-storage.js";
import {
  createFormattedSaturnBackupRam,
  getSaturnFirmwareSlotHint,
  getSega32xFirmwareSlotHint,
  inspectSega32xMediaHeader,
  OpfsStore,
  SATURN_BUP_MAGIC_HEADER,
  validateSaturnFirmwareBytes,
  validateSega32xFirmwareBytes,
} from "../src/storage/opfs-store.js";
import {
  formatSaturnFirmwareStatus,
  formatSega32xFirmwareStatus,
  getSaturnFirmwareSlots,
  getSega32xFirmwareSlots,
  SATURN_HLE_BIOS_BADGE,
  SEGA32X_HLE_BOOT_BADGE,
} from "../src/ui/firmware-registry.js";
import {
  buildSaturnServerConfigPayload,
  buildSaturnVideoOptionsServerPatch,
  buildSega32xServerConfigPayload,
  buildSega32xVideoOptionsServerPatch,
  createInitialSaturnBupSlotEntries,
  hasSaturnBackupRamUserData,
  resolveBatteryFlushFilename,
  resolveSaturnRuntimeConfig,
  resolveSega32xRuntimeConfig,
  SATURN_CONFIG_STORAGE_KEY,
  saturnCartBupFilename,
  saturnInternalBupFilename,
  SEGA32X_CONFIG_STORAGE_KEY,
  sega32xBatterySaveFilename,
  shouldAutoMountSaturnCartBackupRam,
  shouldKeepActiveSystemForSharedOpticalMedia,
  shouldLoadPerGameBatteryFileOnMediaMount,
  shouldPersistSaturnCartBackupRam,
} from "../src/ui/shell-policy.js";
import { partitionDroppedMediaFiles } from "../src/worker/dc-control.js";
import {
  dispatchSaturnControlMessage,
  getSaturnRuntimeConfig,
  matchCueTrackFiles,
  mountSaturnCueBundle,
  mountSaturnCueBundleAsync,
  normalizeSaturnCartSlot,
  normalizeSaturnRuntimeConfig,
  parseCueTrackFilenames,
  parseCueTrackFiles,
  recommendedSaturnRewindStride,
  SATURN_REWIND_STRIDE_DEFAULT,
  swapSaturnDiscBytes,
  swapSaturnDiscDevice,
} from "../src/worker/saturn-control.js";
import {
  dispatchSega32xControlMessage,
  getSega32xRuntimeConfig,
  normalizeSega32xRuntimeConfig,
  recommendedSega32xRewindStride,
  SEGA32X_REWIND_STRIDE_DEFAULT,
} from "../src/worker/sega32x-control.js";

function makeBaseBridge(
  displayName: string,
  width: number,
  height: number,
  overrides: Partial<WasmBridgeMachineInstance> = {},
): WasmBridgeMachineInstance {
  return {
    descriptor_json: () => JSON.stringify({ display_name: displayName }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 16384,
    video_buffer_len: () => width * height * 4,
    video_width: () => width,
    video_height: () => height,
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

test("Saturn (SystemId=17) & 32X (SystemId=30) descriptors, media auto-detect, firmware validation & package.json", () => {
  assert.equal(SystemId.Saturn, 17);
  assert.equal(SystemId.Sega32x, 30);
  assert.ok(SYSTEM_SLUGS.includes("saturn"));
  assert.ok(SYSTEM_SLUGS.includes("32x"));
  assert.equal(systemSlugFromId(SystemId.Saturn), "saturn");
  assert.equal(systemIdFromSlug("saturn"), SystemId.Saturn);
  assert.equal(systemSlugFromId(SystemId.Sega32x), "32x");
  assert.equal(systemIdFromSlug("32x"), SystemId.Sega32x);

  // Saturn descriptor
  const satDesc = createSystemDescriptor("saturn");
  assert.equal(satDesc.id, SystemId.Saturn);
  assert.equal(satDesc.displays[0]?.maxWidth, SATURN_DISPLAY_MAX_WIDTH);
  assert.equal(satDesc.displays[0]?.maxHeight, SATURN_DISPLAY_MAX_HEIGHT);
  assert.equal(satDesc.supportsGpu3d, true);
  assert.equal(satDesc.inputPorts.length, 2);
  const satDev0 = satDesc.inputPorts[0]!.device;
  assert.equal(satDev0.kind, "gamepad");
  if (satDev0.kind === "gamepad") {
    assert.equal(satDev0.buttons.length, 13);
    assert.deepEqual(satDev0.axes, ["LX", "LY", "LT", "RT"]);
  }
  assert.equal(satDesc.mediaSlots.length, 3);
  assert.equal(satDesc.firmwareSlots.length, 1);
  assert.equal(satDesc.firmwareSlots[0]?.key, "saturn-bios");

  // 32X descriptor
  const s32xDesc = createSystemDescriptor("32x");
  assert.equal(s32xDesc.id, SystemId.Sega32x);
  assert.equal(s32xDesc.displays[0]?.maxWidth, SEGA32X_DISPLAY_WIDTH);
  assert.equal(s32xDesc.displays[0]?.maxHeight, SEGA32X_DISPLAY_HEIGHT);
  assert.equal(s32xDesc.supportsGpu3d, false);
  assert.equal(s32xDesc.inputPorts.length, 4);
  assert.equal(s32xDesc.mediaSlots.length, 2);
  assert.equal(s32xDesc.firmwareSlots.length, 3);
  assert.deepEqual(
    s32xDesc.firmwareSlots.map((f) => f.key),
    ["32x-g", "32x-m", "32x-s"],
  );

  // Firmware validation & Clean-Room HLE badges
  assert.equal(getSaturnFirmwareSlots().length, 1);
  assert.ok(SATURN_HLE_BIOS_BADGE.includes("HLE"));
  assert.equal(formatSaturnFirmwareStatus(new Set()).mode, "hle");
  assert.equal(formatSaturnFirmwareStatus(new Set(["saturn-bios"])).mode, "byo");
  assert.equal(validateSaturnFirmwareBytes("saturn-bios", new Uint8Array(SATURN_BIOS_SIZE_BYTES)).ok, true);
  assert.equal(validateSaturnFirmwareBytes("saturn-bios", new Uint8Array(1024)).ok, false);
  assert.ok((getSaturnFirmwareSlotHint("saturn-bios") ?? "").includes("512 KiB"));

  assert.equal(getSega32xFirmwareSlots().length, 3);
  assert.ok(SEGA32X_HLE_BOOT_BADGE.includes("HLE"));
  assert.equal(formatSega32xFirmwareStatus(new Set()).mode, "hle");
  assert.equal(formatSega32xFirmwareStatus(new Set(["32x-g"])).mode, "byo-partial");
  assert.equal(formatSega32xFirmwareStatus(new Set(["32x-g", "32x-m", "32x-s"])).mode, "byo-all");
  assert.equal(validateSega32xFirmwareBytes("32x-g", new Uint8Array(SEGA32X_BOOT_G_SIZE_BYTES)).ok, true);
  assert.equal(validateSega32xFirmwareBytes("32x-m", new Uint8Array(SEGA32X_BOOT_M_SIZE_BYTES)).ok, true);
  assert.equal(validateSega32xFirmwareBytes("32x-s", new Uint8Array(SEGA32X_BOOT_S_SIZE_BYTES)).ok, true);
  assert.equal(validateSega32xFirmwareBytes("32x-m", new Uint8Array(128)).ok, false);
  assert.ok((getSega32xFirmwareSlotHint("32x-m") ?? "").includes("2 KiB"));

  // Media auto-detection & slot routing
  const satIp = new Uint8Array(64);
  const satSig = "SEGA SEGASATURN ";
  for (let i = 0; i < satSig.length; i++) satIp[16 + i] = satSig.charCodeAt(i);
  assert.equal(detectSystemFromMedia("disc.bin", satIp), "saturn");
  assert.equal(detectSystemFromMedia("disc.iso", satIp), "saturn");
  assert.equal(
    shouldKeepActiveSystemForSharedOpticalMedia("saturn", "psx", "game.chd", new Uint8Array(32)),
    true,
  );
  assert.equal(shouldLoadPerGameBatteryFileOnMediaMount("saturn"), false);
  assert.equal(detectMediaSlotForFilename("saturn", "disc1.cue"), SATURN_MEDIA_SLOT.DISC);
  assert.equal(detectMediaSlotForFilename("saturn", "saturn-bup-int.sav"), SATURN_MEDIA_SLOT.BUP_INTERNAL);
  assert.equal(detectMediaSlotForFilename("saturn", "saturn-bup-cart.sav"), SATURN_MEDIA_SLOT.BUP_CART);

  assert.equal(detectSystemFromFilename("demo.32x"), "32x");
  const rom32x = new Uint8Array(0x400);
  const s32xHdr = "SEGA 32X        ";
  for (let i = 0; i < s32xHdr.length; i++) rom32x[0x100 + i] = s32xHdr.charCodeAt(i);
  const marsSig = "MARS CHECK MODE ";
  for (let i = 0; i < marsSig.length; i++) rom32x[0x3c0 + i] = marsSig.charCodeAt(i);
  rom32x[0x1f0] = "E".charCodeAt(0);
  assert.equal(detectSystemFromMedia("cart.bin", rom32x), "32x");
  const hdrInfo = inspectSega32xMediaHeader("cart.32x", rom32x);
  assert.equal(hdrInfo.hasSega32xHeader, true);
  assert.equal(hdrInfo.hasMarsSecurityBlock, true);
  assert.equal(hdrInfo.regionHint, "pal");
  assert.equal(detectMediaSlotForFilename("32x", "cart.32x"), SEGA32X_MEDIA_SLOT.CARTRIDGE);
  assert.equal(detectMediaSlotForFilename("32x", "cart.srm"), SEGA32X_MEDIA_SLOT.SAVE);

  // package.json zero runtime dependencies + build:wasm:saturn & build:wasm:32x
  const pkg = JSON.parse(readFileSync(resolve(process.cwd(), "package.json"), "utf8")) as {
    dependencies: Record<string, string>;
    scripts: Record<string, string>;
  };
  assert.deepEqual(pkg.dependencies, {});
  assert.ok((pkg.scripts["build:wasm:saturn"] ?? "").includes("wasmulator-saturn"));
  assert.ok((pkg.scripts["build:wasm:32x"] ?? "").includes("wasmulator-32x"));

  const readme = readFileSync(resolve(process.cwd(), "public/wasm/README.md"), "utf8");
  assert.ok(readme.includes("wasmulator-saturn.wasm"));
  assert.ok(readme.includes("wasmulator-32x.wasm"));
});

test("Saturn & 32X calibration, shell-policy filenames & OPFS Backup RAM / SRAM persistence", async () => {
  const satCal = createCalibrationForSystem("saturn");
  assert.equal(satCal.parMode, "4:3");
  assert.equal(satCal.overscanCrop, false);
  const satVp = computeDisplayViewport(320, 224, 1280, 720, satCal);
  assert.ok(Math.abs(satVp.width / satVp.height - 4 / 3) < 0.02);
  assert.deepEqual(resolveSaturnNativeFps("ntsc-j"), SATURN_NTSC_FPS);
  assert.deepEqual(resolveSaturnNativeFps("pal"), SATURN_PAL_FPS);
  const satMode = describeSaturnDisplayMode(704, 480, { deinterlace: "bob", meshSmoothAlpha: true });
  assert.equal(satMode.interlaced, true);
  assert.ok(satMode.label.includes("Smooth Mesh"));

  const s32xCal = createCalibrationForSystem("32x");
  assert.equal(s32xCal.parMode, "4:3");
  assert.deepEqual(resolveSega32xNativeFps("ntsc-u"), SEGA32X_NTSC_FPS);
  assert.deepEqual(resolveSega32xNativeFps("pal"), SEGA32X_PAL_FPS);

  assert.equal(SATURN_CONFIG_STORAGE_KEY, "wasmulator.saturn.config.v1");
  assert.equal(SEGA32X_CONFIG_STORAGE_KEY, "wasmulator.32x.config.v1");
  assert.equal(saturnInternalBupFilename(), "saturn-bup-int.sav");
  assert.equal(saturnCartBupFilename(), "saturn-bup-cart.sav");
  assert.equal(resolveBatteryFlushFilename("saturn", "saturn-disc1"), "saturn-bup-int.sav");
  assert.equal(sega32xBatterySaveFilename("32x-game"), "32x-game.srm");
  assert.equal(resolveBatteryFlushFilename("32x", "32x-game"), "32x-game.srm");

  const initBup = createInitialSaturnBupSlotEntries();
  assert.equal(initBup.length, 2);
  assert.equal(initBup[0]?.opfsKey, "saturn-bup-int.sav");
  assert.equal(initBup[0]?.sizeBytes, SATURN_BUP_INT_SIZE_BYTES);
  assert.equal(initBup[1]?.opfsKey, "saturn-bup-cart.sav");
  assert.equal(initBup[1]?.sizeBytes, SATURN_BUP_CART_512K_BYTES);

  // Formatted Backup RAM magic header + OPFS round-trip
  const bupInt = createFormattedSaturnBackupRam(SATURN_BUP_INT_SIZE_BYTES);
  assert.equal(bupInt.byteLength, SATURN_BUP_INT_SIZE_BYTES);
  const magic = new TextDecoder().decode(bupInt.subarray(0, SATURN_BUP_MAGIC_HEADER.length));
  assert.equal(magic, SATURN_BUP_MAGIC_HEADER);

  const store = new OpfsStore();
  await store.init();
  bupInt[64] = 0x5a;
  await store.writeBytes("saves", saturnInternalBupFilename(), bupInt);
  const restoredBup = await store.readBytes("saves", saturnInternalBupFilename());
  assert.ok(restoredBup !== null);
  assert.equal(restoredBup.byteLength, SATURN_BUP_INT_SIZE_BYTES);
  assert.equal(restoredBup[64], 0x5a);

  const s32xSram = new Uint8Array(8192);
  s32xSram[0] = 0x32;
  await store.writeBytes("saves", sega32xBatterySaveFilename("32x-test"), s32xSram);
  const restored32x = await store.readBytes("saves", sega32xBatterySaveFilename("32x-test"));
  assert.ok(restored32x !== null);
  assert.equal(restored32x[0], 0x32);
});

test("WasmHybridCore + saturn-control.ts & sega32x-control.ts forward all config, JIT, Backup RAM & multi-disc swap", () => {
  // 1. Saturn
  const satCalls: Array<readonly unknown[]> = [];
  const satMem = new WebAssembly.Memory({ initial: 16 });
  let satDirty = true;
  const satBridge = makeBaseBridge("Sega Saturn", SATURN_DISPLAY_WIDTH, SATURN_DISPLAY_HEIGHT, {
    persistent_dirty: () => satDirty,
    set_region: (r: string) => satCalls.push(["set_region", r]),
    set_saturn_cart_slot: (c: string) => satCalls.push(["set_saturn_cart_slot", c]),
    set_saturn_pad_mode: (p: string) => satCalls.push(["set_saturn_pad_mode", p]),
    set_saturn_video_options: (s: number, mesh: boolean, bob: boolean) =>
      satCalls.push(["set_saturn_video_options", s, mesh, bob]),
    set_use_wasm_jit: (en: boolean) => satCalls.push(["set_use_wasm_jit", en]),
    set_saturn_config: (...args: unknown[]) => satCalls.push(["set_saturn_config", ...args]),
    swap_disc: (bytes: Uint8Array) => satCalls.push(["swap_disc", bytes.byteLength]),
    mount_host_media: (slotId: number, handle: number, len: number) =>
      satCalls.push(["mount_host_media", slotId, handle, len]),
  });

  const satHybrid = new WasmHybridCore("saturn", satMem, satBridge);
  assert.equal(recommendedSaturnRewindStride("none"), 6);
  assert.equal(recommendedSaturnRewindStride("auto"), SATURN_REWIND_STRIDE_DEFAULT);
  assert.equal(recommendedSaturnRewindStride("ram-4m"), 10);
  assert.equal(normalizeSaturnRuntimeConfig(null).padMode, "standard-6btn");

  // First-boot Backup RAM slots registered so dirty writes flush to OPFS immediately
  const dirtySlots = satHybrid.consumeDirtyMediaSlots();
  assert.ok(dirtySlots.includes(SATURN_MEDIA_SLOT.BUP_INTERNAL));
  assert.ok(dirtySlots.includes(SATURN_MEDIA_SLOT.BUP_CART));
  satDirty = false;

  const rCfg = dispatchSaturnControlMessage(satHybrid, {
    type: "set-saturn-config",
    config: {
      region: "pal",
      cartSlot: "ram-4m",
      padMode: "3d-pad",
      useWasmJit: false,
      videoOptions: { internalScale: 3, meshSmoothAlpha: true, deinterlace: "bob" },
    },
  });
  assert.equal(rCfg.clearRewind, true);
  assert.equal(rCfg.scale3d, 3);
  assert.equal(rCfg.recommendedRewindStride, 10);
  assert.equal(getSaturnRuntimeConfig(satHybrid)?.padMode, "3d-pad");
  assert.equal(satHybrid.descriptor.nativeFpsNum, SATURN_PAL_FPS.num);

  const rJit = dispatchSaturnControlMessage(satHybrid, { type: "set-saturn-wasm-jit", enabled: true });
  assert.equal(rJit.response?.type, "saturn-wasm-jit-updated");

  const blockStorage = new WorkerBlockStorageBridge();
  const swapInline = swapSaturnDiscBytes(satHybrid, blockStorage, "disc2.cue", new Uint8Array([9, 8, 7]));
  assert.equal(swapInline.byteLength, 3);
  const dev = new MemoryBlockDevice("disc2.chd", new Uint8Array(4096), false);
  const swapHost = swapSaturnDiscDevice(satHybrid, blockStorage, "disc2.chd", dev);
  assert.equal(swapHost.hostStreamed, true);
  blockStorage.dispose();

  assert.ok(satCalls.some((c) => c[0] === "set_region" && c[1] === "pal"));
  assert.ok(satCalls.some((c) => c[0] === "set_saturn_cart_slot" && c[1] === "ram-4m"));
  assert.ok(satCalls.some((c) => c[0] === "set_saturn_pad_mode" && c[1] === "3d-pad"));
  assert.ok(satCalls.some((c) => c[0] === "set_saturn_video_options" && c[1] === 3 && c[2] === true && c[3] === true));
  assert.ok(satCalls.some((c) => c[0] === "set_use_wasm_jit" && c[1] === true));
  assert.ok(satCalls.some((c) => c[0] === "swap_disc" && c[1] === 3));
  assert.ok(satCalls.some((c) => c[0] === "mount_host_media" && c[1] === SATURN_MEDIA_SLOT.DISC));
  satHybrid.dispose();

  // 2. Sega 32X
  const s32xCalls: Array<readonly unknown[]> = [];
  const s32xMem = new WebAssembly.Memory({ initial: 16 });
  const s32xBridge = makeBaseBridge("Sega 32X", SEGA32X_DISPLAY_WIDTH, SEGA32X_DISPLAY_HEIGHT, {
    set_region: (r: string) => s32xCalls.push(["set_region", r]),
    set_pad_mode: (sixBtn: boolean) => s32xCalls.push(["set_pad_mode", sixBtn]),
    set_32x_video_options: (comp: boolean) => s32xCalls.push(["set_32x_video_options", comp]),
    set_use_wasm_jit: (en: boolean) => s32xCalls.push(["set_use_wasm_jit", en]),
    set_32x_config: (...args: unknown[]) => s32xCalls.push(["set_32x_config", ...args]),
  });

  const s32xHybrid = new WasmHybridCore("32x", s32xMem, s32xBridge);
  assert.equal(recommendedSega32xRewindStride(), SEGA32X_REWIND_STRIDE_DEFAULT);
  assert.equal(normalizeSega32xRuntimeConfig(null).padMode, "6button");

  const r32 = dispatchSega32xControlMessage(s32xHybrid, {
    type: "set-32x-config",
    config: {
      region: "pal",
      padMode: "3button",
      useWasmJit: false,
      videoOptions: { compositeBlend: true },
    },
  });
  assert.equal(r32.clearRewind, true);
  assert.equal(s32xHybrid.descriptor.nativeFpsNum, SEGA32X_PAL_FPS.num);
  assert.equal(getSega32xRuntimeConfig(s32xHybrid)?.padMode, "3button");
  assert.equal(getSega32xRuntimeConfig(s32xHybrid)?.videoOptions.compositeBlend, true);
  assert.ok(s32xCalls.some((c) => c[0] === "set_region" && c[1] === "pal"));
  assert.ok(s32xCalls.some((c) => c[0] === "set_pad_mode" && c[1] === false));
  assert.ok(s32xCalls.some((c) => c[0] === "set_32x_video_options" && c[1] === true));
  assert.ok(s32xCalls.some((c) => c[0] === "set_use_wasm_jit" && c[1] === false));
  s32xHybrid.dispose();
});

test("Saturn 13-button (0x00C0_0BFF, C->C_RIGHT) + 3D Pad 128B axes, 32X 4P (0x0180_0AFF) & neutral MIT SVG pads", () => {
  // Exact locked button_bits contract
  assert.equal(padButtonBit("C", "saturn"), BUTTON_BITS.C_RIGHT);
  assert.ok(padButtonBit("C", "saturn") !== padButtonBit("R", "saturn"));
  assert.equal(padButtonBit("C", "32x"), BUTTON_BITS.R);
  assert.equal(padButtonBit("C", "md"), BUTTON_BITS.R);

  let satMask = 0;
  for (const btn of ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "C", "X", "Y", "Z", "L", "R", "START"]) {
    satMask |= padButtonBit(btn, "saturn");
  }
  assert.equal(satMask >>> 0, 0x00c00bff, "Saturn 13-button bitmask must equal 0x00C0_0BFF");

  let s32xMask = 0;
  for (const btn of ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "C", "X", "Y", "Z", "START", "MODE"]) {
    s32xMask |= padButtonBit(btn, "32x");
  }
  assert.equal(s32xMask >>> 0, 0x01800aff, "32X 12-button bitmask must equal MD 0x0180_0AFF");

  assert.equal(analogAxisToSaturnU8(0), 128);
  assert.equal(analogAxisToSaturnU8(-32767), 0);
  assert.equal(analogAxisToSaturnU8(32767), 255);
  assert.equal(analogTriggerToSaturnU8(0), 0);
  assert.equal(analogTriggerToSaturnU8(32767), 255);

  // Saturn 3D Control Pad InputFrame packing: keyboard C/Z + analog stick + gamepad LT/RT without spurious Z
  const satDesc = createSystemDescriptor("saturn");
  const satInput = new InputManager(satDesc);
  satInput.setKeyState("KeyC", true); // Saturn C -> C_RIGHT
  satInput.setKeyState("KeyE", true); // Saturn R -> R + RT mirror
  const gp: GamepadLike = {
    axes: [0.75, -0.5, 0, 0],
    buttons: Array.from({ length: 16 }, (_, idx) =>
      idx === 6
        ? { pressed: true, value: 0.6 } // L2 / LT analog trigger (must NOT press Saturn Z!)
        : idx === 7
          ? { pressed: true, value: 0.85 } // R2 / RT
          : { pressed: false, value: 0 },
    ),
  };
  const packed = satInput.samplePacked([gp]);
  assert.equal(packed.byteLength, INPUT_FRAME_BYTES);
  const unpacked = unpackInputFrame(packed);
  assert.ok((unpacked.padButtons[0]! & PAD_BIT.C_RIGHT) !== 0, "Saturn C must pack into C_RIGHT");
  assert.ok((unpacked.padButtons[0]! & PAD_BIT.L) !== 0, "LT >= 50% must mirror onto L");
  assert.ok((unpacked.padButtons[0]! & PAD_BIT.R) !== 0, "RT >= 50% must mirror onto R");
  assert.equal((unpacked.padButtons[0]! & PAD_BIT.Z) !== 0, false, "Saturn L2 trigger must NOT trigger Z");
  assert.ok(unpacked.padAxes[0]![AXIS_INDEX.LX]! > 20000);
  assert.ok(unpacked.padAxes[0]![AXIS_INDEX.LY]! < -10000);
  assert.ok(unpacked.padAxes[0]![AXIS_INDEX.LT]! > 18000);
  assert.ok(unpacked.padAxes[0]![AXIS_INDEX.RT]! > 26000);

  // Neutral MIT SVG virtual touch overlays (zero vendor trademarks)
  const satStdLayout = deriveVirtualPadLayout(satDesc, { saturnPadMode: "standard-6btn" });
  assert.equal(satStdLayout.actionButtons.length, 6);
  assert.equal(satStdLayout.hasShoulders, true);
  assert.equal(satStdLayout.hasAnalogStick, false);

  const sat3dLayout = deriveVirtualPadLayout(satDesc, { saturnPadMode: "3d-pad" });
  assert.equal(sat3dLayout.actionButtons.length, 6);
  assert.equal(sat3dLayout.hasAnalogStick, true);
  const satSvg = renderVirtualPadSvgMarkup(satDesc, { saturnPadMode: "3d-pad" });
  assert.ok(satSvg.includes('data-btn="C"') && satSvg.includes('data-btn="Z"') && satSvg.includes('data-el="vpad-stick"'));
  assert.ok(!/sega|nintendo|sony/i.test(satSvg), "Virtual SVG pad must remain strictly neutral");

  const s32xDesc = createSystemDescriptor("32x");
  assert.equal(deriveVirtualPadLayout(s32xDesc, { sega32xPadMode: "3button" }).actionButtons.length, 3);
  assert.equal(deriveVirtualPadLayout(s32xDesc, { sega32xPadMode: "6button" }).actionButtons.length, 6);
  const s32xSvg = renderVirtualPadSvgMarkup(s32xDesc, { sega32xPadMode: "6button" });
  assert.ok(s32xSvg.includes('data-btn="MODE"') && s32xSvg.includes('data-btn="C"'));
});

test("Saturn Action Replay & 32X cheats decode and apply cleanly", () => {
  assert.ok(getCheatFormatHint("saturn").includes("Action Replay"));
  assert.ok(getCheatPlaceholder("saturn").includes("160"));
  assert.ok(getCheatFormatHint("32x").includes("Pro Action Replay"));

  const ram = new Uint8Array(0x200);
  const prog = SaturnActionReplayDecoder.decodeProgram(
    "16000010 1234\n36000012 00AB\nD0000010 1234\n36000013 00CD",
  );
  SaturnActionReplayDecoder.applyToRam(prog, ram);
  assert.equal(ram[0x10], 0x12);
  assert.equal(ram[0x11], 0x34);
  assert.equal(ram[0x12], 0xab);
  assert.equal(ram[0x13], 0xcd);

  const satEntry = parseCheatCode("16000010 03E7", "Lives", "saturn");
  assert.equal(satEntry.addr, 0x10);
  assert.equal(satEntry.size, 2);
  assert.equal(satEntry.value, 0x03e7);

  const s32xEntry = parseCheatCode("FF0010:0063", "HP", "32x");
  assert.equal(s32xEntry.kind, "ram-write");
});

test("LocalServerCore forwards all Saturn & 32X config payloads via set_config RPC", async () => {
  const sentConfigs: Array<Record<string, unknown>> = [];
  let wsStub: ServerWebSocketLike | null = null;
  const factory = (): ServerWebSocketLike => {
    const sock: ServerWebSocketLike = {
      binaryType: "arraybuffer",
      readyState: 1,
      onopen: null,
      onclose: null,
      onerror: null,
      onmessage: null,
      send(data: Uint8Array | ArrayBuffer) {
        const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
        const decoded = decodeServerMessage(bytes);
        if (decoded.type === ServerMsgType.Hello) {
          sock.onmessage?.({
            data: encodeAuthOk({
              protocolVersion: 1,
              sessionToken: "sess-sat32x",
              hostKind: "rust-cli",
              gpuBackend: "wgpu-metal",
              jitBackend: "cranelift",
              availableSystems: ["saturn", "32x"],
              rewindCapMb: 256,
              hasLocalLibrary: false,
            }),
          });
        } else if (decoded.type === ServerMsgType.ControlReq && decoded.payload.op === "set_config") {
          sentConfigs.push((decoded.payload.params as Record<string, unknown>) ?? {});
          sock.onmessage?.({
            data: encodeControlResp({ reqId: decoded.payload.reqId, ok: true, result: { ok: true } }),
          });
        }
      },
      close() {},
    };
    wsStub = sock;
    queueMicrotask(() => sock.onopen?.({}));
    return sock;
  };

  const server = new LocalServerCore({ webSocketFactory: factory });
  await server.connect({ hostPort: "127.0.0.1:17777", token: "tok-16" });

  const satCfg: SaturnRuntimeConfig = resolveSaturnRuntimeConfig({
    region: "ntsc-j",
    cartSlot: "ram-4m",
    padMode: "3d-pad",
    useWasmJit: true,
    videoOptions: { internalScale: 2, meshSmoothAlpha: true, deinterlace: "bob" },
  });
  await server.setConfig(buildSaturnServerConfigPayload(satCfg));
  await server.setConfig(buildSaturnVideoOptionsServerPatch(satCfg.videoOptions));

  const s32xCfg: Sega32xRuntimeConfig = resolveSega32xRuntimeConfig({
    region: "pal",
    padMode: "3button",
    useWasmJit: false,
    videoOptions: { compositeBlend: true },
  });
  await server.setConfig(buildSega32xServerConfigPayload(s32xCfg));
  await server.setConfig(buildSega32xVideoOptionsServerPatch(s32xCfg.videoOptions));

  assert.equal(sentConfigs.length, 4);
  assert.deepEqual(sentConfigs[0], {
    saturnRegion: "ntsc-j",
    saturnCartSlot: "ram-4m",
    saturnPadMode: "3d-pad",
    saturnMeshSmoothAlpha: true,
    saturnDeinterlace: "bob",
    useWasmJit: true,
    internalScale: 2,
  });
  assert.deepEqual(sentConfigs[2], {
    sega32xRegion: "pal",
    sega32xPadMode: "3button",
    sega32xCompositeBlend: true,
    useWasmJit: false,
  });
  assert.ok(wsStub !== null);
  server.dispose();
});

test("MockCore('saturn') & MockCore('32x') end-to-end smoke (SHADER_SATURN_VDP1, 3D Pad, BUP, Disc Swap, SaveState, Rewind, WMOV v2)", () => {
  // 1. MockCore("saturn")
  const sat = new MockCore("saturn");
  sat.setSaturnConfig({
    region: "ntsc-u",
    cartSlot: "bup-512k",
    padMode: "3d-pad",
    useWasmJit: true,
    videoOptions: { internalScale: 2, meshSmoothAlpha: true, deinterlace: "weave" },
  });

  const inState = createEmptyInputFrame();
  inState.padButtons[0] = PAD_BIT.START | PAD_BIT.C_RIGHT | PAD_BIT.R;
  inState.padAxes[0]![AXIS_INDEX.LX] = 24000;
  inState.padAxes[0]![AXIS_INDEX.LT] = 20000;
  const inBuf = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(inState, inBuf, 0);

  const satRewind = new RewindBuffer(16, 1);
  sat.runFrame(inBuf);
  satRewind.push(sat.saveState());
  const gpuCmds = sat.getGpuCommandBuffer();
  assert.ok(gpuCmds !== null && gpuCmds.byteLength > 12);
  assert.equal(detectGpuStreamPipeline(gpuCmds), ShaderPipelineId.SaturnVdp1);
  const vdp1Ref = executeSaturnVdp1CpuReference(gpuCmds, 2);
  assert.equal(vdp1Ref.metrics.rttCaptures, 1);
  assert.equal(vdp1Ref.metrics.rttBinds, 1);

  // Backup RAM internal + cart marked dirty by Start+R
  const satDirtySlots = sat.consumeDirtyMediaSlots();
  assert.ok(satDirtySlots.includes(SATURN_MEDIA_SLOT.BUP_INTERNAL));
  assert.ok(satDirtySlots.includes(SATURN_MEDIA_SLOT.BUP_CART));

  // Multi-disc hot-swap preserves RAM & increments swap count
  sat.writeRam(16, new Uint8Array([0x77]));
  sat.swapSaturnDisc("disc2.cue", new Uint8Array([1, 2, 3, 4]));
  assert.equal(sat.getSaturnDiscSwapCount(), 1);
  assert.equal(sat.readRam(16, 1)[0], 0x77);

  // WMLT SaveState + Rewind + WMOV v2 round-trip
  const savedSat = sat.saveState();
  sat.runFrame(inBuf);
  sat.loadState(savedSat);
  assert.equal(sat.readRam(16, 1)[0], 0x77);
  assert.ok(satRewind.pop(1) !== null);
  const satWmov = encodeWmov({
    systemId: SystemId.Saturn,
    flags: 1,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: savedSat,
    frames: [inBuf],
  });
  const decSatWmov = decodeWmov(satWmov);
  assert.equal(decSatWmov.systemId, SystemId.Saturn);
  assert.equal(decSatWmov.frames.length, 1);

  // 2. MockCore("32x")
  const s32x = new MockCore("32x");
  s32x.setSega32xPadMode("3button");
  const in32x = createEmptyInputFrame();
  in32x.padButtons[0] = PAD_BIT.A | PAD_BIT.X | PAD_BIT.Z | PAD_BIT.MODE | PAD_BIT.START;
  const buf32x = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(in32x, buf32x, 0);
  s32x.runFrame(buf32x);
  assert.equal((s32x.getSega32xLastEffectiveButtons(0) & (PAD_BIT.X | PAD_BIT.Z | PAD_BIT.MODE)) === 0, true);

  // Composite blend visibly changes the vertical dither strip
  const pxSharp = new Uint8Array(s32x.getVideoSurface(0).pixels);
  s32x.setSega32xVideoOptions({ compositeBlend: true });
  s32x.runFrame(buf32x);
  const pxBlended = new Uint8Array(s32x.getVideoSurface(0).pixels);
  const ditherRowOff = 60 * SEGA32X_DISPLAY_WIDTH * 4;
  assert.ok(pxSharp[ditherRowOff] !== pxBlended[ditherRowOff]);

  // WMLT SaveState + WMOV v2 with SystemId.Sega32x = 30
  const saved32x = s32x.saveState();
  const wmov32x = encodeWmov({
    systemId: SystemId.Sega32x,
    flags: 1,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: saved32x,
    frames: [buf32x],
  });
  const dec32x = decodeWmov(wmov32x);
  assert.equal(dec32x.systemId, SystemId.Sega32x);
  assert.equal(dec32x.frames.length, 1);
  s32x.loadState(saved32x);
});

test("Phase 16 QA P0-2: Saturn & 32X default useWasmJit=false across defaults, normalizers, cores & shell policy (toggleable)", () => {
  assert.equal(DEFAULT_SATURN_RUNTIME_CONFIG.useWasmJit, false);
  assert.equal(DEFAULT_SEGA32X_RUNTIME_CONFIG.useWasmJit, false);
  assert.equal(normalizeSaturnRuntimeConfig(null).useWasmJit, false);
  assert.equal(normalizeSega32xRuntimeConfig(null).useWasmJit, false);
  assert.equal(resolveSaturnRuntimeConfig(null).useWasmJit, false);
  assert.equal(resolveSaturnRuntimeConfig({}).useWasmJit, false);
  assert.equal(resolveSega32xRuntimeConfig(null).useWasmJit, false);
  assert.equal(resolveSega32xRuntimeConfig({}).useWasmJit, false);

  // Explicit opt-in toggle remains selectable for testing/comparison
  assert.equal(resolveSaturnRuntimeConfig({ useWasmJit: true }).useWasmJit, true);
  assert.equal(resolveSega32xRuntimeConfig({ useWasmJit: true }).useWasmJit, true);

  const mockSat = new MockCore("saturn");
  assert.equal(mockSat.getSaturnConfig().useWasmJit, false);
  mockSat.setSaturnUseWasmJit(true);
  assert.equal(mockSat.getSaturnConfig().useWasmJit, true);
  mockSat.dispose();

  const mock32x = new MockCore("32x");
  assert.equal(mock32x.getSega32xConfig().useWasmJit, false);
  mock32x.setSega32xUseWasmJit(true);
  assert.equal(mock32x.getSega32xConfig().useWasmJit, true);
  mock32x.dispose();

  const mem = new WebAssembly.Memory({ initial: 16 });
  const satHybrid = new WasmHybridCore(
    "saturn",
    mem,
    makeBaseBridge("Sega Saturn", SATURN_DISPLAY_WIDTH, SATURN_DISPLAY_HEIGHT),
  );
  assert.equal(satHybrid.getSaturnConfig().useWasmJit, false);
  satHybrid.dispose();

  const s32xHybrid = new WasmHybridCore(
    "32x",
    mem,
    makeBaseBridge("Sega 32X", SEGA32X_DISPLAY_WIDTH, SEGA32X_DISPLAY_HEIGHT),
  );
  assert.equal(s32xHybrid.getSega32xConfig().useWasmJit, false);
  s32xHybrid.dispose();
});

test("Phase 16 QA P0-1: Saturn multi-file .cue + companion track bundling, lone-.cue guard, WasmHybridCore feature detection & MockCore", async () => {
  const joCue = [
    'FILE "game.bin" BINARY',
    "  TRACK 01 MODE1/2048",
    "    INDEX 01 00:00:00",
    "  TRACK 02 AUDIO",
    "    INDEX 01 00:10:00",
  ].join("\r\n");

  const multiFileCue = [
    'FILE "game.iso" BINARY',
    "  TRACK 01 MODE1/2048",
    "    INDEX 01 00:00:00",
    'FILE "02_TITLE.WAV" WAVE',
    "  TRACK 02 AUDIO",
    "    INDEX 01 00:00:00",
    'FILE "track 03.raw" BINARY',
    "  TRACK 03 AUDIO",
    "    INDEX 01 00:00:00",
  ].join("\n");

  assert.deepEqual(parseCueTrackFilenames(joCue), ["game.bin"]);
  assert.deepEqual(parseCueTrackFilenames(multiFileCue), [
    "game.iso",
    "02_TITLE.WAV",
    "track 03.raw",
  ]);
  const parsedEntries = parseCueTrackFiles(multiFileCue);
  assert.equal(parsedEntries[0]?.hasDataTrack, true);
  assert.equal(parsedEntries[0]?.isAudioOnly, false);
  assert.equal(parsedEntries[1]?.isAudioOnly, true);
  assert.equal(parsedEntries[2]?.isAudioOnly, true);

  const makeFakeFile = (name: string, fill: number) => ({
    name,
    size: 16,
    async arrayBuffer() {
      return new Uint8Array(16).fill(fill).buffer;
    },
  });

  const cueFile = makeFakeFile("game.cue", 0);
  const isoFile = makeFakeFile("GAME.ISO", 0x11);
  const wavFile = makeFakeFile("02_title.wav", 0x22);
  const rawFile = makeFakeFile("track 03.raw", 0x33);

  // partitionDroppedMediaFiles groups .cue + companions ONLY when activeSystem === "saturn"
  const satSelection = partitionDroppedMediaFiles([isoFile, cueFile, wavFile, rawFile], "saturn");
  assert.equal(satSelection?.kind, "saturn-cue-bundle");
  if (satSelection?.kind === "saturn-cue-bundle") {
    assert.equal(satSelection.cueFile.name, "game.cue");
    assert.equal(satSelection.companionFiles.length, 3);
    const matchedAll = matchCueTrackFiles(multiFileCue, satSelection.companionFiles);
    assert.deepEqual(matchedAll.missing, []);
    assert.deepEqual(matchedAll.missingRequired, []);
    assert.deepEqual(matchedAll.missingOptionalAudio, []);
    assert.deepEqual(
      matchedAll.matched.map((m) => m.trackName),
      ["game.iso", "02_TITLE.WAV", "track 03.raw"],
    );
  }

  // Non-Saturn systems (e.g. PSX) are NOT hijacked by Saturn .cue bundling
  const psxSelection = partitionDroppedMediaFiles([cueFile, isoFile], "psx");
  assert.equal(psxSelection?.kind, "single");

  // Lone .cue dropped on Saturn is partitioned as saturn-cue-bundle with 0 companions and caught as missing required tracks
  const loneSelection = partitionDroppedMediaFiles([cueFile], "saturn");
  assert.equal(loneSelection?.kind, "saturn-cue-bundle");
  const loneMatch = matchCueTrackFiles(joCue, []);
  assert.deepEqual(loneMatch.matched, []);
  assert.deepEqual(loneMatch.missingRequired, ["game.bin"]);

  // Optional CD-DA audio tracks missing (like Disasteroids shipping game.cue + game.iso without WAVs)
  const partialMatch = matchCueTrackFiles(multiFileCue, [isoFile]);
  assert.deepEqual(partialMatch.matched.map((m) => m.trackName), ["game.iso"]);
  assert.deepEqual(partialMatch.missingRequired, []);
  assert.deepEqual(partialMatch.missingOptionalAudio, ["02_TITLE.WAV", "track 03.raw"]);

  // WasmHybridCore("saturn") WITH mount_cue_track + load_cue_manifest invokes them in exact order
  const wasmCalls: Array<readonly unknown[]> = [];
  const memory = new WebAssembly.Memory({ initial: 16 });
  const bridgeWithCue = makeBaseBridge("Sega Saturn", SATURN_DISPLAY_WIDTH, SATURN_DISPLAY_HEIGHT, {
    mount_cue_track: (name: string, bytes: Uint8Array) =>
      wasmCalls.push(["mount_cue_track", name, bytes.byteLength, bytes[0]]),
    load_cue_manifest: (cueText: string) =>
      wasmCalls.push(["load_cue_manifest", cueText.includes("game.iso")]),
  });
  const hybridWithCue = new WasmHybridCore("saturn", memory, bridgeWithCue);
  const asyncRes = await mountSaturnCueBundleAsync(hybridWithCue, "game.cue", multiFileCue, [
    { name: "game.iso", file: isoFile },
    { name: "02_TITLE.WAV", file: wavFile },
    { name: "track 03.raw", file: rawFile },
  ]);
  assert.equal(asyncRes.ok, true);
  assert.equal(asyncRes.supported, true);
  assert.equal(asyncRes.tracksMounted, 3);
  assert.deepEqual(wasmCalls, [
    ["mount_cue_track", "game.iso", 16, 0x11],
    ["mount_cue_track", "02_TITLE.WAV", 16, 0x22],
    ["mount_cue_track", "track 03.raw", 16, 0x33],
    ["load_cue_manifest", true],
  ]);

  // Empty tracks guard rejects lone .cue at bundle mount boundary
  const emptyRes = await mountSaturnCueBundleAsync(hybridWithCue, "game.cue", joCue, []);
  assert.equal(emptyRes.ok, false);
  assert.equal(emptyRes.supported, true);
  hybridWithCue.dispose();

  // Feature-detection safety: WasmHybridCore("saturn") WITHOUT mount_cue_track / load_cue_manifest
  const hybridLegacy = new WasmHybridCore(
    "saturn",
    memory,
    makeBaseBridge("Sega Saturn", SATURN_DISPLAY_WIDTH, SATURN_DISPLAY_HEIGHT),
  );
  const legacyRes = mountSaturnCueBundle(hybridLegacy, "game.cue", joCue, [
    { name: "game.bin", bytes: new Uint8Array([1, 2, 3]) },
  ]);
  assert.equal(legacyRes.ok, false);
  assert.equal(legacyRes.supported, false);
  hybridLegacy.dispose();

  // MockCore("saturn") supports multi-track .cue drop-in end-to-end
  const mockSat = new MockCore("saturn");
  const mockRes = mountSaturnCueBundle(mockSat, "game.cue", multiFileCue, [
    { name: "game.iso", bytes: new Uint8Array(32).fill(1) },
    { name: "02_TITLE.WAV", bytes: new Uint8Array(32).fill(2) },
  ]);
  assert.equal(mockRes.ok, true);
  assert.equal(mockRes.tracksMounted, 2);
  assert.deepEqual(mockSat.getSaturnCueState().trackNames, ["game.iso", "02_TITLE.WAV"]);
  mockSat.dispose();

  // Verify AppShell, StoragePanel & Worker wire mount-saturn-cue & multi-file Saturn disc swap cleanly
  const appShellSrc = readFileSync(resolve(process.cwd(), "src/ui/app-shell.ts"), "utf8");
  const workerSrc = readFileSync(resolve(process.cwd(), "src/worker/emulator-worker.ts"), "utf8");
  const storageSrc = readFileSync(
    resolve(process.cwd(), "src/ui/components/wmul-storage-panel.ts"),
    "utf8",
  );
  assert.ok(appShellSrc.includes("handleSaturnCueBundle"));
  assert.ok(appShellSrc.includes("mountSaturnCueBundle("));
  assert.ok(workerSrc.includes('case "mount-saturn-cue":'));
  assert.ok(
    storageSrc.includes(
      'type="file" multiple hidden accept=".cue,.chd,.iso,.bin,.wav,.raw,.m3u" data-el="saturn-disc-swap-input"',
    ),
  );
});

test("Phase 16 QA P2-1: saturn-bup-cart.sav OPFS auto-mount does NOT hijack cartSlot='auto' away from 4 MiB RAM Cart", () => {
  const zeroBuf = new Uint8Array(SATURN_BUP_CART_512K_BYTES);
  const blankFormatted = createFormattedSaturnBackupRam(SATURN_BUP_CART_512K_BYTES);
  const userSaveBuf = createFormattedSaturnBackupRam(SATURN_BUP_CART_512K_BYTES);
  userSaveBuf[512] = 0x80; // Non-zero user save block past 64-byte header

  assert.equal(hasSaturnBackupRamUserData(null), false);
  assert.equal(hasSaturnBackupRamUserData(zeroBuf), false);
  assert.equal(hasSaturnBackupRamUserData(blankFormatted), false);
  assert.equal(hasSaturnBackupRamUserData(userSaveBuf), true);

  // cartSlot="auto" (and RAM/ROM/None) MUST NOT auto-mount saturn-bup-cart.sav
  assert.equal(shouldAutoMountSaturnCartBackupRam("auto", zeroBuf), false);
  assert.equal(shouldAutoMountSaturnCartBackupRam("auto", blankFormatted), false);
  assert.equal(shouldAutoMountSaturnCartBackupRam("auto", userSaveBuf), false);
  assert.equal(shouldAutoMountSaturnCartBackupRam("ram-4m", userSaveBuf), false);
  assert.equal(shouldAutoMountSaturnCartBackupRam("ram-1m", userSaveBuf), false);
  assert.equal(shouldAutoMountSaturnCartBackupRam("none", userSaveBuf), false);
  assert.equal(shouldAutoMountSaturnCartBackupRam("rom", userSaveBuf), false);

  // Explicit Backup Memory Cart slots auto-mount persisted OPFS saturn-bup-cart.sav
  assert.equal(shouldAutoMountSaturnCartBackupRam("bup-512k", blankFormatted), true);
  assert.equal(shouldAutoMountSaturnCartBackupRam("bup-4m", userSaveBuf), true);
  assert.equal(shouldAutoMountSaturnCartBackupRam("bup-512k", null), false);

  // Blank cart BUP buffers are never persisted to OPFS while on cartSlot="auto" / RAM cart
  assert.equal(shouldPersistSaturnCartBackupRam("auto", blankFormatted), false);
  assert.equal(shouldPersistSaturnCartBackupRam("ram-4m", zeroBuf), false);
  assert.equal(shouldPersistSaturnCartBackupRam("bup-512k", blankFormatted), true);
  assert.equal(shouldPersistSaturnCartBackupRam("auto", userSaveBuf), true);

  const appShellSrc = readFileSync(resolve(process.cwd(), "src/ui/app-shell.ts"), "utf8");
  assert.ok(appShellSrc.includes("shouldAutoMountSaturnCartBackupRam("));
  assert.ok(appShellSrc.includes("shouldPersistSaturnCartBackupRam("));
});

test("Phase 16 QA P2-2: Standard 16-button W3C Web Gamepad maps all 6 Saturn face buttons (A/B/C/X/Y/Z) + L/R + analog LT/RT", () => {
  const satDesc = createSystemDescriptor("saturn");
  const satInput = new InputManager(satDesc);

  const make16BtnPad = (
    pressedIndices: readonly number[],
    opts: { axes?: readonly number[]; ltValue?: number; rtValue?: number } = {},
  ): GamepadLike => ({
    axes: opts.axes ?? [0, 0, 0, 0],
    buttons: Array.from({ length: 16 }, (_, idx) => {
      const pressed = pressedIndices.includes(idx);
      let value = pressed ? 1 : 0;
      if (idx === 6 && opts.ltValue !== undefined) value = opts.ltValue;
      if (idx === 7 && opts.rtValue !== undefined) value = opts.rtValue;
      return { pressed, value };
    }),
  });

  // 1. R1/RB (button 5) -> Saturn C (C_RIGHT), with zero collision on R/RT
  const cFrame = unpackInputFrame(satInput.samplePacked([make16BtnPad([5])]));
  assert.equal(cFrame.padButtons[0], PAD_BIT.C_RIGHT);
  assert.equal(cFrame.padAxes[0]![AXIS_INDEX.RT], 0);

  // 2. L1/LB (button 4) -> Saturn Z, with zero collision on L/LT
  const zFrame = unpackInputFrame(satInput.samplePacked([make16BtnPad([4])]));
  assert.equal(zFrame.padButtons[0], PAD_BIT.Z);
  assert.equal(zFrame.padAxes[0]![AXIS_INDEX.LT], 0);

  // 3. L2/LT (button 6) & R2/RT (button 7) -> Saturn L/R shoulders + 3D Pad analog LT/RT without Z/C
  const lrFrame = unpackInputFrame(
    satInput.samplePacked([make16BtnPad([6, 7], { ltValue: 0.75, rtValue: 0.9 })]),
  );
  assert.equal(lrFrame.padButtons[0], (PAD_BIT.L | PAD_BIT.R) >>> 0);
  assert.ok(lrFrame.padAxes[0]![AXIS_INDEX.LT]! > 22000);
  assert.ok(lrFrame.padAxes[0]![AXIS_INDEX.RT]! > 28000);

  // 4. All 13 Saturn digital buttons reachable simultaneously on a standard 16-button W3C pad
  const all13Frame = unpackInputFrame(
    satInput.samplePacked([make16BtnPad([0, 1, 2, 3, 4, 5, 6, 7, 9, 12, 13, 14, 15])]),
  );
  assert.equal(
    all13Frame.padButtons[0]! >>> 0,
    0x00c00bff,
    "Standard 16-button W3C pad must assert exact Saturn 13-button mask 0x00C0_0BFF",
  );

  // 5. Fallback analog triggers on axes[4]/axes[5] when buttons[6..7] are absent
  const axesTriggerPad: GamepadLike = {
    axes: [0, 0, 0, 0, 0.8, 0.6],
    buttons: Array.from({ length: 6 }, () => ({ pressed: false, value: 0 })),
  };
  const axesFrame = unpackInputFrame(satInput.samplePacked([axesTriggerPad]));
  assert.ok((axesFrame.padButtons[0]! & PAD_BIT.L) !== 0);
  assert.ok((axesFrame.padButtons[0]! & PAD_BIT.R) !== 0);
  assert.ok(axesFrame.padAxes[0]![AXIS_INDEX.LT]! > 24000);
  assert.ok(axesFrame.padAxes[0]![AXIS_INDEX.RT]! > 18000);
});

test("Phase 16 QA P2-3: Saturn 'rom' cartridge slot passes cleanly through types, worker, WasmHybridCore, MockCore, shell-policy & UI", () => {
  assert.equal(normalizeSaturnCartSlot("rom"), "rom");
  assert.equal(recommendedSaturnRewindStride("rom"), 6);
  assert.equal(resolveSaturnRuntimeConfig({ cartSlot: "rom" }).cartSlot, "rom");
  assert.equal(
    buildSaturnServerConfigPayload(resolveSaturnRuntimeConfig({ cartSlot: "rom" })).saturnCartSlot,
    "rom",
  );

  const satCalls: Array<readonly unknown[]> = [];
  const mem = new WebAssembly.Memory({ initial: 16 });
  const bridge = makeBaseBridge("Sega Saturn", SATURN_DISPLAY_WIDTH, SATURN_DISPLAY_HEIGHT, {
    set_saturn_cart_slot: (c: string) => satCalls.push(["set_saturn_cart_slot", c]),
    set_saturn_config: (...args: unknown[]) => satCalls.push(["set_saturn_config", ...args]),
  });
  const hybrid = new WasmHybridCore("saturn", mem, bridge);
  const res = dispatchSaturnControlMessage(hybrid, {
    type: "set-saturn-cart-slot",
    cartSlot: "rom",
  });
  assert.equal(res.recommendedRewindStride, 6);
  assert.equal(hybrid.getSaturnConfig().cartSlot, "rom");
  assert.ok(satCalls.some((c) => c[0] === "set_saturn_cart_slot" && c[1] === "rom"));
  hybrid.dispose();

  const mockSat = new MockCore("saturn");
  mockSat.setSaturnCartSlot("rom");
  assert.equal(mockSat.getSaturnConfig().cartSlot, "rom");
  assert.equal(mockSat.descriptor.defaultRewindStride, 6);
  mockSat.dispose();

  const displayPanelSrc = readFileSync(
    resolve(process.cwd(), "src/ui/components/wmul-display-panel.ts"),
    "utf8",
  );
  const storagePanelSrc = readFileSync(
    resolve(process.cwd(), "src/ui/components/wmul-storage-panel.ts"),
    "utf8",
  );
  assert.ok(displayPanelSrc.includes('<option value="rom">'));
  assert.ok(storagePanelSrc.includes('value="rom"'));
});
