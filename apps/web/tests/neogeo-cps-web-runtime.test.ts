// SPDX-License-Identifier: MIT
// Comprehensive Phase 17 Wave 1 SNK Neo Geo (`neogeo`, SystemId = 18) & Capcom CPS-1 / CPS-2
// (`cps`, SystemId = 19) Web Runtime unit test suite:
// - SystemId.NeoGeo = 18, SystemId.Cps = 19, SYSTEM_SLUGS, SystemDescriptors (2D supportsGpu3d=false),
//   package.json (dependencies: {}, build:wasm:neogeo, build:wasm:cps) & public/wasm/README.md
// - Locked button bitmasks: Neo Geo (bits 0..12, 2P) & CPS (bits 0..13, 2P 6-btn / 4P beat-'em-up),
//   InputManager keyboard defaults (zero P1/P2 collisions) & W3C Gamepad remapping
// - Display calibration: Neo Geo 320x224 vs 304x224 (cropOverscan), 4:3 DAR, AES 59.5995 Hz /
//   MVS 59.1856 Hz; CPS 384x224 (4:3 DAR) normal vs 224x384 (3:4 DAR) TATE 90° CW / 270° CCW,
//   59.6374 Hz
// - Media auto-detection (.neo, NEO\x01, NEO-GEO, .cps/.cps1/.cps2, CPS1/CPS2), shared .rom/.bin
//   retention, multi-file unencrypted P/C/S/M/V & CPS bundle drop + PKZIP STORE packer (zero keys)
// - Optional BYO 128 KiB Neo Geo BIOS validation & HLE badge, CPS direct-boot badge, OPFS Memory
//   Card / MVS NVRAM / 93C46 EEPROM persistence + BroadcastChannel multi-tab lock guard
// - neogeo-control.ts, cps-control.ts & WasmHybridCore ABI bridge forwarding (WasmulatorNeoGeo,
//   WasmulatorCps) + TATE control rotation matrix
// - Neutral MIT SVG virtual touch overlays (zero circle overlap, zero commercial trademarks)
// - End-to-end MockCore("neogeo") & MockCore("cps") lifecycle (2D frames, TATE, audio, raw 68k
//   RAM cheats, WMLT SaveState, Rewind, WMOV v2) & LocalServerCore config forwarding.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  getCheatFormatHint,
  getCheatPlaceholder,
  parseCheatCode,
} from "../src/abi/cheats.js";
import {
  CPS_BUTTON_BITS,
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  NEOGEO_BUTTON_BITS,
  packInputFrame,
  padButtonBit,
  unpackInputFrame,
} from "../src/abi/input-frame.js";
import { createSystemDescriptor, MockCore } from "../src/abi/mock-core.js";
import { decodeWmov, encodeWmov, RewindBuffer } from "../src/abi/rewind-and-containers.js";
import {
  CPS_DISPLAY_HEIGHT,
  CPS_DISPLAY_MAX_HEIGHT,
  CPS_DISPLAY_MAX_WIDTH,
  CPS_DISPLAY_WIDTH,
  CPS_EEPROM_SIZE_BYTES,
  CPS_FPS,
  CPS_MEDIA_SLOT,
  CPS_TATE_DISPLAY_HEIGHT,
  CPS_TATE_DISPLAY_WIDTH,
  DEFAULT_CPS_RUNTIME_CONFIG,
  DEFAULT_NEOGEO_RUNTIME_CONFIG,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  detectSystemFromMedia,
  NEOGEO_AES_FPS,
  NEOGEO_BIOS_SIZE_BYTES,
  NEOGEO_DISPLAY_CROPPED_WIDTH,
  NEOGEO_DISPLAY_HEIGHT,
  NEOGEO_DISPLAY_WIDTH,
  NEOGEO_MEDIA_SLOT,
  NEOGEO_MEMCARD_SIZE_BYTES,
  NEOGEO_MVS_FPS,
  NEOGEO_MVS_NVRAM_SIZE_BYTES,
  SYSTEM_SLUGS,
  SystemId,
  systemIdFromSlug,
  systemSlugFromId,
  type CpsRuntimeConfig,
  type NeoGeoRuntimeConfig,
} from "../src/abi/types.js";
import { WasmHybridCore, type WasmBridgeMachineInstance } from "../src/abi/wasm-loader.js";
import { InputManager, type GamepadLike } from "../src/input/input-manager.js";
import {
  deriveVirtualPadLayout,
  renderVirtualPadSvgMarkup,
} from "../src/input/virtual-pad-svg.js";
import {
  computeDisplayViewport,
  createCalibrationForSystem,
  describeCpsDisplayMode,
  describeNeoGeoDisplayMode,
  resolveCpsDisplayDimensions,
  resolveNeoGeoNativeFps,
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
} from "../src/server/protocol.js";
import { DebouncedFlushController } from "../src/storage/debounced-flush.js";
import { OpfsLockManager } from "../src/storage/opfs-lock.js";
import {
  createFormattedCpsEeprom,
  createFormattedNeoGeoMemcard,
  createFormattedNeoGeoNvram,
  getNeoGeoFirmwareSlotHint,
  inspectCpsMediaHeader,
  inspectNeoGeoMediaHeader,
  OpfsStore,
  validateNeoGeoFirmwareBytes,
} from "../src/storage/opfs-store.js";
import {
  formatNeoGeoFirmwareStatus,
  getFirmwareSlotSizeHint,
  getNeoGeoFirmwareSlots,
  NEOGEO_HLE_BIOS_BADGE,
} from "../src/ui/firmware-registry.js";
import {
  buildCpsServerConfigPayload,
  buildNeoGeoServerConfigPayload,
  CPS_CONFIG_STORAGE_KEY,
  CPS_DIRECT_BOOT_BADGE,
  cpsEepromFilename,
  createInitialCpsEepromSlotEntry,
  createInitialNeoGeoSaveSlotEntries,
  NEOGEO_CONFIG_STORAGE_KEY,
  neogeoMemcardFilename,
  neogeoNvramFilename,
  resolveBatteryFlushFilename,
  resolveCpsRuntimeConfig,
  resolveNeoGeoRuntimeConfig,
  shouldKeepActiveSystemForSharedOpticalMedia,
  shouldLoadPerGameBatteryFileOnMediaMount,
} from "../src/ui/shell-policy.js";
import {
  dispatchCpsControlMessage,
  getCpsRuntimeConfig,
  normalizeCpsRuntimeConfig,
  recommendedCpsRewindStride,
  rotateCpsDpadBits,
} from "../src/worker/cps-control.js";
import { partitionDroppedMediaFiles } from "../src/worker/dc-control.js";
import {
  classifyNeoGeoBundleFiles,
  classifyNeoGeoRomPartName,
  dispatchNeoGeoControlMessage,
  getNeoGeoRuntimeConfig,
  normalizeNeoGeoRuntimeConfig,
  packUncompressedRomBundleZip,
  recommendedNeoGeoRewindStride,
} from "../src/worker/neogeo-control.js";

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

test("Phase 17 IDs, Descriptors (2D supportsGpu3d=false), package.json & public/wasm/README.md", () => {
  // 1. Locked SystemIds & slug conversions
  assert.equal(SystemId.NeoGeo, 18);
  assert.equal(SystemId.Cps, 19);
  assert.equal(systemSlugFromId(SystemId.NeoGeo), "neogeo");
  assert.equal(systemSlugFromId(SystemId.Cps), "cps");
  assert.equal(systemIdFromSlug("neogeo"), SystemId.NeoGeo);
  assert.equal(systemIdFromSlug("cps"), SystemId.Cps);
  assert.ok(SYSTEM_SLUGS.includes("neogeo"));
  assert.ok(SYSTEM_SLUGS.includes("cps"));

  // 2. Neo Geo SystemDescriptor
  const ng = createSystemDescriptor("neogeo");
  assert.equal(ng.id, SystemId.NeoGeo);
  assert.equal(ng.slug, "neogeo");
  assert.equal(ng.supportsGpu3d, false);
  assert.equal(ng.displays.length, 1);
  assert.equal(ng.displays[0]?.maxWidth, NEOGEO_DISPLAY_WIDTH);
  assert.equal(ng.displays[0]?.maxHeight, NEOGEO_DISPLAY_HEIGHT);
  assert.equal(ng.displays[0]?.aspectNum, 4);
  assert.equal(ng.displays[0]?.aspectDen, 3);
  assert.equal(ng.nativeFpsNum, NEOGEO_AES_FPS.num);
  assert.equal(ng.nativeFpsDen, NEOGEO_AES_FPS.den);
  assert.equal(ng.inputPorts.length, 2);
  assert.equal(ng.mediaSlots[0]?.slotId, NEOGEO_MEDIA_SLOT.CART);
  assert.deepEqual(ng.mediaSlots[0]?.extensions, [".neo", ".zip", ".bin", ".rom"]);
  assert.equal(ng.mediaSlots[1]?.slotId, NEOGEO_MEDIA_SLOT.MEMCARD);
  assert.equal(ng.mediaSlots[1]?.writable, true);
  assert.equal(ng.mediaSlots[2]?.slotId, NEOGEO_MEDIA_SLOT.NVRAM);
  assert.equal(ng.mediaSlots[2]?.writable, true);
  assert.equal(ng.firmwareSlots.length, 1);
  assert.equal(ng.firmwareSlots[0]?.key, "neogeo-bios");
  assert.equal(ng.firmwareSlots[0]?.required, false);
  assert.equal(ng.firmwareSlots[0]?.hleAvailable, true);

  // 3. CPS-1 / CPS-2 SystemDescriptor
  const cps = createSystemDescriptor("cps");
  assert.equal(cps.id, SystemId.Cps);
  assert.equal(cps.slug, "cps");
  assert.equal(cps.supportsGpu3d, false);
  assert.equal(cps.displays.length, 1);
  assert.equal(cps.displays[0]?.maxWidth, CPS_DISPLAY_MAX_WIDTH);
  assert.equal(cps.displays[0]?.maxHeight, CPS_DISPLAY_MAX_HEIGHT);
  assert.equal(cps.nativeFpsNum, CPS_FPS.num);
  assert.equal(cps.nativeFpsDen, CPS_FPS.den);
  assert.equal(cps.inputPorts.length, 4);
  assert.equal(cps.mediaSlots[0]?.slotId, CPS_MEDIA_SLOT.ROMSET);
  assert.deepEqual(cps.mediaSlots[0]?.extensions, [
    ".cps",
    ".cps1",
    ".cps2",
    ".zip",
    ".bin",
    ".rom",
  ]);
  assert.equal(cps.mediaSlots[1]?.slotId, CPS_MEDIA_SLOT.EEPROM);
  assert.equal(cps.mediaSlots[1]?.writable, true);
  assert.equal(cps.firmwareSlots.length, 0);

  // 4. package.json: zero runtime dependencies + exact build:wasm scripts
  const pkgJson = JSON.parse(
    readFileSync(resolve(process.cwd(), "package.json"), "utf8"),
  ) as {
    dependencies?: Record<string, string>;
    scripts?: Record<string, string>;
  };
  assert.deepEqual(pkgJson.dependencies ?? {}, {});
  assert.ok(pkgJson.scripts?.["build:wasm:neogeo"]?.includes("wasmulator-neogeo"));
  assert.ok(pkgJson.scripts?.["build:wasm:neogeo"]?.includes("wasmulator-neogeo.wasm"));
  assert.ok(pkgJson.scripts?.["build:wasm:cps"]?.includes("wasmulator-cps"));
  assert.ok(pkgJson.scripts?.["build:wasm:cps"]?.includes("wasmulator-cps.wasm"));

  // 5. public/wasm/README.md documents both artifacts
  const wasmReadme = readFileSync(resolve(process.cwd(), "public/wasm/README.md"), "utf8");
  assert.ok(wasmReadme.includes("wasmulator-neogeo.wasm"));
  assert.ok(wasmReadme.includes("wasmulator-cps.wasm"));
});

test("Locked Neo Geo (0..12) & CPS (0..13) button bitmasks, 2P/4P keyboard defaults & W3C Gamepad remapping", () => {
  // 1. Exact locked Neo Geo bits (0..12)
  const expectedNgBits: ReadonlyArray<readonly [string, number]> = [
    ["UP", 1 << 0],
    ["DOWN", 1 << 1],
    ["LEFT", 1 << 2],
    ["RIGHT", 1 << 3],
    ["A", 1 << 4],
    ["B", 1 << 5],
    ["C", 1 << 6],
    ["D", 1 << 7],
    ["START", 1 << 8],
    ["SELECT", 1 << 9],
    ["COIN", 1 << 10],
    ["SERVICE", 1 << 11],
    ["TEST", 1 << 12],
  ];
  for (const [name, bit] of expectedNgBits) {
    assert.equal(padButtonBit(name, "neogeo"), bit, `Neo Geo bit mismatch for ${name}`);
  }
  assert.equal(NEOGEO_BUTTON_BITS.START, 1 << 8);
  assert.equal(NEOGEO_BUTTON_BITS.SELECT, 1 << 9);
  assert.equal(NEOGEO_BUTTON_BITS.COIN, 1 << 10);
  assert.equal(NEOGEO_BUTTON_BITS.SERVICE, 1 << 11);
  assert.equal(NEOGEO_BUTTON_BITS.TEST, 1 << 12);
  // Non-NeoGeo names MUST return 0 so generic bits cannot collide with Coin/Service/Test
  assert.equal(padButtonBit("LP", "neogeo"), 0);
  assert.equal(padButtonBit("Z", "neogeo"), 0);

  // 2. Exact locked CPS bits (0..13)
  const expectedCpsBits: ReadonlyArray<readonly [string, number]> = [
    ["UP", 1 << 0],
    ["DOWN", 1 << 1],
    ["LEFT", 1 << 2],
    ["RIGHT", 1 << 3],
    ["LP", 1 << 4],
    ["MP", 1 << 5],
    ["HP", 1 << 6],
    ["LK", 1 << 7],
    ["MK", 1 << 8],
    ["HK", 1 << 9],
    ["START", 1 << 10],
    ["COIN", 1 << 11],
    ["SERVICE", 1 << 12],
    ["TEST", 1 << 13],
  ];
  for (const [name, bit] of expectedCpsBits) {
    assert.equal(padButtonBit(name, "cps"), bit, `CPS bit mismatch for ${name}`);
  }
  assert.equal(CPS_BUTTON_BITS.LP, 1 << 4);
  assert.equal(CPS_BUTTON_BITS.HK, 1 << 9);
  assert.equal(CPS_BUTTON_BITS.START, 1 << 10);
  assert.equal(CPS_BUTTON_BITS.COIN, 1 << 11);
  assert.equal(CPS_BUTTON_BITS.SERVICE, 1 << 12);
  assert.equal(CPS_BUTTON_BITS.TEST, 1 << 13);
  // Non-CPS names MUST return 0 so generic A/B/Select never collide with LP..TEST
  assert.equal(padButtonBit("A", "cps"), 0);
  assert.equal(padButtonBit("SELECT", "cps"), 0);

  // 3. InputManager keyboard defaults: zero P1/P2 key collisions & exact bit packing
  const ngMgr = new InputManager(createSystemDescriptor("neogeo"));
  const ngSnap = ngMgr.getBindings();
  const ngP1Keys = Object.values(ngSnap.ports[0]?.buttons ?? {});
  const ngP2Keys = Object.values(ngSnap.ports[1]?.buttons ?? {});
  assert.equal(ngP1Keys.length, 13);
  assert.equal(new Set(ngP1Keys).size, ngP1Keys.length, "Neo Geo P1 keys must be unique");
  assert.equal(new Set(ngP2Keys).size, ngP2Keys.length, "Neo Geo P2 keys must be unique");
  for (const k of ngP2Keys) {
    assert.equal(ngP1Keys.includes(k), false, `Neo Geo P1/P2 collision on ${k}`);
  }
  // Virtual touch press encodes locked Neo Geo bits
  ngMgr.setVirtualButton("D", true);
  ngMgr.setVirtualButton("START", true);
  ngMgr.setVirtualButton("COIN", true);
  ngMgr.setVirtualButton("TEST", true);
  const ngFrame = unpackInputFrame(ngMgr.samplePacked());
  assert.equal(
    ngFrame.padButtons[0],
    NEOGEO_BUTTON_BITS.D |
      NEOGEO_BUTTON_BITS.START |
      NEOGEO_BUTTON_BITS.COIN |
      NEOGEO_BUTTON_BITS.TEST,
  );

  // 4. InputManager W3C Gamepad remapping for Neo Geo
  const makePad = (pressedIndices: readonly number[]): GamepadLike => ({
    axes: [0, 0, 0, 0],
    buttons: Array.from({ length: 16 }, (_, idx) => ({
      pressed: pressedIndices.includes(idx),
      value: pressedIndices.includes(idx) ? 1 : 0,
    })),
  });
  const ngPadMgr = new InputManager(createSystemDescriptor("neogeo"));
  const ngPadBits = unpackInputFrame(
    ngPadMgr.samplePacked([makePad([0, 1, 2, 3, 4, 8, 9, 10, 11, 12])]),
  ).padButtons[0]!;
  assert.equal(
    ngPadBits,
    NEOGEO_BUTTON_BITS.A |
      NEOGEO_BUTTON_BITS.B |
      NEOGEO_BUTTON_BITS.C |
      NEOGEO_BUTTON_BITS.D |
      NEOGEO_BUTTON_BITS.COIN |
      NEOGEO_BUTTON_BITS.SELECT |
      NEOGEO_BUTTON_BITS.START |
      NEOGEO_BUTTON_BITS.SERVICE |
      NEOGEO_BUTTON_BITS.TEST |
      NEOGEO_BUTTON_BITS.UP,
  );

  // 5. CPS keyboard defaults: zero P1/P2 key collisions & 4 ports present
  const cpsMgr = new InputManager(createSystemDescriptor("cps"));
  const cpsSnap = cpsMgr.getBindings();
  const cpsP1Keys = Object.values(cpsSnap.ports[0]?.buttons ?? {});
  const cpsP2Keys = Object.values(cpsSnap.ports[1]?.buttons ?? {});
  assert.equal(cpsSnap.ports.length, 4);
  assert.equal(cpsP1Keys.length, 14);
  assert.equal(new Set(cpsP1Keys).size, cpsP1Keys.length, "CPS P1 keys must be unique");
  assert.equal(new Set(cpsP2Keys).size, cpsP2Keys.length, "CPS P2 keys must be unique");
  for (const k of cpsP2Keys) {
    assert.equal(cpsP1Keys.includes(k), false, `CPS P1/P2 collision on ${k}`);
  }
  cpsMgr.setVirtualButton("HP", true);
  cpsMgr.setVirtualButton("HK", true);
  cpsMgr.setVirtualButton("START", true);
  cpsMgr.setVirtualButton("COIN", true);
  const cpsFrame = unpackInputFrame(cpsMgr.samplePacked());
  assert.equal(
    cpsFrame.padButtons[0],
    CPS_BUTTON_BITS.HP | CPS_BUTTON_BITS.HK | CPS_BUTTON_BITS.START | CPS_BUTTON_BITS.COIN,
  );

  // 6. CPS W3C Gamepad 6-button remapping (X/Y/RB = LP/MP/HP, A/B/RT = LK/MK/HK, L3/R3 = Service/Test)
  const cpsPadMgr = new InputManager(createSystemDescriptor("cps"));
  const cpsPadBits = unpackInputFrame(
    cpsPadMgr.samplePacked([makePad([0, 1, 2, 3, 5, 7, 8, 9, 10, 11, 15])]),
  ).padButtons[0]!;
  assert.equal(
    cpsPadBits,
    CPS_BUTTON_BITS.LK |
      CPS_BUTTON_BITS.MK |
      CPS_BUTTON_BITS.LP |
      CPS_BUTTON_BITS.MP |
      CPS_BUTTON_BITS.HP |
      CPS_BUTTON_BITS.HK |
      CPS_BUTTON_BITS.COIN |
      CPS_BUTTON_BITS.START |
      CPS_BUTTON_BITS.SERVICE |
      CPS_BUTTON_BITS.TEST |
      CPS_BUTTON_BITS.RIGHT,
  );
});

test("Neo Geo (320x224/304x224 4:3, AES/MVS Hz) & CPS TATE (384x224 4:3 vs 224x384 3:4 DAR) calibration", () => {
  // Neo Geo calibration & FPS
  const ngCal = createCalibrationForSystem("neogeo");
  assert.equal(ngCal.parMode, "4:3");
  assert.equal(ngCal.overscanCrop, false);

  const aesFps = resolveNeoGeoNativeFps("aes");
  const mvsFps = resolveNeoGeoNativeFps("mvs");
  assert.equal(aesFps.num, 595995);
  assert.equal(aesFps.den, 10000);
  assert.equal(mvsFps.num, 591856);
  assert.equal(mvsFps.den, 10000);

  const ngFull = describeNeoGeoDisplayMode({ cropOverscan: false, machineMode: "aes" });
  assert.equal(ngFull.width, 320);
  assert.equal(ngFull.height, 224);
  assert.equal(ngFull.aspectLabel, "4:3");
  const ngCropped = describeNeoGeoDisplayMode({ cropOverscan: true, machineMode: "mvs" });
  assert.equal(ngCropped.width, 304);
  assert.equal(ngCropped.height, 224);
  assert.equal(ngCropped.aspectLabel, "4:3");

  const ngVp = computeDisplayViewport(1920, 1080, 320, 224, ngCal);
  assert.equal(ngVp.width, 1440);
  assert.equal(ngVp.height, 1080);

  // CPS calibration: normal 0° (384x224 4:3) vs TATE CW 90° / CCW 270° (224x384 3:4)
  const cpsCal = createCalibrationForSystem("cps");
  assert.equal(cpsCal.parMode, "4:3");
  assert.equal(cpsCal.tateRotation, "normal");

  assert.deepEqual(resolveCpsDisplayDimensions("normal"), {
    width: 384,
    height: 224,
    aspectLabel: "4:3",
    isTate: false,
  });
  assert.deepEqual(resolveCpsDisplayDimensions("tate-cw"), {
    width: 224,
    height: 384,
    aspectLabel: "3:4",
    isTate: true,
  });
  assert.deepEqual(resolveCpsDisplayDimensions("tate-ccw"), {
    width: 224,
    height: 384,
    aspectLabel: "3:4",
    isTate: true,
  });

  const cpsNormDesc = describeCpsDisplayMode({ rotation: "normal" });
  assert.equal(cpsNormDesc.aspectLabel, "4:3");
  assert.equal(cpsNormDesc.isTate, false);
  const cpsTateDesc = describeCpsDisplayMode({ rotation: "tate-cw" });
  assert.equal(cpsTateDesc.width, 224);
  assert.equal(cpsTateDesc.height, 384);
  assert.equal(cpsTateDesc.aspectLabel, "3:4");
  assert.equal(cpsTateDesc.isTate, true);

  // Normal 0° viewport on 1920x1080 -> 1440x1080 (4:3)
  const cpsNormVp = computeDisplayViewport(1920, 1080, 384, 224, cpsCal);
  assert.equal(cpsNormVp.width, 1440);
  assert.equal(cpsNormVp.height, 1080);

  // TATE 90° CW with parMode="3:4" -> portrait 810x1080 (3:4 DAR!)
  const tateVpExplicit = computeDisplayViewport(1920, 1080, 224, 384, {
    ...cpsCal,
    parMode: "3:4",
    tateRotation: "tate-cw",
  });
  assert.equal(tateVpExplicit.width, 810);
  assert.equal(tateVpExplicit.height, 1080);
  assert.ok(tateVpExplicit.width < tateVpExplicit.height);

  // TATE 270° CCW auto-inverts "4:3" -> "3:4" even if calibration stayed on "4:3"
  const tateVpAuto = computeDisplayViewport(1920, 1080, 224, 384, {
    ...cpsCal,
    parMode: "4:3",
    tateRotation: "tate-ccw",
  });
  assert.equal(tateVpAuto.width, 810);
  assert.equal(tateVpAuto.height, 1080);

  // TATE with integerScale=true maintains portrait 3:4 geometry
  const tateVpInt = computeDisplayViewport(1920, 1080, 224, 384, {
    ...cpsCal,
    parMode: "3:4",
    tateRotation: "tate-cw",
    integerScale: true,
  });
  assert.equal(tateVpInt.height, 768); // 2 * 384
  assert.equal(tateVpInt.width, 576); // 768 * 3/4
  assert.ok(tateVpInt.width < tateVpInt.height);
});

test("Media auto-detection, header sniffing, unencrypted P/C/S/M/V bundle classification & PKZIP STORE packer", () => {
  // 1. Filename detection
  assert.equal(detectSystemFromFilename("homebrew.neo"), "neogeo");
  assert.equal(detectSystemFromFilename("homebrew.cps"), "cps");
  assert.equal(detectSystemFromFilename("demo.cps1"), "cps");
  assert.equal(detectSystemFromFilename("demo.cps2"), "cps");

  // 2. Binary header detection (NEO\x01, NEO-GEO at 0x100, CPS1, CPS2)
  const neoHdr = new Uint8Array(4096);
  neoHdr[0] = 0x4e;
  neoHdr[1] = 0x45;
  neoHdr[2] = 0x4f;
  neoHdr[3] = 0x01;
  assert.equal(detectSystemFromMedia("rom.bin", neoHdr), "neogeo");
  assert.equal(inspectNeoGeoMediaHeader("rom.neo", neoHdr).format, "neo");
  assert.equal(inspectNeoGeoMediaHeader("rom.neo", neoHdr).hasNeoContainerMagic, true);

  const neo68k = new Uint8Array(512);
  neo68k.set(new TextEncoder().encode("NEO-GEO"), 0x100);
  assert.equal(detectSystemFromMedia("p1.bin", neo68k), "neogeo");
  assert.equal(inspectNeoGeoMediaHeader("p1.bin", neo68k).hasNeoGeoPromMagic, true);

  const cps1Hdr = new Uint8Array(256);
  cps1Hdr.set(new TextEncoder().encode("CPS1"), 0);
  assert.equal(detectSystemFromMedia("board.bin", cps1Hdr), "cps");
  assert.equal(inspectCpsMediaHeader("board.bin", cps1Hdr).suggestedBoard, "cps1");

  const cps2Hdr = new Uint8Array(256);
  cps2Hdr.set(new TextEncoder().encode("CPS2"), 0);
  assert.equal(detectSystemFromMedia("board2.bin", cps2Hdr), "cps");
  assert.equal(inspectCpsMediaHeader("board2.bin", cps2Hdr).suggestedBoard, "cps2");

  // 3. Shared .rom/.bin stay on active neogeo/cps instead of auto-switching to MSX
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("neogeo", "msx", "p1.rom"), true);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("cps", "msx", "prog.rom"), true);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("neogeo", "psx", "rom.bin"), true);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("cps", "psx", "rom.bin"), true);

  // 4. Media slot detection
  assert.equal(detectMediaSlotForFilename("neogeo", "homebrew.neo"), NEOGEO_MEDIA_SLOT.CART);
  assert.equal(detectMediaSlotForFilename("neogeo", "card.mem"), NEOGEO_MEDIA_SLOT.MEMCARD);
  assert.equal(detectMediaSlotForFilename("neogeo", "cabinet.nvram"), NEOGEO_MEDIA_SLOT.NVRAM);
  assert.equal(detectMediaSlotForFilename("cps", "arcade.cps2"), CPS_MEDIA_SLOT.ROMSET);
  assert.equal(detectMediaSlotForFilename("cps", "scores.eep"), CPS_MEDIA_SLOT.EEPROM);

  // 5. Unencrypted Neo Geo P/C/S/M/V classification & multi-file partition
  assert.equal(classifyNeoGeoRomPartName("200-p1.p1"), "p");
  assert.equal(classifyNeoGeoRomPartName("200-c1.c1"), "c");
  assert.equal(classifyNeoGeoRomPartName("200-s1.s1"), "s");
  assert.equal(classifyNeoGeoRomPartName("200-m1.m1"), "m");
  assert.equal(classifyNeoGeoRomPartName("200-v1.v1"), "v");
  assert.equal(classifyNeoGeoRomPartName("readme.txt"), "other");

  const bundleSummary = classifyNeoGeoBundleFiles([
    { name: "demo-p1.p1" },
    { name: "demo-c1.c1" },
    { name: "demo-c2.c2" },
    { name: "demo-s1.s1" },
    { name: "demo-m1.m1" },
    { name: "demo-v1.v1" },
  ]);
  assert.equal(bundleSummary.pFiles.length, 1);
  assert.equal(bundleSummary.cFiles.length, 2);
  assert.equal(bundleSummary.sFiles.length, 1);
  assert.equal(bundleSummary.mFiles.length, 1);
  assert.equal(bundleSummary.vFiles.length, 1);
  assert.equal(bundleSummary.looksLikeNeoGeoBundle, true);

  const ngFiles = [
    { name: "demo-p1.p1" },
    { name: "demo-c1.c1" },
    { name: "demo-s1.s1" },
  ];
  // Even when another system is active, multi-file P/C/S/M/V drop partitions as neogeo-rom-bundle
  const ngDrop = partitionDroppedMediaFiles(ngFiles, "nes");
  assert.equal(ngDrop?.kind, "neogeo-rom-bundle");
  if (ngDrop?.kind === "neogeo-rom-bundle") {
    assert.equal(ngDrop.files.length, 3);
  }

  // Multi-file CPS ROM drop when activeSystem === "cps" partitions as cps-rom-bundle
  const cpsDrop = partitionDroppedMediaFiles(
    [{ name: "prog01.bin" }, { name: "gfx01.bin" }, { name: "snd01.rom" }],
    "cps",
  );
  assert.equal(cpsDrop?.kind, "cps-rom-bundle");

  // 6. Standard uncompressed PKZIP STORE (method 0) verification
  const payloadA = new TextEncoder().encode("NEOGEO-P1-TEST");
  const payloadB = new Uint8Array([0xde, 0xad, 0xbe, 0xef, 0x12, 0x34]);
  const zip = packUncompressedRomBundleZip([
    { name: "demo-p1.p1", bytes: payloadA },
    { name: "demo-s1.s1", bytes: payloadB },
  ]);
  const dv = new DataView(zip.buffer, zip.byteOffset, zip.byteLength);
  // Local file header 0 signature PK\x03\x04 + method === 0 (STORE)
  assert.equal(dv.getUint32(0, true), 0x04034b50);
  assert.equal(dv.getUint16(8, true), 0); // STORE
  assert.equal(dv.getUint32(18, true), payloadA.byteLength);
  assert.equal(dv.getUint32(22, true), payloadA.byteLength);
  // EOCD signature PK\x05\x06 at end - 22
  const eocdOff = zip.byteLength - 22;
  assert.equal(dv.getUint32(eocdOff, true), 0x06054b50);
  assert.equal(dv.getUint16(eocdOff + 8, true), 2); // 2 entries
  assert.equal(dv.getUint16(eocdOff + 10, true), 2);
  const cdOff = dv.getUint32(eocdOff + 16, true);
  assert.equal(dv.getUint32(cdOff, true), 0x02014b50); // Central Directory header
});

test("Neo Geo optional BYO 128 KiB BIOS validation, HLE/Direct-Boot badges & OPFS Save + Lock persistence", async () => {
  // 1. Neo Geo BIOS validation (exact 128 KiB)
  assert.ok((getNeoGeoFirmwareSlotHint("neogeo-bios") ?? "").includes("128 KiB"));
  assert.ok((getFirmwareSlotSizeHint("neogeo", "neogeo-bios") ?? "").includes("128 KiB"));
  assert.equal(
    validateNeoGeoFirmwareBytes("neogeo-bios", new Uint8Array(NEOGEO_BIOS_SIZE_BYTES)).ok,
    true,
  );
  assert.equal(
    validateNeoGeoFirmwareBytes("neogeo-bios", new Uint8Array(65536)).ok,
    false,
  );

  // 2. Clean-Room HLE default status & BYO BIOS active status
  const ngFwSlots = getNeoGeoFirmwareSlots();
  assert.equal(ngFwSlots.length, 1);
  assert.equal(ngFwSlots[0]?.key, "neogeo-bios");
  assert.equal(ngFwSlots[0]?.required, false);
  assert.equal(ngFwSlots[0]?.hleAvailable, true);

  const hleStatus = formatNeoGeoFirmwareStatus(new Set());
  assert.equal(hleStatus.badgeText, NEOGEO_HLE_BIOS_BADGE);
  assert.equal(hleStatus.mode, "hle");

  const byoStatus = formatNeoGeoFirmwareStatus(new Set(["neogeo-bios"]));
  assert.equal(byoStatus.mode, "byo");
  assert.ok(byoStatus.badgeText.includes("BYO"));

  assert.ok(CPS_DIRECT_BOOT_BADGE.includes("Direct Arcade ROM Execution"));

  // 3. Formatted save images & OPFS key helpers
  const memcard = createFormattedNeoGeoMemcard();
  assert.equal(memcard.byteLength, NEOGEO_MEMCARD_SIZE_BYTES);
  const nvram = createFormattedNeoGeoNvram();
  assert.equal(nvram.byteLength, NEOGEO_MVS_NVRAM_SIZE_BYTES);
  const eeprom = createFormattedCpsEeprom();
  assert.equal(eeprom.byteLength, CPS_EEPROM_SIZE_BYTES);
  assert.equal(eeprom[0], 0xff);
  assert.equal(eeprom[127], 0xff);

  assert.equal(resolveBatteryFlushFilename("neogeo", "neogeo-demo.neo"), neogeoMemcardFilename());
  assert.equal(resolveBatteryFlushFilename("cps", "cps-demo.cps"), cpsEepromFilename("cps-demo.cps"));
  assert.equal(shouldLoadPerGameBatteryFileOnMediaMount("neogeo"), false);
  assert.equal(shouldLoadPerGameBatteryFileOnMediaMount("cps"), true);

  const ngEntries = createInitialNeoGeoSaveSlotEntries(new Map([[NEOGEO_MEDIA_SLOT.MEMCARD, 2048]]));
  assert.equal(ngEntries.length, 2);
  assert.equal(ngEntries[0]?.opfsKey, neogeoMemcardFilename());
  assert.equal(ngEntries[1]?.opfsKey, neogeoNvramFilename());
  const cpsEntry = createInitialCpsEepromSlotEntry("cps-demo.cps", 128);
  assert.equal(cpsEntry.slotId, CPS_MEDIA_SLOT.EEPROM);
  assert.equal(cpsEntry.opfsKey, "cps-demo.cps.eep");

  // 4. OPFS store + DebouncedFlushController + BroadcastChannel Lock Guard
  const opfs = new OpfsStore();
  await opfs.init();
  memcard[16] = 0x5a;
  nvram[32] = 0xa5;
  eeprom[0] = 0x42;
  let flushCount = 0;
  const flusher = new DebouncedFlushController(async () => {
    flushCount++;
    await opfs.writeBytes("saves", neogeoMemcardFilename(), memcard);
    await opfs.writeBytes("saves", neogeoNvramFilename(), nvram);
    await opfs.writeBytes("saves", cpsEepromFilename("cps-demo.cps"), eeprom);
  }, 15);
  flusher.markDirty();
  await flusher.flushNow("manual-save");
  assert.equal(flushCount, 1);
  assert.equal((await opfs.readBytes("saves", neogeoMemcardFilename()))?.[16], 0x5a);
  assert.equal((await opfs.readBytes("saves", neogeoNvramFilename()))?.[32], 0xa5);
  assert.equal((await opfs.readBytes("saves", cpsEepromFilename("cps-demo.cps")))?.[0], 0x42);

  // Verify OpfsLockManager handles lock acquisition cleanly
  const locks = new OpfsLockManager();
  const lockState = await locks.acquire("neogeo-demo.neo");
  assert.equal(lockState.status, "owned");
  locks.release("neogeo-demo.neo");
  locks.dispose();
  flusher.dispose();
});

test("neogeo-control.ts, cps-control.ts, rotateCpsDpadBits & WasmHybridCore ABI forwarding", () => {
  // 1. Default configs & normalizers
  assert.deepEqual(normalizeNeoGeoRuntimeConfig(null), DEFAULT_NEOGEO_RUNTIME_CONFIG);
  assert.deepEqual(resolveNeoGeoRuntimeConfig(null), DEFAULT_NEOGEO_RUNTIME_CONFIG);
  assert.deepEqual(normalizeCpsRuntimeConfig(null), DEFAULT_CPS_RUNTIME_CONFIG);
  assert.deepEqual(resolveCpsRuntimeConfig(null), DEFAULT_CPS_RUNTIME_CONFIG);
  assert.equal(recommendedNeoGeoRewindStride(), 1);
  assert.equal(recommendedCpsRewindStride(), 1);
  assert.equal(NEOGEO_CONFIG_STORAGE_KEY, "wasmulator.neogeo.config.v1");
  assert.equal(CPS_CONFIG_STORAGE_KEY, "wasmulator.cps.config.v1");

  // 2. rotateCpsDpadBits: exact 90° CW, 270° CCW, disabled toggle & action bit preservation
  const actionMask =
    CPS_BUTTON_BITS.LP | CPS_BUTTON_BITS.HK | CPS_BUTTON_BITS.START | CPS_BUTTON_BITS.COIN;
  assert.equal(
    rotateCpsDpadBits(CPS_BUTTON_BITS.UP | actionMask, "normal", true),
    CPS_BUTTON_BITS.UP | actionMask,
  );
  assert.equal(
    rotateCpsDpadBits(CPS_BUTTON_BITS.UP | actionMask, "tate-cw", false),
    CPS_BUTTON_BITS.UP | actionMask,
  );
  // 90° CW display rotation (`tate-cw`): original LEFT edge moves to TOP, so physical
  // Up -> Left, Right -> Up, Down -> Right, Left -> Down (inverse display rotation).
  assert.equal(
    rotateCpsDpadBits(CPS_BUTTON_BITS.UP | actionMask, "tate-cw", true),
    CPS_BUTTON_BITS.LEFT | actionMask,
  );
  assert.equal(
    rotateCpsDpadBits(CPS_BUTTON_BITS.RIGHT | actionMask, "tate-cw", true),
    CPS_BUTTON_BITS.UP | actionMask,
  );
  assert.equal(
    rotateCpsDpadBits(CPS_BUTTON_BITS.DOWN | actionMask, "tate-cw", true),
    CPS_BUTTON_BITS.RIGHT | actionMask,
  );
  assert.equal(
    rotateCpsDpadBits(CPS_BUTTON_BITS.LEFT | actionMask, "tate-cw", true),
    CPS_BUTTON_BITS.DOWN | actionMask,
  );
  // 270° / 90° CCW display rotation (`tate-ccw`): original RIGHT edge moves to TOP, so
  // physical Up -> Right, Right -> Down, Down -> Left, Left -> Up.
  assert.equal(
    rotateCpsDpadBits(CPS_BUTTON_BITS.UP | actionMask, "tate-ccw", true),
    CPS_BUTTON_BITS.RIGHT | actionMask,
  );
  assert.equal(
    rotateCpsDpadBits(CPS_BUTTON_BITS.RIGHT | actionMask, "tate-ccw", true),
    CPS_BUTTON_BITS.DOWN | actionMask,
  );
  assert.equal(
    rotateCpsDpadBits(CPS_BUTTON_BITS.DOWN | actionMask, "tate-ccw", true),
    CPS_BUTTON_BITS.LEFT | actionMask,
  );
  assert.equal(
    rotateCpsDpadBits(CPS_BUTTON_BITS.LEFT | actionMask, "tate-ccw", true),
    CPS_BUTTON_BITS.UP | actionMask,
  );

  // 3. WasmHybridCore("neogeo") + neogeo-control.ts forwarding
  const ngCalls: Array<readonly unknown[]> = [];
  const mem = new WebAssembly.Memory({ initial: 16 });
  const ngBridge = makeBaseBridge("SNK Neo Geo", NEOGEO_DISPLAY_WIDTH, NEOGEO_DISPLAY_HEIGHT, {
    set_neogeo_machine_mode: (mode: string) => ngCalls.push(["machine_mode", mode]),
    set_neogeo_region: (region: string) => ngCalls.push(["region", region]),
    set_neogeo_video_options: (crop: boolean, limit: boolean) => ngCalls.push(["video", crop, limit]),
    set_neogeo_bios_mode: (mode: string) => ngCalls.push(["bios_mode", mode]),
    set_neogeo_dip_switches: (dip: number) => ngCalls.push(["dip", dip]),
    mount_firmware: (slotKey: string, bytes: Uint8Array) =>
      ngCalls.push(["firmware", slotKey, bytes.byteLength]),
  });
  const ngCore = new WasmHybridCore("neogeo", mem, ngBridge);
  const ngCustom: NeoGeoRuntimeConfig = {
    machineMode: "mvs",
    region: "jp",
    cropOverscan: true,
    spriteLimit: false,
    biosMode: "bios",
    dipSwitches: 0x55,
  };
  const ngRes = dispatchNeoGeoControlMessage(ngCore, {
    type: "set-neogeo-config",
    config: ngCustom,
  });
  assert.equal(ngRes.response?.type, "neogeo-config-updated");
  assert.deepEqual(getNeoGeoRuntimeConfig(ngCore), ngCustom);
  assert.equal(ngCore.descriptor.nativeFpsNum, NEOGEO_MVS_FPS.num);
  assert.ok(ngCalls.some((c) => c[0] === "machine_mode" && c[1] === "mvs"));
  assert.ok(ngCalls.some((c) => c[0] === "region" && c[1] === "jp"));
  assert.ok(ngCalls.some((c) => c[0] === "video" && c[1] === true && c[2] === false));
  assert.ok(ngCalls.some((c) => c[0] === "bios_mode" && c[1] === "bios"));
  assert.ok(ngCalls.some((c) => c[0] === "dip" && c[1] === 0x55));

  // BYO 128 KiB BIOS mounts cleanly; wrong size throws
  ngCore.mountFirmware("neogeo-bios", new Uint8Array(NEOGEO_BIOS_SIZE_BYTES));
  assert.throws(() => ngCore.mountFirmware("neogeo-bios", new Uint8Array(1024)), /128 KiB/);
  assert.ok(ngCalls.some((c) => c[0] === "firmware" && c[1] === "neogeo-bios" && c[2] === 131072));
  ngCore.dispose();

  // 4. WasmHybridCore("cps") + cps-control.ts forwarding
  const cpsCalls: Array<readonly unknown[]> = [];
  const cpsBridge = makeBaseBridge("Capcom CPS-1 / CPS-2", CPS_DISPLAY_WIDTH, CPS_DISPLAY_HEIGHT, {
    set_cps_board: (board: string) => cpsCalls.push(["board", board]),
    set_cps_rotation: (rotation: string, rotCtrl: boolean) =>
      cpsCalls.push(["rotation", rotation, rotCtrl]),
    set_cps_players: (players: number) => cpsCalls.push(["players", players]),
    set_cps_region: (region: string) => cpsCalls.push(["region", region]),
    set_cps_qsound_echo: (enabled: boolean) => cpsCalls.push(["qsound_echo", enabled]),
    set_cps_dips: (a: number, b: number, c: number) => cpsCalls.push(["dips", a, b, c]),
  });
  const cpsCore = new WasmHybridCore("cps", mem, cpsBridge);
  const cpsCustom: CpsRuntimeConfig = {
    board: "cps2",
    rotation: "tate-cw",
    tateRotateControls: true,
    players: 4,
    region: "eu",
    qsoundEcho: false,
    dipA: 0x11,
    dipB: 0x22,
    dipC: 0x33,
  };
  const cpsRes = dispatchCpsControlMessage(cpsCore, {
    type: "set-cps-config",
    config: cpsCustom,
  });
  assert.equal(cpsRes.response?.type, "cps-config-updated");
  assert.deepEqual(getCpsRuntimeConfig(cpsCore), cpsCustom);
  assert.ok(cpsCalls.some((c) => c[0] === "board" && c[1] === "cps2"));
  assert.ok(cpsCalls.some((c) => c[0] === "rotation" && c[1] === "tate-cw" && c[2] === true));
  assert.ok(cpsCalls.some((c) => c[0] === "players" && c[1] === 4));
  assert.ok(cpsCalls.some((c) => c[0] === "region" && c[1] === "eu"));
  assert.ok(cpsCalls.some((c) => c[0] === "qsound_echo" && c[1] === false));
  assert.ok(cpsCalls.some((c) => c[0] === "dips" && c[1] === 0x11 && c[2] === 0x22 && c[3] === 0x33));
  cpsCore.dispose();
});

test("Neutral MIT SVG virtual touch overlays for Neo Geo (4-btn A/B/C/D) & CPS (6-btn LP..HK) have zero overlaps", () => {
  const assertNoFaceOverlap = (
    buttons: ReadonlyArray<{
      readonly id: string;
      readonly label: string;
      readonly cx: number;
      readonly cy: number;
      readonly r: number;
    }>,
  ) => {
    for (let i = 0; i < buttons.length; i++) {
      for (let j = i + 1; j < buttons.length; j++) {
        const a = buttons[i]!;
        const b = buttons[j]!;
        const dist = Math.hypot(a.cx - b.cx, a.cy - b.cy);
        assert.ok(
          dist >= a.r + b.r,
          `Virtual pad buttons '${a.label}' and '${b.label}' overlap (dist=${dist.toFixed(1)}, rSum=${a.r + b.r})`,
        );
      }
    }
  };

  // Neo Geo AES & MVS virtual pad
  const ngDesc = createSystemDescriptor("neogeo");
  const ngAesLayout = deriveVirtualPadLayout(ngDesc, { neogeoMachineMode: "aes" });
  assert.deepEqual(
    ngAesLayout.actionButtons.map((b) => b.id),
    ["A", "B", "C", "D"],
  );
  assert.deepEqual(ngAesLayout.centerButtons, ["SELECT", "COIN", "START"]);
  assertNoFaceOverlap(ngAesLayout.actionButtons);

  const ngMvsLayout = deriveVirtualPadLayout(ngDesc, { neogeoMachineMode: "mvs" });
  assert.deepEqual(ngMvsLayout.centerButtons, ["SELECT", "COIN", "START", "SERVICE", "TEST"]);
  const ngSvg = renderVirtualPadSvgMarkup(ngDesc, { neogeoMachineMode: "mvs" });
  assert.ok(ngSvg.includes("<svg"));
  assert.ok(ngSvg.includes('data-btn="A"'));
  assert.ok(ngSvg.includes('data-btn="D"'));
  assert.ok(ngSvg.includes('data-btn="COIN"'));
  assert.ok(ngSvg.includes('data-btn="START"'));
  assert.equal(/snk|capcom|neo\s*geo/i.test(ngSvg), false);

  // CPS 6-button virtual pad (LP/MP/HP + LK/MK/HK + COIN/START)
  const cpsDesc = createSystemDescriptor("cps");
  const cpsLayout = deriveVirtualPadLayout(cpsDesc);
  assert.deepEqual(
    cpsLayout.actionButtons.map((b) => b.id),
    ["LP", "MP", "HP", "LK", "MK", "HK"],
  );
  assert.deepEqual(cpsLayout.centerButtons, ["COIN", "START"]);
  assertNoFaceOverlap(cpsLayout.actionButtons);
  const cpsSvg = renderVirtualPadSvgMarkup(cpsDesc);
  assert.ok(cpsSvg.includes("<svg"));
  assert.ok(cpsSvg.includes('data-btn="LP"'));
  assert.ok(cpsSvg.includes('data-btn="HK"'));
  assert.ok(cpsSvg.includes('data-btn="COIN"'));
  assert.ok(cpsSvg.includes('data-btn="START"'));
  assert.equal(/snk|capcom/i.test(cpsSvg), false);
});

test("MockCore('neogeo') & MockCore('cps') full lifecycle: frames, overscan, TATE CW/CCW, cheats, audio, SaveState, Rewind & WMOV v2", () => {
  // 1. MockCore("neogeo")
  const ng = new MockCore("neogeo");
  assert.equal(ng.descriptor.id, SystemId.NeoGeo);
  assert.equal(ng.getVideoSurface(0).width, NEOGEO_DISPLAY_WIDTH);
  assert.equal(ng.getVideoSurface(0).height, NEOGEO_DISPLAY_HEIGHT);

  // Crop overscan dynamically switches 320x224 <-> 304x224
  ng.setNeoGeoVideoOptions(true, true);
  assert.equal(ng.getVideoSurface(0).width, NEOGEO_DISPLAY_CROPPED_WIDTH);
  assert.equal(ng.getVideoSurface(0).height, NEOGEO_DISPLAY_HEIGHT);
  ng.setNeoGeoMachineMode("mvs");
  assert.equal(ng.descriptor.nativeFpsNum, NEOGEO_MVS_FPS.num);

  // Raw 68k WRAM cheat ($100000..$10FFFF)
  const ngCheat = parseCheatCode("100010:77", "NG Lives", "neogeo");
  assert.equal(ngCheat.addr, 0x100010);
  assert.equal(ngCheat.value, 0x77);
  ng.syncCheats([ngCheat]);
  assert.ok(getCheatFormatHint("neogeo").includes("$100000"));
  assert.ok(getCheatPlaceholder("neogeo").includes("100100"));

  const ngInput = createEmptyInputFrame();
  ngInput.padButtons[0] = NEOGEO_BUTTON_BITS.A | NEOGEO_BUTTON_BITS.START | NEOGEO_BUTTON_BITS.COIN;
  const ngBuf = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(ngInput, ngBuf, 0);

  const ngRewind = new RewindBuffer(16, 1);
  ng.runFrame(ngBuf);
  ngRewind.push(ng.saveState());
  assert.equal(ng.readRam(0x10, 1)[0], 0x77);
  assert.ok(ng.getAudioSamples().length > 0);
  assert.equal(ng.consumeBatteryDirty(), true);
  const ngDirtySlots = ng.consumeDirtyMediaSlots();
  assert.ok(ngDirtySlots.includes(NEOGEO_MEDIA_SLOT.MEMCARD));
  assert.ok(ngDirtySlots.includes(NEOGEO_MEDIA_SLOT.NVRAM));

  // WMLT SaveState + Rewind + WMOV v2 round-trip (SystemId.NeoGeo = 18)
  ng.writeRam(0x20, new Uint8Array([0x5c]));
  const ngSaved = ng.saveState();
  ng.writeRam(0x20, new Uint8Array([0x00]));
  ng.loadState(ngSaved);
  assert.equal(ng.readRam(0x20, 1)[0], 0x5c);
  assert.ok(ngRewind.pop(1) !== null);
  const ngWmov = encodeWmov({
    systemId: SystemId.NeoGeo,
    flags: 1,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: ngSaved,
    frames: [ngBuf],
  });
  const decNgWmov = decodeWmov(ngWmov);
  assert.equal(decNgWmov.systemId, SystemId.NeoGeo);
  assert.equal(decNgWmov.frames.length, 1);
  ng.dispose();

  // 2. MockCore("cps")
  const cps = new MockCore("cps");
  assert.equal(cps.descriptor.id, SystemId.Cps);
  assert.equal(cps.getVideoSurface(0).width, CPS_DISPLAY_WIDTH);
  assert.equal(cps.getVideoSurface(0).height, CPS_DISPLAY_HEIGHT);

  // TATE 90° CW -> 224x384 vertical framebuffer + rotated D-pad controls
  cps.setCpsRotation("tate-cw", true);
  assert.equal(cps.getVideoSurface(0).width, CPS_TATE_DISPLAY_WIDTH);
  assert.equal(cps.getVideoSurface(0).height, CPS_TATE_DISPLAY_HEIGHT);

  const cpsInput = createEmptyInputFrame();
  cpsInput.padButtons[0] = CPS_BUTTON_BITS.UP | CPS_BUTTON_BITS.LP | CPS_BUTTON_BITS.START;
  cpsInput.padButtons[2] = CPS_BUTTON_BITS.DOWN | CPS_BUTTON_BITS.HK;
  const cpsBuf = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(cpsInput, cpsBuf, 0);

  // 2P default masks P3/P4; tate-cw inverse-rotates physical P1 UP -> LEFT
  cps.runFrame(cpsBuf);
  assert.equal(
    cps.getCpsLastEffectiveButtons(0),
    CPS_BUTTON_BITS.LEFT | CPS_BUTTON_BITS.LP | CPS_BUTTON_BITS.START,
  );
  assert.equal(cps.getCpsLastEffectiveButtons(2), 0);
  const pxCw = new Uint8Array(cps.getVideoSurface(0).pixels);

  // 4P mode exposes rotated P3 (DOWN -> RIGHT in tate-cw)
  cps.setCpsPlayers(4);
  cps.runFrame(cpsBuf);
  assert.equal(cps.getCpsLastEffectiveButtons(2), CPS_BUTTON_BITS.RIGHT | CPS_BUTTON_BITS.HK);

  // TATE 270° CCW renders distinct rotated pixels & inverse-rotates physical P1 UP -> RIGHT
  cps.setCpsRotation("tate-ccw", true);
  assert.equal(cps.getVideoSurface(0).width, CPS_TATE_DISPLAY_WIDTH);
  assert.equal(cps.getVideoSurface(0).height, CPS_TATE_DISPLAY_HEIGHT);
  cps.runFrame(cpsBuf);
  assert.equal(
    cps.getCpsLastEffectiveButtons(0),
    CPS_BUTTON_BITS.RIGHT | CPS_BUTTON_BITS.LP | CPS_BUTTON_BITS.START,
  );
  const pxCcw = new Uint8Array(cps.getVideoSurface(0).pixels);
  let pixelDiffs = 0;
  for (let i = 0; i < pxCw.length; i += 4) {
    if (pxCw[i] !== pxCcw[i] || pxCw[i + 1] !== pxCcw[i + 1] || pxCw[i + 2] !== pxCcw[i + 2]) {
      pixelDiffs++;
    }
  }
  assert.ok(pixelDiffs > 0, "tate-cw and tate-ccw must produce distinct rendered frames");

  // Raw 68k WRAM cheat ($FF0000..$FFFFFF)
  const cpsCheat = parseCheatCode("FF0020:42", "CPS Score", "cps");
  assert.equal(cpsCheat.addr, 0xff0020);
  cps.syncCheats([cpsCheat]);
  assert.ok(getCheatFormatHint("cps").includes("$FF0000"));
  assert.ok(getCheatPlaceholder("cps").includes("FF0100"));
  cps.runFrame(cpsBuf);
  assert.equal(cps.readRam(0x20, 1)[0], 0x42);
  assert.ok(cps.getAudioSamples().length > 0);
  assert.equal(cps.consumeBatteryDirty(), true);
  assert.ok(cps.consumeDirtyMediaSlots().includes(CPS_MEDIA_SLOT.EEPROM));

  // WMLT SaveState + WMOV v2 round-trip (SystemId.Cps = 19)
  const cpsRewind = new RewindBuffer(16, 1);
  const cpsSaved = cps.saveState();
  cpsRewind.push(cpsSaved);
  cps.writeRam(0x20, new Uint8Array([0x00]));
  cps.loadState(cpsSaved);
  assert.equal(cps.readRam(0x20, 1)[0], 0x42);
  assert.ok(cpsRewind.pop(1) !== null);
  const cpsWmov = encodeWmov({
    systemId: SystemId.Cps,
    flags: 1,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: cpsSaved,
    frames: [cpsBuf],
  });
  const decCpsWmov = decodeWmov(cpsWmov);
  assert.equal(decCpsWmov.systemId, SystemId.Cps);
  assert.equal(decCpsWmov.frames.length, 1);
  cps.dispose();
});

test("LocalServerCore forwards ALL Neo Geo & CPS config keys & UI/Worker wiring smoke checks", async () => {
  const ngPayload = buildNeoGeoServerConfigPayload({
    machineMode: "mvs",
    region: "jp",
    cropOverscan: true,
    spriteLimit: false,
    biosMode: "hle",
    dipSwitches: 0x3a,
  });
  assert.deepEqual(ngPayload, {
    neogeoMachineMode: "mvs",
    neogeoRegion: "jp",
    neogeoCropOverscan: true,
    neogeoSpriteLimit: false,
    neogeoBiosMode: "hle",
    neogeoDipSwitches: 0x3a,
  });

  const cpsPayload = buildCpsServerConfigPayload({
    board: "cps1-qsound",
    rotation: "tate-cw",
    tateRotateControls: true,
    players: 4,
    region: "eu",
    qsoundEcho: false,
    dipA: 0xaa,
    dipB: 0xbb,
    dipC: 0xcc,
  });
  assert.deepEqual(cpsPayload, {
    cpsBoard: "cps1-qsound",
    cpsRotation: "tate-cw",
    cpsTateRotateControls: true,
    cpsPlayers: 4,
    cpsRegion: "eu",
    cpsQsoundEcho: false,
    cpsDipA: 0xaa,
    cpsDipB: 0xbb,
    cpsDipC: 0xcc,
  });

  // Verify LocalServerCore transmits both config payloads over ControlReq set_config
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
              sessionToken: "sess-p17",
              hostKind: "rust-cli",
              gpuBackend: "wgpu-metal",
              jitBackend: "cranelift",
              availableSystems: ["neogeo", "cps"],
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
  await server.connect({ hostPort: "127.0.0.1:19876", token: "p17-tok" });
  await server.setConfig(ngPayload);
  await server.setConfig(cpsPayload);

  assert.ok(wsStub !== null);
  assert.equal(sentConfigs.length, 2);
  assert.deepEqual(sentConfigs[0], ngPayload);
  assert.deepEqual(sentConfigs[1], cpsPayload);
  server.dispose();

  // Source-level wiring verification across UI components, worker & AppShell
  const toolbarSrc = readFileSync(resolve(process.cwd(), "src/ui/components/wmul-toolbar.ts"), "utf8");
  const displaySrc = readFileSync(
    resolve(process.cwd(), "src/ui/components/wmul-display-panel.ts"),
    "utf8",
  );
  const storageSrc = readFileSync(
    resolve(process.cwd(), "src/ui/components/wmul-storage-panel.ts"),
    "utf8",
  );
  const inputSrc = readFileSync(
    resolve(process.cwd(), "src/ui/components/wmul-input-mapper.ts"),
    "utf8",
  );
  const appShellSrc = readFileSync(resolve(process.cwd(), "src/ui/app-shell.ts"), "utf8");
  const workerSrc = readFileSync(resolve(process.cwd(), "src/worker/emulator-worker.ts"), "utf8");

  assert.ok(toolbarSrc.includes('"neogeo"') && toolbarSrc.includes('"cps"'));
  assert.ok(displaySrc.includes('data-el="neogeo-machine-mode"'));
  assert.ok(displaySrc.includes('data-el="cps-rotation"'));
  assert.ok(displaySrc.includes('value="3:4"'));
  assert.ok(storageSrc.includes('data-el="neogeo-storage-mode"'));
  assert.ok(storageSrc.includes('data-el="cps-storage-rotation"'));
  assert.ok(inputSrc.includes('data-el="cps-input-tate-rotate-controls"'));
  assert.ok(appShellSrc.includes("handleArcadeRomBundle"));
  assert.ok(appShellSrc.includes("wmul:neogeo-machine-mode-change"));
  assert.ok(appShellSrc.includes("wmul:cps-rotation-change"));
  assert.ok(workerSrc.includes("dispatchNeoGeoControlMessage"));
  assert.ok(workerSrc.includes("dispatchCpsControlMessage"));
});
