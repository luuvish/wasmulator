// SPDX-License-Identifier: MIT
// Comprehensive Phase 12 Wave 1 Sharp X68000 / X68030 Web Runtime unit test suite:
// - Locked SystemId.X68k (= 13), SYSTEM_SLUGS, SystemDescriptor (256x256..1024x512 4:3 DAR,
//   55.45 Hz / 61.46 Hz, 2P Joypads + 15x8 KeyboardMatrix + 2-button Bus Mouse, FDD0/FDD1
//   .xdf/.dim + SASI/SCSI HDD0 .hdf/.hds, 3 optional BYO ROM slots with HLE IPL/IOCS + JIS font)
// - Pure Vanilla TS package.json invariants (`dependencies: {}`, `build:wasm:x68k`) & README
// - Dynamic CRTC calibration (256x256, 512x512, 768x512, 1024x512, interlaced & progressive,
//   4:3 DAR default, 1:1 PAR toggle, scanlines shader params)
// - Worker control dispatcher (`x68k-control.ts`) & `WasmHybridCore("x68k")` native rewind sync
//   (`rewindBufferedFrames` + adaptive stride 4..6 on profile/RAM changes) + CoW WASM exports
// - Dual .xdf/.dim FDD hot-swap, debounced OPFS persistence, & >64 MiB .hdf/.hds CoW OPFS overlay
//   (`WCOV` codec, CRC32C checks, FileReaderSync 0-copy base, save/restore/reset, BroadcastChannel lock)
// - BYO x68k-ipl (128 KiB), x68k-cgrom (768 KiB), x68k-scsi (8 KiB) validation & HLE default badge
// - Full X68000 JIS/Intl keyboard matrix ($01..$73), 2-button Bus Mouse, 2P Atari/6-btn/CyberStick
//   joypads via 128B InputFrame & neutral MIT SVG touch controls
// - 24-bit/32-bit Raw RAM/ROM cheats & MockCore("x68k") end-to-end lifecycle (layers, WMLT, Rewind, WMOV v2).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  getCheatFormatHint,
  getCheatPlaceholder,
  parseCheatCode,
  validateCheatCode,
} from "../src/abi/cheats.js";
import {
  AXIS_INDEX,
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
  x68kProfileDisplayName,
} from "../src/abi/mock-core.js";
import {
  decodeWmlt,
  decodeWmov,
  encodeWmov,
  RewindBuffer,
} from "../src/abi/rewind-and-containers.js";
import {
  DEFAULT_X68K_RUNTIME_CONFIG,
  DEFAULT_X68K_VIDEO_OPTIONS,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  detectSystemFromMedia,
  SYSTEM_SLUGS,
  SystemId,
  systemIdFromSlug,
  systemSlugFromId,
  X68K_CGROM_SIZE_BYTES,
  X68K_CRTC_RESOLUTIONS,
  X68K_DISPLAY_MAX_HEIGHT,
  X68K_DISPLAY_MAX_WIDTH,
  X68K_FIRMWARE_KEYS,
  X68K_FPS_15KHZ,
  X68K_FPS_31KHZ,
  X68K_IPL_ROM_SIZE_BYTES,
  X68K_MEDIA_SLOT,
  X68K_RAM_MAX_MB,
  X68K_RAM_MIN_MB,
  X68K_SCSI_ROM_SIZE_BYTES,
  type X68kVideoOptions,
} from "../src/abi/types.js";
import {
  normalizeRustDescriptor,
  WasmHybridCore,
  type WasmBridgeMachineInstance,
} from "../src/abi/wasm-loader.js";
import {
  getX68kLayoutDisplayName,
  getX68kLayoutHint,
  InputManager,
  isX68kMatrixKeyCode,
  mapKeyboardCodeToX68kMatrix,
  writePressedCodesToX68kMatrix,
  X68K_GAMEPLAY_PASSTHROUGH_CODES,
  X68K_KEYBOARD_COLS,
  X68K_KEYBOARD_ROWS,
  x68kMatrixToScanCode,
  x68kScanCodeToMatrix,
} from "../src/input/input-manager.js";
import {
  deriveVirtualPadLayout,
  renderVirtualPadSvgMarkup,
} from "../src/input/virtual-pad-svg.js";
import {
  computeDisplayViewport,
  createCalibrationForSystem,
  describeFramePresentation,
  describeX68kCrtcMode,
  X68K_CRT_SCANLINE_PARAMS,
} from "../src/renderer/calibration.js";
import {
  FileReaderSyncBlockDevice,
  selectMediaBackingStrategy,
  SMALL_MEDIA_MEMORY_LIMIT_BYTES,
  WorkerBlockStorageBridge,
} from "../src/storage/block-storage.js";
import {
  CowBlockDevice,
  CowOverlayPersistenceStore,
  decodeWcovOverlay,
  encodeWcovOverlay,
  WCOV_ENTRY_HEADER_BYTES,
  WCOV_FLAG_LZ4_COMPRESSED,
  WCOV_HEADER_BYTES,
  WCOV_MAGIC,
} from "../src/storage/cow-overlay.js";
import { DebouncedFlushController } from "../src/storage/debounced-flush.js";
import {
  OpfsLockManager,
  type OpfsLockChannelLike,
} from "../src/storage/opfs-lock.js";
import {
  classifyFirmwareSlotStatus,
  inspectX68kMediaHeader,
  OpfsStore,
  validateX68kFirmwareBytes,
  X68K_XDF_STANDARD_SIZE_BYTES,
} from "../src/storage/opfs-store.js";
import {
  formatX68kFirmwareStatus,
  resolveGlobalShortcut,
  resolveX68kRuntimeConfig,
  shouldHardResetOnMediaMount,
  X68K_CONFIG_STORAGE_KEY,
  X68K_HLE_DEFAULT_BADGE,
  x68kCowOverlayKey,
} from "../src/ui/shell-policy.js";
import { mountLargeMediaDevice } from "../src/worker/nds-control.js";
import {
  clampX68kRamMb,
  dispatchX68kControlMessage,
  getX68kCowStats,
  getX68kRuntimeConfig,
  normalizeX68kRuntimeConfig,
  recommendedX68kRewindStride,
} from "../src/worker/x68k-control.js";

class InMemoryBroadcastBus {
  private readonly peers = new Set<(ev: MessageEvent) => void>();

  createChannel(): OpfsLockChannelLike {
    const localListeners = new Set<(ev: MessageEvent) => void>();
    const dispatch = (ev: MessageEvent): void => {
      for (const fn of localListeners) fn(ev);
    };
    this.peers.add(dispatch);
    return {
      postMessage: (message: unknown) => {
        for (const peer of this.peers) {
          if (peer !== dispatch) {
            peer({ data: message } as MessageEvent);
          }
        }
      },
      addEventListener: (_type, listener) => {
        localListeners.add(listener);
      },
      removeEventListener: (_type, listener) => {
        localListeners.delete(listener);
      },
      close: () => {
        this.peers.delete(dispatch);
        localListeners.clear();
      },
    };
  }
}

function makeBaseX68kBridge(
  overrides: Partial<WasmBridgeMachineInstance> = {},
): WasmBridgeMachineInstance {
  return {
    descriptor_json: () =>
      JSON.stringify({
        display_name: "X68000 XVI",
        native_fps_num: X68K_FPS_31KHZ.num,
        native_fps_den: X68K_FPS_31KHZ.den,
        supports_gpu_3d: false,
        supports_save_state: true,
        default_rewind_stride: 4,
      }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 16384,
    video_buffer_len: () => 512 * 512 * 4,
    video_width: () => 512,
    video_height: () => 512,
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
    debug_memory_regions_json: () => JSON.stringify([{ id: 0, size: 4 * 1024 * 1024 }]),
    debug_read_memory: () => new Uint8Array(0),
    debug_write_memory: () => 0,
    ...overrides,
  };
}

test("X68000 / X68030 SystemId (= 13), Descriptor, package.json (dependencies: {}, build:wasm:x68k) & public/wasm/README", () => {
  assert.equal(SystemId.X68k, 13);
  assert.equal(systemSlugFromId(SystemId.X68k), "x68k");
  assert.equal(systemIdFromSlug("x68k"), SystemId.X68k);
  assert.ok(SYSTEM_SLUGS.includes("x68k"));

  const desc = createSystemDescriptor("x68k");
  assert.equal(desc.id, SystemId.X68k);
  assert.equal(desc.slug, "x68k");
  assert.equal(desc.displayName, "X68000 XVI");
  assert.equal(desc.nativeFpsNum, 5545);
  assert.equal(desc.nativeFpsDen, 100);
  assert.equal(desc.supportsGpu3d, false);
  assert.equal(desc.supportsSaveState, true);
  assert.equal(desc.defaultRewindStride, 4);

  // Single 1024x512 max CRTC display (4:3 DAR, non-touch)
  assert.equal(desc.displays.length, 1);
  assert.deepEqual(desc.displays[0], {
    id: 0,
    label: "CRTC Display",
    maxWidth: X68K_DISPLAY_MAX_WIDTH,
    maxHeight: X68K_DISPLAY_MAX_HEIGHT,
    parNum: 1,
    parDen: 1,
    aspectNum: 4,
    aspectDen: 3,
    touchCapable: false,
  });

  // 4 Input ports: 2P joypads + 15x8 X68000 Keyboard + 2-button Bus Mouse
  assert.equal(desc.inputPorts.length, 4);
  assert.equal(desc.inputPorts[0]!.device.kind, "gamepad");
  assert.equal(desc.inputPorts[1]!.device.kind, "gamepad");
  const kbd = desc.inputPorts[2]!.device;
  assert.equal(kbd.kind, "keyboard-matrix");
  if (kbd.kind === "keyboard-matrix") {
    assert.equal(kbd.rows, 15);
    assert.equal(kbd.cols, 8);
    assert.deepEqual(kbd.layouts, ["intl", "jis"]);
  }
  const mouse = desc.inputPorts[3]!.device;
  assert.equal(mouse.kind, "pointer");
  if (mouse.kind === "pointer") {
    assert.equal(mouse.relative, true);
    assert.equal(mouse.buttons, 2);
  }

  // Exact media slots: FDD0, FDD1 (.xdf/.dim writable hot-swappable), HDD0 (.hdf/.hds writable CoW)
  assert.deepEqual(
    desc.mediaSlots.map((s) => ({
      slotId: s.slotId,
      extensions: s.extensions,
      writable: s.writable,
      hotSwappable: Boolean(s.hotSwappable),
      required: s.required,
    })),
    [
      {
        slotId: X68K_MEDIA_SLOT.FDD0,
        extensions: [".xdf", ".dim"],
        writable: true,
        hotSwappable: true,
        required: false,
      },
      {
        slotId: X68K_MEDIA_SLOT.FDD1,
        extensions: [".xdf", ".dim"],
        writable: true,
        hotSwappable: true,
        required: false,
      },
      {
        slotId: X68K_MEDIA_SLOT.HDD0,
        extensions: [".hdf", ".hds"],
        writable: true,
        hotSwappable: false,
        required: false,
      },
    ],
  );

  // Exact 3 optional BYO firmware slots (128 KiB IPL, 768 KiB CGROM, 8 KiB SCSI, all HLE-backed)
  assert.deepEqual(X68K_FIRMWARE_KEYS, ["x68k-ipl", "x68k-cgrom", "x68k-scsi"]);
  assert.deepEqual(
    desc.firmwareSlots.map((f) => ({
      key: f.key,
      expectedSizeBytes: f.expectedSizeBytes,
      hleAvailable: f.hleAvailable,
      required: f.required,
      category: f.category,
    })),
    [
      {
        key: "x68k-ipl",
        expectedSizeBytes: X68K_IPL_ROM_SIZE_BYTES,
        hleAvailable: true,
        required: false,
        category: "bios",
      },
      {
        key: "x68k-cgrom",
        expectedSizeBytes: X68K_CGROM_SIZE_BYTES,
        hleAvailable: true,
        required: false,
        category: "extension",
      },
      {
        key: "x68k-scsi",
        expectedSizeBytes: X68K_SCSI_ROM_SIZE_BYTES,
        hleAvailable: true,
        required: false,
        category: "bios",
      },
    ],
  );

  // Pure Vanilla TS package.json invariants + public/wasm/README.md
  const pkgPath = decodeURIComponent(new URL("../../package.json", import.meta.url).pathname);
  const pkg = JSON.parse(readFileSync(pkgPath, "utf8")) as {
    dependencies: Record<string, string>;
    scripts: Record<string, string>;
  };
  assert.deepEqual(pkg.dependencies, {});
  assert.ok(typeof pkg.scripts["build:wasm:x68k"] === "string");
  assert.ok(pkg.scripts["build:wasm:x68k"]!.includes("wasmulator-x68k"));
  assert.ok(pkg.scripts["build:wasm:x68k"]!.includes("wasmulator_x68k.wasm"));
  assert.ok(pkg.scripts["build:wasm:x68k"]!.includes("+simd128"));

  const readmePath = decodeURIComponent(
    new URL("../../public/wasm/README.md", import.meta.url).pathname,
  );
  const readme = readFileSync(readmePath, "utf8");
  assert.ok(readme.includes("wasmulator-x68k.wasm"));
});

test("Dynamic CRTC calibration (256x256, 512x512, 768x512, 1024x512, interlaced & progressive) with 4:3 DAR default & 1:1 PAR toggle", () => {
  const cal = createCalibrationForSystem("x68k");
  assert.equal(cal.parMode, "4:3");
  assert.equal(cal.overscanCrop, false);
  assert.equal(cal.lcdColorCorrection, false);
  assert.equal(X68K_CRT_SCANLINE_PARAMS[1] > 0, true);

  assert.deepEqual(X68K_CRTC_RESOLUTIONS, [
    [256, 256],
    [512, 512],
    [768, 512],
    [1024, 512],
  ]);

  // All 4 canonical CRTC modes maintain 4:3 DAR by default and exact native ratio in 1:1 PAR
  for (const [w, h] of X68K_CRTC_RESOLUTIONS) {
    const vp43 = computeDisplayViewport(1200, 900, w, h, cal, "progressive");
    assert.ok(
      Math.abs(vp43.width / vp43.height - 4 / 3) < 0.01,
      `${w}x${h} in 4:3 DAR should fill 4:3`,
    );

    const vp11 = computeDisplayViewport(1200, 900, w, h, { ...cal, parMode: "1:1" }, "progressive");
    assert.ok(
      Math.abs(vp11.width / vp11.height - w / h) < 0.02,
      `${w}x${h} in 1:1 PAR should preserve exact pixel ratio ${w}/${h}`,
    );

    const meta = describeFramePresentation({
      displayId: 0,
      width: w,
      height: h,
      strideBytes: w * 4,
      format: "rgba8888",
      pixels: new Uint8Array(0),
      interlacedField: "progressive",
    });
    assert.equal(meta.logicalWidth, w, `Progressive ${w}x${h} keeps exact logicalWidth`);
    assert.equal(meta.logicalHeight, h, `Progressive ${w}x${h} keeps exact logicalHeight`);
    assert.equal(meta.isInterlaced, false);
  }

  // Interlaced fields & scan-rate timing classification
  const mode15 = describeX68kCrtcMode(256, 256, "progressive");
  assert.equal(mode15.scanRateKhz, 15);
  assert.equal(mode15.nativeFpsNum, X68K_FPS_15KHZ.num);
  assert.equal(mode15.interlaced, false);

  const mode31Int = describeX68kCrtcMode(768, 512, "odd");
  assert.equal(mode31Int.scanRateKhz, 31);
  assert.equal(mode31Int.nativeFpsNum, X68K_FPS_31KHZ.num);
  assert.equal(mode31Int.interlaced, true);
  assert.ok(mode31Int.label.includes("Interlaced"));

  // Interlaced Bob deinterlace shifts field UV on 256-line single-field surfaces
  const bobCal = { ...cal, deinterlace: "bob" as const };
  const vpEven = computeDisplayViewport(1024, 768, 256, 256, bobCal, "even");
  const vpOdd = computeDisplayViewport(1024, 768, 256, 256, bobCal, "odd");
  assert.ok(vpOdd.uvMinY > vpEven.uvMinY);
});

test("x68k-control.ts dispatches profile, RAM (2..12 MiB), 5 video toggles, and CoW overlay RPC cleanly", () => {
  assert.equal(getX68kRuntimeConfig(new MockCore("nes")), undefined);
  assert.equal(getX68kCowStats(new MockCore("nes")), undefined);
  assert.deepEqual(normalizeX68kRuntimeConfig(null), DEFAULT_X68K_RUNTIME_CONFIG);
  assert.equal(clampX68kRamMb(1), X68K_RAM_MIN_MB);
  assert.equal(clampX68kRamMb(32), X68K_RAM_MAX_MB);
  assert.equal(clampX68kRamMb(NaN), DEFAULT_X68K_RUNTIME_CONFIG.ramMb);

  // Adaptive rewind stride stays strictly within 4..6 across all profile/RAM combinations
  assert.equal(recommendedX68kRewindStride("x68000-ace", 2), 4);
  assert.equal(recommendedX68kRewindStride("x68000-xvi", 4), 4);
  assert.equal(recommendedX68kRewindStride("x68000-xvi", 8), 5);
  assert.equal(recommendedX68kRewindStride("x68030", 4), 5);
  assert.equal(recommendedX68kRewindStride("x68030", 12), 6);

  const core = new MockCore("x68k");
  // Video options toggle does NOT clear rewind
  const videoOpts: X68kVideoOptions = {
    textEnabled: false,
    gvramEnabled: true,
    spritesEnabled: false,
    bgEnabled: true,
    extendedSpriteLimit: true,
  };
  const vRes = dispatchX68kControlMessage(core, {
    type: "set-x68k-video-options",
    options: videoOpts,
  });
  assert.equal(vRes.clearRewind, false);
  assert.deepEqual(vRes.response, {
    type: "x68k-video-options-updated",
    options: videoOpts,
  });
  assert.deepEqual(core.getX68kVideoOptions(), videoOpts);

  // Switching profile to X68030 with 12 MiB clears rewind & bumps stride to 6
  const pRes = dispatchX68kControlMessage(core, {
    type: "set-x68k-profile",
    profile: "x68030",
    ramMb: 12,
  });
  assert.equal(pRes.clearRewind, true);
  assert.equal(pRes.recommendedRewindStride, 6);
  assert.deepEqual(pRes.response, {
    type: "x68k-profile-updated",
    profile: "x68030",
    ramMb: 12,
    displayName: "X68030",
    recommendedRewindStride: 6,
  });

  // Changing RAM alone clears rewind & updates stride
  const rRes = dispatchX68kControlMessage(core, {
    type: "set-x68k-ram-mb",
    ramMb: 2,
  });
  assert.equal(rRes.clearRewind, true);
  assert.equal(rRes.recommendedRewindStride, 5);
  assert.equal(core.getX68kRamMb(), 2);

  // CoW import/export/reset control messages
  core.mountHostMedia(X68K_MEDIA_SLOT.HDD0, "human68k.hds", 2, 128 * 1024 * 1024, true);
  core.writeX68kHddBytes(4096 * 3 + 16, new Uint8Array([0xde, 0xad, 0xbe, 0xef]));

  const expRes = dispatchX68kControlMessage(core, {
    type: "x68k-export-cow-overlay",
    reqId: 10,
    reason: "manual-save",
  });
  assert.equal(expRes.response?.type, "x68k-cow-overlay-data");
  assert.ok(expRes.transfer && expRes.transfer.length === 1);
  const exported =
    expRes.response?.type === "x68k-cow-overlay-data" ? expRes.response.bytes : null;
  assert.ok(exported && exported.byteLength > WCOV_HEADER_BYTES);

  const resetRes = dispatchX68kControlMessage(core, {
    type: "x68k-reset-cow-overlay",
    reqId: 11,
  });
  assert.equal(resetRes.response?.type, "x68k-cow-overlay-reset");
  if (resetRes.response?.type === "x68k-cow-overlay-reset") {
    assert.equal(resetRes.response.stats.dirtyBlockCount, 0);
    assert.equal(resetRes.response.stats.overlayBytes, 0);
  }

  const impRes = dispatchX68kControlMessage(core, {
    type: "x68k-import-cow-overlay",
    reqId: 12,
    bytes: exported!,
  });
  assert.equal(impRes.response?.type, "x68k-cow-overlay-imported");
  if (impRes.response?.type === "x68k-cow-overlay-imported") {
    assert.equal(impRes.response.ok, true);
    assert.equal(impRes.response.stats.dirtyBlockCount, 1);
  }
  assert.deepEqual(
    Array.from(core.readX68kHddBytes(4096 * 3 + 16, 4)),
    [0xde, 0xad, 0xbe, 0xef],
  );

  // Corrupt overlay import returns ok: false with error message cleanly
  const badImp = dispatchX68kControlMessage(core, {
    type: "x68k-import-cow-overlay",
    reqId: 13,
    bytes: new Uint8Array([1, 2, 3, 4]),
  });
  assert.equal(badImp.response?.type, "x68k-cow-overlay-imported");
  if (badImp.response?.type === "x68k-cow-overlay-imported") {
    assert.equal(badImp.response.ok, false);
    assert.ok(badImp.response.error && badImp.response.error.length > 0);
  }
});

test("WasmHybridCore('x68k') forwards all X68k WASM exports & syncs native rewind state (stride 4..6 & rewindBufferedFrames)", () => {
  const normDesc = normalizeRustDescriptor(
    "x68k",
    JSON.stringify({
      display_name: "X68000 XVI",
      native_fps_num: 5545,
      native_fps_den: 100,
      firmware_slots: [
        { slot_id: 0, id: "x68k-ipl", display_name: "IPL BIOS", required: false, hle_available: true, expected_size: 131072 },
        { slot_id: 1, id: "x68k-cgrom", display_name: "CGROM", required: false, hle_available: true, expected_size: 786432 },
        { slot_id: 2, id: "x68k-scsi", display_name: "SCSI ROM", required: false, hle_available: true, expected_size: 8192 },
      ],
    }),
  );
  assert.equal(normDesc.id, SystemId.X68k);
  assert.equal(normDesc.firmwareSlots[0]!.category, "bios");
  assert.equal(normDesc.firmwareSlots[1]!.category, "extension");
  assert.equal(normDesc.firmwareSlots[2]!.category, "bios");

  const memory = new WebAssembly.Memory({ initial: 32, maximum: 48 });
  const profileCalls: string[] = [];
  const ramCalls: number[] = [];
  const videoCalls: Array<readonly [boolean, boolean, boolean, boolean, boolean]> = [];
  const rewindConfigs: Array<{ enabled: boolean; maxMb: number; stride: number }> = [];
  let rewindBytes = 0;
  let cowDirtyBlocks = 2;
  let cowOverlayBytes = 8192;
  let importedOverlayLen = 0;
  let resetCowCalls = 0;
  const fakeOverlay = encodeWcovOverlay({
    blockSizeBytes: 4096,
    baseByteLength: 100 * 1024 * 1024,
    blocks: new Map([[0, new Uint8Array(4096).fill(0x5a)]]),
  });

  const bridge = makeBaseX68kBridge({
    run_frame: () => {
      rewindBytes += 4096;
      return 64;
    },
    rewind_memory_bytes: () => rewindBytes,
    set_rewind_config: (enabled, maxMb, stride) => {
      rewindConfigs.push({ enabled, maxMb, stride });
    },
    set_x68k_profile: (profile) => {
      profileCalls.push(profile);
      rewindBytes = 0;
    },
    set_x68k_ram_mb: (ramMb) => {
      ramCalls.push(ramMb);
      rewindBytes = 0;
    },
    set_x68k_video_options: (t, g, s, b, ext) => {
      videoCalls.push([t, g, s, b, ext]);
    },
    x68k_cow_stats_json: () =>
      JSON.stringify({
        mounted: true,
        hdd_name: "system.hds",
        block_size_bytes: 4096,
        base_byte_length: 100 * 1024 * 1024,
        dirty_block_count: cowDirtyBlocks,
        overlay_bytes: cowOverlayBytes,
        dirty: cowDirtyBlocks > 0,
      }),
    export_x68k_cow_overlay: () => fakeOverlay,
    import_x68k_cow_overlay: (bytes) => {
      importedOverlayLen = bytes.byteLength;
      cowDirtyBlocks = 1;
      cowOverlayBytes = 4096;
    },
    reset_x68k_cow_overlay: () => {
      resetCowCalls++;
      cowDirtyBlocks = 0;
      cowOverlayBytes = 0;
    },
  });

  const core = new WasmHybridCore("x68k", memory, bridge);
  for (let i = 0; i < 6; i++) {
    core.runFrame(new Uint8Array(INPUT_FRAME_BYTES));
  }
  assert.equal(core.getRewindStats().bufferedFrames, 6);
  assert.equal(core.getRewindStats().stride, 4);

  // Profile + RAM change to X68030 / 12 MiB resets rewindBufferedFrames & bumps stride to 6
  core.setX68kProfile("x68030", 12);
  assert.deepEqual(profileCalls, ["x68030"]);
  assert.deepEqual(ramCalls, [12]);
  assert.equal(core.descriptor.displayName, x68kProfileDisplayName("x68030"));
  assert.equal(core.descriptor.defaultRewindStride, 6);
  assert.equal(core.getRewindStats().stride, 6);
  assert.equal(core.getRewindStats().bufferedFrames, 0);
  assert.equal(rewindConfigs[rewindConfigs.length - 1]?.stride, 6);

  // Step a few frames, then change RAM to 4 MiB on X68030 -> stride 5 and bufferedFrames synced to 0
  for (let i = 0; i < 3; i++) {
    core.runFrame(new Uint8Array(INPUT_FRAME_BYTES));
  }
  assert.equal(core.getRewindStats().bufferedFrames, 3);
  core.setX68kRamMb(4);
  assert.equal(core.getRewindStats().stride, 5);
  assert.equal(core.getRewindStats().bufferedFrames, 0);

  // Change back to X68000 Ace / 2 MiB -> stride 4
  core.setX68kProfile("x68000-ace", 2);
  assert.equal(core.descriptor.displayName, "X68000 Ace");
  assert.equal(core.getRewindStats().stride, 4);

  // Video options export
  core.setX68kVideoOptions({
    textEnabled: true,
    gvramEnabled: false,
    spritesEnabled: true,
    bgEnabled: false,
    extendedSpriteLimit: true,
  });
  assert.deepEqual(videoCalls, [[true, false, true, false, true]]);

  // CoW stats / export / import / reset exports
  const stats = core.getX68kCowStats();
  assert.equal(stats.mounted, true);
  assert.equal(stats.hddName, "system.hds");
  assert.equal(stats.dirtyBlockCount, 2);
  assert.equal(stats.overlayBytes, 8192);

  const exported = core.exportX68kCowOverlay();
  assert.deepEqual(exported, fakeOverlay);

  core.resetX68kCowOverlay();
  assert.equal(resetCowCalls, 1);
  assert.equal(core.getX68kCowStats().dirtyBlockCount, 0);

  core.importX68kCowOverlay(fakeOverlay);
  assert.equal(importedOverlayLen, fakeOverlay.byteLength);
  assert.equal(core.getX68kCowStats().dirtyBlockCount, 1);

  // Mounting HDD0 does NOT cache full image in writable floppy map
  core.mountMedia(X68K_MEDIA_SLOT.HDD0, "hdd.hdf", new Uint8Array(64), 64, true);
  assert.deepEqual(core.consumeDirtyMediaSlots(), []);

  // When Rust WASM x68k_cow_stats_json omits hdd_name, WasmHybridCore supplies mounted HDD0 filename
  const noNameBridge = makeBaseX68kBridge({
    x68k_cow_stats_json: () =>
      JSON.stringify({
        mounted: true,
        block_size_bytes: 4096,
        base_byte_length: 4 * 1024 * 1024,
        dirty_block_count: 1,
        overlay_bytes: 4096,
        dirty: true,
      }),
  });
  const coreNoName = new WasmHybridCore("x68k", memory, noNameBridge);
  coreNoName.mountMedia(X68K_MEDIA_SLOT.HDD0, "workdisk.hdf", new Uint8Array(64), 64, true);
  assert.equal(coreNoName.getX68kCowStats().hddName, "workdisk.hdf");
  coreNoName.ejectMedia(X68K_MEDIA_SLOT.HDD0);
  assert.equal(coreNoName.getX68kCowStats().hddName, null);
});

test("Dual .xdf/.dim FDD hot-swap, slot routing, debounced OPFS persistence & boot-vs-hotswap policy", async () => {
  // Extension detection (zero regression on MSX .dsk / PC-88 .d88)
  for (const name of ["disk0.xdf", "DISK1.DIM", "sasi.hdf", "SCSI.HDS"]) {
    assert.equal(detectSystemFromFilename(name), "x68k");
    assert.equal(detectSystemFromMedia(name), "x68k");
  }
  assert.equal(detectSystemFromFilename("game.dsk"), "msx");
  assert.equal(detectSystemFromFilename("game.d88"), "pc88");

  // Slot routing: FDD0 -> FDD1 -> FDD0, and .hdf/.hds -> HDD0
  assert.equal(detectMediaSlotForFilename("x68k", "disk1.xdf"), X68K_MEDIA_SLOT.FDD0);
  assert.equal(
    detectMediaSlotForFilename("x68k", "disk2.dim", new Set([X68K_MEDIA_SLOT.FDD0])),
    X68K_MEDIA_SLOT.FDD1,
  );
  assert.equal(
    detectMediaSlotForFilename(
      "x68k",
      "disk3.xdf",
      new Set([X68K_MEDIA_SLOT.FDD0, X68K_MEDIA_SLOT.FDD1]),
    ),
    X68K_MEDIA_SLOT.FDD0,
  );
  assert.equal(detectMediaSlotForFilename("x68k", "os.hdf"), X68K_MEDIA_SLOT.HDD0);
  assert.equal(
    detectMediaSlotForFilename("x68k", "os.hds", new Set([X68K_MEDIA_SLOT.FDD0])),
    X68K_MEDIA_SLOT.HDD0,
  );

  // Header inspection for .xdf, .dim, .hdf, .hds
  assert.equal(
    inspectX68kMediaHeader("boot.xdf", new Uint8Array(16), X68K_XDF_STANDARD_SIZE_BYTES).format,
    "xdf",
  );
  const dimHdr = new Uint8Array(256);
  dimHdr[0] = 0x01; // 2HS
  const dimInfo = inspectX68kMediaHeader("disk.dim", dimHdr);
  assert.equal(dimInfo.format, "dim");
  assert.equal(dimInfo.dimMediaType, "2HS");
  assert.equal(dimInfo.isFloppy, true);

  const scsiHdr = new TextEncoder().encode("X68SCSI1\x00\x00");
  const hdsInfo = inspectX68kMediaHeader("drive.hds", scsiHdr);
  assert.equal(hdsInfo.format, "hds");
  assert.equal(hdsInfo.isHdd, true);
  assert.equal(hdsInfo.hasScsiSignature, true);

  // Boot vs hot-swap reset policy
  assert.equal(shouldHardResetOnMediaMount("x68k", X68K_MEDIA_SLOT.FDD0, new Set()), true);
  assert.equal(
    shouldHardResetOnMediaMount("x68k", X68K_MEDIA_SLOT.FDD0, new Set([X68K_MEDIA_SLOT.FDD0])),
    false,
    "Replacing an already mounted FDD0 is a live hot-swap (no hard reset)",
  );
  assert.equal(
    shouldHardResetOnMediaMount("x68k", X68K_MEDIA_SLOT.FDD1, new Set([X68K_MEDIA_SLOT.FDD0])),
    false,
    "Mounting FDD1 never resets the machine",
  );
  assert.equal(
    shouldHardResetOnMediaMount("x68k", X68K_MEDIA_SLOT.FDD0, new Set([X68K_MEDIA_SLOT.HDD0])),
    false,
    "Inserting FDD0 while booted from HDD0 stays a live hot-swap",
  );
  assert.equal(shouldHardResetOnMediaMount("x68k", X68K_MEDIA_SLOT.HDD0, new Set()), true);

  // Live dual-FDD hot-swap & debounced OPFS floppy persistence
  const core = new MockCore("x68k");
  const diskA = new Uint8Array(4096).fill(0x11);
  const diskB = new Uint8Array(4096).fill(0x22);
  core.mountMedia(X68K_MEDIA_SLOT.FDD0, "diskA.xdf", diskA, diskA.byteLength, true);
  core.mountMedia(X68K_MEDIA_SLOT.FDD1, "diskB.dim", diskB, diskB.byteLength, true);
  core.runFrame(new Uint8Array(INPUT_FRAME_BYTES));
  const frameBeforeSwap = core.runFrame(new Uint8Array(INPUT_FRAME_BYTES)).frameIndex;

  // Mutate FDD1 sector, verify dirty reporting & debounced OPFS write
  assert.equal(core.writeMediaSectorByte(X68K_MEDIA_SLOT.FDD1, 10, 0x99), true);
  assert.deepEqual(core.consumeDirtyMediaSlots(), [X68K_MEDIA_SLOT.FDD1]);

  const opfs = new OpfsStore();
  let flushedBytes: Uint8Array | null = null;
  const flusher = new DebouncedFlushController(async () => {
    const bytes = core.getMediaBytes(X68K_MEDIA_SLOT.FDD1);
    if (bytes) {
      await opfs.writeFloppyImage("x68k-fdd-diskB.dim", bytes);
      flushedBytes = bytes;
    }
  }, 60);
  flusher.markDirty();
  await new Promise((r) => setTimeout(r, 95));
  assert.ok(flushedBytes);
  const restoredFdd = await opfs.readFloppyImage("x68k-fdd-diskB.dim");
  assert.equal(restoredFdd?.[10], 0x99);
  flusher.dispose();

  // Hot-swapping FDD0 preserves running frame counter (no unintended reset)
  const diskA2 = new Uint8Array(4096).fill(0x33);
  core.mountMedia(X68K_MEDIA_SLOT.FDD0, "diskA2.xdf", diskA2, diskA2.byteLength, true);
  assert.equal(core.runFrame(new Uint8Array(INPUT_FRAME_BYTES)).frameIndex, frameBeforeSwap + 1);
});

test(">64 MiB .hdf/.hds CoW OPFS overlay: FileReaderSync 0-copy base, WCOV save/restore/reset & BroadcastChannel multi-tab lock", async () => {
  // 128 MiB (>64 MiB threshold) sparse virtual HDD image via FileReaderSync (zero full-image RAM copy!)
  const hddBytes = 128 * 1024 * 1024;
  assert.equal(hddBytes > SMALL_MEDIA_MEMORY_LIMIT_BYTES, true);
  assert.equal(selectMediaBackingStrategy(hddBytes), "file-reader-sync");

  let readCalls = 0;
  const fakeBlob = {
    size: hddBytes,
    slice(start = 0, end = hddBytes): Blob {
      return { start, end } as unknown as Blob;
    },
  };
  const fakeReader = {
    readAsArrayBuffer(blob: Blob): ArrayBuffer {
      readCalls++;
      const { start, end } = blob as unknown as { start: number; end: number };
      const len = Math.max(0, end - start);
      const out = new Uint8Array(len);
      for (let i = 0; i < len; i++) {
        out[i] = ((start + i) >>> 8) & 0xff;
      }
      return out.buffer;
    },
  };

  const baseDev = new FileReaderSyncBlockDevice("human68k_128m.hds", fakeBlob, fakeReader);
  const cow = new CowBlockDevice("human68k_128m.hds", baseDev, hddBytes, 4096);

  // Clean read falls through to immutable FileReaderSync base
  const cleanRead = new Uint8Array(16);
  assert.equal(cow.readSync(0x1000, cleanRead), 16);
  assert.equal(cleanRead[0], 0x10);
  assert.equal(cow.dirtyBlockCount, 0);
  assert.equal(readCalls > 0, true);

  // Cross-block partial write spanning block 1 (end) and block 2 (start)
  const patch = new Uint8Array([0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff]);
  assert.equal(cow.writeSync(4096 * 2 - 3, patch), 6);
  assert.equal(cow.dirtyBlockCount, 2);
  assert.equal(cow.overlayBytes, 8192);
  assert.equal(cow.isDirty, true);

  // Unaligned read spanning clean prefix + dirty cross-block write + clean suffix
  const verifySpan = new Uint8Array(10);
  assert.equal(cow.readSync(4096 * 2 - 5, verifySpan), 10);
  assert.deepEqual(Array.from(verifySpan.subarray(2, 8)), [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff]);
  // Untouched bytes inside hydrated partial block preserved base contents
  assert.equal(verifySpan[0], ((4096 * 2 - 5) >>> 8) & 0xff);
  assert.equal(verifySpan[9], ((4096 * 2 + 4) >>> 8) & 0xff);

  // WCOV v1 32-byte binary header & entry layout round-trip (exact Rust CowBlockStorage parity)
  assert.equal(WCOV_HEADER_BYTES, 32);
  assert.equal(WCOV_ENTRY_HEADER_BYTES, 12);
  const wcovBytes = cow.exportOverlay();
  assert.deepEqual(Array.from(wcovBytes.subarray(0, 4)), Array.from(WCOV_MAGIC));
  const wcovHdrView = new DataView(wcovBytes.buffer, wcovBytes.byteOffset, WCOV_HEADER_BYTES);
  assert.equal(wcovHdrView.getUint16(4, true), 1); // version
  assert.equal(wcovHdrView.getUint16(6, true), 0); // flags (raw uncompressed)
  assert.equal(wcovHdrView.getUint32(8, true), 4096); // block_size
  assert.equal(Number(wcovHdrView.getBigUint64(12, true)), hddBytes); // base_len
  assert.equal(wcovHdrView.getUint32(20, true), 2); // block_count
  assert.equal(wcovHdrView.getUint32(24, true), 2 * (12 + 4096)); // uncompressed_payload_len
  assert.equal(wcovBytes.byteLength, WCOV_HEADER_BYTES + 2 * (12 + 4096));
  const decoded = decodeWcovOverlay(wcovBytes);
  assert.equal(decoded.blockSizeBytes, 4096);
  assert.equal(decoded.baseByteLength, hddBytes);
  assert.equal(decoded.uncompressedPayloadLength, 2 * (12 + 4096));
  assert.equal(decoded.blocks.size, 2);

  // Trailing partial block support when base_len is not a multiple of block_size
  const oddBaseLen = 4096 + 512;
  const oddCow = new CowBlockDevice("odd.hdf", null, oddBaseLen, 4096);
  assert.equal(oddCow.writeSync(4096 + 100, new Uint8Array([0x12, 0x34])), 2);
  assert.equal(oddCow.dirtyBlockCount, 1);
  assert.equal(oddCow.overlayBytes, 512);
  const oddWcov = oddCow.exportOverlay();
  assert.equal(oddWcov.byteLength, WCOV_HEADER_BYTES + WCOV_ENTRY_HEADER_BYTES + 512);
  const oddDecoded = decodeWcovOverlay(oddWcov);
  assert.equal(oddDecoded.blocks.get(1)?.byteLength, 512);
  assert.equal(oddDecoded.blocks.get(1)?.[100], 0x12);

  // Corruption, version, unknown flags, LZ4 flag & non-ascending block_index rejection
  const corrupted = new Uint8Array(wcovBytes);
  const lastIdx = corrupted.length - 1;
  corrupted[lastIdx] = (corrupted[lastIdx] ?? 0) ^ 0xff;
  assert.throws(() => decodeWcovOverlay(corrupted), /CRC32C/);

  const badMagic = new Uint8Array(wcovBytes);
  badMagic[0] = 0x00;
  assert.throws(() => decodeWcovOverlay(badMagic), /magic/i);

  const badVer = new Uint8Array(wcovBytes);
  new DataView(badVer.buffer).setUint16(4, 99, true);
  assert.throws(() => decodeWcovOverlay(badVer), /version/i);

  const badFlags = new Uint8Array(wcovBytes);
  new DataView(badFlags.buffer).setUint16(6, 0x0002, true);
  assert.throws(() => decodeWcovOverlay(badFlags), /flags/i);

  const lz4Flags = new Uint8Array(wcovBytes);
  new DataView(lz4Flags.buffer).setUint16(6, WCOV_FLAG_LZ4_COMPRESSED, true);
  assert.throws(() => decodeWcovOverlay(lz4Flags), /LZ4/i);

  // Non-ascending block_index payload (with valid CRC32C) must be rejected cleanly
  const swappedOrder = new Uint8Array(wcovBytes);
  const entry0Off = WCOV_HEADER_BYTES;
  const entry1Off = WCOV_HEADER_BYTES + WCOV_ENTRY_HEADER_BYTES + 4096;
  const dvSwap = new DataView(swappedOrder.buffer);
  dvSwap.setBigUint64(entry0Off, 2n, true);
  dvSwap.setBigUint64(entry1Off, 1n, true);
  // Recompute valid CRC32C over swapped payload so ascending-index check itself triggers
  const { crc32c } = await import("../src/abi/rewind-and-containers.js");
  dvSwap.setUint32(28, crc32c(swappedOrder.subarray(WCOV_HEADER_BYTES)), true);
  assert.throws(() => decodeWcovOverlay(swappedOrder), /ascending/i);

  // Restore into a fresh CowBlockDevice over the same 128 MiB base & verify persistence
  const cow2 = new CowBlockDevice("human68k_128m.hds", baseDev, hddBytes, 4096);
  cow2.importOverlay(wcovBytes);
  assert.equal(cow2.dirtyBlockCount, 2);
  const afterRestore = new Uint8Array(6);
  cow2.readSync(4096 * 2 - 3, afterRestore);
  assert.deepEqual(Array.from(afterRestore), [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff]);

  // Reset CoW overlay restores clean base image untouched
  cow2.resetOverlay();
  assert.equal(cow2.dirtyBlockCount, 0);
  assert.equal(cow2.overlayBytes, 0);
  const afterReset = new Uint8Array(6);
  cow2.readSync(4096 * 2 - 3, afterReset);
  assert.ok(
    afterReset.some((b, i) => b !== patch[i]),
    "Reset CoW overlay must discard patched bytes and read immutable base image",
  );

  // Worker mountLargeMediaDevice mounts >64 MiB HDD0 writable without copying base into RAM
  const bridge = new WorkerBlockStorageBridge();
  const mockCore = new MockCore("x68k");
  const mounted = mountLargeMediaDevice(
    mockCore,
    bridge,
    X68K_MEDIA_SLOT.HDD0,
    "human68k_128m.hds",
    baseDev,
    true,
  );
  assert.equal(mounted.hostStreamed, true);
  assert.equal(mounted.backing, "file-reader-sync");
  assert.equal(mounted.byteLength, hddBytes);
  assert.equal(mockCore.getX68kCowStats().baseByteLength, hddBytes);

  // OPFS CowOverlayPersistenceStore: debounced flush + immediate pagehide/pause flush + BroadcastChannel multi-tab lock guard + reset
  const opfs = new OpfsStore();
  const bus = new InMemoryBroadcastBus();
  const lockTab1 = new OpfsLockManager(() => bus.createChannel(), "tab-1");
  const lockTab2 = new OpfsLockManager(() => bus.createChannel(), "tab-2");
  const overlayKey = x68kCowOverlayKey("human68k_128m.hds");

  const flushedReasons: string[] = [];
  const exportReasons: string[] = [];
  const storeTab1 = new CowOverlayPersistenceStore(
    opfs,
    lockTab1,
    {
      exportOverlayBytes: async (reason) => {
        exportReasons.push(reason);
        return cow.exportOverlay();
      },
      onOverlayFlushed: (_k, _len, reason) => flushedReasons.push(reason),
    },
    60,
  );
  const storeTab2 = new CowOverlayPersistenceStore(
    opfs,
    lockTab2,
    { exportOverlayBytes: async () => cow.exportOverlay() },
    60,
  );

  // Tab 1 acquires exclusive lock and auto-flushes after debounce window
  const att1 = await storeTab1.attach(overlayKey, 30);
  assert.equal(att1.lockState.status, "owned");
  assert.equal(att1.savedOverlay, null);

  storeTab1.markDirty();
  await new Promise((r) => setTimeout(r, 95));
  assert.ok(flushedReasons.includes("debounce-2s"));
  const persisted = await opfs.readCowOverlay(overlayKey);
  assert.ok(persisted && persisted.byteLength === wcovBytes.byteLength);

  // Immediate flush on pause / pagehide
  storeTab1.markDirty();
  assert.equal(await storeTab1.flushNow("pagehide"), true);
  assert.ok(flushedReasons.includes("pagehide"));
  assert.ok(exportReasons.includes("pagehide"));

  // Tab 2 probes same HDD overlay -> enters non-destructive Read-Only Conflict mode & cannot overwrite/reset!
  const att2 = await storeTab2.attach(overlayKey, 30);
  assert.equal(att2.lockState.status, "read-only-conflict");
  assert.equal(storeTab2.isReadOnly(), true);
  assert.equal(await storeTab2.flushNow("manual-save"), false);
  assert.equal(await storeTab2.resetPersistedOverlay(), false);

  // Tab 1 resets CoW overlay -> removes OPFS .wcov entry, then detaches so Tab 2 can claim lock
  assert.equal(await storeTab1.resetPersistedOverlay(), true);
  assert.equal(await opfs.readCowOverlay(overlayKey), null);
  await storeTab1.detach("eject");

  const claimed = await storeTab2.claimLock(30);
  assert.equal(claimed.status, "owned");
  assert.equal(storeTab2.isReadOnly(), false);

  storeTab1.dispose();
  storeTab2.dispose();
  lockTab1.dispose();
  lockTab2.dispose();
});

test("BYO x68k-ipl (128 KiB), x68k-cgrom (768 KiB), x68k-scsi (8 KiB) validation & Clean-Room HLE IPL/IOCS + Embedded JIS Font badge", () => {
  // Default HLE badge (zero BYO ROMs installed)
  const hle = formatX68kFirmwareStatus(new Set());
  assert.equal(hle.mode, "hle");
  assert.equal(hle.badgeText, X68K_HLE_DEFAULT_BADGE);
  assert.ok(hle.badgeText.includes("HLE IPL/IOCS"));
  assert.ok(hle.badgeText.includes("JIS Font"));

  const desc = createSystemDescriptor("x68k");
  for (const slot of desc.firmwareSlots) {
    assert.equal(classifyFirmwareSlotStatus(slot, false).kind, "hle");
    assert.equal(classifyFirmwareSlotStatus(slot, true).kind, "loaded");
  }

  // Partial & full BYO badges
  const partial = formatX68kFirmwareStatus(new Set(["x68k-ipl"]));
  assert.equal(partial.mode, "byo-partial");
  assert.deepEqual(partial.loadedKeys, ["x68k-ipl"]);

  const all = formatX68kFirmwareStatus(new Set(["x68k-ipl", "x68k-cgrom", "x68k-scsi"]));
  assert.equal(all.mode, "byo-all");
  assert.equal(all.loadedKeys.length, 3);

  // Strict byte-size validator
  assert.equal(validateX68kFirmwareBytes("x68k-ipl", new Uint8Array(131072)).ok, true);
  assert.equal(validateX68kFirmwareBytes("x68k-ipl", new Uint8Array(65536)).ok, false);
  assert.equal(validateX68kFirmwareBytes("x68k-cgrom", new Uint8Array(786432)).ok, true);
  assert.equal(validateX68kFirmwareBytes("x68k-cgrom", new Uint8Array(262144)).ok, false);
  assert.equal(validateX68kFirmwareBytes("x68k-scsi", new Uint8Array(8192)).ok, true);
  assert.equal(validateX68kFirmwareBytes("x68k-scsi", new Uint8Array(4096)).ok, false);

  // MockCore & WasmHybridCore both enforce BYO ROM size validation
  const mock = new MockCore("x68k");
  assert.throws(() => mock.mountFirmware("x68k-ipl", new Uint8Array(1024)), /128 KiB/);
  assert.throws(() => mock.mountFirmware("x68k-cgrom", new Uint8Array(1024)), /768 KiB/);
  assert.throws(() => mock.mountFirmware("x68k-scsi", new Uint8Array(1024)), /8 KiB/);
  mock.mountFirmware("x68k-ipl", new Uint8Array(X68K_IPL_ROM_SIZE_BYTES));
  mock.mountFirmware("x68k-cgrom", new Uint8Array(X68K_CGROM_SIZE_BYTES));
  mock.mountFirmware("x68k-scsi", new Uint8Array(X68K_SCSI_ROM_SIZE_BYTES));
  mock.clearFirmware("x68k-ipl");

  const mountedInBridge: string[] = [];
  const clearedInBridge: string[] = [];
  const hybrid = new WasmHybridCore(
    "x68k",
    new WebAssembly.Memory({ initial: 32, maximum: 40 }),
    makeBaseX68kBridge({
      mount_firmware: (k) => mountedInBridge.push(k),
      clear_firmware: (k) => clearedInBridge.push(k),
    }),
  );
  assert.throws(() => hybrid.mountFirmware("x68k-ipl", new Uint8Array(16)), /128 KiB/);
  assert.throws(() => hybrid.mountFirmware("x68k-cgrom", new Uint8Array(16)), /768 KiB/);
  assert.throws(() => hybrid.mountFirmware("x68k-scsi", new Uint8Array(16)), /8 KiB/);
  hybrid.mountFirmware("x68k-ipl", new Uint8Array(X68K_IPL_ROM_SIZE_BYTES));
  hybrid.mountFirmware("x68k-cgrom", new Uint8Array(X68K_CGROM_SIZE_BYTES));
  hybrid.mountFirmware("x68k-scsi", new Uint8Array(X68K_SCSI_ROM_SIZE_BYTES));
  hybrid.clearFirmware("x68k-scsi");
  assert.deepEqual(mountedInBridge, ["x68k-ipl", "x68k-cgrom", "x68k-scsi"]);
  assert.deepEqual(clearedInBridge, ["x68k-scsi"]);
});

test("X68000 JIS/Intl keyboard matrix ($01..$73), 2-button Bus Mouse, 2P Atari/6-btn/CyberStick pads & neutral MIT SVG touch controls", () => {
  assert.equal(X68K_KEYBOARD_ROWS, 15);
  assert.equal(X68K_KEYBOARD_COLS, 8);
  assert.equal(getX68kLayoutDisplayName("intl"), "International (QWERTY)");
  assert.equal(getX68kLayoutDisplayName("jis"), "Japanese (JIS)");
  assert.ok(getX68kLayoutHint("intl").includes("OPT.1"));
  assert.ok(getX68kLayoutHint("jis").includes("XF1"));

  // Scan-code <-> matrix coordinate bijectivity ($01..$73)
  const opt1 = mapKeyboardCodeToX68kMatrix("AltLeft", "intl")!;
  assert.equal(opt1.scanCode, 0x72);
  assert.equal(x68kMatrixToScanCode(opt1.row, opt1.col), 0x72);
  assert.deepEqual(x68kScanCodeToMatrix(0x73), mapKeyboardCodeToX68kMatrix("AltRight", "intl"));
  assert.equal(mapKeyboardCodeToX68kMatrix("Escape", "intl")?.scanCode, 0x01);
  assert.equal(mapKeyboardCodeToX68kMatrix("Enter", "intl")?.scanCode, 0x1d);
  assert.equal(mapKeyboardCodeToX68kMatrix("Space", "intl")?.scanCode, 0x35);
  assert.equal(mapKeyboardCodeToX68kMatrix("PageUp", "intl")?.scanCode, 0x38); // ROLL UP
  assert.equal(mapKeyboardCodeToX68kMatrix("PageDown", "intl")?.scanCode, 0x39); // ROLL DOWN
  assert.equal(mapKeyboardCodeToX68kMatrix("End", "intl")?.scanCode, 0x3a); // UNDO
  assert.equal(mapKeyboardCodeToX68kMatrix("Pause", "intl")?.scanCode, 0x61); // BREAK
  assert.equal(mapKeyboardCodeToX68kMatrix("PrintScreen", "intl")?.scanCode, 0x62); // COPY
  assert.equal(mapKeyboardCodeToX68kMatrix("F1", "intl")?.scanCode, 0x63);
  assert.equal(mapKeyboardCodeToX68kMatrix("F10", "intl")?.scanCode, 0x6c);

  // Intl vs JIS punctuation overrides
  assert.equal(mapKeyboardCodeToX68kMatrix("Backquote", "intl")?.scanCode, 0x1b); // '@'
  assert.equal(mapKeyboardCodeToX68kMatrix("BracketLeft", "intl")?.scanCode, 0x1c); // '['
  assert.equal(mapKeyboardCodeToX68kMatrix("BracketLeft", "jis")?.scanCode, 0x1b); // JIS '@'
  assert.equal(mapKeyboardCodeToX68kMatrix("BracketRight", "jis")?.scanCode, 0x1c); // JIS '['
  assert.equal(mapKeyboardCodeToX68kMatrix("Backslash", "jis")?.scanCode, 0x29); // JIS ']'
  assert.equal(mapKeyboardCodeToX68kMatrix("Backquote", "jis")?.scanCode, 0x60); // JIS 全角
  assert.equal(mapKeyboardCodeToX68kMatrix("NonConvert", "jis")?.scanCode, 0x55); // XF1
  assert.equal(mapKeyboardCodeToX68kMatrix("Convert", "jis")?.scanCode, 0x56); // XF2
  assert.equal(mapKeyboardCodeToX68kMatrix("KanaMode", "jis")?.scanCode, 0x57); // XF3
  assert.equal(isX68kMatrixKeyCode("KeyQ", "intl"), true);
  assert.equal(isX68kMatrixKeyCode("UnknownKey", "intl"), false);

  const matrix = new Uint8Array(16);
  writePressedCodesToX68kMatrix(["Escape", "AltLeft", "F1"], "intl", matrix);
  assert.equal((matrix[0]! & (1 << 1)) !== 0, true);
  assert.equal((matrix[14]! & (1 << 2)) !== 0, true);
  assert.equal((matrix[12]! & (1 << 3)) !== 0, true);

  // InputManager integration: passthrough, Capture ON, 2-button Bus Mouse, 2P pads + CyberStick analog
  const desc = createSystemDescriptor("x68k");
  const mgr = new InputManager(desc);
  assert.equal(mgr.hasKeyboardMatrix(), true);
  assert.equal(mgr.hasRelativePointer(), true);
  assert.equal(mgr.hasAnalogStick(), true);
  assert.equal(resolveGlobalShortcut("Space", true, false), null);
  assert.equal(resolveGlobalShortcut("KeyP", true, false), "toggle-pause");
  assert.ok(X68K_GAMEPLAY_PASSTHROUGH_CODES.has("AltLeft"));
  assert.ok(X68K_GAMEPLAY_PASSTHROUGH_CODES.has("Space"));

  // Capture OFF: passthrough keys reach matrix while 2P split keyboard drives P1 & P2 joypads
  mgr.setKeyState("AltLeft", true); // OPT.1 passthrough
  mgr.setKeyState("KeyX", true); // P1 A
  mgr.setKeyState("KeyO", true); // P2 A
  mgr.setPointerLockActive(true);
  mgr.accumulateRelativePointerDelta(18, -11);
  mgr.setRelativeMouseButton("left", true);
  mgr.setRelativeMouseButton("right", true);

  // Simulate 2P Web Gamepads (Port 0 CyberStick dual-axis + Port 1 6-button)
  const fakePads = [
    {
      buttons: Array.from({ length: 18 }, (_, i) => ({
        pressed: i === 0 || i === 17, // A + MODE
        value: i === 0 || i === 17 ? 1 : 0,
      })),
      axes: [0.8, -0.6, 0.5, -0.25],
    },
    {
      buttons: Array.from({ length: 16 }, (_, i) => ({
        pressed: i === 1 || i === 9, // B + START
        value: i === 1 || i === 9 ? 1 : 0,
      })),
      axes: [0, 0],
    },
  ];
  const packed = mgr.samplePacked(fakePads);
  assert.equal(packed.byteLength, INPUT_FRAME_BYTES);
  const frame = unpackInputFrame(packed);
  assert.equal(isMatrixKeyPressedInFrame(frame, opt1.row, opt1.col), true, "OPT.1 passthrough");
  assert.equal((frame.padButtons[0] & (PAD_BIT.A | PAD_BIT.MODE)) !== 0, true);
  assert.equal((frame.padButtons[1] & (PAD_BIT.A | PAD_BIT.B | PAD_BIT.START)) !== 0, true);
  assert.ok(frame.padAxes[0][AXIS_INDEX.LX] > 20000);
  assert.ok(frame.padAxes[0][AXIS_INDEX.LY] < -12000);
  assert.ok(frame.padAxes[0][AXIS_INDEX.RX] > 10000);
  assert.equal(frame.pointerX, 18);
  assert.equal(frame.pointerY, -11);
  assert.equal(frame.pointerButtons, 0x03);
  assert.equal(
    frame.pointerFlags & (POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE),
    POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE,
  );

  // Capture ON + JIS layout routes full typing exclusively to matrix & suppresses keyboard joypads
  mgr.setKeyboardLayout("jis");
  mgr.setKeyboardCapture(true);
  mgr.setKeyState("KeyQ", true);
  mgr.setKeyState("Backquote", true); // JIS 全角 ($60)
  const capFrame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(capFrame.keyboardLayout, KeyboardLayoutCode.Jis);
  assert.equal(capFrame.padButtons[0], 0);
  assert.equal(isMatrixKeyPressedInFrame(capFrame, 0x11 >>> 3, 0x11 & 7), true);
  assert.equal(isMatrixKeyPressedInFrame(capFrame, 0x60 >>> 3, 0x60 & 7), true);

  // Neutral MIT SVG touch controls for all 3 X68000 controller modes
  const atariLayout = deriveVirtualPadLayout(desc, { x68kJoypadMode: "atari-2btn" });
  assert.equal(atariLayout.actionButtons.length, 2);
  assert.equal(atariLayout.hasAnalogStick, false);

  const sixBtnLayout = deriveVirtualPadLayout(desc, { x68kJoypadMode: "6-button" });
  assert.equal(sixBtnLayout.actionButtons.length, 6);
  assert.ok(sixBtnLayout.centerButtons.includes("MODE"));
  // Verify zero button overlap in 6-button grid
  for (let i = 0; i < sixBtnLayout.actionButtons.length; i++) {
    for (let j = i + 1; j < sixBtnLayout.actionButtons.length; j++) {
      const a = sixBtnLayout.actionButtons[i]!;
      const b = sixBtnLayout.actionButtons[j]!;
      assert.ok(Math.hypot(a.cx - b.cx, a.cy - b.cy) >= a.r + b.r);
    }
  }

  const cyberLayout = deriveVirtualPadLayout(desc, { x68kJoypadMode: "cyberstick" });
  assert.equal(cyberLayout.hasAnalogStick, true);
  assert.equal(cyberLayout.hasRightAnalogStick, true);
  assert.equal(cyberLayout.hasShoulders, true);

  const svg6 = renderVirtualPadSvgMarkup(desc, { x68kJoypadMode: "6-button" });
  const svgCyber = renderVirtualPadSvgMarkup(desc, { x68kJoypadMode: "cyberstick" });
  assert.ok(svg6.includes("<svg"));
  assert.ok(svgCyber.includes('data-el="vpad-stick"'));
  assert.ok(svgCyber.includes('data-el="vpad-stick-right"'));
  // Strictly neutral MIT SVGs: zero vendor logos/trademarks
  for (const markup of [svg6, svgCyber]) {
    assert.equal(/sharp|sega|nintendo|sony|atari/i.test(markup), false);
  }
});

test("X68000 / X68030 24/32-bit Raw RAM/ROM cheats & MockCore('x68k') full lifecycle (layers, CRTC, WMLT, Rewind, WMOV v2)", () => {
  // Cheat hints & 24/32-bit parser
  const hint = getCheatFormatHint("x68k");
  const placeholder = getCheatPlaceholder("x68k");
  assert.ok(hint.includes("24-bit"));
  assert.ok(hint.includes("32-bit"));
  assert.ok(placeholder.includes("01000000"));

  const ram24 = parseCheatCode("001000:2:03E7", "Score", "x68k");
  assert.equal(ram24.kind, "ram-write");
  assert.equal(ram24.addr, 0x001000);
  assert.equal(ram24.size, 2);
  assert.equal(ram24.value, 0x03e7);

  const ram32 = parseCheatCode("01000010:4:DEADBEEF", "X68030 HighRAM", "x68k");
  assert.equal(ram32.kind, "ram-write");
  assert.equal(ram32.addr, 0x01000010);
  assert.equal(ram32.size, 4);
  assert.equal(ram32.value, 0xdeadbeef);

  const rom8 = parseCheatCode("ROM:FF0000:4E=71", "IPL Byte Patch", "x68k");
  assert.equal(rom8.kind, "rom-compare-replace");
  assert.equal(rom8.addr, 0xff0000);
  assert.equal(rom8.size, 1);
  assert.equal(rom8.value, 0x4e);
  assert.equal(rom8.compare, 0x71);

  const rom8Explicit = parseCheatCode("ROM:00FF0004:8:4E=75", "IPL 8-bit Explicit", "x68k");
  assert.equal(rom8Explicit.kind, "rom-compare-replace");
  assert.equal(rom8Explicit.addr, 0x00ff0004);
  assert.equal(rom8Explicit.size, 1);
  assert.equal(rom8Explicit.value, 0x4e);
  assert.equal(rom8Explicit.compare, 0x75);

  // Rust CheatKind::RomCompareReplace is strictly 8-bit — 16/32-bit ROM widths must be rejected
  assert.equal(validateCheatCode("ROM:00FF0004:2:4E71=4E75", "x68k").ok, false);
  assert.equal(validateCheatCode("ROM:00FF0004:16:4E71=4E75", "x68k").ok, false);
  assert.equal(validateCheatCode("ROM:00FF0004:4:12345678", "x68k").ok, false);
  assert.equal(validateCheatCode("NOT_A_VALID_CODE", "x68k").ok, false);

  // Shell-policy persisted config resolution
  assert.equal(X68K_CONFIG_STORAGE_KEY, "x68k-config");
  const resolved = resolveX68kRuntimeConfig({
    profile: "x68030",
    ramMb: 99,
    scanlines: true,
    joypadMode: "cyberstick",
    videoOptions: { ...DEFAULT_X68K_VIDEO_OPTIONS, textEnabled: false },
  });
  assert.equal(resolved.profile, "x68030");
  assert.equal(resolved.ramMb, 12);
  assert.equal(resolved.scanlines, true);
  assert.equal(resolved.joypadMode, "cyberstick");
  assert.equal(resolved.videoOptions.textEnabled, false);

  // MockCore('x68k') dynamic CRTC resolutions + visual layer toggles + 32-bit Raw cheat + WMLT + Rewind + WMOV v2
  const core = new MockCore("x68k");
  assert.equal(core.descriptor.id, SystemId.X68k);

  const input = createEmptyInputFrame();
  input.padButtons[0] = PAD_BIT.RIGHT | PAD_BIT.A;
  const packed = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(input, packed);

  // Verify all 4 dynamic CRTC resolutions render exact RGBA dimensions
  for (const [w, h] of X68K_CRTC_RESOLUTIONS) {
    core.setX68kResolution(w, h, h === 512 && w === 768 ? "even" : "progressive");
    core.runFrame(packed);
    const surf = core.getVideoSurface(0);
    assert.equal(surf.width, w);
    assert.equal(surf.height, h);
    assert.equal(surf.pixels.byteLength, w * h * 4);
  }

  // Layer toggles produce deterministic distinct pixels
  core.setX68kResolution(512, 512, "progressive");
  core.setX68kVideoOptions({ ...DEFAULT_X68K_VIDEO_OPTIONS });
  core.runFrame(packed);
  const allLayers = new Uint8Array(core.getVideoSurface(0).pixels);

  core.setX68kVideoOptions({
    textEnabled: false,
    gvramEnabled: false,
    spritesEnabled: false,
    bgEnabled: false,
    extendedSpriteLimit: false,
  });
  core.runFrame(packed);
  const noLayers = new Uint8Array(core.getVideoSurface(0).pixels);
  let diffPixels = 0;
  for (let i = 0; i < allLayers.length; i++) {
    if (allLayers[i] !== noLayers[i]) {
      diffPixels++;
      break;
    }
  }
  assert.ok(diffPixels > 0, "Disabling all CRTC/Cynthia video layers must alter rendered pixels");

  // Apply 32-bit X68030 Raw RAM cheat live
  core.syncCheats([ram32]);
  core.runFrame(packed);
  const ramSlice = core.readRam(0x10, 4);
  assert.deepEqual(Array.from(ramSlice), [0xef, 0xbe, 0xad, 0xde]);

  // WMLT SaveState + RewindBuffer + WMOV v2 round-trip with SystemId.X68k (= 13)
  const rw = new RewindBuffer(8, 1);
  const states: Uint8Array[] = [];
  for (let i = 0; i < 4; i++) {
    core.runFrame(packed);
    const st = core.saveState();
    const hdr = decodeWmlt(st);
    assert.equal(hdr.systemId, SystemId.X68k);
    states.push(st);
    rw.push(st);
  }
  assert.deepEqual(rw.pop(1), states[2]);

  const wmov = encodeWmov({
    systemId: SystemId.X68k,
    flags: 0,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: states[0]!,
    frames: [packed, packed, packed],
  });
  const decodedMovie = decodeWmov(wmov);
  assert.equal(decodedMovie.systemId, SystemId.X68k);
  assert.equal(decodedMovie.frames.length, 3);
  assert.deepEqual(decodedMovie.frames[0], packed);
});
