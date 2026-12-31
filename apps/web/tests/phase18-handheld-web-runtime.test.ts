// SPDX-License-Identifier: MIT
// Comprehensive Phase 18 Wave 1 Handheld Systems Web Runtime test suite:
// - Bandai WonderSwan / Color (`ws`, SystemId = 20)
// - SNK Neo Geo Pocket / Color (`ngp`, SystemId = 21)
// - Nintendo Virtual Boy (`vb`, SystemId = 22)
// Covers locked contracts: SystemIds, SystemDescriptors (2D supportsGpu3d = false),
// package.json (dependencies: {}, build:wasm:{ws,ngp,vb}), button bitmasks & Gamepad Right
// Stick -> VB R-Pad, WS 90° CCW TATE input rotation (MockCore-only, zero double-rotation),
// calibrated viewports (224x144 <-> 144x224, 160x152, 384x224 <-> 768x224 SBS 3D),
// media auto-detect & OPFS persistence, optional BYO firmware validation & HLE badges,
// WasmHybridCore atomic setters & rewindBufferedFrames sync, LocalServerCore config & firmware
// forwarding, Raw RAM cheat decoders, neutral MIT SVG touch overlays, and MockCore lifecycles.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  getCheatFormatHint,
  getCheatPlaceholder,
  NgpCheatDecoder,
  parseCheatCode,
  VbCheatDecoder,
  WsCheatDecoder,
} from "../src/abi/cheats.js";
import {
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  NGP_BUTTON_BITS,
  packInputFrame,
  padButtonBit,
  unpackInputFrame,
  VB_BUTTON_BITS,
  WS_BUTTON_BITS,
} from "../src/abi/input-frame.js";
import { createSystemDescriptor, MockCore } from "../src/abi/mock-core.js";
import { decodeWmov, encodeWmov, RewindBuffer } from "../src/abi/rewind-and-containers.js";
import {
  DEFAULT_CPS_RUNTIME_CONFIG,
  DEFAULT_DC_RUNTIME_CONFIG,
  DEFAULT_GB_RUNTIME_CONFIG,
  DEFAULT_MD_RUNTIME_CONFIG,
  DEFAULT_N64_RUNTIME_CONFIG,
  DEFAULT_NDS_RUNTIME_CONFIG,
  DEFAULT_NGP_RUNTIME_CONFIG,
  DEFAULT_PSP_RUNTIME_CONFIG,
  DEFAULT_PSX_RUNTIME_CONFIG,
  DEFAULT_SATURN_RUNTIME_CONFIG,
  DEFAULT_SNES_RUNTIME_CONFIG,
  DEFAULT_VB_RUNTIME_CONFIG,
  DEFAULT_WS_RUNTIME_CONFIG,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  detectSystemFromMedia,
  NGP_BIOS_SIZE_BYTES,
  NGP_DISPLAY_HEIGHT,
  NGP_DISPLAY_WIDTH,
  NGP_FPS,
  NGP_MEDIA_SLOT,
  SYSTEM_SLUGS,
  SystemId,
  systemIdFromSlug,
  systemSlugFromId,
  VB_DISPLAY_HEIGHT,
  VB_DISPLAY_MAX_WIDTH,
  VB_DISPLAY_WIDTH,
  VB_FPS,
  VB_MEDIA_SLOT,
  VB_SBS_DISPLAY_WIDTH,
  VB_SRAM_DEFAULT_SIZE_BYTES,
  WS_BOOT_COLOR_SIZE_BYTES,
  WS_BOOT_MONO_SIZE_BYTES,
  WS_DISPLAY_HEIGHT,
  WS_DISPLAY_MAX_HEIGHT,
  WS_DISPLAY_MAX_WIDTH,
  WS_DISPLAY_WIDTH,
  WS_FPS,
  WS_MEDIA_SLOT,
  WS_SRAM_DEFAULT_SIZE_BYTES,
  WS_TATE_DISPLAY_HEIGHT,
  WS_TATE_DISPLAY_WIDTH,
  type NgpRuntimeConfig,
  type VbRuntimeConfig,
  type WsRuntimeConfig,
} from "../src/abi/types.js";
import { WasmHybridCore, type WasmBridgeMachineInstance } from "../src/abi/wasm-loader.js";
import { InputManager, type GamepadLike } from "../src/input/input-manager.js";
import {
  deriveVirtualPadLayout,
  renderVirtualPadSvgMarkup,
} from "../src/input/virtual-pad-svg.js";
import {
  compositeVbStereoPixel,
  computeDisplayViewport,
  createCalibrationForSystem,
  describeNgpDisplayMode,
  describeVbDisplayMode,
  describeWsDisplayMode,
  resolveNgpMonoPaletteRgb,
  resolveVbDisplayDimensions,
  resolveWsDisplayDimensions,
  resolveWsMonoPaletteRgb,
} from "../src/renderer/calibration.js";
import {
  LocalServerCore,
  type ServerWebSocketLike,
} from "../src/server/local-server-core.js";
import {
  computeServerDisplayRect,
  ServerVideoPresenter,
  type ServerCanvas2DLike,
  type ServerCanvasLike,
} from "../src/server/lz4-tile-decoder.js";
import {
  decodeServerMessage,
  encodeAuthOk,
  encodeControlResp,
  ServerMsgType,
  ServerVideoCodec,
} from "../src/server/protocol.js";
import { DebouncedFlushController } from "../src/storage/debounced-flush.js";
import { OpfsLockManager } from "../src/storage/opfs-lock.js";
import {
  createFormattedNgpFlashSave,
  createFormattedVbSram,
  createFormattedWsSram,
  getNgpFirmwareSlotHint,
  getWsFirmwareSlotHint,
  inspectNgpCartridgeHeader,
  inspectVbCartridgeHeader,
  inspectWsCartridgeHeader,
  OpfsStore,
  validateNgpFirmwareBytes,
  validateWsFirmwareBytes,
} from "../src/storage/opfs-store.js";
import {
  formatNgpFirmwareStatus,
  formatWsFirmwareStatus,
  getFirmwareSlotSizeHint,
  getNgpFirmwareSlots,
  getWsFirmwareSlots,
  NGP_HLE_BIOS_BADGE,
  WS_DIRECT_BOOT_BADGE,
} from "../src/ui/firmware-registry.js";
import {
  buildNgpServerConfigPayload,
  buildVbServerConfigPayload,
  buildWsServerConfigPayload,
  hasPrimaryMountedMedia,
  isDedicatedSaveNamespaceMediaSlot,
  mountServerFirmwareWithOpfsCleanup,
  NGP_CONFIG_STORAGE_KEY,
  ngpFlashFilename,
  resolveBatteryFlushFilename,
  resolveNgpRuntimeConfig,
  resolveSystemCalibrationConfig,
  resolveVbRuntimeConfig,
  resolveWsRuntimeConfig,
  shouldFlushMediaSlotInBatteryPass,
  shouldKeepActiveSystemForSharedOpticalMedia,
  shouldLoadPerGameBatteryFileOnMediaMount,
  VB_CONFIG_STORAGE_KEY,
  VB_DIRECT_BOOT_BADGE,
  vbSramFilename,
  WS_CONFIG_STORAGE_KEY,
  wsSramFilename,
} from "../src/ui/shell-policy.js";
import {
  dispatchNgpControlMessage,
  getNgpRuntimeConfig,
  normalizeNgpRuntimeConfig,
  recommendedNgpRewindStride,
} from "../src/worker/ngp-control.js";
import {
  dispatchVbControlMessage,
  getVbRuntimeConfig,
  normalizeVbRuntimeConfig,
  recommendedVbRewindStride,
} from "../src/worker/vb-control.js";
import {
  dispatchWsControlMessage,
  getWsRuntimeConfig,
  normalizeWsRuntimeConfig,
  recommendedWsRewindStride,
  resolveWsEffectiveVertical,
  rotateWsInputBits,
} from "../src/worker/ws-control.js";

function makeBaseBridge(
  displayName: string,
  width: number,
  height: number,
  overrides: Partial<WasmBridgeMachineInstance> = {},
): WasmBridgeMachineInstance {
  let frame = 0n;
  let rewindMemBytes = 0;
  return {
    descriptor_json: () => JSON.stringify({ display_name: displayName }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: (displayId?: number) => ((displayId ?? 0) === 0 ? 16384 : 0),
    video_buffer_len: (displayId?: number) => ((displayId ?? 0) === 0 ? width * height * 4 : 0),
    video_width: (displayId?: number) => ((displayId ?? 0) === 0 ? width : 0),
    video_height: (displayId?: number) => ((displayId ?? 0) === 0 ? height : 0),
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
      rewindMemBytes += 4096;
      return 800;
    },
    reset: () => {
      rewindMemBytes = 0;
    },
    mount_media: () => {
      rewindMemBytes = 0;
    },
    eject_media: () => {
      rewindMemBytes = 0;
    },
    mount_firmware: () => {
      rewindMemBytes = 0;
    },
    clear_firmware: () => {
      rewindMemBytes = 0;
    },
    export_media: () => new Uint8Array(0),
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
    rewind_memory_bytes: () => rewindMemBytes,
    start_movie_recording: () => {},
    stop_movie_recording: () => new Uint8Array(0),
    load_movie: () => BigInt(0),
    stop_movie_playback: () => {},
    debug_memory_regions_json: () => JSON.stringify([{ id: 0, name: "RAM", size: 65536 }]),
    debug_read_memory: (_r: number, _off: number, len: number) => new Uint8Array(len),
    debug_write_memory: (_r: number, _off: number, data: Uint8Array) => data.byteLength,
    ...overrides,
  };
}

function makeFakeCanvas(): ServerCanvasLike {
  const ctx: ServerCanvas2DLike = {
    imageSmoothingEnabled: true,
    createImageData: (w, h) =>
      ({
        width: w,
        height: h,
        data: new Uint8ClampedArray(w * h * 4),
        colorSpace: "srgb",
      }) as ImageData,
    putImageData: () => {},
    drawImage: () => {},
  };
  return {
    width: 0,
    height: 0,
    style: { width: "", height: "" },
    getContext: () => ctx,
  };
}

function makeStandardGamepad(
  pressedIndices: readonly number[],
  axes: readonly number[] = [0, 0, 0, 0],
): GamepadLike {
  const pressedSet = new Set(pressedIndices);
  const buttons = Array.from({ length: 16 }, (_, i) => ({
    pressed: pressedSet.has(i),
    value: pressedSet.has(i) ? 1 : 0,
  }));
  return { buttons, axes };
}

function packToNewBuf(state: ReturnType<typeof createEmptyInputFrame>): Uint8Array {
  const buf = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(state, buf, 0);
  return buf;
}

test("Phase 18 SystemIds (20=ws, 21=ngp, 22=vb), SystemDescriptors (2D), package.json & public/wasm/README", () => {
  assert.equal(SystemId.Ws, 20);
  assert.equal(SystemId.Ngp, 21);
  assert.equal(SystemId.Vb, 22);
  assert.equal(systemIdFromSlug("ws"), SystemId.Ws);
  assert.equal(systemIdFromSlug("ngp"), SystemId.Ngp);
  assert.equal(systemIdFromSlug("vb"), SystemId.Vb);
  assert.equal(systemSlugFromId(SystemId.Ws), "ws");
  assert.equal(systemSlugFromId(SystemId.Ngp), "ngp");
  assert.equal(systemSlugFromId(SystemId.Vb), "vb");
  assert.ok(SYSTEM_SLUGS.includes("ws"));
  assert.ok(SYSTEM_SLUGS.includes("ngp"));
  assert.ok(SYSTEM_SLUGS.includes("vb"));

  // 1. WonderSwan / Color descriptor
  const wsDesc = createSystemDescriptor("ws");
  assert.equal(wsDesc.slug, "ws");
  assert.equal(wsDesc.id, 20);
  assert.equal(wsDesc.supportsGpu3d, false);
  assert.equal(wsDesc.nativeFpsNum, 3_072_000);
  assert.equal(wsDesc.nativeFpsDen, 40_704);
  assert.ok(Math.abs(WS_FPS.num / WS_FPS.den - 75.4717) < 0.0005);
  assert.equal(wsDesc.displays[0]?.maxWidth, WS_DISPLAY_MAX_WIDTH);
  assert.equal(wsDesc.displays[0]?.maxHeight, WS_DISPLAY_MAX_HEIGHT);
  assert.equal(wsDesc.mediaSlots.length, 2);
  assert.equal(wsDesc.mediaSlots[0]?.slotId, WS_MEDIA_SLOT.CART);
  assert.deepEqual(wsDesc.mediaSlots[0]?.extensions, [".ws", ".wsc", ".bin", ".rom"]);
  assert.equal(wsDesc.mediaSlots[1]?.slotId, WS_MEDIA_SLOT.SRAM);
  assert.equal(wsDesc.mediaSlots[1]?.writable, true);
  assert.deepEqual(wsDesc.mediaSlots[1]?.extensions, [".sav", ".srm", ".eep", ".rtc"]);
  assert.equal(wsDesc.firmwareSlots.length, 1);
  assert.equal(wsDesc.firmwareSlots[0]?.key, "ws-boot");
  assert.equal(wsDesc.firmwareSlots[0]?.required, false);
  assert.equal(wsDesc.firmwareSlots[0]?.hleAvailable, true);

  // 2. Neo Geo Pocket / Color descriptor
  const ngpDesc = createSystemDescriptor("ngp");
  assert.equal(ngpDesc.slug, "ngp");
  assert.equal(ngpDesc.id, 21);
  assert.equal(ngpDesc.supportsGpu3d, false);
  assert.equal(ngpDesc.nativeFpsNum, 6_144_000);
  assert.equal(ngpDesc.nativeFpsDen, 102_485);
  assert.ok(Math.abs(NGP_FPS.num / NGP_FPS.den - 59.9502) < 0.0005);
  assert.equal(ngpDesc.displays[0]?.maxWidth, NGP_DISPLAY_WIDTH);
  assert.equal(ngpDesc.displays[0]?.maxHeight, NGP_DISPLAY_HEIGHT);
  assert.equal(ngpDesc.mediaSlots.length, 2);
  assert.equal(ngpDesc.mediaSlots[0]?.slotId, NGP_MEDIA_SLOT.CART);
  assert.deepEqual(ngpDesc.mediaSlots[0]?.extensions, [".ngp", ".ngc", ".npc"]);
  assert.equal(ngpDesc.mediaSlots[1]?.slotId, NGP_MEDIA_SLOT.FLASH);
  assert.equal(ngpDesc.mediaSlots[1]?.writable, true);
  assert.deepEqual(ngpDesc.mediaSlots[1]?.extensions, [".ngf", ".sav", ".fla"]);
  assert.equal(ngpDesc.firmwareSlots.length, 1);
  assert.equal(ngpDesc.firmwareSlots[0]?.key, "ngp-bios");
  assert.equal(ngpDesc.firmwareSlots[0]?.required, false);
  assert.equal(ngpDesc.firmwareSlots[0]?.hleAvailable, true);

  // 3. Virtual Boy descriptor
  const vbDesc = createSystemDescriptor("vb");
  assert.equal(vbDesc.slug, "vb");
  assert.equal(vbDesc.id, 22);
  assert.equal(vbDesc.supportsGpu3d, false);
  assert.equal(vbDesc.nativeFpsNum, 20_000_000);
  assert.equal(vbDesc.nativeFpsDen, 397_840);
  assert.ok(Math.abs(VB_FPS.num / VB_FPS.den - 50.2715) < 0.0005);
  assert.equal(vbDesc.displays[0]?.maxWidth, VB_DISPLAY_MAX_WIDTH);
  assert.equal(vbDesc.displays[0]?.maxHeight, VB_DISPLAY_HEIGHT);
  assert.equal(vbDesc.mediaSlots.length, 2);
  assert.equal(vbDesc.mediaSlots[0]?.slotId, VB_MEDIA_SLOT.CART);
  assert.deepEqual(vbDesc.mediaSlots[0]?.extensions, [".vb", ".vboy", ".bin"]);
  assert.equal(vbDesc.mediaSlots[1]?.slotId, VB_MEDIA_SLOT.SRAM);
  assert.equal(vbDesc.mediaSlots[1]?.writable, true);
  assert.deepEqual(vbDesc.mediaSlots[1]?.extensions, [".sav", ".srm"]);
  assert.equal(vbDesc.firmwareSlots.length, 0);

  // 4. package.json preserves dependencies: {} and declares build:wasm:{ws,ngp,vb}
  const pkg = JSON.parse(readFileSync(resolve(process.cwd(), "package.json"), "utf8")) as {
    dependencies?: Record<string, string>;
    scripts?: Record<string, string>;
  };
  assert.deepEqual(pkg.dependencies ?? {}, {});
  assert.ok(pkg.scripts?.["build:wasm:ws"]?.includes("wasmulator-ws.wasm"));
  assert.ok(pkg.scripts?.["build:wasm:ngp"]?.includes("wasmulator-ngp.wasm"));
  assert.ok(pkg.scripts?.["build:wasm:vb"]?.includes("wasmulator-vb.wasm"));

  // 5. public/wasm/README.md lists all three WASM bundles
  const wasmReadme = readFileSync(resolve(process.cwd(), "public/wasm/README.md"), "utf8");
  assert.ok(wasmReadme.includes("wasmulator-ws.wasm"));
  assert.ok(wasmReadme.includes("wasmulator-ngp.wasm"));
  assert.ok(wasmReadme.includes("wasmulator-vb.wasm"));
});

test("Locked WS/NGP/VB button bitmasks, zero-collision keys, Gamepad Right Stick -> VB R-Pad & WS rotateWsInputBits", () => {
  // 1. Locked bit positions
  assert.equal(WS_BUTTON_BITS.X1, 1 << 0);
  assert.equal(WS_BUTTON_BITS.X2, 1 << 1);
  assert.equal(WS_BUTTON_BITS.X3, 1 << 2);
  assert.equal(WS_BUTTON_BITS.X4, 1 << 3);
  assert.equal(WS_BUTTON_BITS.Y1, 1 << 4);
  assert.equal(WS_BUTTON_BITS.Y2, 1 << 5);
  assert.equal(WS_BUTTON_BITS.Y3, 1 << 6);
  assert.equal(WS_BUTTON_BITS.Y4, 1 << 7);
  assert.equal(WS_BUTTON_BITS.A, 1 << 8);
  assert.equal(WS_BUTTON_BITS.B, 1 << 9);
  assert.equal(WS_BUTTON_BITS.START, 1 << 10);
  assert.equal(padButtonBit("X1", "ws"), 1 << 0);
  assert.equal(padButtonBit("Y4", "ws"), 1 << 7);
  assert.equal(padButtonBit("START", "ws"), 1 << 10);

  assert.equal(NGP_BUTTON_BITS.UP, 1 << 0);
  assert.equal(NGP_BUTTON_BITS.DOWN, 1 << 1);
  assert.equal(NGP_BUTTON_BITS.LEFT, 1 << 2);
  assert.equal(NGP_BUTTON_BITS.RIGHT, 1 << 3);
  assert.equal(NGP_BUTTON_BITS.A, 1 << 4);
  assert.equal(NGP_BUTTON_BITS.B, 1 << 5);
  assert.equal(NGP_BUTTON_BITS.OPTION, 1 << 6);
  assert.equal(padButtonBit("OPTION", "ngp"), 1 << 6);

  assert.equal(VB_BUTTON_BITS.L_UP, 1 << 0);
  assert.equal(VB_BUTTON_BITS.L_DOWN, 1 << 1);
  assert.equal(VB_BUTTON_BITS.L_LEFT, 1 << 2);
  assert.equal(VB_BUTTON_BITS.L_RIGHT, 1 << 3);
  assert.equal(VB_BUTTON_BITS.R_UP, 1 << 4);
  assert.equal(VB_BUTTON_BITS.R_DOWN, 1 << 5);
  assert.equal(VB_BUTTON_BITS.R_LEFT, 1 << 6);
  assert.equal(VB_BUTTON_BITS.R_RIGHT, 1 << 7);
  assert.equal(VB_BUTTON_BITS.A, 1 << 8);
  assert.equal(VB_BUTTON_BITS.B, 1 << 9);
  assert.equal(VB_BUTTON_BITS.L, 1 << 10);
  assert.equal(VB_BUTTON_BITS.R, 1 << 11);
  assert.equal(VB_BUTTON_BITS.START, 1 << 12);
  assert.equal(VB_BUTTON_BITS.SELECT, 1 << 13);
  assert.equal(padButtonBit("R_RIGHT", "vb"), 1 << 7);
  assert.equal(padButtonBit("SELECT", "vb"), 1 << 13);

  // 2. Collision-free keyboard bindings for all 3 systems
  for (const slug of ["ws", "ngp", "vb"] as const) {
    const im = new InputManager(createSystemDescriptor(slug));
    const port0 = im.getBindings().ports[0] ?? {};
    const keys = Object.values(port0);
    assert.equal(new Set(keys).size, keys.length, `Duplicate default keys in ${slug}`);
  }

  // 3. W3C Gamepad polling: WS (D-Pad/LStick -> X1..X4, RStick -> Y1..Y4, A/B/START)
  const wsInput = new InputManager(createSystemDescriptor("ws"));
  const wsFrame = unpackInputFrame(
    wsInput.samplePacked([makeStandardGamepad([0, 1, 9, 12, 15], [0, 0, 0.9, -0.9])]),
  );
  assert.equal(
    wsFrame.padButtons[0],
    WS_BUTTON_BITS.A |
      WS_BUTTON_BITS.B |
      WS_BUTTON_BITS.START |
      WS_BUTTON_BITS.X1 |
      WS_BUTTON_BITS.X2 |
      WS_BUTTON_BITS.Y1 |
      WS_BUTTON_BITS.Y2,
  );

  // 4. W3C Gamepad polling: NGP (D-Pad + A/B/Option)
  const ngpInput = new InputManager(createSystemDescriptor("ngp"));
  const ngpFrame = unpackInputFrame(
    ngpInput.samplePacked([makeStandardGamepad([0, 1, 9, 13, 14], [0, 0, 0, 0])]),
  );
  assert.equal(
    ngpFrame.padButtons[0],
    NGP_BUTTON_BITS.A |
      NGP_BUTTON_BITS.B |
      NGP_BUTTON_BITS.OPTION |
      NGP_BUTTON_BITS.DOWN |
      NGP_BUTTON_BITS.LEFT,
  );

  // 5. W3C Gamepad polling: Virtual Boy Right Analog Stick (axes[2]/axes[3]) -> R-Pad!
  const vbInput = new InputManager(createSystemDescriptor("vb"));
  const vbFrameUpRight = unpackInputFrame(
    vbInput.samplePacked([makeStandardGamepad([0, 4, 8, 12], [0, 0, 0.85, -0.85])]),
  );
  assert.equal(
    vbFrameUpRight.padButtons[0],
    VB_BUTTON_BITS.A |
      VB_BUTTON_BITS.L |
      VB_BUTTON_BITS.SELECT |
      VB_BUTTON_BITS.L_UP |
      VB_BUTTON_BITS.R_UP |
      VB_BUTTON_BITS.R_RIGHT,
  );
  const vbFrameDownLeft = unpackInputFrame(
    vbInput.samplePacked([makeStandardGamepad([1, 5, 9], [-0.9, 0.9, -0.9, 0.9])]),
  );
  assert.equal(
    vbFrameDownLeft.padButtons[0],
    VB_BUTTON_BITS.B |
      VB_BUTTON_BITS.R |
      VB_BUTTON_BITS.START |
      VB_BUTTON_BITS.L_DOWN |
      VB_BUTTON_BITS.L_LEFT |
      VB_BUTTON_BITS.R_DOWN |
      VB_BUTTON_BITS.R_LEFT,
  );

  // 6. Locked rotateWsInputBits true 90° CCW permutation (and zero-rotation when horizontal or disabled)
  const preserved = WS_BUTTON_BITS.A | WS_BUTTON_BITS.B | WS_BUTTON_BITS.START;
  assert.equal(rotateWsInputBits(WS_BUTTON_BITS.X1 | preserved, false, true), WS_BUTTON_BITS.X1 | preserved);
  assert.equal(rotateWsInputBits(WS_BUTTON_BITS.X1 | preserved, true, false), WS_BUTTON_BITS.X1 | preserved);
  assert.equal(rotateWsInputBits(WS_BUTTON_BITS.X1 | preserved, true, true), WS_BUTTON_BITS.Y2 | preserved);
  assert.equal(rotateWsInputBits(WS_BUTTON_BITS.X2 | preserved, true, true), WS_BUTTON_BITS.Y3 | preserved);
  assert.equal(rotateWsInputBits(WS_BUTTON_BITS.X3 | preserved, true, true), WS_BUTTON_BITS.Y4 | preserved);
  assert.equal(rotateWsInputBits(WS_BUTTON_BITS.X4 | preserved, true, true), WS_BUTTON_BITS.Y1 | preserved);
  assert.equal(rotateWsInputBits(WS_BUTTON_BITS.Y1 | preserved, true, true), WS_BUTTON_BITS.X2 | preserved);
  assert.equal(rotateWsInputBits(WS_BUTTON_BITS.Y2 | preserved, true, true), WS_BUTTON_BITS.X3 | preserved);
  assert.equal(rotateWsInputBits(WS_BUTTON_BITS.Y3 | preserved, true, true), WS_BUTTON_BITS.X4 | preserved);
  assert.equal(rotateWsInputBits(WS_BUTTON_BITS.Y4 | preserved, true, true), WS_BUTTON_BITS.X1 | preserved);
  // True 90° CCW dual-pad permutation has order 4 (2× = 180° opposite on same pad, 4× = identity)
  let stepped = WS_BUTTON_BITS.X1 | WS_BUTTON_BITS.Y2 | preserved;
  stepped = rotateWsInputBits(stepped, true, true);
  assert.equal(stepped, WS_BUTTON_BITS.Y2 | WS_BUTTON_BITS.X3 | preserved);
  stepped = rotateWsInputBits(stepped, true, true);
  assert.equal(stepped, WS_BUTTON_BITS.X3 | WS_BUTTON_BITS.Y4 | preserved);
  stepped = rotateWsInputBits(stepped, true, true);
  assert.equal(stepped, WS_BUTTON_BITS.Y4 | WS_BUTTON_BITS.X1 | preserved);
  stepped = rotateWsInputBits(stepped, true, true);
  assert.equal(stepped, WS_BUTTON_BITS.X1 | WS_BUTTON_BITS.Y2 | preserved);

  // 7. Verify InputManager & LocalServerCore NEVER call rotateWsInputBits (zero double-rotation)
  const inputMgrSrc = readFileSync(resolve(process.cwd(), "src/input/input-manager.ts"), "utf8");
  const serverCoreSrc = readFileSync(
    resolve(process.cwd(), "src/server/local-server-core.ts"),
    "utf8",
  );
  assert.equal(inputMgrSrc.includes("rotateWsInputBits"), false);
  assert.equal(serverCoreSrc.includes("rotateWsInputBits"), false);
});

test("Display calibration & LocalServer calibrated viewports (224x144 <-> 144x224, 160x152, 384x224 <-> 768x224)", () => {
  // 1. Calibration defaults: 1:1 PAR, no overscan crop, GPU shader lcdColorCorrection=false (core handles it)
  const wsCal = createCalibrationForSystem("ws");
  const ngpCal = createCalibrationForSystem("ngp");
  const vbCal = createCalibrationForSystem("vb");
  assert.equal(wsCal.parMode, "1:1");
  assert.equal(wsCal.overscanCrop, false);
  assert.equal(wsCal.lcdColorCorrection, false);
  assert.equal(ngpCal.parMode, "1:1");
  assert.equal(ngpCal.overscanCrop, false);
  assert.equal(ngpCal.lcdColorCorrection, false);
  assert.equal(vbCal.parMode, "1:1");
  assert.equal(vbCal.overscanCrop, false);
  assert.equal(vbCal.lcdColorCorrection, false);

  // 2. Dimension resolvers
  assert.deepEqual(resolveWsDisplayDimensions("horizontal", true), {
    width: WS_DISPLAY_WIDTH,
    height: WS_DISPLAY_HEIGHT,
    aspectLabel: "14:9",
    isVertical: false,
  });
  assert.deepEqual(resolveWsDisplayDimensions("vertical", false), {
    width: WS_TATE_DISPLAY_WIDTH,
    height: WS_TATE_DISPLAY_HEIGHT,
    aspectLabel: "9:14",
    isVertical: true,
  });
  assert.deepEqual(resolveWsDisplayDimensions("auto", true), {
    width: 144,
    height: 224,
    aspectLabel: "9:14",
    isVertical: true,
  });
  assert.deepEqual(resolveVbDisplayDimensions("anaglyph-red-cyan"), {
    width: VB_DISPLAY_WIDTH,
    height: VB_DISPLAY_HEIGHT,
    aspectLabel: "12:7",
    isSbs3d: false,
  });
  assert.deepEqual(resolveVbDisplayDimensions("sbs-3d"), {
    width: VB_SBS_DISPLAY_WIDTH,
    height: VB_DISPLAY_HEIGHT,
    aspectLabel: "24:7",
    isSbs3d: true,
  });

  // 3. Exact DAR across computeDisplayViewport and LocalServer computeServerDisplayRect
  const wsHorizVp = computeDisplayViewport(1000, 1000, 224, 144, wsCal);
  assert.ok(Math.abs(wsHorizVp.width / wsHorizVp.height - 224 / 144) < 0.01);
  const wsVertVp = computeDisplayViewport(1000, 1000, 144, 224, wsCal);
  assert.ok(Math.abs(wsVertVp.width / wsVertVp.height - 144 / 224) < 0.01);
  const ngpVp = computeDisplayViewport(1000, 1000, 160, 152, ngpCal);
  assert.ok(Math.abs(ngpVp.width / ngpVp.height - 160 / 152) < 0.01);
  const vb2dVp = computeDisplayViewport(1000, 1000, 384, 224, vbCal);
  assert.ok(Math.abs(vb2dVp.width / vb2dVp.height - 384 / 224) < 0.01);
  const vbSbsVp = computeDisplayViewport(1000, 1000, 768, 224, vbCal);
  assert.ok(Math.abs(vbSbsVp.width / vbSbsVp.height - 768 / 224) < 0.01);

  const serverWsVert = computeServerDisplayRect(900, 900, 144, 224, wsCal, 1);
  assert.ok(Math.abs(serverWsVert.widthPx / serverWsVert.heightPx - 9 / 14) < 0.01);
  const serverNgp = computeServerDisplayRect(900, 900, 160, 152, ngpCal, 1);
  assert.ok(Math.abs(serverNgp.widthPx / serverNgp.heightPx - 20 / 19) < 0.01);
  const serverVbSbs = computeServerDisplayRect(900, 900, 768, 224, vbCal, 1);
  assert.ok(Math.abs(serverVbSbs.widthPx / serverVbSbs.heightPx - 24 / 7) < 0.01);

  // Verify ServerVideoPresenter resizes live when VB switches 384x224 -> 768x224
  const canvas = makeFakeCanvas();
  const presenter = new ServerVideoPresenter({ primaryCanvas: canvas });
  presenter.setDisplayCalibration(vbCal, 960, 540, 1);
  presenter.presentPacket({
    displayId: 0,
    codec: ServerVideoCodec.RawRgba,
    keyframe: true,
    width: 384,
    height: 224,
    frameSeq: 1,
    tileCount: 0,
    tileSize: 32,
    uncompressedLen: 384 * 224 * 4,
    payload: new Uint8Array(384 * 224 * 4),
  });
  assert.equal(canvas.width, 384);
  presenter.presentPacket({
    displayId: 0,
    codec: ServerVideoCodec.RawRgba,
    keyframe: true,
    width: 768,
    height: 224,
    frameSeq: 2,
    tileCount: 0,
    tileSize: 32,
    uncompressedLen: 768 * 224 * 4,
    payload: new Uint8Array(768 * 224 * 4),
  });
  assert.equal(canvas.width, 768);
  assert.equal(canvas.height, 224);

  // 4. Mono palettes, VB stereo pixel compositor & display mode descriptors
  assert.equal(resolveWsMonoPaletteRgb("classic").length, 8);
  assert.equal(resolveWsMonoPaletteRgb("grayscale").length, 8);
  assert.equal(resolveWsMonoPaletteRgb("amber").length, 8);
  assert.equal(resolveNgpMonoPaletteRgb("grayscale").length, 8);
  assert.equal(resolveNgpMonoPaletteRgb("k1ge-green").length, 8);
  assert.equal(resolveNgpMonoPaletteRgb("k1ge-amber").length, 8);
  assert.equal(resolveNgpMonoPaletteRgb("k1ge-red").length, 8);

  assert.deepEqual(compositeVbStereoPixel(200, 100, "anaglyph-red-cyan", "left", 0), [200, 100, 100]);
  assert.deepEqual(compositeVbStereoPixel(200, 100, "anaglyph-red-blue", "left", 0), [200, 0, 100]);
  assert.deepEqual(compositeVbStereoPixel(200, 100, "2d-red", "left", 0), [200, 0, 0]);
  assert.deepEqual(compositeVbStereoPixel(200, 100, "2d-red", "right", 0), [100, 0, 0]);
  assert.deepEqual(compositeVbStereoPixel(200, 100, "2d-grayscale", "right", 0), [100, 100, 100]);
  // Anti-ghosting reduces cross-eye bleed
  const ghostReduced = compositeVbStereoPixel(200, 100, "anaglyph-red-cyan", "left", 50);
  assert.ok(ghostReduced[0] < 200);
  assert.ok(ghostReduced[1] < 100);

  assert.ok(
    describeWsDisplayMode({ model: "swancrystal", orientation: "vertical" }).label.includes("144×224"),
  );
  assert.ok(describeNgpDisplayMode({ model: "color" }).label.includes("160×152"));
  assert.ok(describeVbDisplayMode({ stereoMode: "sbs-3d" }).label.includes("768×224"));
});

test("Media auto-detect, header inspection, BYO firmware validation & OPFS save persistence", async () => {
  // 1. Extension auto-detection & shared .bin retention on VB
  assert.equal(detectSystemFromFilename("homebrew.ws"), "ws");
  assert.equal(detectSystemFromFilename("homebrew.wsc"), "ws");
  assert.equal(detectSystemFromFilename("homebrew.ngp"), "ngp");
  assert.equal(detectSystemFromFilename("homebrew.ngc"), "ngp");
  assert.equal(detectSystemFromFilename("homebrew.npc"), "ngp");
  assert.equal(detectSystemFromFilename("homebrew.vb"), "vb");
  assert.equal(detectSystemFromFilename("homebrew.vboy"), "vb");
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("vb", "psx", "homebrew.bin"), true);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("vb", "md", "homebrew.bin"), false);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("ws", "vb", "homebrew.vb"), false);

  // SNK NGP header magic inside generic .bin
  const ngpRom = new Uint8Array(64 * 1024);
  const magic = new TextEncoder().encode(" COPYRIGHT BY SNK CORPORATION");
  ngpRom.set(magic, 0);
  ngpRom[0x23] = 0x10; // NGPC color flag
  assert.equal(detectSystemFromMedia("homebrew.bin", ngpRom), "ngp");
  const ngpInfo = inspectNgpCartridgeHeader("homebrew.bin", ngpRom);
  assert.equal(ngpInfo.hasSnkHeader, true);
  assert.equal(ngpInfo.colorSupported, true);
  assert.equal(ngpInfo.format, "ngc");

  // WonderSwan 10-byte ROM footer inspection (vertical orientation + Color + 32 KiB SRAM + RTC)
  const wsRom = new Uint8Array(128 * 1024);
  const f = wsRom.length - 10;
  wsRom[f + 0] = 0x42; // publisher
  wsRom[f + 1] = 0x01; // color
  wsRom[f + 2] = 0x07; // gameId
  wsRom[f + 3] = 0x01; // revision
  wsRom[f + 4] = 0x02; // romSizeCode
  wsRom[f + 5] = 0x02; // 32 KiB SRAM
  wsRom[f + 6] = 0x01; // vertical bit 0
  wsRom[f + 7] = 0x01; // RTC present
  const wsInfo = inspectWsCartridgeHeader("homebrew.wsc", wsRom);
  assert.equal(wsInfo.colorSupported, true);
  assert.equal(wsInfo.isVertical, true);
  assert.equal(wsInfo.hasRtc, true);
  assert.equal(wsInfo.sramBytes, 32 * 1024);
  assert.equal(resolveWsEffectiveVertical("auto", wsInfo.isVertical), true);

  // Virtual Boy footer inspection
  const vbRom = new Uint8Array(512 * 1024);
  const vbInfo = inspectVbCartridgeHeader("homebrew.vb", vbRom);
  assert.equal(vbInfo.format, "vb");
  assert.equal(vbInfo.hasHeaderFooter, true);
  assert.equal(vbInfo.byteLength, 512 * 1024);

  // 2. Slot routing
  assert.equal(detectMediaSlotForFilename("ws", "test.ws", new Set()), WS_MEDIA_SLOT.CART);
  assert.equal(detectMediaSlotForFilename("ws", "test.sav", new Set()), WS_MEDIA_SLOT.SRAM);
  assert.equal(detectMediaSlotForFilename("ws", "test.eep", new Set()), WS_MEDIA_SLOT.SRAM);
  assert.equal(detectMediaSlotForFilename("ngp", "test.ngc", new Set()), NGP_MEDIA_SLOT.CART);
  assert.equal(detectMediaSlotForFilename("ngp", "test.ngf", new Set()), NGP_MEDIA_SLOT.FLASH);
  assert.equal(detectMediaSlotForFilename("ngp", "test.fla", new Set()), NGP_MEDIA_SLOT.FLASH);
  assert.equal(detectMediaSlotForFilename("vb", "test.vb", new Set()), VB_MEDIA_SLOT.CART);
  assert.equal(detectMediaSlotForFilename("vb", "test.srm", new Set()), VB_MEDIA_SLOT.SRAM);

  // 3. BYO firmware validation & HLE/Direct-Boot badges
  assert.equal(getWsFirmwareSlots().length, 1);
  assert.equal(getNgpFirmwareSlots().length, 1);
  assert.ok(getWsFirmwareSlotHint("ws-boot")?.includes("4 KiB"));
  assert.ok(getNgpFirmwareSlotHint("ngp-bios")?.includes("64 KiB"));
  assert.equal(getFirmwareSlotSizeHint("ws", "ws-boot"), getWsFirmwareSlotHint("ws-boot"));
  assert.equal(getFirmwareSlotSizeHint("ngp", "ngp-bios"), getNgpFirmwareSlotHint("ngp-bios"));

  assert.equal(validateWsFirmwareBytes("ws-boot", new Uint8Array(WS_BOOT_MONO_SIZE_BYTES)).ok, true);
  assert.equal(validateWsFirmwareBytes("ws-boot", new Uint8Array(WS_BOOT_COLOR_SIZE_BYTES)).ok, true);
  assert.equal(validateWsFirmwareBytes("ws-boot", new Uint8Array(1024)).ok, false);
  assert.equal(validateNgpFirmwareBytes("ngp-bios", new Uint8Array(NGP_BIOS_SIZE_BYTES)).ok, true);
  assert.equal(validateNgpFirmwareBytes("ngp-bios", new Uint8Array(8192)).ok, false);

  assert.equal(formatWsFirmwareStatus(new Set()).badgeText, WS_DIRECT_BOOT_BADGE);
  assert.equal(formatWsFirmwareStatus(new Set(["ws-boot"])).mode, "byo");
  assert.equal(formatNgpFirmwareStatus(new Set()).badgeText, NGP_HLE_BIOS_BADGE);
  assert.equal(formatNgpFirmwareStatus(new Set(["ngp-bios"])).mode, "byo");
  assert.ok(VB_DIRECT_BOOT_BADGE.includes("Direct Cartridge Boot"));

  // 4. OPFS save persistence + DebouncedFlushController + OpfsLockManager
  assert.equal(resolveBatteryFlushFilename("ws", "ws-demo"), wsSramFilename("ws-demo"));
  assert.equal(resolveBatteryFlushFilename("ngp", "ngp-demo"), ngpFlashFilename("ngp-demo"));
  assert.equal(resolveBatteryFlushFilename("vb", "vb-demo"), vbSramFilename("vb-demo"));
  assert.equal(shouldLoadPerGameBatteryFileOnMediaMount("ws"), true);
  assert.equal(shouldLoadPerGameBatteryFileOnMediaMount("ngp"), true);
  assert.equal(shouldLoadPerGameBatteryFileOnMediaMount("vb"), true);

  const wsSram = createFormattedWsSram();
  const ngpFlash = createFormattedNgpFlashSave(64);
  const vbSram = createFormattedVbSram();
  assert.equal(wsSram.byteLength, WS_SRAM_DEFAULT_SIZE_BYTES);
  assert.equal(ngpFlash.byteLength, 64);
  assert.equal(vbSram.byteLength, VB_SRAM_DEFAULT_SIZE_BYTES);

  const opfs = new OpfsStore();
  await opfs.init();
  wsSram[10] = 0x5a;
  ngpFlash[20] = 0xa5;
  vbSram[30] = 0x77;
  const flusher = new DebouncedFlushController(async () => {
    await opfs.writeBytes("saves", wsSramFilename("ws-demo"), wsSram);
    await opfs.writeBytes("saves", ngpFlashFilename("ngp-demo"), ngpFlash);
    await opfs.writeBytes("saves", vbSramFilename("vb-demo"), vbSram);
  }, 15);
  flusher.markDirty();
  await flusher.flushNow("manual-save");
  assert.equal((await opfs.readBytes("saves", wsSramFilename("ws-demo")))?.[10], 0x5a);
  assert.equal((await opfs.readBytes("saves", ngpFlashFilename("ngp-demo")))?.[20], 0xa5);
  assert.equal((await opfs.readBytes("saves", vbSramFilename("vb-demo")))?.[30], 0x77);

  const locks = new OpfsLockManager();
  assert.equal((await locks.acquire("ws-demo")).status, "owned");
  locks.release("ws-demo");
  locks.dispose();
  flusher.dispose();
});

test("ws-control, ngp-control, vb-control & WasmHybridCore atomic/fallback setters + rewindBufferedFrames sync", () => {
  assert.deepEqual(normalizeWsRuntimeConfig(null), DEFAULT_WS_RUNTIME_CONFIG);
  assert.deepEqual(resolveWsRuntimeConfig(null), DEFAULT_WS_RUNTIME_CONFIG);
  assert.deepEqual(normalizeNgpRuntimeConfig(null), DEFAULT_NGP_RUNTIME_CONFIG);
  assert.deepEqual(resolveNgpRuntimeConfig(null), DEFAULT_NGP_RUNTIME_CONFIG);
  assert.deepEqual(normalizeVbRuntimeConfig(null), DEFAULT_VB_RUNTIME_CONFIG);
  assert.deepEqual(resolveVbRuntimeConfig(null), DEFAULT_VB_RUNTIME_CONFIG);
  assert.equal(recommendedWsRewindStride(), 1);
  assert.equal(recommendedNgpRewindStride(), 1);
  assert.equal(recommendedVbRewindStride(), 1);
  assert.equal(WS_CONFIG_STORAGE_KEY, "wasmulator.ws.config.v1");
  assert.equal(NGP_CONFIG_STORAGE_KEY, "wasmulator.ngp.config.v1");
  assert.equal(VB_CONFIG_STORAGE_KEY, "wasmulator.vb.config.v1");

  const mem = new WebAssembly.Memory({ initial: 32 });
  const inputBytes = packToNewBuf(createEmptyInputFrame());

  // 1. WasmHybridCore("ws") atomic set_ws_config + clear_firmware + export_media + rewind sync
  let wsRewindMem = 16384;
  const wsCalls: Array<readonly unknown[]> = [];
  const wsBridge = makeBaseBridge("WonderSwan / Color", WS_DISPLAY_WIDTH, WS_DISPLAY_HEIGHT, {
    rewind_memory_bytes: () => wsRewindMem,
    run_frame: () => {
      wsRewindMem += 4096;
      return 800;
    },
    set_ws_config: (...args: unknown[]) => {
      wsCalls.push(["set_ws_config", ...args]);
      wsRewindMem = 0; // simulate core reset clearing rewind ring
    },
    set_ws_model: (m: string) => wsCalls.push(["set_ws_model", m]),
    set_ws_orientation: (o: string, ar: boolean) => wsCalls.push(["set_ws_orientation", o, ar]),
    set_ws_video_options: (cc: boolean, p: boolean) => wsCalls.push(["set_ws_video_options", cc, p]),
    set_ws_mono_palette: (pal: string) => wsCalls.push(["set_ws_mono_palette", pal]),
    mount_firmware: (slot: string, b: Uint8Array) => {
      wsCalls.push(["mount_firmware", slot, b.byteLength]);
      wsRewindMem = 0;
    },
    clear_firmware: (slot: string) => {
      wsCalls.push(["clear_firmware", slot]);
      wsRewindMem = 0;
    },
    export_media: (slot: number) =>
      slot === WS_MEDIA_SLOT.SRAM ? new Uint8Array([1, 2, 3, 4]) : new Uint8Array(0),
  });
  const wsCore = new WasmHybridCore("ws", mem, wsBridge);
  wsCore.runFrame(inputBytes);
  wsCore.runFrame(inputBytes);
  assert.ok(wsCore.getRewindStats().bufferedFrames > 0);
  const wsCustom: WsRuntimeConfig = {
    model: "swancrystal",
    orientation: "vertical",
    autoRotateControls: false,
    lcdColorCorrection: false,
    lcdPersistence: true,
    monoPalette: "amber",
  };
  const wsRes = dispatchWsControlMessage(wsCore, { type: "set-ws-config", config: wsCustom });
  assert.equal(wsRes.response?.type, "ws-config-updated");
  assert.deepEqual(getWsRuntimeConfig(wsCore), wsCustom);
  assert.equal(
    wsCore.getRewindStats().bufferedFrames,
    0,
    "rewindBufferedFrames must sync to 0 after core reset",
  );
  assert.deepEqual(wsCalls[0], [
    "set_ws_config",
    "swancrystal",
    "vertical",
    false,
    false,
    true,
    "amber",
  ]);
  wsCore.mountFirmware("ws-boot", new Uint8Array(WS_BOOT_COLOR_SIZE_BYTES));
  assert.throws(() => wsCore.mountFirmware("ws-boot", new Uint8Array(512)), /4 KiB|8 KiB/);
  wsCore.clearFirmware("ws-boot");
  assert.ok(wsCalls.some((c) => c[0] === "clear_firmware" && c[1] === "ws-boot"));
  assert.deepEqual(wsCore.getBatteryRam(), new Uint8Array([1, 2, 3, 4]));
  wsCore.dispose();

  // Fallback path when set_ws_config is absent
  const wsFallbackCalls: string[] = [];
  const wsFallbackCore = new WasmHybridCore(
    "ws",
    mem,
    makeBaseBridge("WonderSwan / Color", WS_DISPLAY_WIDTH, WS_DISPLAY_HEIGHT, {
      set_ws_model: () => wsFallbackCalls.push("model"),
      set_ws_orientation: () => wsFallbackCalls.push("orientation"),
      set_ws_video_options: () => wsFallbackCalls.push("video"),
      set_ws_mono_palette: () => wsFallbackCalls.push("palette"),
    }),
  );
  wsFallbackCore.setWsConfig(wsCustom);
  assert.deepEqual(wsFallbackCalls, ["model", "orientation", "video", "palette"]);
  wsFallbackCore.dispose();

  // 2. WasmHybridCore("ngp") atomic set_ngp_config + clear_firmware + export_media + rewind sync
  let ngpRewindMem = 16384;
  const ngpCalls: Array<readonly unknown[]> = [];
  const ngpBridge = makeBaseBridge("Neo Geo Pocket", NGP_DISPLAY_WIDTH, NGP_DISPLAY_HEIGHT, {
    rewind_memory_bytes: () => ngpRewindMem,
    run_frame: () => {
      ngpRewindMem += 4096;
      return 800;
    },
    set_ngp_config: (...args: unknown[]) => {
      ngpCalls.push(["set_ngp_config", ...args]);
      ngpRewindMem = 0;
    },
    mount_firmware: (slot: string, b: Uint8Array) => {
      ngpCalls.push(["mount_firmware", slot, b.byteLength]);
      ngpRewindMem = 0;
    },
    clear_firmware: (slot: string) => {
      ngpCalls.push(["clear_firmware", slot]);
      ngpRewindMem = 0;
    },
    export_media: (slot: number) =>
      slot === NGP_MEDIA_SLOT.FLASH ? new Uint8Array([9, 8, 7]) : new Uint8Array(0),
  });
  const ngpCore = new WasmHybridCore("ngp", mem, ngpBridge);
  ngpCore.runFrame(inputBytes);
  assert.ok(ngpCore.getRewindStats().bufferedFrames > 0);
  const ngpCustom: NgpRuntimeConfig = {
    model: "mono",
    language: "jp",
    lcdColorCorrection: false,
    monoPalette: "k1ge-green",
    biosMode: "hle",
  };
  const ngpRes = dispatchNgpControlMessage(ngpCore, { type: "set-ngp-config", config: ngpCustom });
  assert.equal(ngpRes.response?.type, "ngp-config-updated");
  assert.deepEqual(getNgpRuntimeConfig(ngpCore), ngpCustom);
  assert.equal(ngpCore.getRewindStats().bufferedFrames, 0);
  assert.deepEqual(ngpCalls[0], ["set_ngp_config", "mono", "jp", false, "k1ge-green", "hle"]);
  ngpCore.mountFirmware("ngp-bios", new Uint8Array(NGP_BIOS_SIZE_BYTES));
  assert.throws(() => ngpCore.mountFirmware("ngp-bios", new Uint8Array(4096)), /64 KiB/);
  ngpCore.clearFirmware("ngp-bios");
  assert.ok(ngpCalls.some((c) => c[0] === "clear_firmware" && c[1] === "ngp-bios"));
  assert.deepEqual(ngpCore.getBatteryRam(), new Uint8Array([9, 8, 7]));
  ngpCore.dispose();

  // 3. WasmHybridCore("vb") atomic set_vb_config + individual setters + export_media + rewind sync
  let vbRewindMem = 16384;
  const vbCalls: Array<readonly unknown[]> = [];
  const vbBridge = makeBaseBridge("Virtual Boy", VB_DISPLAY_WIDTH, VB_DISPLAY_HEIGHT, {
    rewind_memory_bytes: () => vbRewindMem,
    run_frame: () => {
      vbRewindMem += 4096;
      return 800;
    },
    set_vb_config: (...args: unknown[]) => {
      vbCalls.push(["set_vb_config", ...args]);
      vbRewindMem = 0;
    },
    set_vb_stereo_mode: (m: string) => vbCalls.push(["set_vb_stereo_mode", m]),
    set_vb_eye_select: (e: string) => vbCalls.push(["set_vb_eye_select", e]),
    set_vb_anaglyph_ghosting: (g: number) => vbCalls.push(["set_vb_anaglyph_ghosting", g]),
    set_vb_parallax_scale: (s: number) => vbCalls.push(["set_vb_parallax_scale", s]),
    export_media: (slot: number) =>
      slot === VB_MEDIA_SLOT.SRAM ? new Uint8Array([5, 6]) : new Uint8Array(0),
  });
  const vbCore = new WasmHybridCore("vb", mem, vbBridge);
  vbCore.runFrame(inputBytes);
  assert.ok(vbCore.getRewindStats().bufferedFrames > 0);
  const vbCustom: VbRuntimeConfig = {
    stereoMode: "sbs-3d",
    eyeSelect: "right",
    anaglyphGhosting: 25,
    parallaxScale: 150,
  };
  const vbRes = dispatchVbControlMessage(vbCore, { type: "set-vb-config", config: vbCustom });
  assert.equal(vbRes.response?.type, "vb-config-updated");
  assert.deepEqual(getVbRuntimeConfig(vbCore), vbCustom);
  assert.equal(vbCore.getRewindStats().bufferedFrames, 0);
  assert.deepEqual(vbCalls[0], ["set_vb_config", "sbs-3d", "right", 25, 150]);
  assert.deepEqual(vbCore.getBatteryRam(), new Uint8Array([5, 6]));
  vbCore.dispose();
});

test("Phase 18 Raw RAM cheat decoders (WS, NGP, VB) & panel hints/placeholders", () => {
  // 1. WonderSwan
  const wsRam = parseCheatCode("0123:99", "WS RAM", "ws");
  assert.equal(wsRam.bank, 0);
  assert.equal(wsRam.addr, 0x0123);
  assert.equal(wsRam.value, 0x99);
  const wsSram = WsCheatDecoder.decode("SRAM:0040:7F", "WS SRAM");
  assert.equal(wsSram.bank, 1);
  assert.equal(wsSram.addr, 0x0040);
  assert.equal(WsCheatDecoder.decode("10040:7F").bank, 1);
  assert.throws(() => WsCheatDecoder.decode("20000:11"));
  assert.ok(getCheatFormatHint("ws").includes("SRAM:"));
  assert.ok(getCheatPlaceholder("ws").length > 0);

  // 2. Neo Geo Pocket
  const ngpMain = parseCheatCode("004100:05", "NGP Main", "ngp");
  assert.equal(ngpMain.bank, 0);
  assert.equal(ngpMain.addr, 0x0100);
  assert.equal(ngpMain.value, 0x05);
  const ngpMainRel = NgpCheatDecoder.decode("0100:05");
  assert.equal(ngpMainRel.bank, 0);
  assert.equal(ngpMainRel.addr, 0x0100);
  const ngpZ80 = NgpCheatDecoder.decode("007010:AB");
  assert.equal(ngpZ80.bank, 1);
  assert.equal(ngpZ80.addr, 0x0010);
  const ngpZ80Prefixed = NgpCheatDecoder.decode("Z80:0010:AB");
  assert.equal(ngpZ80Prefixed.bank, 1);
  assert.equal(ngpZ80Prefixed.addr, 0x0010);
  assert.throws(() => NgpCheatDecoder.decode("008000:FF"));
  assert.ok(getCheatFormatHint("ngp").includes("Z80:"));
  assert.ok(getCheatPlaceholder("ngp").length > 0);

  // 3. Virtual Boy
  const vbWram = parseCheatCode("05001234:42", "VB WRAM", "vb");
  assert.equal(vbWram.bank, 0);
  assert.equal(vbWram.addr, 0x1234);
  assert.equal(vbWram.value, 0x42);
  const vbWramShort = VbCheatDecoder.decode("1234:42");
  assert.equal(vbWramShort.bank, 0);
  assert.equal(vbWramShort.addr, 0x1234);
  const vbSram = VbCheatDecoder.decode("06000010:FE");
  assert.equal(vbSram.bank, 1);
  assert.equal(vbSram.addr, 0x0010);
  const vbSramPrefixed = VbCheatDecoder.decode("SRAM:0010:FE");
  assert.equal(vbSramPrefixed.bank, 1);
  assert.equal(vbSramPrefixed.addr, 0x0010);
  assert.throws(() => VbCheatDecoder.decode("07000000:11"));
  assert.ok(getCheatFormatHint("vb").includes("0500"));
  assert.ok(getCheatPlaceholder("vb").length > 0);
});

test("Neutral MIT SVG virtual touch overlays (WS adaptive H/V, NGP 8-way stick, VB dual D-pad) have zero overlap & zero trademarks", () => {
  const forbiddenTerms = ["nintendo", "bandai", "snk", "wonderswan", "virtual boy", "neo geo"];

  // 1. WonderSwan Horizontal & Vertical
  for (const wsVertical of [false, true]) {
    const layout = deriveVirtualPadLayout(createSystemDescriptor("ws"), { wsVertical });
    assert.ok(layout.primaryDpad !== undefined);
    assert.ok(layout.secondaryDpad !== undefined);
    const svg = renderVirtualPadSvgMarkup(createSystemDescriptor("ws"), { wsVertical });
    for (const btn of ["X1", "X2", "X3", "X4", "Y1", "Y2", "Y3", "Y4", "A", "B", "START"]) {
      assert.ok(svg.includes(`data-btn="${btn}"`), `Missing WS button ${btn}`);
    }
    const lower = svg.toLowerCase();
    for (const term of forbiddenTerms) {
      assert.equal(lower.includes(term), false, `Forbidden trademark term '${term}' in WS SVG`);
    }
    // Verify action circles do not overlap
    for (let i = 0; i < layout.actionButtons.length; i++) {
      for (let j = i + 1; j < layout.actionButtons.length; j++) {
        const a = layout.actionButtons[i]!;
        const b = layout.actionButtons[j]!;
        assert.ok(Math.hypot(a.cx - b.cx, a.cy - b.cy) >= a.r + b.r - 1);
      }
    }
  }

  // 2. Neo Geo Pocket (8-way thumbstick ring + A/B/Option)
  const ngpLayout = deriveVirtualPadLayout(createSystemDescriptor("ngp"));
  assert.equal(ngpLayout.dpadStyle, "thumbstick-8way");
  const ngpSvg = renderVirtualPadSvgMarkup(createSystemDescriptor("ngp"));
  for (const btn of ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "OPTION"]) {
    assert.ok(ngpSvg.includes(`data-btn="${btn}"`), `Missing NGP button ${btn}`);
  }
  for (const term of forbiddenTerms) {
    assert.equal(ngpSvg.toLowerCase().includes(term), false);
  }

  // 3. Virtual Boy (L/R shoulders + L-Pad + R-Pad + A/B/Start/Select = 14 buttons)
  const vbLayout = deriveVirtualPadLayout(createSystemDescriptor("vb"));
  assert.ok(vbLayout.primaryDpad !== undefined);
  assert.ok(vbLayout.secondaryDpad !== undefined);
  assert.equal(vbLayout.hasShoulders, true);
  const vbSvg = renderVirtualPadSvgMarkup(createSystemDescriptor("vb"));
  for (const btn of [
    "L_UP",
    "L_DOWN",
    "L_LEFT",
    "L_RIGHT",
    "R_UP",
    "R_DOWN",
    "R_LEFT",
    "R_RIGHT",
    "A",
    "B",
    "L",
    "R",
    "START",
    "SELECT",
  ]) {
    assert.ok(vbSvg.includes(`data-btn="${btn}"`), `Missing VB button ${btn}`);
  }
  for (const term of forbiddenTerms) {
    assert.equal(vbSvg.toLowerCase().includes(term), false);
  }
});

test("End-to-end MockCore('ws'), MockCore('ngp'), MockCore('vb') lifecycles (TATE, SBS 3D, audio, cheats, WMLT, Rewind, WMOV v2)", () => {
  // 1. WonderSwan MockCore
  const ws = new MockCore("ws");
  const wsRomVert = new Uint8Array(64 * 1024);
  wsRomVert[wsRomVert.length - 4] = 0x01; // vertical bit
  ws.mountMedia(WS_MEDIA_SLOT.CART, "vert-homebrew.wsc", wsRomVert);
  const wsInputState = createEmptyInputFrame();
  wsInputState.padButtons[0] = WS_BUTTON_BITS.X1 | WS_BUTTON_BITS.A;
  const wsInputBuf = packToNewBuf(wsInputState);
  ws.runFrame(wsInputBuf);
  const wsVertSurf = ws.getVideoSurface(0);
  assert.equal(wsVertSurf.width, 144);
  assert.equal(wsVertSurf.height, 224);
  assert.equal(
    ws.getWsLastEffectiveButtons(),
    WS_BUTTON_BITS.Y2 | WS_BUTTON_BITS.A,
    "MockCore('ws') rotates X1 -> Y2 (true 90° CCW) in vertical mode",
  );
  // Switch to horizontal -> 224x144 & unrotated X1
  ws.setWsOrientation("horizontal", true);
  ws.runFrame(wsInputBuf);
  assert.equal(ws.getVideoSurface(0).width, 224);
  assert.equal(ws.getVideoSurface(0).height, 144);
  assert.equal(ws.getWsLastEffectiveButtons(), WS_BUTTON_BITS.X1 | WS_BUTTON_BITS.A);
  // Audio + Cheats + SaveState + Rewind + WMOV v2
  assert.ok(ws.getAudioSamples().length > 0);
  ws.syncCheats([parseCheatCode("0010:5A", "WS Test", "ws")]);
  ws.runFrame(wsInputBuf);
  assert.equal(ws.readRam(0x10, 1)[0], 0x5a);
  const wsState = ws.saveState();
  assert.equal(new DataView(wsState.buffer, wsState.byteOffset).getUint16(8, true), SystemId.Ws);
  ws.loadState(wsState);
  const wsRewind = new RewindBuffer(4, 1);
  wsRewind.push(wsState);
  assert.equal(wsRewind.getStats().bufferedFrames, 1);
  const wsWmov = encodeWmov({
    systemId: SystemId.Ws,
    flags: 1,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: wsState,
    frames: [wsInputBuf],
  });
  assert.equal(decodeWmov(wsWmov).systemId, SystemId.Ws);
  ws.dispose();

  // 2. Neo Geo Pocket MockCore
  const ngp = new MockCore("ngp");
  ngp.mountFirmware("ngp-bios", new Uint8Array(NGP_BIOS_SIZE_BYTES));
  ngp.clearFirmware("ngp-bios");
  const ngpInputState = createEmptyInputFrame();
  ngpInputState.padButtons[0] = NGP_BUTTON_BITS.UP | NGP_BUTTON_BITS.OPTION;
  const ngpInputBuf = packToNewBuf(ngpInputState);
  ngp.runFrame(ngpInputBuf);
  const ngpSurf = ngp.getVideoSurface(0);
  assert.equal(ngpSurf.width, 160);
  assert.equal(ngpSurf.height, 152);
  assert.equal(ngp.getNgpLastButtons(), NGP_BUTTON_BITS.UP | NGP_BUTTON_BITS.OPTION);
  assert.ok(ngp.getAudioSamples().length > 0);
  ngp.syncCheats([parseCheatCode("004020:7E", "NGP Test", "ngp")]);
  ngp.runFrame(ngpInputBuf);
  assert.equal(ngp.readRam(0x20, 1)[0], 0x7e);
  const ngpState = ngp.saveState();
  assert.equal(new DataView(ngpState.buffer, ngpState.byteOffset).getUint16(8, true), SystemId.Ngp);
  ngp.loadState(ngpState);
  const ngpWmov = encodeWmov({
    systemId: SystemId.Ngp,
    flags: 1,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: ngpState,
    frames: [ngpInputBuf],
  });
  assert.equal(decodeWmov(ngpWmov).systemId, SystemId.Ngp);
  ngp.dispose();

  // 3. Virtual Boy MockCore (384x224 Anaglyph <-> 768x224 SBS 3D)
  const vb = new MockCore("vb");
  const vbInputState = createEmptyInputFrame();
  vbInputState.padButtons[0] = VB_BUTTON_BITS.L_UP | VB_BUTTON_BITS.R_RIGHT | VB_BUTTON_BITS.A;
  const vbInputBuf = packToNewBuf(vbInputState);
  vb.runFrame(vbInputBuf);
  assert.equal(vb.getVideoSurface(0).width, 384);
  assert.equal(vb.getVideoSurface(0).height, 224);
  assert.equal(
    vb.getVbLastButtons(),
    VB_BUTTON_BITS.L_UP | VB_BUTTON_BITS.R_RIGHT | VB_BUTTON_BITS.A,
  );
  vb.setVbStereoMode("sbs-3d");
  vb.setVbParallaxScale(140);
  vb.runFrame(vbInputBuf);
  assert.equal(vb.getVideoSurface(0).width, 768);
  assert.equal(vb.getVideoSurface(0).height, 224);
  assert.ok(vb.getAudioSamples().length > 0);
  vb.syncCheats([parseCheatCode("05000030:C3", "VB Test", "vb")]);
  vb.runFrame(vbInputBuf);
  assert.equal(vb.readRam(0x30, 1)[0], 0xc3);
  const vbState = vb.saveState();
  assert.equal(new DataView(vbState.buffer, vbState.byteOffset).getUint16(8, true), SystemId.Vb);
  vb.loadState(vbState);
  const vbWmov = encodeWmov({
    systemId: SystemId.Vb,
    flags: 1,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: vbState,
    frames: [vbInputBuf],
  });
  assert.equal(decodeWmov(vbWmov).systemId, SystemId.Vb);
  vb.dispose();
});

test("LocalServerCore forwards locked WS/NGP/VB camelCase config keys, ws-boot & ngp-bios mount/clear, and UI/Worker wiring", async () => {
  const wsPayload = buildWsServerConfigPayload({
    model: "swancrystal",
    orientation: "vertical",
    autoRotateControls: true,
    lcdColorCorrection: true,
    lcdPersistence: true,
    monoPalette: "amber",
  });
  assert.deepEqual(wsPayload, {
    wsModel: "swancrystal",
    wsOrientation: "vertical",
    wsAutoRotateControls: true,
    wsLcdColorCorrection: true,
    wsLcdPersistence: true,
    wsMonoPalette: "amber",
  });

  const ngpPayload = buildNgpServerConfigPayload({
    model: "color",
    language: "jp",
    lcdColorCorrection: false,
    monoPalette: "k1ge-amber",
    biosMode: "bios",
  });
  assert.deepEqual(ngpPayload, {
    ngpModel: "color",
    ngpLanguage: "jp",
    ngpLcdColorCorrection: false,
    ngpMonoPalette: "k1ge-amber",
    ngpBiosMode: "bios",
  });

  const vbPayload = buildVbServerConfigPayload({
    stereoMode: "sbs-3d",
    eyeSelect: "right",
    anaglyphGhosting: 35,
    parallaxScale: 160,
  });
  assert.deepEqual(vbPayload, {
    vbStereoMode: "sbs-3d",
    vbEyeSelect: "right",
    vbAnaglyphGhosting: 35,
    vbParallaxScale: 160,
  });

  const sentOps: Array<{ op: string; params: Record<string, unknown> }> = [];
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
              sessionToken: "sess-p18",
              hostKind: "rust-cli",
              gpuBackend: "wgpu-metal",
              jitBackend: "cranelift",
              availableSystems: ["ws", "ngp", "vb"],
              rewindCapMb: 256,
              hasLocalLibrary: false,
            }),
          });
        } else if (decoded.type === ServerMsgType.ControlReq) {
          sentOps.push({
            op: decoded.payload.op,
            params: (decoded.payload.params as Record<string, unknown>) ?? {},
          });
          sock.onmessage?.({
            data: encodeControlResp({ reqId: decoded.payload.reqId, ok: true, result: { ok: true } }),
          });
        }
      },
      close() {},
    };
    queueMicrotask(() => sock.onopen?.({}));
    return sock;
  };

  const server = new LocalServerCore({ webSocketFactory: factory });
  await server.connect({ hostPort: "127.0.0.1:19877", token: "p18-tok" });
  await server.setConfig(wsPayload);
  await server.setConfig(ngpPayload);
  await server.setConfig(vbPayload);
  await server.mountFirmware("ws-boot", new Uint8Array(WS_BOOT_COLOR_SIZE_BYTES));
  await server.clearFirmware("ws-boot");
  await server.mountFirmware("ngp-bios", new Uint8Array(NGP_BIOS_SIZE_BYTES));
  await server.clearFirmware("ngp-bios");

  const configCalls = sentOps.filter((x) => x.op === "set_config").map((x) => x.params);
  assert.deepEqual(configCalls, [wsPayload, ngpPayload, vbPayload]);
  const fwCalls = sentOps.filter((x) => x.op === "mount_firmware");
  assert.equal(fwCalls.length, 4);
  assert.equal(fwCalls[0]?.params.slotKey, "ws-boot");
  assert.equal(fwCalls[1]?.params.slotKey, "ws-boot");
  assert.equal(fwCalls[1]?.params.clear, true);
  assert.equal(fwCalls[2]?.params.slotKey, "ngp-bios");
  assert.equal(fwCalls[3]?.params.slotKey, "ngp-bios");
  assert.equal(fwCalls[3]?.params.clear, true);
  server.dispose();

  // Source-level wiring verification across UI components, Worker & AppShell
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

  assert.ok(toolbarSrc.includes('"ws"') && toolbarSrc.includes('"ngp"') && toolbarSrc.includes('"vb"'));
  assert.ok(displaySrc.includes('data-el="ws-video-card"'));
  assert.ok(displaySrc.includes('data-el="ngp-video-card"'));
  assert.ok(displaySrc.includes('data-el="vb-video-card"'));
  assert.ok(storageSrc.includes('data-el="ws-config-card"'));
  assert.ok(storageSrc.includes('data-el="ngp-config-card"'));
  assert.ok(storageSrc.includes('data-el="vb-config-card"'));
  assert.ok(inputSrc.includes('data-el="ws-input-auto-rotate-controls"'));
  assert.ok(inputSrc.includes('data-el="vb-controls-card"'));
  assert.ok(appShellSrc.includes("wmul:ws-orientation-change"));
  assert.ok(appShellSrc.includes("wmul:ngp-bios-mode-change"));
  assert.ok(appShellSrc.includes("wmul:vb-stereo-mode-change"));
  assert.ok(appShellSrc.includes('"ws-boot"') && appShellSrc.includes('"ngp-bios"'));
  assert.ok(workerSrc.includes("dispatchWsControlMessage"));
  assert.ok(workerSrc.includes("dispatchNgpControlMessage"));
  assert.ok(workerSrc.includes("dispatchVbControlMessage"));
});

test("Phase 18 QA fixes: Local Server calibration (VB SBS 3D / wsActiveVertical), OPFS flush exclusion, slot RPC parity, BYO cleanup, WS drop/slot routing, CSS & header bit 0", async () => {
  const defaultConfigs = {
    snesConfig: DEFAULT_SNES_RUNTIME_CONFIG,
    ndsConfig: DEFAULT_NDS_RUNTIME_CONFIG,
    pspConfig: DEFAULT_PSP_RUNTIME_CONFIG,
    gbConfig: DEFAULT_GB_RUNTIME_CONFIG,
    psxConfig: DEFAULT_PSX_RUNTIME_CONFIG,
    mdConfig: DEFAULT_MD_RUNTIME_CONFIG,
    n64Config: {
      ...DEFAULT_N64_RUNTIME_CONFIG,
      videoOptions: { ...DEFAULT_N64_RUNTIME_CONFIG.videoOptions, widescreen16x9: true },
    },
    dcConfig: {
      ...DEFAULT_DC_RUNTIME_CONFIG,
      videoOptions: { ...DEFAULT_DC_RUNTIME_CONFIG.videoOptions, widescreen16x9: true },
    },
    saturnConfig: DEFAULT_SATURN_RUNTIME_CONFIG,
    cpsConfig: { ...DEFAULT_CPS_RUNTIME_CONFIG, rotation: "tate-cw" as const },
  };

  // 1. P0-2: Switching from NES (8:7), PSX (4:3), N64 (16:9), or CPS TATE (3:4) to ws/ngp/vb
  // resolves clean 1:1 PAR with overscanCrop=false, lcdColorCorrection=false, and cleared
  // widescreen16x9/tateRotation (even if a polluted saved calibration object is passed).
  const n64Cal = resolveSystemCalibrationConfig("n64", null, defaultConfigs);
  assert.equal(n64Cal.parMode, "16:9");
  assert.equal(n64Cal.widescreen16x9, true);
  const cpsTateCal = resolveSystemCalibrationConfig("cps", null, defaultConfigs);
  assert.equal(cpsTateCal.parMode, "3:4");
  assert.equal(cpsTateCal.tateRotation, "tate-cw");

  const pollutedSaved = {
    lcdColorCorrection: true,
    widescreen16x9: true,
    tateRotation: "tate-cw" as const,
  };
  for (const slug of ["ws", "ngp", "vb"] as const) {
    const cal = resolveSystemCalibrationConfig(slug, pollutedSaved, defaultConfigs);
    assert.equal(cal.parMode, "1:1", `${slug} must use 1:1 PAR`);
    assert.equal(cal.overscanCrop, false, `${slug} must disable NES overscan crop`);
    assert.equal(cal.lcdColorCorrection, false, `${slug} must keep shader LCD gamma off`);
    assert.equal(cal.widescreen16x9, undefined, `${slug} must clear widescreen16x9`);
    assert.equal(cal.tateRotation, undefined, `${slug} must clear tateRotation`);
  }

  // Verify VB SBS 3D (768x224 = 24:7) and WS (224x144 / 144x224) + NGP (160x152) on Local Server
  const vbCal = resolveSystemCalibrationConfig("vb", null, defaultConfigs);
  const vbSbsRect = computeServerDisplayRect(1000, 1000, 768, 224, vbCal, 1);
  assert.ok(
    Math.abs(vbSbsRect.widthPx / vbSbsRect.heightPx - 768 / 224) < 0.02,
    `VB SBS 3D aspect must stay 24:7, got ${vbSbsRect.widthPx}x${vbSbsRect.heightPx}`,
  );
  // Confirm the pre-fix failure mode would have squished VB SBS 3D to 4:3 under PSX calibration
  const psxCal = resolveSystemCalibrationConfig("psx", null, defaultConfigs);
  const squishedRect = computeServerDisplayRect(1000, 1000, 768, 224, psxCal, 1);
  assert.ok(Math.abs(squishedRect.widthPx / squishedRect.heightPx - 4 / 3) < 0.02);

  // Verify AppShell wires loadCalibrationForSystem in initializeSystemRuntimeState,
  // switchSystem (Local Server branch), and bootServerLibraryFile (plus wsActiveVertical reset).
  const appShellSrc = readFileSync(resolve(process.cwd(), "src/ui/app-shell.ts"), "utf8");
  assert.ok(appShellSrc.includes("private async loadCalibrationForSystem(slug: SystemSlug)"));
  const switchServerStart = appShellSrc.indexOf("if (this.serverConnected && this.serverCore) {\n      this.serverSystemLoaded = false;");
  assert.ok(switchServerStart > 0, "switchSystem Local Server branch missing");
  const switchServerSlice = appShellSrc.slice(switchServerStart, switchServerStart + 900);
  const switchCalIdx = switchServerSlice.indexOf("await this.loadCalibrationForSystem(slug);");
  const switchApplyIdx = switchServerSlice.indexOf("await this.applyDescriptorToUi(this.descriptor);");
  assert.ok(switchCalIdx > 0 && switchApplyIdx > switchCalIdx);

  const bootServerStart = appShellSrc.indexOf("private async bootServerLibraryFile(");
  assert.ok(bootServerStart > 0, "bootServerLibraryFile missing");
  const bootServerSlice = appShellSrc.slice(bootServerStart, bootServerStart + 1400);
  const bootVertResetIdx = bootServerSlice.indexOf("this.wsActiveVertical = false;");
  const bootCalIdx = bootServerSlice.indexOf("await this.loadCalibrationForSystem(desc.slug);");
  const bootApplyIdx = bootServerSlice.indexOf("await this.applyDescriptorToUi(desc);");
  assert.ok(bootVertResetIdx > 0, "bootServerLibraryFile must reset wsActiveVertical = false");
  assert.ok(bootCalIdx > 0 && bootApplyIdx > bootCalIdx);

  // 2. P1-2: WS/NGP/VB Slot 1 excluded from performBatteryFlush floppy pass & routed to OPFS "saves"
  assert.equal(shouldFlushMediaSlotInBatteryPass("ws", WS_MEDIA_SLOT.SRAM), false);
  assert.equal(shouldFlushMediaSlotInBatteryPass("ngp", NGP_MEDIA_SLOT.FLASH), false);
  assert.equal(shouldFlushMediaSlotInBatteryPass("vb", VB_MEDIA_SLOT.SRAM), false);
  // Real writable floppy slots still flush through the floppy pass
  assert.equal(shouldFlushMediaSlotInBatteryPass("msx", 2), true);
  assert.equal(shouldFlushMediaSlotInBatteryPass("pc88", 0), true);
  assert.equal(isDedicatedSaveNamespaceMediaSlot("ws", WS_MEDIA_SLOT.SRAM), true);
  assert.equal(isDedicatedSaveNamespaceMediaSlot("ngp", NGP_MEDIA_SLOT.FLASH), true);
  assert.equal(isDedicatedSaveNamespaceMediaSlot("vb", VB_MEDIA_SLOT.SRAM), true);
  assert.equal(isDedicatedSaveNamespaceMediaSlot("msx", 2), false);

  // Verify zero accidental writes to OPFS "floppies" when manually flushing WS/NGP/VB saves
  const flushOpfs = new OpfsStore();
  await flushOpfs.init();
  for (const [slug, slotId, key, bytes] of [
    ["ws", WS_MEDIA_SLOT.SRAM, wsSramFilename("ws-test"), new Uint8Array([1, 2, 3, 4])],
    ["ngp", NGP_MEDIA_SLOT.FLASH, ngpFlashFilename("ngp-test"), new Uint8Array([5, 6, 7, 8])],
    ["vb", VB_MEDIA_SLOT.SRAM, vbSramFilename("vb-test"), new Uint8Array([9, 10, 11, 12])],
  ] as const) {
    await flushOpfs.writeBytes("saves", key, bytes);
    if (shouldFlushMediaSlotInBatteryPass(slug, slotId)) {
      await flushOpfs.writeFloppyImage(key, bytes);
    }
  }
  assert.equal((await flushOpfs.listEntries("floppies")).length, 0);
  assert.equal((await flushOpfs.listEntries("saves")).length, 3);

  // 3. P1-3: Local Server mountFileIntoSlot (wmul:slot-upload) & ejectMediaSlot (wmul:slot-eject)
  const mountSlotIdx = appShellSrc.indexOf("private async mountFileIntoSlot(slotId: number, file: File)");
  assert.ok(mountSlotIdx > 0);
  const mountSlotSlice = appShellSrc.slice(mountSlotIdx, mountSlotIdx + 300);
  assert.ok(
    mountSlotSlice.includes("if (this.serverConnected && this.serverCore)") &&
      mountSlotSlice.includes("this.mountServerFileIntoSlot(slotId, file)"),
    "mountFileIntoSlot must route through serverCore when connected to Local Native Server",
  );
  const ejectSlotIdx = appShellSrc.indexOf("private async ejectMediaSlot(slotId: number)");
  assert.ok(ejectSlotIdx > 0);
  const ejectSlotSlice = appShellSrc.slice(ejectSlotIdx, ejectSlotIdx + 420);
  assert.ok(
    ejectSlotSlice.includes("if (this.serverConnected && this.serverCore)") &&
      ejectSlotSlice.includes("this.serverCore.ejectMedia(slotId)"),
    "ejectMediaSlot must route through serverCore.ejectMedia(slotId) when connected to Local Native Server",
  );

  // Exercise LocalServerCore per-slot mountDragFile + ejectMedia RPCs for WS/NGP/VB
  const slotOps: Array<{ op: string; params: Record<string, unknown> }> = [];
  let rejectNextFw: string | null = null;
  const serverFactory = (): ServerWebSocketLike => {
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
              sessionToken: "sess-qa",
              hostKind: "rust-cli",
              gpuBackend: "wgpu-metal",
              jitBackend: "cranelift",
              availableSystems: ["ws", "ngp", "vb"],
              rewindCapMb: 256,
              hasLocalLibrary: true,
            }),
          });
        } else if (decoded.type === ServerMsgType.ControlReq) {
          const params = (decoded.payload.params as Record<string, unknown>) ?? {};
          slotOps.push({ op: decoded.payload.op, params });
          if (decoded.payload.op === "mount_firmware" && rejectNextFw) {
            const msg = rejectNextFw;
            rejectNextFw = null;
            sock.onmessage?.({
              data: encodeControlResp({ reqId: decoded.payload.reqId, ok: false, error: msg }),
            });
            return;
          }
          sock.onmessage?.({
            data: encodeControlResp({ reqId: decoded.payload.reqId, ok: true, result: { ok: true } }),
          });
        }
      },
      close() {},
    };
    queueMicrotask(() => sock.onopen?.({}));
    return sock;
  };

  const makeMockDragFile = (name: string, bytes: Uint8Array) => ({
    name,
    size: bytes.byteLength,
    arrayBuffer: async () =>
      bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer,
    slice: (start?: number, end?: number) => {
      const sub = bytes.slice(start, end);
      return {
        arrayBuffer: async () =>
          sub.buffer.slice(sub.byteOffset, sub.byteOffset + sub.byteLength) as ArrayBuffer,
      };
    },
  });

  const qaServer = new LocalServerCore({ webSocketFactory: serverFactory });
  await qaServer.connect({ hostPort: "127.0.0.1:19877", token: "qa-tok" });
  await qaServer.mountDragFile(WS_MEDIA_SLOT.CART, makeMockDragFile("game.wsc", new Uint8Array(32)), "ws");
  await qaServer.mountDragFile(WS_MEDIA_SLOT.SRAM, makeMockDragFile("game.sav", new Uint8Array(16)), "ws");
  await qaServer.ejectMedia(WS_MEDIA_SLOT.SRAM);
  await qaServer.ejectMedia(WS_MEDIA_SLOT.CART);
  await qaServer.mountDragFile(NGP_MEDIA_SLOT.FLASH, makeMockDragFile("game.ngf", new Uint8Array(16)), "ngp");
  await qaServer.ejectMedia(NGP_MEDIA_SLOT.FLASH);
  await qaServer.mountDragFile(VB_MEDIA_SLOT.SRAM, makeMockDragFile("game.srm", new Uint8Array(16)), "vb");
  await qaServer.ejectMedia(VB_MEDIA_SLOT.SRAM);

  const dragOps = slotOps.filter((x) => x.op === "mount_drag_media");
  assert.equal(dragOps.length, 4);
  assert.equal(dragOps[0]?.params.slotId, WS_MEDIA_SLOT.CART);
  assert.equal(dragOps[0]?.params.system, "ws");
  assert.equal(dragOps[1]?.params.slotId, WS_MEDIA_SLOT.SRAM);
  assert.equal(dragOps[2]?.params.slotId, NGP_MEDIA_SLOT.FLASH);
  assert.equal(dragOps[3]?.params.slotId, VB_MEDIA_SLOT.SRAM);
  const ejectOps = slotOps.filter((x) => x.op === "eject_media").map((x) => x.params.slotId);
  assert.deepEqual(ejectOps, [WS_MEDIA_SLOT.SRAM, WS_MEDIA_SLOT.CART, NGP_MEDIA_SLOT.FLASH, VB_MEDIA_SLOT.SRAM]);

  // 4. P2-1: Rejected BYO ws-boot / ngp-bios firmware must NOT remain in OPFS in Local Server mode
  const fwOpfs = new OpfsStore();
  await fwOpfs.init();
  // Seed a stale/corrupt entry to verify rollback cleanup removes it on rejection
  await fwOpfs.writeFirmware("ws", "ws-boot", new Uint8Array(123));
  rejectNextFw = "invalid ws-boot firmware size";
  const rejectedWs = await mountServerFirmwareWithOpfsCleanup({
    slug: "ws",
    key: "ws-boot",
    bytes: new Uint8Array(512),
    mountFirmware: (k, b) => qaServer.mountFirmware(k, b),
    writeFirmware: (s, k, b) => fwOpfs.writeFirmware(s, k, b),
    deleteFirmware: (s, k) => fwOpfs.deleteFirmware(s, k),
  });
  assert.equal(rejectedWs.ok, false);
  assert.equal(await fwOpfs.readFirmware("ws", "ws-boot"), null);
  assert.equal((await fwOpfs.listFirmware("ws")).length, 0);

  rejectNextFw = "invalid ngp-bios firmware size";
  const rejectedNgp = await mountServerFirmwareWithOpfsCleanup({
    slug: "ngp",
    key: "ngp-bios",
    bytes: new Uint8Array(1024),
    mountFirmware: (k, b) => qaServer.mountFirmware(k, b),
    writeFirmware: (s, k, b) => fwOpfs.writeFirmware(s, k, b),
    deleteFirmware: (s, k) => fwOpfs.deleteFirmware(s, k),
  });
  assert.equal(rejectedNgp.ok, false);
  assert.equal(await fwOpfs.readFirmware("ngp", "ngp-bios"), null);
  assert.equal((await fwOpfs.listFirmware("ngp")).length, 0);

  // Accepted BYO ws-boot & ngp-bios DO persist cleanly to OPFS
  const validWsBoot = new Uint8Array(WS_BOOT_COLOR_SIZE_BYTES);
  validWsBoot[0] = 0xeb;
  const acceptedWs = await mountServerFirmwareWithOpfsCleanup({
    slug: "ws",
    key: "ws-boot",
    bytes: validWsBoot,
    mountFirmware: (k, b) => qaServer.mountFirmware(k, b),
    writeFirmware: (s, k, b) => fwOpfs.writeFirmware(s, k, b),
    deleteFirmware: (s, k) => fwOpfs.deleteFirmware(s, k),
  });
  assert.equal(acceptedWs.ok, true);
  assert.equal((await fwOpfs.readFirmware("ws", "ws-boot"))?.byteLength, WS_BOOT_COLOR_SIZE_BYTES);
  qaServer.dispose();

  // 5. P2-2: Active ws protection on .rom/.bin drops + .rtc (WS) / .srm (NGP) slot routing
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("ws", "msx", "homebrew.rom"), true);
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("ws", "psx", "homebrew.bin"), true);
  const psxExeMagic = new TextEncoder().encode("PS-X EXE\0\0\0\0");
  assert.equal(
    shouldKeepActiveSystemForSharedOpticalMedia("ws", "psx", "homebrew.bin", psxExeMagic),
    false,
    "Explicit PS-X EXE .bin must still auto-switch to PSX",
  );
  assert.equal(shouldKeepActiveSystemForSharedOpticalMedia("ws", "ngp", "homebrew.ngc"), false);
  assert.equal(detectMediaSlotForFilename("ws", "save.rtc", new Set()), WS_MEDIA_SLOT.SRAM);
  assert.equal(detectMediaSlotForFilename("ngp", "save.srm", new Set()), NGP_MEDIA_SLOT.FLASH);

  // 6. P3-2: Responsive CSS rules for dual D-Pad & WS horizontal/vertical touch layouts
  const mainCss = readFileSync(resolve(process.cwd(), "src/styles/main.css"), "utf8");
  assert.ok(mainCss.includes(".vpad-dpad--secondary"));
  assert.ok(mainCss.includes(".vpad-ws--horizontal"));
  assert.ok(mainCss.includes(".vpad-ws--vertical"));

  // 7. P3-3: Explicit ws/ngp/vb Slot 0 checks in hasPrimaryMountedMedia & WS header colorFlag bit 0
  assert.equal(hasPrimaryMountedMedia("ws", new Set([WS_MEDIA_SLOT.SRAM])), false);
  assert.equal(hasPrimaryMountedMedia("ws", new Set([WS_MEDIA_SLOT.CART])), true);
  assert.equal(hasPrimaryMountedMedia("ngp", new Set([NGP_MEDIA_SLOT.FLASH])), false);
  assert.equal(hasPrimaryMountedMedia("ngp", new Set([NGP_MEDIA_SLOT.CART])), true);
  assert.equal(hasPrimaryMountedMedia("vb", new Set([VB_MEDIA_SLOT.SRAM])), false);
  assert.equal(hasPrimaryMountedMedia("vb", new Set([VB_MEDIA_SLOT.CART])), true);

  const wsBit0Rom = new Uint8Array(64 * 1024);
  wsBit0Rom[wsBit0Rom.length - 9] = 0x03; // bit 0 set + upper bit set
  const bit0Info = inspectWsCartridgeHeader("homebrew.ws", wsBit0Rom);
  assert.equal(bit0Info.colorSupported, true);
  assert.equal(bit0Info.format, "wsc");

  const wsBit0ClearRom = new Uint8Array(64 * 1024);
  wsBit0ClearRom[wsBit0ClearRom.length - 9] = 0x02; // bit 0 clear, bit 1 set
  const bit0ClearInfo = inspectWsCartridgeHeader("homebrew.ws", wsBit0ClearRom);
  assert.equal(bit0ClearInfo.colorSupported, false);
  assert.equal(bit0ClearInfo.format, "ws");
});
