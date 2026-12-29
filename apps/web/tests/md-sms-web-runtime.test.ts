// SPDX-License-Identifier: MIT
// Comprehensive Phase 11 Wave 1 Sega Mega Drive (SystemId.Md = 11) & Independent
// Sega Master System / Game Gear (SystemId.Sms = 12) Web Runtime tests:
// - package.json invariants (`dependencies: {}`, `build:wasm:md`, `build:wasm:sms`)
// - Independent SystemId.Md = 11 ("md") & SystemId.Sms = 12 ("sms"), descriptors,
//   rational NTSC/PAL FPS, auto-detect (.md/.gen/.smd & .sms/.gg/.sg + header magic)
// - Display calibration (MD 320x224 / 256x224 / 320x448i Bob/Weave, SMS 256x192 / 240 & GG 160x144)
// - Exact WasmulatorMd & WasmulatorSms Hybrid ABI contracts + md-control.ts & sms-control.ts
// - 100% Rust <-> Web parity for all 4 Sega cheat decoders (MdGameGenieDecoder, MdParDecoder,
//   SmsGameGenieDecoder, SmsParDecoder) + Raw RAM routing & cheat panel hints
// - Neutral MIT SVG virtual touch pads (MD 6-button/3-button & SMS/GG) + 4P MD / 2P SMS InputFrame
// - OPFS SRAM/EEPROM persistence (2s debounce + BroadcastChannel lock) & optional sms-bios/gg-bios
// - MockCore("md") & MockCore("sms") full lifecycle (WMLT SaveState, Rewind, WMOV v2, RAM Search).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  getCheatFormatHint,
  getCheatPlaceholder,
  MdGameGenieDecoder,
  MdParDecoder,
  parseCheatCode,
  RamSearcher,
  SmsGameGenieDecoder,
  SmsParDecoder,
  validateCheatCode,
} from "../src/abi/cheats.js";
import {
  BUTTON_BITS,
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  packInputFrame,
  PAD_BIT,
  padButtonBit,
  unpackInputFrame,
} from "../src/abi/input-frame.js";
import {
  createSystemDescriptor,
  MockCore,
  smsProfileDisplayName,
} from "../src/abi/mock-core.js";
import {
  decodeWmlt,
  decodeWmov,
  encodeWmov,
  RewindBuffer,
} from "../src/abi/rewind-and-containers.js";
import {
  DEFAULT_MD_RUNTIME_CONFIG,
  DEFAULT_MD_VIDEO_OPTIONS,
  DEFAULT_SMS_RUNTIME_CONFIG,
  DEFAULT_SMS_VIDEO_OPTIONS,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  detectSystemFromMedia,
  GG_DISPLAY_HEIGHT,
  GG_DISPLAY_WIDTH,
  MD_DISPLAY_HEIGHT,
  MD_DISPLAY_MAX_HEIGHT,
  MD_DISPLAY_MAX_WIDTH,
  MD_DISPLAY_WIDTH,
  MD_MEDIA_SLOT,
  MD_NTSC_FPS,
  MD_PAL_FPS,
  MD_REGION_CODE,
  mdRegionFromCode,
  SMS_DISPLAY_HEIGHT,
  SMS_DISPLAY_MAX_HEIGHT,
  SMS_DISPLAY_MAX_WIDTH,
  SMS_DISPLAY_WIDTH,
  SMS_FIRMWARE_KEYS,
  SMS_FM_MODE_CODE,
  SMS_MEDIA_SLOT,
  SMS_NTSC_FPS,
  SMS_PAL_FPS,
  SMS_PROFILE_CODE,
  smsFmModeFromCode,
  smsProfileFromCode,
  SYSTEM_SLUGS,
  SystemId,
  systemIdFromSlug,
  systemSlugFromId,
  type MdRegion,
  type SmsFmMode,
  type SmsProfile,
} from "../src/abi/types.js";
import {
  normalizeRustDescriptor,
  WasmHybridCore,
  type WasmBridgeMachineInstance,
} from "../src/abi/wasm-loader.js";
import {
  buildDefaultBindings,
  InputManager,
  type GamepadLike,
} from "../src/input/input-manager.js";
import {
  deriveVirtualPadLayout,
  DPAD_HIT_RECTS,
  renderVirtualPadSvgMarkup,
} from "../src/input/virtual-pad-svg.js";
import {
  applyGgLcdColorCorrectionRgb,
  computeDisplayViewport,
  createCalibrationForSystem,
  describeFramePresentation,
  ggCram12ToRgb888,
  mdCram9ToRgb888,
  resolveLogicalDisplaySize,
  smsCram6ToRgb888,
} from "../src/renderer/calibration.js";
import { DebouncedFlushController } from "../src/storage/debounced-flush.js";
import {
  OpfsLockManager,
  type OpfsLockChannelLike,
} from "../src/storage/opfs-lock.js";
import {
  classifyFirmwareSlotStatus,
  inspectMdMediaHeader,
  inspectSmsMediaHeader,
  OpfsStore,
  validateSmsFirmwareBytes,
} from "../src/storage/opfs-store.js";
import {
  formatSmsFirmwareStatus,
  MD_CONFIG_STORAGE_KEY,
  MD_DIRECT_BOOT_BADGE,
  mdBatterySaveFilename,
  resolveMdRuntimeConfig,
  resolveSmsRuntimeConfig,
  SMS_CONFIG_STORAGE_KEY,
  SMS_DIRECT_BOOT_DEFAULT_BADGE,
  smsBatterySaveFilename,
} from "../src/ui/shell-policy.js";
import { resolveRendererCalibration } from "../src/worker/gb-control.js";
import {
  dispatchMdControlMessage,
  getMdRuntimeConfig,
  normalizeMdVideoOptions,
} from "../src/worker/md-control.js";
import {
  dispatchSmsControlMessage,
  getSmsRuntimeConfig,
  normalizeSmsVideoOptions,
} from "../src/worker/sms-control.js";
import { dispatchSnesControlMessage } from "../src/worker/snes-control.js";

function makeBaseBridge(
  displayName: string,
  fpsNum: number,
  fpsDen: number,
  maxW: number,
  maxH: number,
  ramBytes: number,
  overrides: Partial<WasmBridgeMachineInstance> = {},
): WasmBridgeMachineInstance {
  return {
    descriptor_json: () =>
      JSON.stringify({
        display_name: displayName,
        native_fps_num: fpsNum,
        native_fps_den: fpsDen,
        supports_gpu_3d: false,
        supports_save_state: true,
        default_rewind_stride: 1,
      }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 4096,
    video_buffer_len: () => maxW * maxH * 4,
    video_width: () => maxW,
    video_height: () => maxH,
    video_format: () => 0,
    video_field: () => 0,
    audio_buffer_ptr: () => 4096 + maxW * maxH * 4,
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
    clear_firmware: () => {},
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
    debug_memory_regions_json: () => JSON.stringify([{ id: 0, size: ramBytes }]),
    debug_read_memory: () => new Uint8Array(0),
    debug_write_memory: () => 0,
    ...overrides,
  };
}

function makeStandardPad(pressedIndices: readonly number[]): GamepadLike {
  const buttons = Array.from({ length: 19 }, (_, i) => {
    const pressed = pressedIndices.includes(i);
    return { pressed, value: pressed ? 1 : 0 };
  });
  return { buttons, axes: [0, 0, 0, 0] };
}

function createInMemoryBroadcastBus() {
  const endpoints: Array<{
    listeners: Set<(ev: MessageEvent) => void>;
    channel: OpfsLockChannelLike;
  }> = [];
  const createChannel = (): OpfsLockChannelLike => {
    const listeners = new Set<(ev: MessageEvent) => void>();
    const channel: OpfsLockChannelLike = {
      postMessage(message: unknown) {
        for (const ep of endpoints) {
          if (ep.channel === channel) continue;
          for (const fn of ep.listeners) {
            fn({ data: message } as MessageEvent);
          }
        }
      },
      addEventListener(_type, listener) {
        listeners.add(listener);
      },
      removeEventListener(_type, listener) {
        listeners.delete(listener);
      },
      close() {
        listeners.clear();
      },
    };
    endpoints.push({ listeners, channel });
    return channel;
  };
  return { createChannel };
}

test("apps/web/package.json preserves zero runtime dependencies and defines BOTH build:wasm:md and build:wasm:sms", () => {
  const pkgPath = resolve(process.cwd(), "package.json");
  const pkg = JSON.parse(readFileSync(pkgPath, "utf8")) as {
    dependencies?: Record<string, string>;
    scripts?: Record<string, string>;
  };

  assert.deepEqual(pkg.dependencies ?? {}, {});
  assert.ok(pkg.scripts?.["build:wasm:md"], "build:wasm:md script must exist");
  assert.ok(pkg.scripts?.["build:wasm:sms"], "build:wasm:sms script must exist");
  assert.ok(/-p wasmulator-md\b/.test(pkg.scripts!["build:wasm:md"]!));
  assert.ok(/--out-name wasmulator-md\b/.test(pkg.scripts!["build:wasm:md"]!));
  assert.ok(/public\/wasm\/wasmulator-md\.wasm/.test(pkg.scripts!["build:wasm:md"]!));
  assert.ok(/\+simd128/.test(pkg.scripts!["build:wasm:md"]!));

  assert.ok(/-p wasmulator-sms\b/.test(pkg.scripts!["build:wasm:sms"]!));
  assert.ok(/--out-name wasmulator-sms\b/.test(pkg.scripts!["build:wasm:sms"]!));
  assert.ok(/public\/wasm\/wasmulator-sms\.wasm/.test(pkg.scripts!["build:wasm:sms"]!));
  assert.ok(/\+simd128/.test(pkg.scripts!["build:wasm:sms"]!));
});

test("Mega Drive (SystemId.Md = 11) and SMS/Game Gear (SystemId.Sms = 12) descriptors, constants & auto-detect are strictly independent", () => {
  assert.equal(SystemId.Md, 11);
  assert.equal(SystemId.Sms, 12);
  assert.equal(systemSlugFromId(SystemId.Md), "md");
  assert.equal(systemIdFromSlug("md"), SystemId.Md);
  assert.equal(systemSlugFromId(SystemId.Sms), "sms");
  assert.equal(systemIdFromSlug("sms"), SystemId.Sms);
  assert.ok(SYSTEM_SLUGS.includes("md"));
  assert.ok(SYSTEM_SLUGS.includes("sms"));

  // Region / profile / FM numeric wire codes round-trip cleanly
  const regions: MdRegion[] = ["auto", "ntsc-u", "ntsc-j", "pal"];
  for (const r of regions) {
    assert.equal(mdRegionFromCode(MD_REGION_CODE[r]), r);
  }
  const profiles: SmsProfile[] = [
    "auto",
    "sms-ntsc",
    "sms-pal",
    "sms-japan-fm",
    "game-gear",
    "sg1000",
  ];
  for (const p of profiles) {
    assert.equal(smsProfileFromCode(SMS_PROFILE_CODE[p]), p);
  }
  const fmModes: SmsFmMode[] = ["auto", "on", "off"];
  for (const fm of fmModes) {
    assert.equal(smsFmModeFromCode(SMS_FM_MODE_CODE[fm]), fm);
  }

  // Mega Drive descriptor contract
  const md = createSystemDescriptor("md");
  assert.equal(md.id, SystemId.Md);
  assert.equal(md.slug, "md");
  assert.equal(md.displayName, "Mega Drive");
  assert.equal(md.nativeFpsNum, MD_NTSC_FPS.num);
  assert.equal(md.nativeFpsDen, MD_NTSC_FPS.den);
  assert.ok(Math.abs(md.nativeFpsNum / md.nativeFpsDen - 59.9227) < 0.001);
  assert.ok(Math.abs(MD_PAL_FPS.num / MD_PAL_FPS.den - 49.7015) < 0.001);
  assert.equal(md.supportsGpu3d, false);
  assert.equal(md.supportsSaveState, true);
  assert.equal(md.defaultRewindStride, 1);
  assert.deepEqual(md.displays[0], {
    id: 0,
    label: "VDP Output",
    maxWidth: MD_DISPLAY_MAX_WIDTH,
    maxHeight: MD_DISPLAY_MAX_HEIGHT,
    parNum: 1,
    parDen: 1,
    aspectNum: 4,
    aspectDen: 3,
    touchCapable: false,
  });
  assert.equal(md.inputPorts.length, 4);
  for (let p = 0; p < 4; p++) {
    const dev = md.inputPorts[p]!.device;
    assert.equal(dev.kind, "gamepad");
    if (dev.kind === "gamepad") {
      assert.deepEqual(dev.buttons, [
        "UP",
        "DOWN",
        "LEFT",
        "RIGHT",
        "A",
        "B",
        "C",
        "X",
        "Y",
        "Z",
        "START",
        "MODE",
      ]);
    }
  }
  assert.equal(md.mediaSlots.length, 2);
  assert.equal(md.mediaSlots[0]!.slotId, MD_MEDIA_SLOT.CARTRIDGE);
  assert.deepEqual(md.mediaSlots[0]!.extensions, [".md", ".gen", ".smd"]);
  assert.equal(md.mediaSlots[1]!.slotId, MD_MEDIA_SLOT.SAVE);
  assert.equal(md.mediaSlots[1]!.writable, true);
  assert.equal(md.firmwareSlots.length, 0);

  // SMS / Game Gear descriptor contract (independent)
  const sms = createSystemDescriptor("sms");
  assert.equal(sms.id, SystemId.Sms);
  assert.equal(sms.slug, "sms");
  assert.equal(sms.displayName, "SMS / Game Gear");
  assert.equal(sms.nativeFpsNum, SMS_NTSC_FPS.num);
  assert.equal(sms.nativeFpsDen, SMS_NTSC_FPS.den);
  assert.ok(Math.abs(sms.nativeFpsNum / sms.nativeFpsDen - 59.9227) < 0.001);
  assert.ok(Math.abs(SMS_PAL_FPS.num / SMS_PAL_FPS.den - 49.7015) < 0.001);
  assert.equal(sms.supportsGpu3d, false);
  assert.equal(sms.supportsSaveState, true);
  assert.equal(sms.defaultRewindStride, 1);
  assert.deepEqual(sms.displays[0], {
    id: 0,
    label: "VDP Output",
    maxWidth: SMS_DISPLAY_MAX_WIDTH,
    maxHeight: SMS_DISPLAY_MAX_HEIGHT,
    parNum: 1,
    parDen: 1,
    aspectNum: 4,
    aspectDen: 3,
    touchCapable: false,
  });
  assert.equal(sms.inputPorts.length, 2);
  assert.equal(sms.inputPorts[0]!.device.kind, "gamepad");
  if (sms.inputPorts[0]!.device.kind === "gamepad") {
    assert.deepEqual(sms.inputPorts[0]!.device.buttons, [
      "UP",
      "DOWN",
      "LEFT",
      "RIGHT",
      "1",
      "2",
      "PAUSE",
    ]);
  }
  assert.equal(sms.mediaSlots.length, 2);
  assert.equal(sms.mediaSlots[0]!.slotId, SMS_MEDIA_SLOT.CARTRIDGE);
  assert.deepEqual(sms.mediaSlots[0]!.extensions, [".sms", ".gg", ".sg"]);
  assert.equal(sms.mediaSlots[1]!.slotId, SMS_MEDIA_SLOT.SAVE);
  assert.equal(sms.mediaSlots[1]!.writable, true);
  assert.deepEqual(
    sms.firmwareSlots.map((f) => f.key),
    [...SMS_FIRMWARE_KEYS],
  );
  assert.equal(sms.firmwareSlots.every((f) => !f.required && f.hleAvailable), true);

  // Extension & header auto-detection
  assert.equal(detectSystemFromFilename("homebrew.md"), "md");
  assert.equal(detectSystemFromFilename("homebrew.gen"), "md");
  assert.equal(detectSystemFromFilename("homebrew.smd"), "md");
  assert.equal(detectSystemFromFilename("homebrew.sms"), "sms");
  assert.equal(detectSystemFromFilename("homebrew.gg"), "sms");
  assert.equal(detectSystemFromFilename("homebrew.sg"), "sms");

  // Header auto-detect for raw .bin files without colliding with PSX/PSP
  const mdBin = new Uint8Array(0x200);
  const mdSig = "SEGA MEGA DRIVE ";
  for (let i = 0; i < mdSig.length; i++) mdBin[0x100 + i] = mdSig.charCodeAt(i);
  mdBin[0x1f0] = "E".charCodeAt(0);
  assert.equal(detectSystemFromMedia("homebrew.bin", mdBin), "md");
  assert.equal(inspectMdMediaHeader("homebrew.bin", mdBin).regionHint, "pal");

  const smdBin = new Uint8Array(512 + 16384);
  smdBin[8] = 0xaa;
  smdBin[9] = 0xbb;
  smdBin[10] = 0x06;
  assert.equal(detectSystemFromMedia("copier.bin", smdBin), "md");
  assert.equal(inspectMdMediaHeader("copier.smd", smdBin).format, "smd-interleaved");

  const smsBin = new Uint8Array(0x8000);
  const tmr = "TMR SEGA";
  for (let i = 0; i < tmr.length; i++) smsBin[0x7ff0 + i] = tmr.charCodeAt(i);
  smsBin[0x7fff] = 0x3a; // region nibble 3 = SMS Japan FM
  assert.equal(detectSystemFromMedia("homebrew.bin", smsBin), "sms");
  const smsInspect = inspectSmsMediaHeader("homebrew.sms", smsBin);
  assert.equal(smsInspect.hasTmrSegaHeader, true);
  assert.equal(smsInspect.suggestedProfile, "sms-japan-fm");

  const ggInspect = inspectSmsMediaHeader("handheld.gg", new Uint8Array(1024));
  assert.equal(ggInspect.suggestedProfile, "game-gear");
  const sgInspect = inspectSmsMediaHeader("legacy.sg", new Uint8Array(1024));
  assert.equal(sgInspect.suggestedProfile, "sg1000");

  // Media slot routing
  assert.equal(detectMediaSlotForFilename("md", "demo.md"), MD_MEDIA_SLOT.CARTRIDGE);
  assert.equal(detectMediaSlotForFilename("md", "demo.srm"), MD_MEDIA_SLOT.SAVE);
  assert.equal(detectMediaSlotForFilename("md", "demo.eep"), MD_MEDIA_SLOT.SAVE);
  assert.equal(detectMediaSlotForFilename("sms", "demo.sms"), SMS_MEDIA_SLOT.CARTRIDGE);
  assert.equal(detectMediaSlotForFilename("sms", "demo.gg"), SMS_MEDIA_SLOT.CARTRIDGE);
  assert.equal(detectMediaSlotForFilename("sms", "demo.sav"), SMS_MEDIA_SLOT.SAVE);
});

test("MD & SMS/GG display calibration handles 320x224/320x448i Bob/Weave, 256x192/240 & 160x144 GG colors", () => {
  // MD 4:3 DAR default & 320x448 interlace logical height halving
  const mdCal = createCalibrationForSystem("md");
  assert.equal(mdCal.parMode, "4:3");
  assert.equal(mdCal.overscanCrop, false);
  assert.equal(mdCal.deinterlace, "weave");

  const log448 = resolveLogicalDisplaySize(MD_DISPLAY_WIDTH, MD_DISPLAY_MAX_HEIGHT);
  assert.equal(log448.logicalWidth, 320);
  assert.equal(log448.logicalHeight, 224);
  assert.equal(log448.isInterlacedHeight, true);

  const vp224 = computeDisplayViewport(960, 720, 320, 224, mdCal);
  const vp448 = computeDisplayViewport(960, 720, 320, 448, mdCal);
  assert.ok(Math.abs(vp224.width / vp224.height - 4 / 3) < 0.02);
  assert.equal(vp224.width, vp448.width);
  assert.equal(vp224.height, vp448.height);

  // Bob field shift differs between even & odd single-field frames
  const mdBobCal = createCalibrationForSystem("md", { deinterlace: "bob" });
  const vpEven = computeDisplayViewport(960, 720, 320, 224, mdBobCal, "even");
  const vpOdd = computeDisplayViewport(960, 720, 320, 224, mdBobCal, "odd");
  assert.ok(vpEven.uvMinY !== vpOdd.uvMinY);

  const meta448 = describeFramePresentation({
    displayId: 0,
    width: 320,
    height: 448,
    strideBytes: 320 * 4,
    format: "rgba8888",
    pixels: new Uint8Array(320 * 448 * 4),
    interlacedField: "odd",
  });
  assert.equal(meta448.isInterlaced, true);
  assert.equal(meta448.logicalHeight, 224);

  // MD 9-bit CRAM nonlinear 3-bit DAC curve
  assert.deepEqual(mdCram9ToRgb888(0x000), [0, 0, 0]);
  assert.deepEqual(mdCram9ToRgb888(0x1ff), [255, 255, 255]);
  const midMd = mdCram9ToRgb888(0o444); // 4 in each 3-bit channel -> 144
  assert.deepEqual(midMd, [144, 144, 144]);

  // SMS / GG calibration & color helpers
  const smsCal = createCalibrationForSystem("sms");
  assert.equal(smsCal.parMode, "4:3");
  assert.equal(smsCal.lcdColorCorrection, false);
  const vpSms = computeDisplayViewport(800, 600, SMS_DISPLAY_WIDTH, SMS_DISPLAY_HEIGHT, smsCal);
  const vpGg = computeDisplayViewport(800, 600, GG_DISPLAY_WIDTH, GG_DISPLAY_HEIGHT, {
    ...smsCal,
    parMode: "1:1",
  });
  assert.ok(Math.abs(vpSms.width / vpSms.height - 4 / 3) < 0.02);
  assert.ok(Math.abs(vpGg.width / vpGg.height - 160 / 144) < 0.02);

  assert.deepEqual(smsCram6ToRgb888(0x00), [0, 0, 0]);
  assert.deepEqual(smsCram6ToRgb888(0x3f), [255, 255, 255]);
  assert.deepEqual(ggCram12ToRgb888(0xfff), [255, 255, 255]);
  const ggRaw = ggCram12ToRgb888(0x0f0); // pure green [0, 255, 0]
  assert.deepEqual(ggRaw, [0, 255, 0]);
  const ggCc = applyGgLcdColorCorrectionRgb(ggRaw[0], ggRaw[1], ggRaw[2]);
  assert.ok(ggCc[0] > 0 && ggCc[2] > 0 && ggCc[1] < 255, "GG LCD CC cross-talk adjusts pure green");

  // Double color-correction guard for SMS
  const guarded = resolveRendererCalibration(
    "sms",
    { ...smsCal, lcdColorCorrection: true },
    false,
    true,
  );
  assert.equal(guarded.lcdColorCorrection, false);
});

test("WasmHybridCore('md') & md-control.ts enforce exact WasmulatorMd WASM contract", () => {
  const calls: Array<{ method: string; args: unknown[] }> = [];
  let exportedSave = new Uint8Array([0x53, 0x52, 0x41, 0x4d]);
  const bridge = makeBaseBridge(
    "Mega Drive",
    MD_NTSC_FPS.num,
    MD_NTSC_FPS.den,
    MD_DISPLAY_MAX_WIDTH,
    MD_DISPLAY_MAX_HEIGHT,
    65536,
    {
      video_options_json: () =>
        JSON.stringify({
          deinterlace_bob: true,
          composite_blend: true,
          sprite_limit: false,
          ym2612_ladder: false,
        }),
      set_video_options: (bob, comp, spr, ladder) => {
        calls.push({ method: "set_video_options", args: [bob, comp, spr, ladder] });
      },
      set_pad_mode: (sixBtn) => {
        calls.push({ method: "set_pad_mode", args: [sixBtn] });
      },
      set_region: (reg) => {
        calls.push({ method: "set_region", args: [reg] });
      },
      mount_media: (slot, bytes, writable) => {
        calls.push({ method: "mount_media", args: [slot, bytes.byteLength, writable] });
        if (slot === MD_MEDIA_SLOT.SAVE) {
          exportedSave = new Uint8Array(bytes);
        }
      },
      export_media: (slot) => {
        calls.push({ method: "export_media", args: [slot] });
        return slot === MD_MEDIA_SLOT.SAVE ? exportedSave : new Uint8Array(0);
      },
    },
  );

  const mem = new WebAssembly.Memory({ initial: 16 });
  const core = new WasmHybridCore("md", mem, bridge);
  assert.equal(core.descriptor.id, SystemId.Md);
  assert.equal(core.getRamSize(), 65536);

  // Initial video_options_json hydration
  assert.deepEqual(core.getMdVideoOptions(), {
    deinterlace: "bob",
    compositeBlend: true,
    spriteLimit: false,
    ym2612Ladder: false,
  });

  // Worker control dispatcher: set-md-region (u8 code)
  const rPal = dispatchMdControlMessage(core, { type: "set-md-region", region: "pal" });
  assert.equal(rPal.clearRewind, true);
  assert.deepEqual(rPal.response, {
    type: "md-region-updated",
    region: "pal",
    nativeFpsNum: MD_PAL_FPS.num,
    nativeFpsDen: MD_PAL_FPS.den,
  });
  assert.deepEqual(calls.at(-1), { method: "set_region", args: [3] });

  dispatchMdControlMessage(core, { type: "set-md-region", region: "ntsc-j" });
  assert.deepEqual(calls.at(-1), { method: "set_region", args: [2] });
  assert.equal(core.descriptor.nativeFpsNum, MD_NTSC_FPS.num);

  // Worker control dispatcher: set-md-pad-mode (bool)
  const rPad3 = dispatchMdControlMessage(core, { type: "set-md-pad-mode", mode: "3button" });
  assert.deepEqual(rPad3.response, { type: "md-pad-mode-updated", mode: "3button" });
  assert.deepEqual(calls.at(-1), { method: "set_pad_mode", args: [false] });

  const rPad6 = dispatchMdControlMessage(core, { type: "set-md-pad-mode", mode: "6button" });
  assert.deepEqual(rPad6.response, { type: "md-pad-mode-updated", mode: "6button" });
  assert.deepEqual(calls.at(-1), { method: "set_pad_mode", args: [true] });

  // Worker control dispatcher: set-md-video-options (4 bools)
  const nextOpts = normalizeMdVideoOptions({
    deinterlace: "weave",
    compositeBlend: true,
    spriteLimit: true,
    ym2612Ladder: true,
  });
  const rVid = dispatchMdControlMessage(core, {
    type: "set-md-video-options",
    options: nextOpts,
  });
  assert.deepEqual(rVid.response, { type: "md-video-options-updated", options: nextOpts });
  assert.deepEqual(calls.at(-1), {
    method: "set_video_options",
    args: [false, true, true, true],
  });

  // getMdRuntimeConfig snapshot
  assert.deepEqual(getMdRuntimeConfig(core), {
    region: "ntsc-j",
    padMode: "6button",
    videoOptions: nextOpts,
  });

  // Save RAM export/load via slot 1
  const loadedSave = new Uint8Array([0xaa, 0xbb, 0xcc, 0xdd]);
  core.loadBatteryRam(loadedSave);
  const outSave = core.getBatteryRam();
  assert.deepEqual(outSave, loadedSave);
  assert.ok(calls.some((c) => c.method === "export_media" && c.args[0] === MD_MEDIA_SLOT.SAVE));
});

test("WasmHybridCore('sms') & sms-control.ts enforce exact WasmulatorSms WASM contract & optional sms-bios/gg-bios", () => {
  const calls: Array<{ method: string; args: unknown[] }> = [];
  let exportedSave = new Uint8Array([0x11, 0x22, 0x33, 0x44]);
  const bridge = makeBaseBridge(
    "SMS / Game Gear",
    SMS_NTSC_FPS.num,
    SMS_NTSC_FPS.den,
    SMS_DISPLAY_MAX_WIDTH,
    SMS_DISPLAY_MAX_HEIGHT,
    8192,
    {
      video_options_json: () =>
        JSON.stringify({
          fm_mode: 1,
          sprite_limit: false,
          gg_lcd_cc: false,
        }),
      set_profile: (profileCode) => {
        calls.push({ method: "set_profile", args: [profileCode] });
      },
      set_video_options: (fmMode, sprLimit, ggCc) => {
        calls.push({ method: "set_video_options", args: [fmMode, sprLimit, ggCc] });
      },
      mount_media: (slot, bytes, writable) => {
        calls.push({ method: "mount_media", args: [slot, bytes.byteLength, writable] });
        if (slot === SMS_MEDIA_SLOT.SAVE) {
          exportedSave = new Uint8Array(bytes);
        }
      },
      export_media: (slot) => {
        calls.push({ method: "export_media", args: [slot] });
        return slot === SMS_MEDIA_SLOT.SAVE ? exportedSave : new Uint8Array(0);
      },
      mount_firmware: (id, bytes) => {
        calls.push({ method: "mount_firmware", args: [id, bytes.byteLength] });
      },
      clear_firmware: (id) => {
        calls.push({ method: "clear_firmware", args: [id] });
      },
    },
  );

  const mem = new WebAssembly.Memory({ initial: 16 });
  const core = new WasmHybridCore("sms", mem, bridge);
  assert.equal(core.descriptor.id, SystemId.Sms);
  assert.equal(core.getRamSize(), 8192);
  assert.equal(core.handlesNativeSmsColorCorrection, true);

  // Initial video_options_json hydration
  assert.deepEqual(core.getSmsVideoOptions(), {
    fmSoundUnit: "on",
    spriteLimit: false,
    ggLcdColorCorrection: false,
  });

  // Worker control dispatcher: set-sms-profile (u8 code 0..5)
  const rPal = dispatchSmsControlMessage(core, {
    type: "set-sms-profile",
    profile: "sms-pal",
  });
  assert.equal(rPal.clearRewind, true);
  assert.deepEqual(rPal.response, {
    type: "sms-profile-updated",
    profile: "sms-pal",
    displayName: smsProfileDisplayName("sms-pal"),
    nativeFpsNum: SMS_PAL_FPS.num,
    nativeFpsDen: SMS_PAL_FPS.den,
  });
  assert.deepEqual(calls.at(-1), { method: "set_profile", args: [2] });

  const rGg = dispatchSmsControlMessage(core, {
    type: "set-sms-profile",
    profile: "game-gear",
  });
  assert.deepEqual(rGg.response, {
    type: "sms-profile-updated",
    profile: "game-gear",
    displayName: "Game Gear",
    nativeFpsNum: SMS_NTSC_FPS.num,
    nativeFpsDen: SMS_NTSC_FPS.den,
  });
  assert.deepEqual(calls.at(-1), { method: "set_profile", args: [4] });

  // Worker control dispatcher: set-sms-video-options (u8, bool, bool)
  const nextOpts = normalizeSmsVideoOptions({
    fmSoundUnit: "off",
    spriteLimit: true,
    ggLcdColorCorrection: true,
  });
  const rVid = dispatchSmsControlMessage(core, {
    type: "set-sms-video-options",
    options: nextOpts,
  });
  assert.deepEqual(rVid.response, { type: "sms-video-options-updated", options: nextOpts });
  assert.deepEqual(calls.at(-1), {
    method: "set_video_options",
    args: [2, true, true],
  });

  assert.deepEqual(getSmsRuntimeConfig(core), {
    profile: "game-gear",
    videoOptions: nextOpts,
  });

  // Optional BYO sms-bios & gg-bios mount + clear_firmware(&str) + invalid size rejection
  const validSmsBios = new Uint8Array(8192).fill(0xc9);
  const validGgBios = new Uint8Array(1024).fill(0xc9);
  const fwMountSms = dispatchSnesControlMessage(core, {
    type: "mount-firmware",
    slotKey: "sms-bios",
    bytes: validSmsBios,
  });
  assert.equal(fwMountSms.response?.type === "firmware-mounted" && fwMountSms.response.ok, true);
  assert.deepEqual(calls.at(-1), { method: "mount_firmware", args: ["sms-bios", 8192] });

  const fwMountGg = dispatchSnesControlMessage(core, {
    type: "mount-firmware",
    slotKey: "gg-bios",
    bytes: validGgBios,
  });
  assert.equal(fwMountGg.response?.type === "firmware-mounted" && fwMountGg.response.ok, true);
  assert.deepEqual(calls.at(-1), { method: "mount_firmware", args: ["gg-bios", 1024] });

  const fwBad = dispatchSnesControlMessage(core, {
    type: "mount-firmware",
    slotKey: "sms-bios",
    bytes: new Uint8Array(123),
  });
  assert.equal(fwBad.response?.type === "firmware-mounted" && fwBad.response.ok, false);

  const fwClear = dispatchSnesControlMessage(core, {
    type: "clear-firmware",
    slotKey: "gg-bios",
  });
  assert.equal(fwClear.response?.type === "firmware-cleared" && fwClear.response.ok, true);
  assert.deepEqual(calls.at(-1), { method: "clear_firmware", args: ["gg-bios"] });

  // Save RAM export/load via slot 1
  const smsSave = new Uint8Array([0xde, 0xad, 0xbe, 0xef]);
  core.loadBatteryRam(smsSave);
  assert.deepEqual(core.getBatteryRam(), smsSave);
  assert.ok(calls.some((c) => c.method === "export_media" && c.args[0] === SMS_MEDIA_SLOT.SAVE));

  // Rust descriptor JSON normalizes sms-bios/gg-bios into category "bios"
  const normDesc = normalizeRustDescriptor(
    "sms",
    JSON.stringify({
      display_name: "SMS / Game Gear",
      firmware_slots: [
        { slot_id: 0, id: "sms-bios", display_name: "SMS BIOS", required: false, hle_available: true },
        { slot_id: 1, id: "gg-bios", display_name: "GG BIOS", required: false, hle_available: true },
      ],
    }),
  );
  assert.deepEqual(
    normDesc.firmwareSlots.map((s) => [s.key, s.category]),
    [
      ["sms-bios", "bios"],
      ["gg-bios", "bios"],
    ],
  );
});

test("All 4 Sega cheat decoders match Rust crates/runtime-common 100% identically (MD GG/PAR & SMS/GG GG/PAR)", () => {
  // 1. MdGameGenieDecoder exact reference vectors locked with Rust (#102)
  const vectors: ReadonlyArray<readonly [string, number, number]> = [
    ["AAAA-AAAA", 0x000000, 0x0000],
    ["ATBT-AA32", 0x000338, 0x6004],
    ["REBT-A6XJ", 0x000368, 0x4e71],
    ["AJDV-4A4L", 0x1d074a, 0x6002],
  ];
  for (const [code, expAddr, expVal] of vectors) {
    const decoded = MdGameGenieDecoder.decode(code.toLowerCase().replace("-", " "));
    assert.equal(decoded.kind, "rom-compare-replace");
    assert.equal(decoded.size, 2);
    assert.equal(decoded.addr, expAddr);
    assert.equal(decoded.value, expVal);
    assert.equal(decoded.compare, undefined);
    assert.equal(decoded.code, code);

    // Via parseCheatCode(..., "md")
    const viaParse = parseCheatCode(code, undefined, "md");
    assert.equal(viaParse.addr, expAddr);
    assert.equal(viaParse.value, expVal);
    assert.equal(viaParse.kind, "rom-compare-replace");
    assert.equal(viaParse.size, 2);
  }
  // 9999-9999 sets all 40 bits (full 24-bit addr + 16-bit value bijection check)
  const allOnes = MdGameGenieDecoder.decodeWord("9999-9999");
  assert.equal(allOnes.addr, 0xffffff);
  assert.equal(allOnes.value, 0xffff);
  // Reject disallowed letters (I, O, Q, U) & bad length
  assert.throws(() => MdGameGenieDecoder.decode("IIII-AAAA"));
  assert.throws(() => MdGameGenieDecoder.decode("OOOO-AAAA"));
  assert.throws(() => MdGameGenieDecoder.decode("QQQQ-AAAA"));
  assert.throws(() => MdGameGenieDecoder.decode("UUUU-AAAA"));
  assert.throws(() => MdGameGenieDecoder.decode("AAAA-AAA"));

  // 2. MdParDecoder (0xFF0000..=0xFFFFFF -> 64 KiB WRAM addr & 0xFFFF; <0x400000 -> CoW ROM; middle rejected)
  const mdParRam16 = parseCheatCode("FF1234:0099", "HP", "md");
  assert.equal(mdParRam16.kind, "ram-write");
  assert.equal(mdParRam16.addr, 0x1234);
  assert.equal(mdParRam16.size, 2);
  assert.equal(mdParRam16.value, 0x0099);
  assert.equal(mdParRam16.code, "FF1234:0099");

  const mdParRam8 = parseCheatCode("FF000A-7F", undefined, "md");
  assert.equal(mdParRam8.kind, "ram-write");
  assert.equal(mdParRam8.addr, 0x000a);
  assert.equal(mdParRam8.size, 1);
  assert.equal(mdParRam8.value, 0x7f);
  assert.equal(mdParRam8.code, "FF000A:7F");

  const mdParRom16 = parseCheatCode("001234:4E71", undefined, "md");
  assert.equal(mdParRom16.kind, "rom-compare-replace");
  assert.equal(mdParRom16.addr, 0x001234);
  assert.equal(mdParRom16.size, 2);
  assert.equal(mdParRom16.value, 0x4e71);

  const mdParRom8 = MdParDecoder.decode("3FFFFF:AB");
  assert.equal(mdParRom8.kind, "rom-compare-replace");
  assert.equal(mdParRom8.addr, 0x3fffff);
  assert.equal(mdParRom8.size, 1);
  assert.equal(mdParRom8.value, 0xab);

  // Middle unmapped/I/O range rejected strictly
  assert.throws(() => MdParDecoder.decode("400000:0001"));
  assert.throws(() => MdParDecoder.decode("FEFFFF:FF"));
  assert.equal(validateCheatCode("400000:0001", "md").ok, false);

  // Raw RAM/ROM syntax still works on MD for non-6-hex PAR forms
  const mdRaw = parseCheatCode("0010:99", undefined, "md");
  assert.equal(mdRaw.kind, "ram-write");
  assert.equal(mdRaw.addr, 0x0010);
  assert.equal(mdRaw.value, 0x99);
  const mdRawRom = parseCheatCode("ROM:0200:4E=60", undefined, "md");
  assert.equal(mdRawRom.kind, "rom-compare-replace");
  assert.equal(mdRawRom.addr, 0x0200);
  assert.equal(mdRawRom.value, 0x4e);
  assert.equal(mdRawRom.compare, 0x60);

  // 3. SmsGameGenieDecoder (6-char & 9-char, valid ROM range 0x0000..=0xBFFF)
  const smsGg6 = parseCheatCode("001-50F", undefined, "sms");
  assert.equal(smsGg6.kind, "rom-compare-replace");
  assert.equal(smsGg6.size, 1);
  assert.equal(smsGg6.value, 0x00);
  assert.equal(smsGg6.addr, 0x0150);
  assert.equal(smsGg6.compare, undefined);
  assert.equal(smsGg6.code, "001-50F");

  // Slot 2 ROM address $8000..$BFFF (n[5]=4 -> 4^F = B -> $BFFF)
  const smsGgSlot2 = SmsGameGenieDecoder.decode("ABFF-F4".replace("-", ""));
  assert.equal(smsGgSlot2.addr, 0xbfff);
  assert.equal(smsGgSlot2.value, 0xab);

  // 9-char with compare byte: rawCmp = (0xE << 4) | 0xA = 0xEA; ror2(0xEA) = 0xBA; 0xBA ^ 0xBA = 0x00
  const smsGg9 = parseCheatCode("3E2-458-E6A", undefined, "sms");
  assert.equal(smsGg9.kind, "rom-compare-replace");
  assert.equal(smsGg9.addr, 0x7245);
  assert.equal(smsGg9.value, 0x3e);
  assert.equal(smsGg9.compare, 0x00);
  assert.equal(smsGg9.code, "3E2-458-E6A");

  // Reject >= 0xC000 (n[5] = 0..3 -> addr = 0xF000..0xC000)
  assert.throws(() => SmsGameGenieDecoder.decode("000-003"));
  assert.throws(() => SmsGameGenieDecoder.decode("000-000"));
  assert.throws(() => SmsGameGenieDecoder.decode("001-50G")); // non-hex

  // 4. SmsParDecoder (00AAAA-VV / 00AAAAVV, prefix 00, addr 0xC000..=0xDFFF -> addr & 0x1FFF)
  const smsPar1 = parseCheatCode("00C010-99", "Lives", "sms");
  assert.equal(smsPar1.kind, "ram-write");
  assert.equal(smsPar1.addr, 0x0010);
  assert.equal(smsPar1.size, 1);
  assert.equal(smsPar1.value, 0x99);
  assert.equal(smsPar1.code, "00C010-99");

  const smsPar2 = SmsParDecoder.decode("00DFFFAA");
  assert.equal(smsPar2.kind, "ram-write");
  assert.equal(smsPar2.addr, 0x1fff);
  assert.equal(smsPar2.size, 1);
  assert.equal(smsPar2.value, 0xaa);
  assert.equal(smsPar2.code, "00DFFF-AA");

  // Reject non-00 prefix and out-of-range addresses
  assert.throws(() => SmsParDecoder.decode("01C010-99"));
  assert.throws(() => SmsParDecoder.decode("00BFFF-99"));
  assert.throws(() => SmsParDecoder.decode("00E000-99"));
  assert.equal(validateCheatCode("00E000-99", "sms").ok, false);

  // Raw RAM still works on SMS
  const smsRaw = parseCheatCode("0010:55", undefined, "sms");
  assert.equal(smsRaw.kind, "ram-write");
  assert.equal(smsRaw.addr, 0x0010);
  assert.equal(smsRaw.value, 0x55);

  // Cheat panel hints & placeholders
  assert.ok(/Mega Drive Game Genie/.test(getCheatFormatHint("md")));
  assert.ok(/SMS\/GG Game Genie/.test(getCheatFormatHint("sms")));
  assert.ok(/REBT-A6XJ/.test(getCheatPlaceholder("md")));
  assert.ok(/00C010-99/.test(getCheatPlaceholder("sms")));
});

test("Neutral MIT SVG virtual touch pads & 4P MD / 2P SMS InputManager pack cleanly into 128B InputFrame", () => {
  const mdDesc = createSystemDescriptor("md");
  const smsDesc = createSystemDescriptor("sms");

  // Verify distinct canonical button bits for MD 6-button & SMS/GG
  const mdBits = [
    padButtonBit("UP"),
    padButtonBit("DOWN"),
    padButtonBit("LEFT"),
    padButtonBit("RIGHT"),
    padButtonBit("A"),
    padButtonBit("B"),
    padButtonBit("C"),
    padButtonBit("X"),
    padButtonBit("Y"),
    padButtonBit("Z"),
    padButtonBit("START"),
    padButtonBit("MODE"),
  ];
  assert.equal(new Set(mdBits).size, 12, "all 12 MD buttons map to distinct bits");
  assert.equal(mdBits.every((b) => b !== 0), true);
  assert.equal(padButtonBit("C"), BUTTON_BITS.R);
  assert.equal(padButtonBit("Z"), BUTTON_BITS.Z);
  assert.equal(padButtonBit("MODE"), BUTTON_BITS.MODE);

  assert.equal(padButtonBit("1"), BUTTON_BITS.A);
  assert.equal(padButtonBit("2"), BUTTON_BITS.B);
  assert.equal(padButtonBit("PAUSE"), BUTTON_BITS.START);

  // MD 6-button & 3-button virtual SVG pads: non-overlapping geometry, zero trademarks
  const mdLayout6 = deriveVirtualPadLayout(mdDesc, { mdPadMode: "6button" });
  assert.deepEqual(
    mdLayout6.actionButtons.map((b) => b.id),
    ["X", "Y", "Z", "A", "B", "C"],
  );
  assert.deepEqual(mdLayout6.centerButtons, ["MODE", "START"]);
  for (let i = 0; i < mdLayout6.actionButtons.length; i++) {
    const a = mdLayout6.actionButtons[i]!;
    assert.ok(a.cx - a.r >= 0 && a.cx + a.r <= 160 && a.cy - a.r >= 0 && a.cy + a.r <= 160);
    for (let j = i + 1; j < mdLayout6.actionButtons.length; j++) {
      const b = mdLayout6.actionButtons[j]!;
      assert.ok(Math.hypot(a.cx - b.cx, a.cy - b.cy) >= a.r + b.r, `MD 6-btn overlap ${a.id}/${b.id}`);
    }
  }
  const mdSvg6 = renderVirtualPadSvgMarkup(mdDesc, { mdPadMode: "6button" });
  for (const id of ["X", "Y", "Z", "A", "B", "C", "MODE", "START"]) {
    assert.ok(mdSvg6.includes(`data-btn="${id}"`), `MD 6-btn SVG includes ${id}`);
  }
  assert.equal(/sega|genesis|playstation|nintendo|xbox/i.test(mdSvg6), false);

  const mdLayout3 = deriveVirtualPadLayout(mdDesc, { mdPadMode: "3button" });
  assert.deepEqual(
    mdLayout3.actionButtons.map((b) => b.id),
    ["A", "B", "C"],
  );
  assert.deepEqual(mdLayout3.centerButtons, ["START"]);

  // SMS & Game Gear virtual SVG pads
  const smsLayout = deriveVirtualPadLayout(smsDesc, { smsProfile: "sms-ntsc" });
  assert.deepEqual(
    smsLayout.actionButtons.map((b) => b.id),
    ["1", "2"],
  );
  assert.deepEqual(smsLayout.centerButtons, ["PAUSE"]);
  const smsSvg = renderVirtualPadSvgMarkup(smsDesc, { smsProfile: "sms-ntsc" });
  assert.ok(smsSvg.includes('data-btn="1"') && smsSvg.includes('data-btn="2"'));
  assert.ok(smsSvg.includes("PAUSE/START"));
  assert.equal(/sega|nintendo|playstation|xbox/i.test(smsSvg), false);

  const ggSvg = renderVirtualPadSvgMarkup(smsDesc, { smsProfile: "game-gear" });
  assert.ok(ggSvg.includes('data-btn="PAUSE"') && ggSvg.includes(">START<"));
  assert.equal(DPAD_HIT_RECTS.length, 4);

  // 4P MD default bindings have zero key collisions on P1 & P2 and pack all 4 gamepads into 128B InputFrame
  const mdBindings = buildDefaultBindings(mdDesc);
  const p1Values = Object.values(mdBindings.ports[0]!.buttons).filter(Boolean);
  assert.equal(new Set(p1Values).size, 12, "MD P1 default keybindings have zero collisions");
  const p2Values = Object.values(mdBindings.ports[1]!.buttons).filter(Boolean);
  assert.equal(new Set(p2Values).size, 12, "MD P2 default keybindings have zero collisions");

  const mdInput = new InputManager(mdDesc);
  mdInput.setKeyState("KeyZ", true); // P1 A
  mdInput.setKeyState("KeyC", true); // P1 C
  mdInput.setKeyState("KeyD", true); // P1 Z
  mdInput.setKeyState("ShiftRight", true); // P1 MODE
  const packedMd = mdInput.samplePacked([
    null,
    makeStandardPad([5, 8]), // P2: R->C, SELECT->MODE (note: connected pads map sequentially to ports 0..3)
    makeStandardPad([4, 9]), // P2 in compact list -> port 1: L->Z, START
    makeStandardPad([0, 1]), // port 2: A, B
    makeStandardPad([2, 3]), // port 3: X, Y
  ]);
  assert.equal(packedMd.byteLength, INPUT_FRAME_BYTES);
  const unpackedMd = unpackInputFrame(packedMd);
  assert.ok((unpackedMd.padButtons[0]! & (BUTTON_BITS.A | BUTTON_BITS.R | BUTTON_BITS.Z | BUTTON_BITS.MODE)) !== 0);
  assert.ok((unpackedMd.padButtons[1]! & (BUTTON_BITS.Z | BUTTON_BITS.START)) !== 0);
  assert.ok((unpackedMd.padButtons[2]! & (BUTTON_BITS.A | BUTTON_BITS.B)) !== 0);
  assert.ok((unpackedMd.padButtons[3]! & (BUTTON_BITS.X | BUTTON_BITS.Y)) !== 0);

  // 2P SMS InputManager packing
  const smsInput = new InputManager(smsDesc);
  smsInput.setKeyState("KeyZ", true); // P1 1
  smsInput.setKeyState("KeyX", true); // P1 2
  smsInput.setKeyState("Enter", true); // P1 PAUSE
  smsInput.setKeyState("KeyU", true); // P2 1
  const unpackedSms = unpackInputFrame(smsInput.samplePacked([]));
  assert.equal(unpackedSms.padButtons[0], BUTTON_BITS.A | BUTTON_BITS.B | BUTTON_BITS.START);
  assert.equal(unpackedSms.padButtons[1], BUTTON_BITS.A);
});

test("OPFS saves, optional sms-bios/gg-bios slots, 2s debounced flush & BroadcastChannel lock guard", async () => {
  // Shell policy resolvers & filenames
  assert.equal(MD_CONFIG_STORAGE_KEY, "md-config");
  assert.equal(SMS_CONFIG_STORAGE_KEY, "sms-config");
  assert.ok(MD_DIRECT_BOOT_BADGE.includes("No BIOS"));
  assert.ok(SMS_DIRECT_BOOT_DEFAULT_BADGE.includes("sms-bios"));
  assert.equal(mdBatterySaveFilename("md-game"), "md-game.srm");
  assert.equal(smsBatterySaveFilename("sms-game"), "sms-game.sav");

  assert.deepEqual(resolveMdRuntimeConfig(null), DEFAULT_MD_RUNTIME_CONFIG);
  assert.deepEqual(
    resolveMdRuntimeConfig({
      region: "pal",
      padMode: "3button",
      videoOptions: {
        deinterlace: "bob",
        compositeBlend: true,
        spriteLimit: false,
        ym2612Ladder: false,
      },
    }),
    {
      region: "pal",
      padMode: "3button",
      videoOptions: {
        deinterlace: "bob",
        compositeBlend: true,
        spriteLimit: false,
        ym2612Ladder: false,
      },
    },
  );

  assert.deepEqual(resolveSmsRuntimeConfig(null), DEFAULT_SMS_RUNTIME_CONFIG);
  assert.deepEqual(
    resolveSmsRuntimeConfig({
      profile: "sms-japan-fm",
      videoOptions: {
        fmSoundUnit: "on",
        spriteLimit: false,
        ggLcdColorCorrection: false,
      },
    }),
    {
      profile: "sms-japan-fm",
      videoOptions: {
        fmSoundUnit: "on",
        spriteLimit: false,
        ggLcdColorCorrection: false,
      },
    },
  );

  // SMS firmware status badges & validator
  assert.equal(formatSmsFirmwareStatus(new Set()).mode, "direct-boot");
  assert.equal(formatSmsFirmwareStatus(new Set(["sms-bios"])).mode, "byo-partial");
  assert.equal(formatSmsFirmwareStatus(new Set(["sms-bios", "gg-bios"])).mode, "byo-all");

  assert.equal(validateSmsFirmwareBytes("sms-bios", new Uint8Array(8192)).ok, true);
  assert.equal(validateSmsFirmwareBytes("sms-bios", new Uint8Array(8192 + 512)).ok, true);
  assert.equal(validateSmsFirmwareBytes("gg-bios", new Uint8Array(1024)).ok, true);
  assert.equal(validateSmsFirmwareBytes("sms-bios", new Uint8Array(256)).ok, false);
  assert.equal(validateSmsFirmwareBytes("gg-bios", new Uint8Array(600 * 1024)).ok, false);

  const smsDesc = createSystemDescriptor("sms");
  assert.equal(classifyFirmwareSlotStatus(smsDesc.firmwareSlots[0]!, false).kind, "hle");
  assert.equal(classifyFirmwareSlotStatus(smsDesc.firmwareSlots[0]!, true).kind, "loaded");

  // OPFS round-trip for MD save, SMS save, and optional sms-bios/gg-bios
  const opfs = new OpfsStore();
  await opfs.writeBytes("saves", mdBatterySaveFilename("md-demo"), new Uint8Array([1, 2, 3, 4]));
  await opfs.writeBytes("saves", smsBatterySaveFilename("sms-demo"), new Uint8Array([5, 6, 7, 8]));
  await opfs.writeFirmware("sms", "sms-bios", new Uint8Array(8192).fill(0xaa));
  await opfs.writeFirmware("sms", "gg-bios", new Uint8Array(1024).fill(0xbb));

  assert.deepEqual(await opfs.readBytes("saves", "md-demo.srm"), new Uint8Array([1, 2, 3, 4]));
  assert.deepEqual(await opfs.readBytes("saves", "sms-demo.sav"), new Uint8Array([5, 6, 7, 8]));
  const listed = await opfs.listFirmware("sms");
  assert.deepEqual(
    listed.map((e) => e.key),
    ["gg-bios", "sms-bios"],
  );

  // Debounced flush + multi-tab BroadcastChannel lock conflict guard
  let flushCount = 0;
  const flusher = new DebouncedFlushController(async () => {
    flushCount++;
  }, 30);
  flusher.markDirty();
  flusher.markDirty();
  await new Promise((r) => setTimeout(r, 70));
  assert.equal(flushCount, 1);
  flusher.dispose();

  const bus = createInMemoryBroadcastBus();
  const tabA = new OpfsLockManager(bus.createChannel);
  const tabB = new OpfsLockManager(bus.createChannel);
  const lockA = await tabA.acquire("md-demo", 20);
  const lockB = await tabB.acquire("md-demo", 20);
  assert.equal(lockA.status, "owned");
  assert.equal(lockB.status, "read-only-conflict");
  tabA.dispose();
  tabB.dispose();
});

test("MockCore('md') & MockCore('sms') execute full worker lifecycle (video options, cheats, saves, WMLT, Rewind, WMOV v2, RAM Search)", () => {
  // === Mega Drive MockCore ===
  const mdCore = new MockCore("md");
  assert.equal(mdCore.descriptor.id, SystemId.Md);
  const mdInput = createEmptyInputFrame();
  const mdBuf = new Uint8Array(INPUT_FRAME_BYTES);
  mdInput.padButtons[0] = PAD_BIT.RIGHT | PAD_BIT.A | PAD_BIT.START | PAD_BIT.Z | PAD_BIT.MODE;
  packInputFrame(mdInput, mdBuf);

  // 6-button mode retains Z & MODE; 3-button mode masks them off
  mdCore.setMdPadMode("6button");
  mdCore.runFrame(mdBuf);
  assert.ok((mdCore.getMdLastEffectiveButtons()[0] & (PAD_BIT.Z | PAD_BIT.MODE)) !== 0);
  mdCore.setMdPadMode("3button");
  mdCore.runFrame(mdBuf);
  assert.equal(mdCore.getMdLastEffectiveButtons()[0] & (PAD_BIT.Z | PAD_BIT.MODE), 0);

  // Composite blend & sprite limit change rendered pixels deterministically
  mdCore.setMdVideoOptions({ ...DEFAULT_MD_VIDEO_OPTIONS, compositeBlend: false, spriteLimit: true });
  mdCore.runFrame(mdBuf);
  const pxBase = new Uint8Array(mdCore.getVideoSurface(0).pixels);
  assert.equal(mdCore.getVideoSurface(0).width, MD_DISPLAY_WIDTH);
  assert.equal(mdCore.getVideoSurface(0).height, MD_DISPLAY_HEIGHT);

  mdCore.setMdVideoOptions({ ...DEFAULT_MD_VIDEO_OPTIONS, compositeBlend: true, spriteLimit: false });
  mdCore.runFrame(mdBuf);
  const pxAlt = mdCore.getVideoSurface(0).pixels;
  let diffs = 0;
  for (let i = 0; i < pxBase.length; i += 4) {
    if (pxBase[i] !== pxAlt[i] || pxBase[i + 1] !== pxAlt[i + 1]) diffs++;
  }
  assert.ok(diffs > 50, "compositeBlend & spriteLimit visibly update MD frame");

  // MD Interlace 320x448 Bob mode
  mdCore.setDisplayMode(320, 448, "even");
  mdCore.setMdVideoOptions({ ...DEFAULT_MD_VIDEO_OPTIONS, deinterlace: "bob" });
  mdCore.runFrame(mdBuf);
  assert.equal(mdCore.getVideoSurface(0).height, 448);

  // MD PAR RAM cheat & RAM Search
  const mdCheat = parseCheatCode("FF0000:42", "Freeze X", "md");
  mdCore.syncCheats([mdCheat]);
  mdCore.runFrame(mdBuf);
  assert.equal(mdCore.readRam(0, 1)[0], 0x42);
  const mdSearch = new RamSearcher();
  const mdHits = mdSearch.search(mdCore.readRam(0, mdCore.getRamSize()), "exact", 0x42);
  assert.ok(mdHits.some((h) => h.addr === 0));

  // MD WMLT SaveState, Rewind XOR-delta & WMOV v2
  const mdState = mdCore.saveState();
  assert.equal(decodeWmlt(mdState).systemId, SystemId.Md);
  const mdRw = new RewindBuffer(4, 1);
  mdRw.push(mdState);
  mdCore.runFrame(mdBuf);
  mdRw.push(mdCore.saveState());
  assert.deepEqual(mdRw.pop(1), mdState);
  assert.equal(mdCore.consumeBatteryDirty(), true);

  const mdMovie = decodeWmov(
    encodeWmov({
      systemId: SystemId.Md,
      flags: 0,
      mediaFingerprint: new Uint8Array(32),
      firmwareFingerprint: new Uint8Array(32),
      cheatHash: new Uint8Array(32),
      initialState: new Uint8Array(0),
      frames: [mdBuf],
    }),
  );
  assert.equal(mdMovie.systemId, SystemId.Md);

  // === Independent SMS / Game Gear MockCore ===
  const smsCore = new MockCore("sms");
  assert.equal(smsCore.descriptor.id, SystemId.Sms);
  assert.equal(smsCore.getVideoSurface(0).width, SMS_DISPLAY_WIDTH);
  assert.equal(smsCore.getVideoSurface(0).height, SMS_DISPLAY_HEIGHT);

  // Mounting a .gg cartridge auto-switches viewport to 160x144
  smsCore.mountMedia(SMS_MEDIA_SLOT.CARTRIDGE, "demo.gg", new Uint8Array(32768));
  assert.equal(smsCore.getEffectiveSmsProfile(), "game-gear");
  assert.equal(smsCore.getVideoSurface(0).width, GG_DISPLAY_WIDTH);
  assert.equal(smsCore.getVideoSurface(0).height, GG_DISPLAY_HEIGHT);

  // Game Gear LCD color correction visibly modifies rendered pixels
  const smsInput = createEmptyInputFrame();
  const smsBuf = new Uint8Array(INPUT_FRAME_BYTES);
  smsInput.padButtons[0] = PAD_BIT.RIGHT | PAD_BIT.A | PAD_BIT.START;
  packInputFrame(smsInput, smsBuf);

  smsCore.setSmsVideoOptions({ ...DEFAULT_SMS_VIDEO_OPTIONS, ggLcdColorCorrection: false });
  smsCore.runFrame(smsBuf);
  const ggNoCc = new Uint8Array(smsCore.getVideoSurface(0).pixels);

  smsCore.setSmsVideoOptions({ ...DEFAULT_SMS_VIDEO_OPTIONS, ggLcdColorCorrection: true });
  smsCore.runFrame(smsBuf);
  const ggWithCc = smsCore.getVideoSurface(0).pixels;
  let ggDiffs = 0;
  for (let i = 0; i < ggNoCc.length; i += 4) {
    if (ggNoCc[i] !== ggWithCc[i] || ggNoCc[i + 1] !== ggWithCc[i + 1]) ggDiffs++;
  }
  assert.ok(ggDiffs > 50, "ggLcdColorCorrection visibly transforms Game Gear palette output");

  // SMS PAR RAM cheat & optional sms-bios/gg-bios mount/clear
  const smsCheat = parseCheatCode("00C000-77", "Freeze X", "sms");
  smsCore.syncCheats([smsCheat]);
  smsCore.runFrame(smsBuf);
  assert.equal(smsCore.readRam(0, 1)[0], 0x77);
  smsCore.mountFirmware("sms-bios", new Uint8Array(8192));
  smsCore.clearFirmware("sms-bios");
  assert.throws(() => smsCore.mountFirmware("gg-bios", new Uint8Array(100)));

  // SMS WMLT SaveState & WMOV v2 use SystemId.Sms = 12 (never colliding with Md = 11)
  const smsState = smsCore.saveState();
  assert.equal(decodeWmlt(smsState).systemId, SystemId.Sms);
  assert.throws(() => mdCore.loadState(smsState), /mismatch/);

  const smsMovie = decodeWmov(
    encodeWmov({
      systemId: SystemId.Sms,
      flags: 0,
      mediaFingerprint: new Uint8Array(32),
      firmwareFingerprint: new Uint8Array(32),
      cheatHash: new Uint8Array(32),
      initialState: new Uint8Array(0),
      frames: [smsBuf],
    }),
  );
  assert.equal(smsMovie.systemId, SystemId.Sms);
});

test("UI components & app-shell expose Mega Drive and SMS / Game Gear separately with accept filters and calibration/storage controls", () => {
  const toolbarSrc = readFileSync(
    resolve(process.cwd(), "src/ui/components/wmul-toolbar.ts"),
    "utf8",
  );
  const displaySrc = readFileSync(
    resolve(process.cwd(), "src/ui/components/wmul-display-panel.ts"),
    "utf8",
  );
  const storageSrc = readFileSync(
    resolve(process.cwd(), "src/ui/components/wmul-storage-panel.ts"),
    "utf8",
  );
  const shellSrc = readFileSync(resolve(process.cwd(), "src/ui/app-shell.ts"), "utf8");
  const loaderSrc = readFileSync(resolve(process.cwd(), "src/abi/wasm-loader.ts"), "utf8");

  assert.ok(toolbarSrc.includes('"Mega Drive"') && toolbarSrc.includes('"SMS / Game Gear"'));
  assert.ok(displaySrc.includes('data-el="md-video-card"') && displaySrc.includes('data-el="md-ym2612-ladder"'));
  assert.ok(displaySrc.includes('data-el="sms-video-card"') && displaySrc.includes('data-el="sms-gg-lcd-cc"'));
  assert.ok(storageSrc.includes('data-el="md-config-card"') && storageSrc.includes('data-el="sms-config-card"'));
  assert.ok(shellSrc.includes(".md,.gen,.smd,.sms,.gg,.sg"));
  assert.ok(loaderSrc.includes('md: "WasmulatorMd"') && loaderSrc.includes('sms: "WasmulatorSms"'));
});
