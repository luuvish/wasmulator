// SPDX-License-Identifier: MIT
// Comprehensive Phase 14 Nintendo 64 (N64) Web Runtime unit test suite:
// - SystemId.N64 = 15, SYSTEM_SLUGS, SystemDescriptor (320x240..640x480 4:3 DAR + optional 16:9,
//   NTSC 59.94 Hz / PAL 50.00 Hz, 4P N64 pads with 14 buttons + octagonal analog + 4P Rumble Pak,
//   Cartridge + Save + 4x 32 KiB Controller Paks, zero firmware slots [Clean-Room HLE PIF Boot])
// - .z64 / .n64 / .v64 extension & PI header magic auto-detect (BE/BS/LE)
// - apps/web/package.json zero runtime dependencies + build:wasm:n64 + public/wasm/README.md
// - WasmHybridCore("n64") bridge forwarding + n64-control.ts worker RPC (RSP LLE/HLE, RDP Compute LLE/HLE,
//   Expansion Pak 4/8 MiB + rewind stride 6/8, VI AA/divot/gamma, 16:9 toggle, 4P Pak config, 1x-4x scale)
// - Calibration (4:3 DAR default, 16:9 widescreen opt-in, VI gamma curve) & shell-policy helpers
// - N64GameSharkDecoder (80/81/A0/A1/D0/D1/D2/D3/50 codes, big-endian 16-bit RDRAM, error validation)
// - 4P N64 inputs (0x00F80B3F), octagonal-gate analog clamping, 4P Rumble Pak haptics via vibrationActuator,
//   and neutral MIT SVG touch overlay (D-Pad, octagonal stick, L/Z/R, Start, A/B, C-Up/Down/Left/Right)
// - End-to-end MockCore("n64") lifecycle (Compute LLE + HLE streams, cheats, WMLT SaveState, Rewind, WMOV v2).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  getCheatFormatHint,
  getCheatPlaceholder,
  N64_RDRAM_MASK,
  N64GameSharkDecoder,
  parseCheatCode,
} from "../src/abi/cheats.js";
import {
  AXIS_INDEX,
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
  DEFAULT_N64_RUNTIME_CONFIG,
  DEFAULT_N64_VIDEO_OPTIONS,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  detectSystemFromMedia,
  N64_DISPLAY_BASE_HEIGHT,
  N64_DISPLAY_BASE_WIDTH,
  N64_DISPLAY_MAX_HEIGHT,
  N64_DISPLAY_MAX_WIDTH,
  N64_MEDIA_SLOT,
  N64_MEMPAK_SIZE_BYTES,
  N64_NTSC_FPS,
  N64_PAL_FPS,
  SYSTEM_SLUGS,
  SystemId,
  systemIdFromSlug,
  systemSlugFromId,
  type N64RuntimeConfig,
} from "../src/abi/types.js";
import { WasmHybridCore, type WasmBridgeMachineInstance } from "../src/abi/wasm-loader.js";
import {
  analogAxisToN64I8,
  clampN64OctagonalGate,
  GamepadRumbleController,
  InputManager,
  type DualRumbleEffectParams,
  type GamepadLike,
} from "../src/input/input-manager.js";
import {
  deriveVirtualPadLayout,
  renderVirtualPadSvgMarkup,
} from "../src/input/virtual-pad-svg.js";
import {
  applyN64ViGammaRgb,
  computeDisplayViewport,
  createCalibrationForSystem,
  describeN64ViMode,
} from "../src/renderer/calibration.js";
import {
  detectGpuStreamPipeline,
  GpuCommandOpcode,
  isValidN64Rdp1Payload,
  iterateGpuCommands,
  N64_PIPELINE_FLAG,
  N64_RDP_LLE_SLOT,
  N64_RDP_TMEM_BYTES,
  N64_RDP_TMEM_SLOT,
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
import {
  buildN64ServerConfigPayload,
  buildN64VideoOptionsServerPatch,
  N64_CONFIG_STORAGE_KEY,
  N64_HLE_PIF_BOOT_BADGE,
  n64MempakFilename,
  n64SaveFilename,
  resolveN64RuntimeConfig,
} from "../src/ui/shell-policy.js";
import {
  dispatchN64ControlMessage,
  getN64RuntimeConfig,
  N64_REWIND_STRIDE_4MB,
  N64_REWIND_STRIDE_8MB,
  normalizeN64RuntimeConfig,
  recommendedN64RewindStride,
} from "../src/worker/n64-control.js";

function makeBaseN64Bridge(
  overrides: Partial<WasmBridgeMachineInstance> = {},
): WasmBridgeMachineInstance {
  return {
    descriptor_json: () => JSON.stringify({ display_name: "Nintendo 64 (N64)" }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 16384,
    video_buffer_len: () => N64_DISPLAY_BASE_WIDTH * N64_DISPLAY_BASE_HEIGHT * 4,
    video_width: () => N64_DISPLAY_BASE_WIDTH,
    video_height: () => N64_DISPLAY_BASE_HEIGHT,
    video_format: () => 0,
    video_field: () => 0,
    audio_buffer_ptr: () => 4096,
    audio_buffer_capacity_samples: () => 256,
    audio_samples_written: () => 0,
    gpu_cmd_buffer_ptr: () => 16384 + N64_DISPLAY_BASE_WIDTH * N64_DISPLAY_BASE_HEIGHT * 4,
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

test("N64 SystemId=15, SystemDescriptor, ROM extension/PI magic auto-detect & package.json invariants", () => {
  assert.equal(SystemId.N64, 15);
  assert.ok(SYSTEM_SLUGS.includes("n64"));
  assert.equal(systemSlugFromId(SystemId.N64), "n64");
  assert.equal(systemIdFromSlug("n64"), SystemId.N64);

  const desc = createSystemDescriptor("n64");
  assert.equal(desc.id, SystemId.N64);
  assert.equal(desc.slug, "n64");
  assert.equal(desc.nativeFpsNum, N64_NTSC_FPS.num);
  assert.equal(desc.nativeFpsDen, N64_NTSC_FPS.den);
  assert.equal(desc.displays.length, 1);
  assert.equal(desc.displays[0]?.maxWidth, N64_DISPLAY_MAX_WIDTH);
  assert.equal(desc.displays[0]?.maxHeight, N64_DISPLAY_MAX_HEIGHT);
  assert.equal(desc.displays[0]?.aspectNum, 4);
  assert.equal(desc.displays[0]?.aspectDen, 3);
  assert.equal(desc.supportsGpu3d, true);
  assert.equal(desc.supportsSaveState, true);
  assert.equal(desc.firmwareSlots.length, 0, "Clean-Room HLE PIF Boot requires zero BIOS/PIF slots");
  assert.equal(desc.inputPorts.length, 4);
  for (let p = 0; p < 4; p++) {
    const dev = desc.inputPorts[p]!.device;
    assert.equal(dev.kind, "gamepad");
    if (dev.kind === "gamepad") {
      assert.equal(dev.buttons.length, 14);
      assert.deepEqual(dev.axes, ["LX", "LY"]);
    }
  }
  assert.equal(desc.mediaSlots.length, 6); // Cartridge + Save + 4 MemPaks
  assert.equal(N64_MEMPAK_SIZE_BYTES, 32768);

  // Extension auto-detection
  assert.equal(detectSystemFromFilename("homebrew.z64"), "n64");
  assert.equal(detectSystemFromFilename("homebrew.n64"), "n64");
  assert.equal(detectSystemFromFilename("homebrew.v64"), "n64");

  // PI header magic auto-detection on generic .rom / .bin files (BE / BS / LE)
  const z64Hdr = new Uint8Array([0x80, 0x37, 0x12, 0x40, 0x00, 0x00, 0x00, 0x0f]);
  const v64Hdr = new Uint8Array([0x37, 0x80, 0x40, 0x12, 0x00, 0x00, 0x0f, 0x00]);
  const n64Hdr = new Uint8Array([0x40, 0x12, 0x37, 0x80, 0x0f, 0x00, 0x00, 0x00]);
  assert.equal(detectSystemFromMedia("image.rom", z64Hdr), "n64");
  assert.equal(detectSystemFromMedia("image.bin", v64Hdr), "n64");
  assert.equal(detectSystemFromMedia("image.bin", n64Hdr), "n64");

  // Slot routing
  assert.equal(detectMediaSlotForFilename("n64", "demo.z64"), N64_MEDIA_SLOT.CARTRIDGE);
  assert.equal(detectMediaSlotForFilename("n64", "demo.eep"), N64_MEDIA_SLOT.SAVE);
  assert.equal(detectMediaSlotForFilename("n64", "demo.sra"), N64_MEDIA_SLOT.SAVE);
  assert.equal(detectMediaSlotForFilename("n64", "demo.fla"), N64_MEDIA_SLOT.SAVE);
  assert.equal(detectMediaSlotForFilename("n64", "pak1.mpk"), N64_MEDIA_SLOT.MEMPAK1);

  // package.json zero runtime dependencies + build:wasm:n64
  const pkgRaw = readFileSync(resolve(process.cwd(), "package.json"), "utf8");
  const pkg = JSON.parse(pkgRaw) as {
    dependencies: Record<string, string>;
    scripts: Record<string, string>;
  };
  assert.deepEqual(pkg.dependencies, {});
  const n64Script = pkg.scripts["build:wasm:n64"] ?? "";
  assert.ok(n64Script.includes("-p wasmulator-n64"));
  assert.ok(n64Script.includes("--out-name wasmulator-n64"));
  assert.ok(n64Script.includes("wasmulator-n64.wasm"));

  // public/wasm/README.md lists wasmulator-n64.wasm
  const wasmReadme = readFileSync(resolve(process.cwd(), "public/wasm/README.md"), "utf8");
  assert.ok(wasmReadme.includes("wasmulator-n64.wasm"));
});

test("N64 calibration (4:3 DAR default, optional 16:9 widescreen, VI gamma) & shell-policy helpers", () => {
  const cal = createCalibrationForSystem("n64");
  assert.equal(cal.parMode, "4:3");
  assert.equal(cal.overscanCrop, false);
  assert.equal(cal.widescreen16x9, false);
  assert.equal(cal.viAaDivot, true);
  assert.equal(cal.viGamma, true);
  assert.equal(cal.scale3d, 1);

  const vp43 = computeDisplayViewport(320, 240, 1280, 720, cal);
  assert.ok(Math.abs(vp43.width / vp43.height - 4 / 3) < 0.02);

  const vp169 = computeDisplayViewport(320, 240, 1280, 720, { ...cal, widescreen16x9: true });
  assert.ok(Math.abs(vp169.width / vp169.height - 16 / 9) < 0.02);

  // VI hardware gamma lifts mid-tones (gamma 0.8 curve) and preserves endpoints
  assert.deepEqual(applyN64ViGammaRgb(0, 0, 0), [0, 0, 0]);
  assert.deepEqual(applyN64ViGammaRgb(255, 255, 255), [255, 255, 255]);
  const [lr] = applyN64ViGammaRgb(64, 64, 64);
  assert.ok(lr > 75 && lr < 110, `Expected VI gamma lift of 64 -> ~84, got ${lr}`);

  const mode43 = describeN64ViMode(320, 240, {
    viAaDivot: true,
    viGamma: true,
    widescreen16x9: false,
  });
  assert.equal(mode43.aspectLabel, "4:3");
  assert.ok(mode43.label.includes("4:3") && mode43.label.includes("VI AA/Divot"));

  const mode169 = describeN64ViMode(640, 480, {
    viAaDivot: false,
    viGamma: false,
    widescreen16x9: true,
  });
  assert.equal(mode169.aspectLabel, "16:9");
  assert.ok(mode169.label.includes("16:9"));

  // Shell policy helpers
  assert.equal(N64_CONFIG_STORAGE_KEY, "n64-config");
  assert.ok(N64_HLE_PIF_BOOT_BADGE.includes("HLE PIF"));
  assert.equal(n64SaveFilename("n64-demo"), "n64-demo.sav");
  assert.equal(n64MempakFilename(0), "n64-mempak-p1.mpk");
  assert.equal(n64MempakFilename(3), "n64-mempak-p4.mpk");
  const resolved = resolveN64RuntimeConfig({
    region: "pal",
    rspMode: "hle",
    expansionPak: false,
    controllerPaks: ["rumble", "none", "mempak", "rumble"],
    videoOptions: {
      internalScale: 3,
      rdpMode: "hle",
      viAaDivot: false,
      viGamma: true,
      widescreen16x9: true,
    },
  });
  assert.equal(resolved.region, "pal");
  assert.equal(resolved.rspMode, "hle");
  assert.equal(resolved.expansionPak, false);
  assert.deepEqual(resolved.controllerPaks, ["rumble", "none", "mempak", "rumble"]);
  assert.equal(resolved.videoOptions.internalScale, 3);
  assert.equal(resolved.videoOptions.rdpMode, "hle");
  assert.equal(resolved.videoOptions.widescreen16x9, true);
});

test("WasmHybridCore('n64') & n64-control.ts forward RSP/RDP modes, Expansion Pak, VI options & 4P Paks", () => {
  const calls: Array<readonly unknown[]> = [];
  const memory = new WebAssembly.Memory({ initial: 16 });
  let curCfg: N64RuntimeConfig = {
    ...DEFAULT_N64_RUNTIME_CONFIG,
    controllerPaks: [...DEFAULT_N64_RUNTIME_CONFIG.controllerPaks],
    videoOptions: { ...DEFAULT_N64_VIDEO_OPTIONS },
  };
  const bridge = makeBaseN64Bridge({
    set_region: (r: string) => {
      calls.push(["set_region", r]);
      curCfg = { ...curCfg, region: r === "pal" ? "pal" : r === "ntsc" ? "ntsc" : "auto" };
    },
    set_n64_rsp_mode: (m: string) => {
      calls.push(["set_n64_rsp_mode", m]);
      curCfg = { ...curCfg, rspMode: m === "hle" ? "hle" : "lle" };
    },
    set_n64_rdp_mode: (m: string) => {
      calls.push(["set_n64_rdp_mode", m]);
      curCfg = {
        ...curCfg,
        videoOptions: { ...curCfg.videoOptions, rdpMode: m === "hle" ? "hle" : "webgpu-lle" },
      };
    },
    set_n64_expansion_pak: (en: boolean) => {
      calls.push(["set_n64_expansion_pak", en]);
      curCfg = { ...curCfg, expansionPak: en };
    },
    set_n64_video_options: (scale: number, aa: boolean, gamma: boolean, wide: boolean) => {
      calls.push(["set_n64_video_options", scale, aa, gamma, wide]);
      curCfg = {
        ...curCfg,
        videoOptions: {
          ...curCfg.videoOptions,
          internalScale: scale === 2 || scale === 3 || scale === 4 ? scale : 1,
          viAaDivot: aa,
          viGamma: gamma,
          widescreen16x9: wide,
        },
      };
    },
    set_n64_controller_pak: (port: number, pak: string) => {
      calls.push(["set_n64_controller_pak", port, pak]);
      const paks = [...curCfg.controllerPaks] as N64RuntimeConfig["controllerPaks"];
      paks[port] = pak === "rumble" ? "rumble" : pak === "none" ? "none" : "mempak";
      curCfg = { ...curCfg, controllerPaks: paks };
    },
  });

  const hybrid = new WasmHybridCore("n64", memory, bridge);
  assert.equal(hybrid.descriptor.slug, "n64");
  assert.equal(hybrid.descriptor.id, SystemId.N64);
  assert.equal(getN64RuntimeConfig(hybrid)?.rspMode, "lle");

  // Dispatch every N64 control message through n64-control.ts
  const rReg = dispatchN64ControlMessage(hybrid, { type: "set-n64-region", region: "pal" });
  assert.equal(rReg.clearRewind, true);
  assert.equal(rReg.response?.type, "n64-region-updated");
  if (rReg.response?.type === "n64-region-updated") {
    assert.equal(rReg.response.region, "pal");
    assert.equal(rReg.response.nativeFpsNum, N64_PAL_FPS.num);
    assert.equal(rReg.response.nativeFpsDen, N64_PAL_FPS.den);
  }

  const rRsp = dispatchN64ControlMessage(hybrid, { type: "set-n64-rsp-mode", mode: "hle" });
  assert.equal(rRsp.response?.type, "n64-config-updated");
  assert.equal(getN64RuntimeConfig(hybrid)?.rspMode, "hle");

  const rRdp = dispatchN64ControlMessage(hybrid, { type: "set-n64-rdp-mode", mode: "hle" });
  assert.equal(rRdp.response?.type, "n64-config-updated");
  assert.equal(getN64RuntimeConfig(hybrid)?.videoOptions.rdpMode, "hle");

  const rExp4 = dispatchN64ControlMessage(hybrid, {
    type: "set-n64-expansion-pak",
    enabled: false,
  });
  assert.equal(rExp4.clearRewind, true);
  assert.equal(rExp4.recommendedRewindStride, N64_REWIND_STRIDE_4MB);
  assert.equal(recommendedN64RewindStride(false), 6);
  assert.equal(recommendedN64RewindStride(true), 8);

  const rExp8 = dispatchN64ControlMessage(hybrid, {
    type: "set-n64-expansion-pak",
    enabled: true,
  });
  assert.equal(rExp8.recommendedRewindStride, N64_REWIND_STRIDE_8MB);

  const rVid = dispatchN64ControlMessage(hybrid, {
    type: "set-n64-video-options",
    options: {
      internalScale: 4,
      rdpMode: "webgpu-lle",
      viAaDivot: false,
      viGamma: true,
      widescreen16x9: true,
    },
  });
  assert.equal(rVid.scale3d, 4);
  assert.equal(rVid.response?.type, "n64-video-options-updated");

  const rPak = dispatchN64ControlMessage(hybrid, {
    type: "set-n64-controller-pak",
    port: 2,
    pak: "rumble",
  });
  assert.equal(rPak.response?.type, "n64-controller-pak-updated");
  if (rPak.response?.type === "n64-controller-pak-updated") {
    assert.equal(rPak.response.port, 2);
    assert.equal(rPak.response.pak, "rumble");
    assert.equal(rPak.response.controllerPaks[2], "rumble");
  }

  assert.ok(calls.some((c) => c[0] === "set_region" && c[1] === "pal"));
  assert.ok(calls.some((c) => c[0] === "set_n64_rsp_mode" && c[1] === "hle"));
  assert.ok(calls.some((c) => c[0] === "set_n64_expansion_pak" && c[1] === false));
  assert.ok(calls.some((c) => c[0] === "set_n64_controller_pak" && c[1] === 2 && c[2] === "rumble"));
  assert.equal(normalizeN64RuntimeConfig(null).expansionPak, true);
  hybrid.dispose();
});

test("N64GameSharkDecoder supports 80/81/A0/A1/D0/D1/D2/D3/50 codes with big-endian 16-bit RDRAM", () => {
  assert.equal(N64_RDRAM_MASK, 0x007fffff);
  assert.ok(getCheatFormatHint("n64").includes("GameShark"));
  assert.ok(getCheatPlaceholder("n64").includes("80"));

  const ram = new Uint8Array(0x2000);

  // 80: 8-bit constant write; A0: uncached 8-bit constant write
  const progWrite = N64GameSharkDecoder.decodeProgram("80000100 007F\nA0000101 0042");
  N64GameSharkDecoder.applyToRam(progWrite, ram);
  assert.equal(ram[0x100], 0x7f);
  assert.equal(ram[0x101], 0x42);

  // 81 & A1: 16-bit big-endian constant writes
  const prog16 = N64GameSharkDecoder.decodeProgram("81000200 1234\nA1000202 ABCD");
  N64GameSharkDecoder.applyToRam(prog16, ram);
  assert.equal(ram[0x200], 0x12);
  assert.equal(ram[0x201], 0x34);
  assert.equal(ram[0x202], 0xab);
  assert.equal(ram[0x203], 0xcd);

  // D0 (8-bit ==) & D2 (8-bit !=) conditionals
  ram[0x300] = 0x05;
  const progCond8 = N64GameSharkDecoder.decodeProgram(
    "D0000300 0005\n80000301 00AA\nD2000300 0005\n80000302 00BB",
  );
  N64GameSharkDecoder.applyToRam(progCond8, ram);
  assert.equal(ram[0x301], 0xaa, "D0 matching condition must execute next write");
  assert.equal(ram[0x302], 0x00, "D2 equal condition must skip next write");

  // D1 (16-bit == BE) & D3 (16-bit != BE) conditionals
  ram[0x310] = 0xde;
  ram[0x311] = 0xad;
  const progCond16 = N64GameSharkDecoder.decodeProgram(
    "D1000310 DEAD\n81000312 CAFE\nD3000310 BEEF\n80000314 0055",
  );
  N64GameSharkDecoder.applyToRam(progCond16, ram);
  assert.equal(ram[0x312], 0xca);
  assert.equal(ram[0x313], 0xfe);
  assert.equal(ram[0x314], 0x55);

  // 50: patch repeater / slide (count=3, addrStep=2, valInc=1 starting from 81000400 0010)
  const progSlide = N64GameSharkDecoder.decodeProgram("50000302 0001\n81000400 0010");
  N64GameSharkDecoder.applyToRam(progSlide, ram);
  assert.deepEqual(Array.from(ram.subarray(0x400, 0x406)), [0x00, 0x10, 0x00, 0x11, 0x00, 0x12]);

  // parseCheatCode integration
  const entry = parseCheatCode("81000120 03E7", "Max Health", "n64");
  assert.equal(entry.addr, 0x120);
  assert.equal(entry.size, 2);
  assert.equal(entry.value, 0x03e7);

  // Reject malformed N64 GameShark codes
  assert.throws(() => N64GameSharkDecoder.decode("ZZZZZZZZ 0000"));
  assert.throws(() => N64GameSharkDecoder.decode("99000100 0001"));
  assert.throws(() => N64GameSharkDecoder.decodeProgram("50000202 0001"));
});

test("4P N64 inputs, octagonal-gate analog clamping, 4P Rumble Pak haptics & neutral MIT SVG touch pad", () => {
  // 1. Octagonal-gate analog clamping math
  assert.deepEqual(clampN64OctagonalGate(0.08, 0.05, 0.15), [0, 0]);
  assert.deepEqual(clampN64OctagonalGate(1.0, 0.0, 0.15), [32767, 0]);
  assert.deepEqual(clampN64OctagonalGate(0.0, -1.0, 0.15), [0, -32767]);

  const [diagX, diagY] = clampN64OctagonalGate(1.0, 1.0, 0.15);
  assert.ok(Math.abs(diagX - 23170) <= 2, `Expected 45° diagonal ~23170, got ${diagX}`);
  assert.ok(Math.abs(diagY - 23170) <= 2, `Expected 45° diagonal ~23170, got ${diagY}`);
  assert.ok(Math.abs(diagX) + Math.abs(diagY) <= Math.round(32767 * Math.SQRT2) + 2);

  assert.equal(analogAxisToN64I8(32767), 85);
  assert.equal(analogAxisToN64I8(-32767), -85);
  assert.equal(analogAxisToN64I8(23170), 60);

  // 2. All 14 N64 button bits match 0x00F80B3F and pack across 4P InputFrame
  const desc = createSystemDescriptor("n64");
  const port0Btns =
    desc.inputPorts[0]!.device.kind === "gamepad" ? desc.inputPorts[0]!.device.buttons : [];
  let combinedMask = 0;
  for (const btn of port0Btns) {
    combinedMask |= padButtonBit(btn);
  }
  assert.equal(combinedMask >>> 0, 0x00f80b3f);

  const mgr = new InputManager(desc);
  // Keyboard WASD drives N64 P1 octagonal analog stick without colliding with P1 buttons or P2 IJKL
  mgr.setKeyState("KeyD", true);
  mgr.setKeyState("KeyS", true);
  mgr.setKeyState("KeyX", true); // P1 A
  mgr.setKeyState("KeyC", true); // P1 Z
  mgr.setKeyState("KeyT", true); // P1 C_UP
  mgr.setKeyState("KeyO", true); // P2 A
  const packedKb = mgr.samplePacked([]);
  const frameKb = unpackInputFrame(packedKb);
  assert.ok((frameKb.padButtons[0] & PAD_BIT.A) !== 0);
  assert.ok((frameKb.padButtons[0] & PAD_BIT.Z) !== 0);
  assert.ok((frameKb.padButtons[0] & PAD_BIT.C_UP) !== 0);
  assert.ok((frameKb.padButtons[1] & PAD_BIT.A) !== 0);
  assert.ok(Math.abs(frameKb.padAxes[0][AXIS_INDEX.LX] - 23170) <= 2);
  assert.ok(Math.abs(frameKb.padAxes[0][AXIS_INDEX.LY] - 23170) <= 2);

  // 4P Web Gamepads: octagonal clamping on LX/LY + right stick -> C-buttons + L2 -> Z
  const makePad = (lx: number, ly: number, rx: number, ry: number, l2: boolean): GamepadLike => ({
    buttons: Array.from({ length: 16 }, (_, i) => ({
      pressed: i === 6 ? l2 : false,
      value: i === 6 ? (l2 ? 1 : 0) : 0,
    })),
    axes: [lx, ly, rx, ry],
  });
  mgr.setKeyState("KeyD", false);
  mgr.setKeyState("KeyS", false);
  const packed4p = mgr.samplePacked([
    makePad(1.0, 1.0, 0.8, 0.0, true),
    makePad(-1.0, 0.0, 0.0, -0.8, false),
    makePad(0.0, 1.0, -0.8, 0.0, true),
    makePad(-1.0, -1.0, 0.0, 0.8, false),
  ]);
  const f4p = unpackInputFrame(packed4p);
  assert.ok(Math.abs(f4p.padAxes[0][AXIS_INDEX.LX] - 23170) <= 2);
  assert.ok((f4p.padButtons[0] & PAD_BIT.C_RIGHT) !== 0);
  assert.ok((f4p.padButtons[0] & PAD_BIT.Z) !== 0);
  assert.equal(f4p.padAxes[1][AXIS_INDEX.LX], -32767);
  assert.ok((f4p.padButtons[1] & PAD_BIT.C_UP) !== 0);
  assert.equal(f4p.padAxes[2][AXIS_INDEX.LY], 32767);
  assert.ok((f4p.padButtons[2] & PAD_BIT.C_LEFT) !== 0);
  assert.ok((f4p.padButtons[2] & PAD_BIT.Z) !== 0);
  assert.ok(Math.abs(f4p.padAxes[3][AXIS_INDEX.LX] + 23170) <= 2);
  assert.ok((f4p.padButtons[3] & PAD_BIT.C_DOWN) !== 0);

  // 3. 4P Rumble Pak haptic feedback via MockCore("n64") -> GamepadRumbleController -> vibrationActuator
  const core = new MockCore("n64");
  for (let p = 0; p < 4; p++) {
    core.setN64ControllerPak(p, "rumble");
  }
  const inState = createEmptyInputFrame();
  inState.padButtons[0] = PAD_BIT.Z;
  inState.padButtons[1] = PAD_BIT.Z;
  inState.padButtons[2] = PAD_BIT.Z;
  inState.padButtons[3] = PAD_BIT.Z;
  const inBytes = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(inState, inBytes, 0);
  const stats = core.runFrame(inBytes, false);

  const hapticEffects: Array<{ port: number; params: DualRumbleEffectParams }> = [];
  let resetCalls = 0;
  const padsWithRumble: GamepadLike[] = [0, 1, 2, 3].map((port) => ({
    buttons: [],
    axes: [],
    vibrationActuator: {
      playEffect: (_type, params) => {
        hapticEffects.push({ port, params });
      },
      reset: () => {
        resetCalls++;
      },
    },
  }));
  const rumbleCtrl = new GamepadRumbleController();
  const dispatched = rumbleCtrl.applyRumble(stats.rumble, padsWithRumble, 1000);
  assert.equal(dispatched, 4);
  assert.equal(hapticEffects.length, 4);
  for (let p = 0; p < 4; p++) {
    assert.ok(hapticEffects[p]!.params.strongMagnitude > 0);
  }
  const stopped = rumbleCtrl.stopAll(padsWithRumble);
  assert.equal(stopped, 4);
  assert.equal(resetCalls, 4);

  // 4. Neutral MIT SVG touch overlay for N64
  const layout = deriveVirtualPadLayout(desc);
  assert.equal(layout.hasShoulders, true);
  assert.equal(layout.hasZTrigger, true);
  assert.equal(layout.hasAnalogStick, true);
  assert.equal(layout.octagonalGate, true);
  assert.deepEqual(layout.centerButtons, ["START"]);
  const actionIds = layout.actionButtons.map((b) => b.id);
  assert.deepEqual(actionIds, ["B", "A", "C_UP", "C_DOWN", "C_LEFT", "C_RIGHT"]);

  // Verify zero circle overlaps among action buttons
  for (let i = 0; i < layout.actionButtons.length; i++) {
    for (let j = i + 1; j < layout.actionButtons.length; j++) {
      const a = layout.actionButtons[i]!;
      const b = layout.actionButtons[j]!;
      const dist = Math.hypot(a.cx - b.cx, a.cy - b.cy);
      assert.ok(dist >= a.r + b.r, `Buttons ${a.id} and ${b.id} overlap (${dist} < ${a.r + b.r})`);
    }
  }

  const svg = renderVirtualPadSvgMarkup(desc);
  assert.ok(svg.includes('data-el="vpad-octagon-gate"'));
  assert.ok(svg.includes('data-btn="Z"'));
  assert.ok(svg.includes('data-btn="C_UP"'));
  assert.ok(svg.includes('data-btn="C_RIGHT"'));
  assert.ok(!/nintendo|playstation|sony|sega/i.test(svg));
  core.dispose();
});

test("MockCore('n64') full lifecycle: Compute LLE + HLE WGP1 streams, GameShark cheats, WMLT SaveState, Rewind & WMOV v2", () => {
  const core = new MockCore("n64");
  const z64Rom = new Uint8Array(4096);
  z64Rom.set([0x80, 0x37, 0x12, 0x40], 0);
  core.mountMedia(N64_MEDIA_SLOT.CARTRIDGE, "demo.z64", z64Rom);

  // Sync an N64 GameShark cheat and step
  const cheat = parseCheatCode("81000040 1234", "N64 GS16", "n64");
  core.syncCheats([cheat]);

  const inputBytes = new Uint8Array(INPUT_FRAME_BYTES);
  const st1 = core.runFrame(inputBytes, false);
  assert.equal(st1.frameIndex, 1);

  const ramSlice = core.readRam(0x40, 2);
  assert.equal(ramSlice[0], 0x12);
  assert.equal(ramSlice[1], 0x34);

  // Default RDP mode ("webgpu-lle") emits locked WGP1 with BindPipeline bit 0 + Slot 4 "RDP1" + Slot 5 TMEM
  const gpuLle = core.getGpuCommandBuffer();
  assert.ok(gpuLle !== null && gpuLle.byteLength > 0);
  assert.equal(detectGpuStreamPipeline(gpuLle), ShaderPipelineId.N64Rdp);
  const lleCmds = Array.from(iterateGpuCommands(gpuLle));
  const bindCmd = lleCmds.find((c) => c.opcode === GpuCommandOpcode.BindPipeline);
  assert.ok(bindCmd && bindCmd.opcode === GpuCommandOpcode.BindPipeline);
  assert.ok((bindCmd.flags & N64_PIPELINE_FLAG.COMPUTE_LLE) !== 0);
  const slot4Cmd = lleCmds.find(
    (c) => c.opcode === GpuCommandOpcode.SetUniforms && c.slot === N64_RDP_LLE_SLOT,
  );
  const slot5Cmd = lleCmds.find(
    (c) => c.opcode === GpuCommandOpcode.SetUniforms && c.slot === N64_RDP_TMEM_SLOT,
  );
  assert.ok(slot4Cmd && slot4Cmd.opcode === GpuCommandOpcode.SetUniforms);
  assert.equal(isValidN64Rdp1Payload(slot4Cmd.data), true);
  assert.ok(slot5Cmd && slot5Cmd.opcode === GpuCommandOpcode.SetUniforms);
  assert.equal(slot5Cmd.data.byteLength, N64_RDP_TMEM_BYTES);

  // Switch to HLE mode -> BindPipeline bit 0 cleared and Slot 4/5 omitted
  core.setN64RdpMode("hle");
  core.runFrame(inputBytes, false);
  const gpuHle = core.getGpuCommandBuffer();
  assert.ok(gpuHle !== null);
  const hleCmds = Array.from(iterateGpuCommands(gpuHle));
  const bindHle = hleCmds.find((c) => c.opcode === GpuCommandOpcode.BindPipeline);
  assert.ok(bindHle && bindHle.opcode === GpuCommandOpcode.BindPipeline);
  assert.equal(bindHle.flags & N64_PIPELINE_FLAG.COMPUTE_LLE, 0);
  assert.equal(
    hleCmds.some((c) => c.opcode === GpuCommandOpcode.SetUniforms && c.slot === N64_RDP_LLE_SLOT),
    false,
  );

  // WMLT SaveState round-trip & Rewind
  core.writeRam(0x80, new Uint8Array([0xde, 0xad, 0xbe, 0xef]));
  const savedFrame = core.runFrame(inputBytes, false).frameIndex;
  const saved = core.saveState();
  const rw = new RewindBuffer(16, 1);
  rw.push(saved);
  core.writeRam(0x80, new Uint8Array([0x00, 0x00, 0x00, 0x00]));
  core.runFrame(inputBytes, false);
  const restored = rw.pop();
  assert.ok(restored !== null);
  core.loadState(restored);
  assert.deepEqual(Array.from(core.readRam(0x80, 4)), [0xde, 0xad, 0xbe, 0xef]);
  assert.equal(core.runFrame(inputBytes, false).frameIndex, savedFrame + 1);
  assert.equal(core.getVideoSurface(0).width, N64_DISPLAY_BASE_WIDTH);
  assert.equal(core.getVideoSurface(0).height, N64_DISPLAY_BASE_HEIGHT);

  // WMOV v2 movie round-trip with SystemId.N64 = 15
  const wmovBytes = encodeWmov({
    systemId: SystemId.N64,
    flags: 1,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: saved,
    frames: [inputBytes, inputBytes],
  });
  const decodedMovie = decodeWmov(wmovBytes);
  assert.equal(decodedMovie.systemId, SystemId.N64);
  assert.equal(decodedMovie.frames.length, 2);

  core.dispose();
});

test("LocalServerCore N64 config forwarding uses locked op_set_config JSON keys and app-shell forwards all 6 controls + internalScale", async () => {
  // 1. Pure payload builders emit exact locked JSON keys matching crates/host/server/src/session.rs
  const cfg = resolveN64RuntimeConfig({
    region: "pal",
    rspMode: "hle",
    expansionPak: false,
    controllerPaks: ["rumble", "mempak", "none", "rumble"],
    videoOptions: {
      internalScale: 4,
      rdpMode: "hle",
      viAaDivot: false,
      viGamma: true,
      widescreen16x9: true,
    },
  });
  assert.deepEqual(buildN64ServerConfigPayload(cfg), {
    n64RspMode: "hle",
    n64RdpMode: "hle",
    n64ExpansionPak: false,
    n64Region: "pal",
    viAaDivot: false,
    viGamma: true,
    widescreen16x9: true,
    controllerPaks: ["rumble", "mempak", "none", "rumble"],
    internalScale: 4,
  });
  assert.deepEqual(buildN64VideoOptionsServerPatch(cfg.videoOptions), {
    n64RdpMode: "hle",
    internalScale: 4,
    viAaDivot: false,
    viGamma: true,
    widescreen16x9: true,
  });

  // 2. End-to-end LocalServerCore.setConfig wire RPC check over mock ServerWebSocketLike
  class MockWs implements ServerWebSocketLike {
    binaryType = "arraybuffer";
    readyState = 0;
    onopen: ((ev: unknown) => void) | null = null;
    onclose: ((ev: { code?: number; reason?: string }) => void) | null = null;
    onerror: ((ev: unknown) => void) | null = null;
    onmessage: ((ev: { data: unknown }) => void) | null = null;
    readonly sent: Uint8Array[] = [];
    send(data: Uint8Array | ArrayBuffer): void {
      this.sent.push(data instanceof Uint8Array ? new Uint8Array(data) : new Uint8Array(data));
    }
    close(): void {
      this.readyState = 3;
    }
    open(): void {
      this.readyState = 1;
      this.onopen?.({});
    }
    recv(bytes: Uint8Array): void {
      this.onmessage?.({
        data: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
      });
    }
  }

  let ws!: MockWs;
  const server = new LocalServerCore({
    webSocketFactory() {
      ws = new MockWs();
      return ws;
    },
  });
  const connectP = server.connect({ hostPort: "127.0.0.1:17890", token: "n64-tok" });
  await Promise.resolve();
  ws.open();
  ws.recv(
    encodeAuthOk({
      protocolVersion: 1,
      sessionToken: "n64-sess",
      hostKind: "rust-cli",
      gpuBackend: "wgpu-metal",
      jitBackend: "cranelift",
      availableSystems: ["n64"],
      rewindCapMb: 256,
      hasLocalLibrary: true,
    }),
  );
  await connectP;

  const patches: Record<string, unknown>[] = [
    { n64Region: "pal" },
    { n64RspMode: "hle" },
    { n64RdpMode: "webgpu-lle" },
    { n64ExpansionPak: false },
    buildN64VideoOptionsServerPatch(cfg.videoOptions),
    { controllerPaks: ["rumble", "mempak", "none", "rumble"] },
    { internalScale: 3 },
  ];

  for (const patch of patches) {
    const before = ws.sent.length;
    const rpcP = server.setConfig(patch);
    assert.equal(ws.sent.length, before + 1);
    const decoded = decodeServerMessage(ws.sent[ws.sent.length - 1]!);
    assert.equal(decoded.type, ServerMsgType.ControlReq);
    if (decoded.type === ServerMsgType.ControlReq) {
      assert.equal(decoded.payload.op, "set_config");
      assert.deepEqual(decoded.payload.params, patch);
      ws.recv(encodeControlResp({ reqId: decoded.payload.reqId, ok: true, result: { ok: true } }));
    }
    await rpcP;
  }
  server.dispose();

  // 3. Verify app-shell.ts wires all 6 wmul:n64-*-change listeners + internalScale to forwardServerConfig -> serverCore.setConfig
  const appShellSrc = readFileSync(resolve(process.cwd(), "src/ui/app-shell.ts"), "utf8");
  assert.ok(appShellSrc.includes("this.serverCore.setConfig(patch)"));
  assert.ok(appShellSrc.includes("this.forwardServerConfig({ n64Region: region })"));
  assert.ok(appShellSrc.includes("this.forwardServerConfig({ n64RspMode: mode })"));
  assert.ok(appShellSrc.includes("this.forwardServerConfig({ n64RdpMode: mode })"));
  assert.ok(
    appShellSrc.includes("this.forwardServerConfig({ n64ExpansionPak: this.n64Config.expansionPak })"),
  );
  assert.ok(
    appShellSrc.includes(
      "this.forwardServerConfig(buildN64VideoOptionsServerPatch(this.n64Config.videoOptions))",
    ),
  );
  assert.ok(
    appShellSrc.includes(
      "this.forwardServerConfig({ controllerPaks: [...this.n64Config.controllerPaks] })",
    ),
  );
  assert.ok(appShellSrc.includes("this.forwardServerConfig({ internalScale: this.calibration.scale3d })"));
});
