// SPDX-License-Identifier: MIT
// Comprehensive Phase 15 Sega Dreamcast (DC) Web Runtime unit test suite:
// - SystemId.Dc = 16, SYSTEM_SLUGS, SystemDescriptor (640x480 4:3 DAR + 48x32 non-touch VMU LCD
//   on display_id = 1, VGA 60 Hz / NTSC 59.94 Hz / PAL 50 Hz, 4P Maple pads with 11 buttons +
//   LX/LY + Analog L/R triggers on LT/RT + 4P Jump Pack Rumble, GD-ROM + 4x 128 KiB VMUs,
//   optional BYO dc-bios / dc-flash slots with Clean-Room HLE BIOS badge)
// - .gdi / .cdi / .chd / .elf / .bin auto-detection (SEGA SEGAKATANA IP.BIN & SH-4 ELF magic)
// - apps/web/package.json zero runtime dependencies + build:wasm:dc + public/wasm/README.md
// - WasmHybridCore("dc") bridge forwarding + dc-control.ts worker RPC (region, cable, 1x-4x scale,
//   OIT, Modifier Volumes, 16:9 widescreen, VMU LCD toggle, 4P Maple ports, >64 MiB GD-ROM swap)
// - DcCodeBreakerDecoder (00/01/02/03/04/0C/0D/0E little-endian codes + error rejection)
// - 4P Dreamcast Maple InputFrame packing, Analog L/R triggers, 4P Jump Pack Rumble via
//   vibrationActuator, and neutral MIT SVG touch pad
// - End-to-end MockCore("dc") lifecycle (live WGP1 PVR2 OIT+MV stream, live 48x32 VMU LCD on
//   display_id = 1, Jump Pack Rumble, cheats, disc swap, WMLT SaveState, Rewind, WMOV v2)
// - Auxiliary VMU LCD main-thread presentation policy & LocalServerCore config forwarding for ALL
//   8 Dreamcast config keys (dcRegion, dcCable, dcOitEnabled, dcModifierVolumes, dcWidescreen16x9,
//   dcShowVmuLcd, dcMaplePorts, internalScale).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  DC_MAIN_RAM_MASK,
  DcCodeBreakerDecoder,
  getCheatFormatHint,
  getCheatPlaceholder,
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
  DC_BIOS_SIZE_BYTES,
  DC_DISPLAY_HEIGHT,
  DC_DISPLAY_WIDTH,
  DC_FLASH_SIZE_BYTES,
  DC_MEDIA_SLOT,
  DC_NTSC_FPS,
  DC_PAL_FPS,
  DC_VGA_FPS,
  DC_VMU_LCD_HEIGHT,
  DC_VMU_LCD_WIDTH,
  DC_VMU_SIZE_BYTES,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  detectSystemFromMedia,
  SYSTEM_SLUGS,
  SystemId,
  systemIdFromSlug,
  systemSlugFromId,
  type DcRuntimeConfig,
} from "../src/abi/types.js";
import { WasmHybridCore, type WasmBridgeMachineInstance } from "../src/abi/wasm-loader.js";
import {
  analogAxisToDcU8,
  analogTriggerToDcU8,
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
  computeDisplayViewport,
  createCalibrationForSystem,
  describeDcDisplayMode,
  resolveDcNativeFps,
} from "../src/renderer/calibration.js";
import {
  detectGpuStreamPipeline,
  executeDcPvr2CpuReference,
} from "../src/renderer/gpu-command-decoder.js";
import { ShaderPipelineId, type RenderBackend } from "../src/renderer/types.js";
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
import { getDcFirmwareSlotHint, validateDcFirmwareBytes } from "../src/storage/opfs-store.js";
import {
  DC_HLE_BIOS_BADGE,
  formatDcFirmwareStatus,
  getDcFirmwareSlots,
} from "../src/ui/firmware-registry.js";
import {
  buildDcServerConfigPayload,
  buildDcVideoOptionsServerPatch,
  DC_CONFIG_STORAGE_KEY,
  dcVmuFilename,
  resolveDcRuntimeConfig,
  shouldKeepActiveSystemForSharedOpticalMedia,
} from "../src/ui/shell-policy.js";
import {
  DC_REWIND_STRIDE_DEFAULT,
  dispatchDcControlMessage,
  getDcRuntimeConfig,
  normalizeDcRuntimeConfig,
  recommendedDcRewindStride,
  swapDcDiscBytes,
  swapDcDiscDevice,
} from "../src/worker/dc-control.js";
import { presentMainThreadFrame } from "../src/worker/worker-client.js";

function makeBaseDcBridge(
  overrides: Partial<WasmBridgeMachineInstance> = {},
): WasmBridgeMachineInstance {
  return {
    descriptor_json: () => JSON.stringify({ display_name: "Sega Dreamcast (DC)" }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 16384,
    video_buffer_len: () => DC_DISPLAY_WIDTH * DC_DISPLAY_HEIGHT * 4,
    video_width: () => DC_DISPLAY_WIDTH,
    video_height: () => DC_DISPLAY_HEIGHT,
    video_format: () => 0,
    video_field: () => 0,
    audio_buffer_ptr: () => 4096,
    audio_buffer_capacity_samples: () => 256,
    audio_samples_written: () => 0,
    gpu_cmd_buffer_ptr: () => 16384 + DC_DISPLAY_WIDTH * DC_DISPLAY_HEIGHT * 4,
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

test("Dreamcast SystemId=16, SystemDescriptor (640x480 + 48x32 VMU display_id=1), media auto-detect & package.json", () => {
  assert.equal(SystemId.Dc, 16);
  assert.ok(SYSTEM_SLUGS.includes("dc"));
  assert.equal(systemSlugFromId(SystemId.Dc), "dc");
  assert.equal(systemIdFromSlug("dc"), SystemId.Dc);

  const desc = createSystemDescriptor("dc");
  assert.equal(desc.id, SystemId.Dc);
  assert.equal(desc.slug, "dc");
  assert.equal(desc.nativeFpsNum, DC_VGA_FPS.num);
  assert.equal(desc.nativeFpsDen, DC_VGA_FPS.den);
  assert.equal(desc.displays.length, 2);
  assert.equal(desc.displays[0]?.id, 0);
  assert.equal(desc.displays[0]?.maxWidth, DC_DISPLAY_WIDTH);
  assert.equal(desc.displays[0]?.maxHeight, DC_DISPLAY_HEIGHT);
  assert.equal(desc.displays[0]?.touchCapable, false);
  assert.equal(desc.displays[1]?.id, 1);
  assert.equal(desc.displays[1]?.maxWidth, DC_VMU_LCD_WIDTH);
  assert.equal(desc.displays[1]?.maxHeight, DC_VMU_LCD_HEIGHT);
  assert.equal(desc.displays[1]?.touchCapable, false);
  assert.equal(desc.supportsGpu3d, true);
  assert.equal(desc.supportsSaveState, true);
  assert.equal(desc.defaultRewindStride, 8);

  // 4P Maple controllers with Analog LT/RT triggers
  assert.equal(desc.inputPorts.length, 4);
  for (let p = 0; p < 4; p++) {
    const dev = desc.inputPorts[p]!.device;
    assert.equal(dev.kind, "gamepad");
    if (dev.kind === "gamepad") {
      assert.ok(dev.buttons.includes("A") && dev.buttons.includes("Y") && dev.buttons.includes("START"));
      assert.deepEqual(dev.axes, ["LX", "LY", "LT", "RT"]);
    }
  }

  // 5 media slots: GD-ROM Disc + 4x 128 KiB VMUs
  assert.equal(desc.mediaSlots.length, 5);
  assert.equal(DC_VMU_SIZE_BYTES, 131072);

  // 2 optional BYO firmware slots (dc-bios 2 MiB, dc-flash 128 KiB) with HLE available
  assert.equal(desc.firmwareSlots.length, 2);
  assert.equal(getDcFirmwareSlots().length, 2);
  assert.ok(DC_HLE_BIOS_BADGE.includes("HLE"));
  assert.equal(formatDcFirmwareStatus(new Set()).mode, "hle");
  assert.ok(formatDcFirmwareStatus(new Set()).badgeText.includes("HLE"));
  assert.equal(formatDcFirmwareStatus(new Set(["dc-bios"])).mode, "byo-partial");
  assert.ok(formatDcFirmwareStatus(new Set(["dc-bios"])).badgeText.includes("BYO"));
  assert.equal(validateDcFirmwareBytes("dc-bios", new Uint8Array(DC_BIOS_SIZE_BYTES)).ok, true);
  assert.equal(validateDcFirmwareBytes("dc-bios", new Uint8Array(1024)).ok, false);
  assert.equal(validateDcFirmwareBytes("dc-flash", new Uint8Array(DC_FLASH_SIZE_BYTES)).ok, true);
  assert.equal(validateDcFirmwareBytes("dc-flash", new Uint8Array(64)).ok, false);
  assert.ok((getDcFirmwareSlotHint("dc-bios") ?? "").includes("2 MiB"));

  // Auto-detection: .gdi / .cdi extensions + IP.BIN "SEGA SEGAKATANA" + SH-4 ELF magic
  assert.equal(detectSystemFromFilename("game.gdi"), "dc");
  assert.equal(detectSystemFromFilename("homebrew.cdi"), "dc");
  const ipBin = new Uint8Array(64);
  const sig = "SEGA SEGAKATANA ";
  for (let i = 0; i < sig.length; i++) ipBin[16 + i] = sig.charCodeAt(i);
  assert.equal(detectSystemFromMedia("track03.bin", ipBin), "dc");
  assert.equal(detectSystemFromMedia("disc.chd", ipBin), "dc");

  // SH-4 ELF (e_machine = 0x002A LE at offset 18)
  const sh4Elf = new Uint8Array(32);
  sh4Elf.set([0x7f, 0x45, 0x4c, 0x46, 1, 1, 1], 0);
  sh4Elf[18] = 0x2a;
  sh4Elf[19] = 0x00;
  assert.equal(detectSystemFromMedia("homebrew.elf", sh4Elf), "dc");

  // Slot routing & shared optical media policy
  assert.equal(detectMediaSlotForFilename("dc", "game.gdi"), DC_MEDIA_SLOT.DISC);
  assert.equal(detectMediaSlotForFilename("dc", "save.vmu"), DC_MEDIA_SLOT.VMU_A1);
  assert.equal(detectMediaSlotForFilename("dc", "save.vms"), DC_MEDIA_SLOT.VMU_A1);
  assert.equal(
    shouldKeepActiveSystemForSharedOpticalMedia("dc", "psx", "game.chd", new Uint8Array(32)),
    true,
  );
  assert.equal(
    shouldKeepActiveSystemForSharedOpticalMedia("dc", "psx", "1ST_READ.BIN", new Uint8Array(32)),
    true,
  );

  // package.json zero runtime dependencies + build:wasm:dc + public/wasm/README.md
  const pkg = JSON.parse(readFileSync(resolve(process.cwd(), "package.json"), "utf8")) as {
    dependencies: Record<string, string>;
    scripts: Record<string, string>;
  };
  assert.deepEqual(pkg.dependencies, {});
  const dcScript = pkg.scripts["build:wasm:dc"] ?? "";
  assert.ok(dcScript.includes("-p wasmulator-dc"));
  assert.ok(dcScript.includes("--out-name wasmulator-dc"));
  assert.ok(dcScript.includes("wasmulator-dc.wasm"));

  const wasmReadme = readFileSync(resolve(process.cwd(), "public/wasm/README.md"), "utf8");
  assert.ok(wasmReadme.includes("wasmulator-dc.wasm"));
});

test("DC calibration (4:3 DAR default, 16:9 opt-in, VGA/NTSC/PAL FPS) & shell-policy helpers", () => {
  const cal = createCalibrationForSystem("dc");
  assert.equal(cal.parMode, "4:3");
  assert.equal(cal.overscanCrop, false);
  assert.equal(cal.widescreen16x9, false);
  assert.equal(cal.scale3d, 1);

  const vp43 = computeDisplayViewport(640, 480, 1280, 720, cal);
  assert.ok(Math.abs(vp43.width / vp43.height - 4 / 3) < 0.02);

  const vp169 = computeDisplayViewport(640, 480, 1280, 720, { ...cal, widescreen16x9: true });
  assert.ok(Math.abs(vp169.width / vp169.height - 16 / 9) < 0.02);

  assert.deepEqual(resolveDcNativeFps("auto", "vga"), DC_VGA_FPS);
  assert.deepEqual(resolveDcNativeFps("pal", "vga"), DC_VGA_FPS);
  assert.deepEqual(resolveDcNativeFps("ntsc-u", "rgb"), DC_NTSC_FPS);
  assert.deepEqual(resolveDcNativeFps("pal", "composite"), DC_PAL_FPS);

  const descMode = describeDcDisplayMode(640, 480, {
    cable: "vga",
    widescreen16x9: true,
    oitEnabled: true,
  });
  assert.equal(descMode.aspectLabel, "16:9");
  assert.ok(descMode.label.includes("VGA") && descMode.label.includes("OIT"));

  assert.equal(DC_CONFIG_STORAGE_KEY, "dc-config");
  assert.equal(dcVmuFilename(0), "dc-vmu-a1.vmu");
  assert.equal(dcVmuFilename(3), "dc-vmu-d1.vmu");
  const resolved = resolveDcRuntimeConfig({
    region: "ntsc-j",
    cable: "rgb",
    maplePorts: ["vmu-only", "rumble-only", "none", "vmu-rumble"],
    videoOptions: {
      internalScale: 3,
      oitEnabled: false,
      modifierVolumes: true,
      widescreen16x9: true,
      showVmuLcd: false,
    },
  });
  assert.equal(resolved.region, "ntsc-j");
  assert.equal(resolved.cable, "rgb");
  assert.deepEqual(resolved.maplePorts, ["vmu-only", "rumble-only", "none", "vmu-rumble"]);
  assert.equal(resolved.videoOptions.internalScale, 3);
  assert.equal(resolved.videoOptions.oitEnabled, false);
  assert.equal(resolved.videoOptions.showVmuLcd, false);
});

test("WasmHybridCore('dc') & dc-control.ts forward region/cable/scale/OIT/MV/16:9/VMU/Maple/GD-ROM disc swap", () => {
  const calls: Array<readonly unknown[]> = [];
  const memory = new WebAssembly.Memory({ initial: 32 });
  const bridge = makeBaseDcBridge({
    set_region: (r: string) => calls.push(["set_region", r]),
    set_dc_cable: (c: string) => calls.push(["set_dc_cable", c]),
    set_dc_video_options: (
      scale: number,
      oit: boolean,
      mv: boolean,
      wide: boolean,
      vmu: boolean,
    ) => calls.push(["set_dc_video_options", scale, oit, mv, wide, vmu]),
    set_dc_maple_port: (port: number, kind: string) =>
      calls.push(["set_dc_maple_port", port, kind]),
    swap_disc: (bytes: Uint8Array, writable?: boolean) => {
      calls.push(["swap_disc", bytes.byteLength, Boolean(writable)]);
    },
    mount_host_media: (slotId: number, handle: number, byteLen: number, writable: boolean) => {
      calls.push(["mount_host_media", slotId, handle, byteLen, writable]);
    },
  });

  const hybrid = new WasmHybridCore("dc", memory, bridge);
  assert.equal(hybrid.descriptor.slug, "dc");
  assert.equal(hybrid.descriptor.id, SystemId.Dc);
  assert.equal(recommendedDcRewindStride(), DC_REWIND_STRIDE_DEFAULT);
  assert.equal(normalizeDcRuntimeConfig(null).cable, "vga");

  const rReg = dispatchDcControlMessage(hybrid, { type: "set-dc-region", region: "pal" });
  assert.equal(rReg.clearRewind, true);
  assert.equal(rReg.response?.type, "dc-region-updated");

  const rCab = dispatchDcControlMessage(hybrid, { type: "set-dc-cable", cable: "rgb" });
  assert.equal(rCab.clearRewind, true);
  assert.equal(rCab.response?.type, "dc-region-updated");
  if (rCab.response?.type === "dc-region-updated") {
    assert.equal(rCab.response.nativeFpsNum, DC_PAL_FPS.num);
    assert.equal(rCab.response.nativeFpsDen, DC_PAL_FPS.den);
  }

  const rVid = dispatchDcControlMessage(hybrid, {
    type: "set-dc-video-options",
    options: {
      internalScale: 4,
      oitEnabled: true,
      modifierVolumes: false,
      widescreen16x9: true,
      showVmuLcd: false,
    },
  });
  assert.equal(rVid.scale3d, 4);
  assert.equal(rVid.response?.type, "dc-video-options-updated");

  const rPort = dispatchDcControlMessage(hybrid, {
    type: "set-dc-maple-port",
    port: 1,
    slot: "rumble-only",
  });
  assert.equal(rPort.response?.type, "dc-maple-port-updated");
  assert.equal(getDcRuntimeConfig(hybrid)?.maplePorts[1], "rumble-only");

  // Inline disc swap
  const blockStorage = new WorkerBlockStorageBridge();
  const swapRes = swapDcDiscBytes(hybrid, blockStorage, "disc2.gdi", new Uint8Array([1, 2, 3, 4]));
  assert.equal(swapRes.name, "disc2.gdi");
  assert.equal(swapRes.byteLength, 4);

  // Host-streamed >64 MiB disc swap via SyncBlockDevice
  const dev = new MemoryBlockDevice("disc2.chd", new Uint8Array(2048), false);
  const hostSwap = swapDcDiscDevice(hybrid, blockStorage, "disc2.chd", dev);
  assert.equal(hostSwap.hostStreamed, true);
  assert.equal(hostSwap.name, "disc2.chd");
  blockStorage.dispose();

  assert.ok(calls.some((c) => c[0] === "set_region" && c[1] === "pal"));
  assert.ok(calls.some((c) => c[0] === "set_dc_cable" && c[1] === "rgb"));
  assert.ok(calls.some((c) => c[0] === "set_dc_video_options" && c[1] === 4 && c[3] === false));
  assert.ok(calls.some((c) => c[0] === "set_dc_maple_port" && c[1] === 1 && c[2] === "rumble-only"));
  assert.ok(calls.some((c) => c[0] === "swap_disc" && c[1] === 4));
  assert.ok(calls.some((c) => c[0] === "mount_host_media" && c[1] === DC_MEDIA_SLOT.DISC));
  hybrid.dispose();
});

test("DcCodeBreakerDecoder supports 00/01/02/03/04/0C/0D/0E little-endian codes and rejects malformed inputs", () => {
  assert.equal(DC_MAIN_RAM_MASK, 0x00ffffff);
  assert.ok(getCheatFormatHint("dc").includes("CodeBreaker"));
  assert.ok(getCheatPlaceholder("dc").includes("01"));

  const ram = new Uint8Array(0x2000);

  // 00: 8-bit write, 01: 16-bit LE write, 02: 32-bit LE write
  const progWrites = DcCodeBreakerDecoder.decodeProgram(
    "00000100 0000007F\n01000102 00001234\n02000104 89ABCDEF",
  );
  DcCodeBreakerDecoder.applyToRam(progWrites, ram);
  assert.equal(ram[0x100], 0x7f);
  assert.equal(ram[0x102], 0x34);
  assert.equal(ram[0x103], 0x12);
  assert.deepEqual(Array.from(ram.subarray(0x104, 0x108)), [0xef, 0xcd, 0xab, 0x89]);

  // 03: 8-bit/16-bit increment (subop 00) & decrement (subop 01)
  ram[0x120] = 10;
  const progIncDec = DcCodeBreakerDecoder.decodeProgram(
    "03000005 00000120\n03010003 00000120",
  );
  DcCodeBreakerDecoder.applyToRam(progIncDec, ram);
  assert.equal(ram[0x120], 12);

  // 04: 32-bit slide repeater (count=3, step=4 bytes, valInc=1 starting at 0x200 val 0x00000010)
  const progSlide = DcCodeBreakerDecoder.decodeProgram("04000200 00000010\n00030001 00000001");
  DcCodeBreakerDecoder.applyToRam(progSlide, ram);
  const view = new DataView(ram.buffer);
  assert.equal(view.getUint32(0x200, true), 0x10);
  assert.equal(view.getUint32(0x204, true), 0x11);
  assert.equal(view.getUint32(0x208, true), 0x12);

  // 0C (32-bit eq), 0D (16-bit eq/ne/lt/gt), 0E (16-bit ne)
  view.setUint32(0x300, 0x0000cafe, true);
  view.setUint16(0x310, 0x0050, true);
  const progConds = DcCodeBreakerDecoder.decodeProgram(
    "0C000300 0000CAFE\n00000304 000000AA\n" +
      "0D000310 00000050\n00000312 000000BB\n" +
      "0D000310 00010050\n00000313 000000CC\n" +
      "0E000310 00000099\n00000314 000000DD",
  );
  DcCodeBreakerDecoder.applyToRam(progConds, ram);
  assert.equal(ram[0x304], 0xaa, "0C equal condition executes next write");
  assert.equal(ram[0x312], 0xbb, "0D subop 0 (==) executes next write");
  assert.equal(ram[0x313], 0x00, "0D subop 1 (!=) skips next write when equal");
  assert.equal(ram[0x314], 0xdd, "0E (!=) executes next write when not equal");

  // parseCheatCode integration
  const entry = parseCheatCode("01000240 000003E7", "Max Rings", "dc");
  assert.equal(entry.addr, 0x240);
  assert.equal(entry.size, 2);
  assert.equal(entry.value, 0x03e7);

  assert.throws(() => DcCodeBreakerDecoder.decode("ZZZZZZZZ 00000000"));
  assert.throws(() => DcCodeBreakerDecoder.decode("99000100 00000001"));
  assert.throws(() => DcCodeBreakerDecoder.decodeProgram("04000200 00000010"));
});

test("4P Dreamcast Maple inputs, Analog L/R triggers (LT/RT), 4P Jump Pack Rumble & neutral MIT SVG touch pad", () => {
  assert.equal(analogAxisToDcU8(0), 128);
  assert.equal(analogAxisToDcU8(-32767), 0);
  assert.equal(analogAxisToDcU8(32767), 255);
  assert.equal(analogTriggerToDcU8(0), 0);
  assert.equal(analogTriggerToDcU8(16384), 128);
  assert.equal(analogTriggerToDcU8(32767), 255);

  // Verify 4P Web Gamepads pack LX/LY and analog L/R triggers on LT/RT
  const desc = createSystemDescriptor("dc");
  const mgr = new InputManager(desc);
  const makePad = (
    lx: number,
    ly: number,
    ltVal: number,
    rtVal: number,
    pressA: boolean,
  ): GamepadLike => {
    const buttons = Array.from({ length: 16 }, () => ({ pressed: false, value: 0 }));
    if (pressA) buttons[0] = { pressed: true, value: 1 };
    buttons[6] = { pressed: ltVal > 0.5, value: ltVal };
    buttons[7] = { pressed: rtVal > 0.5, value: rtVal };
    return { axes: [lx, ly, 0, 0], buttons };
  };
  const pads: Array<GamepadLike | null> = [
    makePad(0.75, -0.5, 0.6, 0.9, true),
    makePad(-0.5, 0.5, 0.3, 0.0, false),
    makePad(0.0, 0.0, 0.0, 0.8, true),
    makePad(1.0, 0.0, 1.0, 1.0, false),
  ];

  const packed = mgr.samplePacked(pads);
  const frame = unpackInputFrame(packed);
  assert.ok((frame.padButtons[0] & PAD_BIT.A) !== 0);
  assert.ok(frame.padAxes[0][AXIS_INDEX.LX] > 15000);
  assert.ok(frame.padAxes[0][AXIS_INDEX.LT] > 18000 && frame.padAxes[0][AXIS_INDEX.LT] < 21000);
  assert.ok(frame.padAxes[0][AXIS_INDEX.RT] > 28000);
  assert.ok(frame.padAxes[1][AXIS_INDEX.LT] > 8000 && frame.padAxes[1][AXIS_INDEX.LT] < 11000);
  assert.ok(frame.padAxes[2][AXIS_INDEX.RT] > 24000);
  assert.equal(frame.padAxes[3][AXIS_INDEX.LT], 32767);
  assert.equal(frame.padAxes[3][AXIS_INDEX.RT], 32767);

  // Keyboard / virtual trigger mirroring sets LT/RT when digital L/R pressed
  mgr.setVirtualButton("L", true);
  mgr.setVirtualTriggers(0, 0.75);
  const packedVirt = mgr.samplePacked([]);
  const virtFrame = unpackInputFrame(packedVirt);
  assert.equal(virtFrame.padAxes[0][AXIS_INDEX.LT], 32767);
  assert.ok(virtFrame.padAxes[0][AXIS_INDEX.RT] > 24000);

  // 4P Jump Pack Rumble via GamepadRumbleController -> vibrationActuator
  const rumbleCalls: Array<{ port: number; params: DualRumbleEffectParams }> = [];
  const rumblePads: GamepadLike[] = [0, 1, 2, 3].map((port) => ({
    axes: [0, 0, 0, 0],
    buttons: [],
    vibrationActuator: {
      playEffect: (_type: "dual-rumble", params: DualRumbleEffectParams) => {
        rumbleCalls.push({ port, params });
        return Promise.resolve("complete");
      },
    },
  }));
  const rumbleCtrl = new GamepadRumbleController();
  const dispatched = rumbleCtrl.applyRumble(
    [
      [200, 100],
      [0, 0],
      [128, 255],
      [255, 255],
    ],
    rumblePads,
    1000,
  );
  assert.equal(dispatched, 3);
  assert.equal(rumbleCalls.length, 3);
  assert.equal(rumbleCalls[0]?.port, 0);
  assert.equal(rumbleCalls[1]?.port, 2);
  assert.equal(rumbleCalls[2]?.port, 3);

  // Neutral MIT SVG touch pad (zero vendor marks)
  const layout = deriveVirtualPadLayout(desc);
  assert.equal(layout.hasShoulders, true);
  assert.equal(layout.hasAnalogStick, true);
  assert.deepEqual(layout.centerButtons, ["START"]);
  const actionIds = layout.actionButtons.map((b) => b.id);
  assert.ok(actionIds.includes("A") && actionIds.includes("B") && actionIds.includes("X") && actionIds.includes("Y"));
  for (let i = 0; i < layout.actionButtons.length; i++) {
    for (let j = i + 1; j < layout.actionButtons.length; j++) {
      const a = layout.actionButtons[i]!;
      const b = layout.actionButtons[j]!;
      assert.ok(Math.hypot(a.cx - b.cx, a.cy - b.cy) >= a.r + b.r);
    }
  }
  const svg = renderVirtualPadSvgMarkup(desc);
  assert.ok(svg.includes("<svg"));
  assert.ok(!/sega|dreamcast|sony|nintendo/i.test(svg));

  // Verify Dreamcast core digital button mask (UP/DOWN/LEFT/RIGHT/A/B/X/Y/L/R/START)
  const port0Btns = desc.inputPorts[0]!.device.kind === "gamepad" ? desc.inputPorts[0]!.device.buttons : [];
  let mask = 0;
  for (const b of port0Btns) mask |= padButtonBit(b);
  assert.equal(mask & 0x08ff, 0x08ff);
});

test("MockCore('dc') lifecycle: live PVR2 OIT+MV stream, 48x32 VMU LCD (display_id=1), Jump Pack Rumble, Cheats, Disc Swap & SaveState", () => {
  const core = new MockCore("dc");
  core.mountMedia(DC_MEDIA_SLOT.DISC, "demo.gdi", new Uint8Array(4096));

  const packFrame = (f: ReturnType<typeof createEmptyInputFrame>): Uint8Array => {
    const buf = new Uint8Array(INPUT_FRAME_BYTES);
    packInputFrame(f, buf, 0);
    return buf;
  };
  const emptyBuf = packFrame(createEmptyInputFrame());

  // Run frame with analog L/R triggers held on P1 & P3 (Jump Pack Rumble active) + A button
  const inp = createEmptyInputFrame();
  inp.padButtons[0] = PAD_BIT.A | PAD_BIT.START;
  inp.padAxes[0][AXIS_INDEX.LX] = 16000;
  inp.padAxes[0][AXIS_INDEX.LT] = 24000;
  inp.padAxes[0][AXIS_INDEX.RT] = 30000;
  inp.padAxes[2][AXIS_INDEX.RT] = 28000;
  core.setDcMaplePort(1, "vmu-only");
  inp.padAxes[1][AXIS_INDEX.LT] = 32767; // vmu-only port must NOT rumble!

  const inpBuf = packFrame(inp);
  const stats = core.runFrame(inpBuf);
  assert.equal(stats.frameIndex, 1);
  assert.ok(stats.rumble[0][0] > 150 && stats.rumble[0][1] > 200, "P1 Jump Pack Rumble responds to LT/RT");
  assert.deepEqual(stats.rumble[1], [0, 0], "P2 vmu-only port must remain silent");
  assert.ok(stats.rumble[2][1] > 180, "P3 Jump Pack Rumble responds to RT");

  // Display 0 = 640x480, Display 1 = 48x32 monochrome VMU LCD with non-uniform live pixels
  const disp0 = core.getVideoSurface(0);
  const disp1 = core.getVideoSurface(1);
  assert.equal(disp0.width, 640);
  assert.equal(disp0.height, 480);
  assert.equal(disp1.displayId, 1);
  assert.equal(disp1.width, 48);
  assert.equal(disp1.height, 32);
  let darkPx = 0;
  let lightPx = 0;
  for (let i = 0; i < disp1.pixels.length; i += 4) {
    if (disp1.pixels[i]! < 64) darkPx++;
    else lightPx++;
  }
  assert.ok(darkPx > 100 && lightPx > 500, `Expected crisp monochrome VMU LCD pattern (dark=${darkPx}, light=${lightPx})`);

  // Live WGP1 SHADER_DC_PVR2 stream executes cleanly with OIT + Modifier Volumes!
  const gpuCmds = core.getGpuCommandBuffer();
  assert.ok(gpuCmds !== null && gpuCmds.byteLength > 64);
  assert.equal(detectGpuStreamPipeline(gpuCmds), ShaderPipelineId.DcPvr2);
  const ref = executeDcPvr2CpuReference(gpuCmds, 1, true);
  assert.equal(ref.oitResolved, true);
  assert.equal(ref.modifierVolumesApplied, true);

  // CodeBreaker cheat modifies RAM live
  core.syncCheats([parseCheatCode("01000080 0000BEEF", "CB Test", "dc")]);
  core.runFrame(emptyBuf);
  const ramSlice = core.readRam(0x80, 2);
  assert.deepEqual(Array.from(ramSlice), [0xef, 0xbe]);

  // GD-ROM disc swap preserves RAM state without resetting
  core.swapDcDisc("demo-disc2.gdi", new Uint8Array([0x53, 0x45, 0x47, 0x41]));
  assert.equal(core.getDcDiscSwapCount(), 1);
  assert.deepEqual(Array.from(core.readRam(0x80, 2)), [0xef, 0xbe]);

  // WMLT SaveState round-trip & Rewind & WMOV v2
  const saved = core.saveState();
  const frameAtSave = core.runFrame(emptyBuf).frameIndex;
  assert.equal(frameAtSave, 3);
  core.loadState(saved);
  assert.equal(core.runFrame(emptyBuf).frameIndex, 3);

  const rewind = new RewindBuffer(16, 1);
  rewind.push(saved);
  assert.ok(rewind.pop() !== null);

  const wmov = encodeWmov({
    systemId: SystemId.Dc,
    flags: 1,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: saved,
    frames: [inpBuf],
  });
  const decodedWmov = decodeWmov(wmov);
  assert.equal(decodedWmov.systemId, SystemId.Dc);
  assert.equal(decodedWmov.frames.length, 1);
  core.dispose();
});

test("Auxiliary 48x32 VMU LCD presentation policy & LocalServerCore forwards ALL 8 Dreamcast config keys", async () => {
  // 1. Non-touch auxiliary Display 1 (Dreamcast VMU LCD) must NOT trigger presentDual2D on main canvas
  let present2dCalls = 0;
  let presentDualCalls = 0;
  const fakeRenderer = {
    present2D: () => {
      present2dCalls++;
      return {
        gpuMs: 0.1,
        backend: "webgpu" as const,
        viewportWidth: 640,
        viewportHeight: 480,
        sourceWidth: 640,
        sourceHeight: 480,
        interlacedField: "progressive" as const,
      };
    },
    presentDual2D: () => {
      presentDualCalls++;
      return {
        gpuMs: 0.1,
        backend: "webgpu" as const,
        viewportWidth: 640,
        viewportHeight: 480,
        sourceWidth: 640,
        sourceHeight: 480,
        interlacedField: "progressive" as const,
      };
    },
    executeGpuCommands: () => ({
      backend: "webgpu" as const,
      internalScale: 1 as const,
      targetWidth: 640,
      targetHeight: 480,
      commandCount: 0,
      passCount: 0,
      drawCalls: 0,
      trianglesSubmitted: 0,
      texturesUploaded: 0,
      textureCacheHits: 0,
      textureCacheSize: 0,
      rttCaptures: 0,
      rttBinds: 0,
      gpuMs: 0,
    }),
  } as unknown as RenderBackend;

  presentMainThreadFrame(fakeRenderer, {
    frameIndex: 1,
    frameWidth: 640,
    frameHeight: 480,
    frameInterlacedField: "progressive",
    framePixels: new Uint8Array(640 * 480 * 4),
    frame1Pixels: new Uint8Array(48 * 32 * 4),
    frame1Width: 48,
    frame1Height: 32,
    frame1TouchCapable: false,
  });
  assert.equal(present2dCalls, 1);
  assert.equal(presentDualCalls, 0);

  // 2. Shell policy Server config payload builders emit ALL 8 Dreamcast keys
  const cfg: DcRuntimeConfig = {
    region: "ntsc-j",
    cable: "vga",
    maplePorts: ["vmu-rumble", "vmu-only", "rumble-only", "none"],
    videoOptions: {
      internalScale: 3,
      oitEnabled: true,
      modifierVolumes: false,
      widescreen16x9: true,
      showVmuLcd: true,
    },
  };
  const fullPayload = buildDcServerConfigPayload(cfg);
  assert.deepEqual(fullPayload, {
    dcRegion: "ntsc-j",
    dcCable: "vga",
    dcOitEnabled: true,
    dcModifierVolumes: false,
    dcWidescreen16x9: true,
    dcShowVmuLcd: true,
    dcMaplePorts: ["vmu-rumble", "vmu-only", "rumble-only", "none"],
    internalScale: 3,
  });
  assert.deepEqual(buildDcVideoOptionsServerPatch(cfg.videoOptions), {
    internalScale: 3,
    dcOitEnabled: true,
    dcModifierVolumes: false,
    dcWidescreen16x9: true,
    dcShowVmuLcd: true,
  });

  // 3. LocalServerCore.setConfig forwards ALL 8 DC keys over ControlReq
  const sentControlConfigs: Array<Record<string, unknown>> = [];
  let wsInstance: ServerWebSocketLike | null = null;
  const serverCore = new LocalServerCore({
    webSocketFactory: () => {
      const ws: ServerWebSocketLike = {
        binaryType: "arraybuffer",
        readyState: 1,
        onopen: null,
        onclose: null,
        onerror: null,
        onmessage: null,
        send: (raw) => {
          const bytes = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
          const msg = decodeServerMessage(bytes);
          if (msg.type === ServerMsgType.Hello) {
            ws.onmessage?.({
              data: encodeAuthOk({
                protocolVersion: 1,
                sessionToken: "dc-sess",
                hostKind: "rust-cli",
                gpuBackend: "wgpu-metal",
                jitBackend: "cranelift",
                availableSystems: ["dc"],
                rewindCapMb: 256,
                hasLocalLibrary: false,
              }),
            });
          } else if (msg.type === ServerMsgType.ControlReq) {
            if (msg.payload.op === "set_config") {
              sentControlConfigs.push(
                (msg.payload.params as Record<string, unknown>) ?? {},
              );
            }
            ws.onmessage?.({
              data: encodeControlResp({ reqId: msg.payload.reqId, ok: true, result: { ok: true } }),
            });
          }
        },
        close: () => {},
      };
      wsInstance = ws;
      queueMicrotask(() => ws.onopen?.({}));
      return ws;
    },
  });

  await serverCore.connect({ hostPort: "127.0.0.1:17420", token: "dc-test-token" });
  await serverCore.setConfig(fullPayload as Record<string, unknown>);
  assert.ok(wsInstance !== null);
  assert.equal(sentControlConfigs.length, 1);
  assert.deepEqual(sentControlConfigs[0], fullPayload);
  serverCore.dispose();

  // 4. Verify UI panels & AppShell wire VMU bezel + all 8 DC config keys cleanly
  const appShellSrc = readFileSync(resolve(process.cwd(), "src/ui/app-shell.ts"), "utf8");
  const displayPanelSrc = readFileSync(
    resolve(process.cwd(), "src/ui/components/wmul-display-panel.ts"),
    "utf8",
  );
  const storagePanelSrc = readFileSync(
    resolve(process.cwd(), "src/ui/components/wmul-storage-panel.ts"),
    "utf8",
  );
  const inputMapperSrc = readFileSync(
    resolve(process.cwd(), "src/ui/components/wmul-input-mapper.ts"),
    "utf8",
  );
  for (const key of [
    "dcRegion",
    "dcCable",
    "dcOitEnabled",
    "dcModifierVolumes",
    "dcWidescreen16x9",
    "dcShowVmuLcd",
    "dcMaplePorts",
    "internalScale",
  ]) {
    assert.ok(appShellSrc.includes(key) || readFileSync(resolve(process.cwd(), "src/ui/shell-policy.ts"), "utf8").includes(key));
  }
  assert.ok(appShellSrc.includes("wmul-vmu-bezel"));
  assert.ok(appShellSrc.includes("renderVmuLcdFrame"));
  assert.ok(displayPanelSrc.includes("dc-oit") && displayPanelSrc.includes("dc-modvol"));
  assert.ok(displayPanelSrc.includes("dc-show-vmu-lcd"));
  assert.ok(storagePanelSrc.includes("dc-disc-swap-input"));
  assert.ok(inputMapperSrc.includes("dc-controls-card"));
  assert.ok(inputMapperSrc.includes("data-dc-maple-port"));
});
