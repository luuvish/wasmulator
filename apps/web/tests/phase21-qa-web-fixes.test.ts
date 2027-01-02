// SPDX-License-Identifier: MIT
// Phase 21 Real-Hardware QA Web Runtime regression tests covering every Web defect:
// - P21C-06: AtariCheatDecoder $2800..=$2FFF Work RAM mirror parity & $3000 rejection
// - P21HW-01: First-time Atari SaveKey / Coleco / Lynx boot writable slot registration,
//             OPFS flush/reload persistence & primary-eject dependent save slot cleanup
// - P21HW-02: Atari 2600 (160x228/256) & 7800 160A/B (160x240) horizontal 4:3 calibration
// - P21HW-04: Atari activeModel refresh on .a78 cart mount/eject in "auto" mode (WASM, Mock,
//             worker protocol, 2-button ProLine virtual pad & LocalServer parity)
// - P21HW-06: Coleco $AA55/$55AA .bin/.rom size bounds (8 KiB..=1 MiB) & MD/SMS/2600 collision guards
// - P21HW-08: LocalServerCore load_system HSC + SaveKey simultaneous save path forwarding
// - P21HW-09: MockCore Lynx TATE visual direction parity (Left-90/Right-90, autoRotate true/false)
//             & Web "auto" TATE Right-90 tracking via video_options_json "effective_orientation"

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  ATARI_7800_WORK_RAM_END,
  ATARI_CHEAT_REGION_RAM,
  ATARI_WORK_RAM_MAX_ADDR,
  AtariCheatDecoder,
  getCheatFormatHint,
  parseCheatCode,
} from "../src/abi/cheats.js";
import {
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  LYNX_BUTTON_BITS,
  packInputFrame,
  type InputFrame,
} from "../src/abi/input-frame.js";
import {
  atariProfileDisplayName,
  createSystemDescriptor,
  MockCore,
} from "../src/abi/mock-core.js";
import {
  ATARI_MEDIA_SLOT,
  ATARI_SAVEKEY_EEPROM_SIZE_BYTES,
  COLECO_MEDIA_SLOT,
  DEFAULT_LYNX_RUNTIME_CONFIG,
  detectSystemFromMedia,
  LYNX_DISPLAY_HEIGHT,
  LYNX_DISPLAY_WIDTH,
  LYNX_FPS,
  LYNX_MEDIA_SLOT,
  type SystemSlug,
} from "../src/abi/types.js";
import {
  WasmHybridCore,
  type WasmBridgeMachineInstance,
} from "../src/abi/wasm-loader.js";
import {
  deriveVirtualPadLayout,
  renderVirtualPadSvgMarkup,
} from "../src/input/virtual-pad-svg.js";
import {
  computeDisplayViewport,
  createCalibrationForSystem,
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
  createFormattedAtariSaveKeyEeprom,
  OpfsStore,
} from "../src/storage/opfs-store.js";
import {
  atariSaveKeyEepromFilename,
  getDependentMediaSlotsOnPrimaryEject,
  isDedicatedSaveNamespaceMediaSlot,
  resolveAtariActiveModelFromMedia,
  shouldFlushMediaSlotInBatteryPass,
} from "../src/ui/shell-policy.js";
import {
  buildAtariModelUpdateMessageAfterMediaChange,
} from "../src/worker/atari-control.js";
import {
  buildLynxOrientationUpdateMessageAfterMediaChange,
  cycleLynxOrientation,
  dispatchLynxControlMessage,
  parseLynxEffectiveOrientationFromVideoOptionsJson,
  resolveLynxOrientationFromFrameDimensions,
} from "../src/worker/lynx-control.js";
import type { WorkerToMainMessage } from "../src/worker/protocol.js";
import { EmulatorWorkerClient } from "../src/worker/worker-client.js";

const WEB_ROOT = resolve(process.cwd());

function packToNewBuf(frame: InputFrame): Uint8Array {
  const out = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(frame, out);
  return out;
}

function buildA78Rom(pokeyFlags = 0x01): Uint8Array {
  const rom = new Uint8Array(128 + 16384);
  rom[0] = 3;
  rom.set(new TextEncoder().encode("ATARI7800"), 1);
  rom[53] = 0x00;
  rom[54] = pokeyFlags;
  rom[57] = 0x00; // NTSC
  return rom;
}

function buildLnxRom(rotationByte58: number, audinByte59 = 0, eepromByte60 = 0): Uint8Array {
  const rom = new Uint8Array(64 + 256);
  rom.set(new TextEncoder().encode("LYNX"), 0);
  rom[4] = 0x01;
  rom[8] = 0x01;
  rom[58] = rotationByte58 & 0xff;
  rom[59] = audinByte59 & 0xff;
  rom[60] = eepromByte60 & 0xff;
  return rom;
}

function createMockBridge(
  slug: SystemSlug,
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
  let frame = 0n;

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
    set_audio_sample_rate_hz: () => {},
    frame_number: () => frame,
    persistent_dirty: () => false,
    run_frame: () => {
      frame += 1n;
      return 800;
    },
    reset: () => {},
    mount_media: (slotId: number, bytes: Uint8Array, writable: boolean) => {
      calls.push({ method: "mount_media", args: [slotId, bytes.byteLength, writable] });
    },
    eject_media: (slotId: number) => {
      calls.push({ method: "eject_media", args: [slotId] });
    },
    mount_firmware: () => {},
    clear_firmware: () => {},
    flush_persistent_storage: () => {
      calls.push({ method: "flush_persistent_storage", args: [] });
    },
    save_state: () => new Uint8Array([0x57, 0x4d, 0x4c, 0x54]),
    load_state: () => {},
    add_cheat: () => 1,
    remove_cheat: () => true,
    set_cheat_enabled: () => true,
    clear_cheats: () => {},
    cheats_json: () => "[]",
    set_rewind_config: () => {},
    rewind_frames: () => 0n,
    rewind_memory_bytes: () => 0,
    start_movie_recording: () => {},
    stop_movie_recording: () => new Uint8Array(0),
    load_movie: () => 0n,
    stop_movie_playback: () => {},
    debug_memory_regions_json: () => JSON.stringify([{ id: 0, name: "RAM", size: 65536 }]),
    debug_read_memory: (_r: number, _off: number, len: number) => new Uint8Array(len),
    debug_write_memory: (_r: number, _off: number, data: Uint8Array) => data.byteLength,
    export_media: (slotId: number) => new Uint8Array([0x53, 0x4b, slotId & 0xff, 0xaa]),
    ...overrides,
  };
  return { bridge, memory, calls };
}

class FakeServerSocket implements ServerWebSocketLike {
  binaryType = "arraybuffer";
  readyState = 0;
  onopen: (() => void) | null = null;
  onclose: ((ev: { code?: number; reason?: string }) => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;
  onmessage: ((ev: { data: unknown }) => void) | null = null;
  readonly sentControls: ServerControlReqPayload[] = [];
  controlResultOverride: ((req: ServerControlReqPayload) => unknown) | null = null;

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
          sessionToken: "sess-p21-qa",
          hostKind: "rust-cli",
          gpuBackend: "wgpu-metal",
          jitBackend: "cranelift",
          availableSystems: ["coleco", "atari", "lynx"],
          rewindCapMb: 256,
          hasLocalLibrary: true,
        }),
      });
    } else if (decoded.type === ServerMsgType.ControlReq) {
      this.sentControls.push(decoded.payload);
      const result = this.controlResultOverride?.(decoded.payload);
      this.onmessage?.({
        data: encodeControlResp({
          reqId: decoded.payload.reqId,
          ok: true,
          ...(result !== undefined ? { result } : {}),
        }),
      });
    }
  }

  close(code?: number, reason?: string): void {
    this.readyState = 3;
    this.onclose?.({ code, reason });
  }
}

// ============================================================================
// P21C-06: Atari 7800 Work RAM mirror $2800..=$2FFF cheat decoder parity
// ============================================================================

test("P21C-06: AtariCheatDecoder accepts $2800..=$2FFF mirror across syntaxes and rejects >= $3000", () => {
  assert.equal(ATARI_7800_WORK_RAM_END, 0x27ff);
  assert.equal(ATARI_WORK_RAM_MAX_ADDR, 0x2fff);
  assert.deepEqual(AtariCheatDecoder.resolveBusAddress(0x2800), {
    regionId: ATARI_CHEAT_REGION_RAM,
    addr: 0x2800,
  });
  assert.deepEqual(AtariCheatDecoder.resolveBusAddress(0x2fff), {
    regionId: ATARI_CHEAT_REGION_RAM,
    addr: 0x2fff,
  });
  assert.equal(AtariCheatDecoder.resolveBusAddress(0x3000), null);

  const mirrorBasic = AtariCheatDecoder.decode("2800:42");
  assert.equal(mirrorBasic.bank, ATARI_CHEAT_REGION_RAM);
  assert.equal(mirrorBasic.addr, 0x2800);
  assert.equal(mirrorBasic.size, 1);
  assert.equal(mirrorBasic.value, 0x42);

  const mirrorCmp = parseCheatCode("2FFF:AA=55", "MirrorTop", "atari");
  assert.equal(mirrorCmp.bank, ATARI_CHEAT_REGION_RAM);
  assert.equal(mirrorCmp.addr, 0x2fff);
  assert.equal(mirrorCmp.value, 0xaa);
  assert.equal(mirrorCmp.compare, 0x55);

  const mirrorHex6 = AtariCheatDecoder.decode("281042");
  assert.equal(mirrorHex6.bank, ATARI_CHEAT_REGION_RAM);
  assert.equal(mirrorHex6.addr, 0x2810);
  assert.equal(mirrorHex6.value, 0x42);

  const mirrorTagged16 = AtariCheatDecoder.decode("RAM:2800:16:1234");
  assert.equal(mirrorTagged16.bank, ATARI_CHEAT_REGION_RAM);
  assert.equal(mirrorTagged16.addr, 0x2800);
  assert.equal(mirrorTagged16.size, 2);
  assert.equal(mirrorTagged16.value, 0x1234);

  const mirrorRegion0 = AtariCheatDecoder.decode("0:2FFF:8:7F");
  assert.equal(mirrorRegion0.bank, ATARI_CHEAT_REGION_RAM);
  assert.equal(mirrorRegion0.addr, 0x2fff);
  assert.equal(mirrorRegion0.size, 1);
  assert.equal(mirrorRegion0.value, 0x7f);

  assert.throws(
    () => AtariCheatDecoder.decode("3000:FF"),
    /0x0000\.\.=0x2FFF/,
  );
  assert.throws(
    () => AtariCheatDecoder.decode("0:3000:8:FF"),
    /0x0000\.\.=0x2FFF/,
  );
  assert.throws(() => AtariCheatDecoder.decode("3FFF:FF"));
  assert.ok(getCheatFormatHint("atari").includes("2FFF"));
});

// ============================================================================
// P21HW-01: First-time Atari SaveKey / Coleco / Lynx OPFS dirty tracking & eject cleanup
// ============================================================================

test("P21HW-01: WasmHybridCore registers Phase 21 writable slots at boot, persists first-time Atari SaveKey, and cleans dependent slots on eject", async () => {
  // 1) First-time Atari SaveKey write (NO prior mountMedia(SAVEKEY_EEPROM))
  const saveKeyBytes = createFormattedAtariSaveKeyEeprom(ATARI_SAVEKEY_EEPROM_SIZE_BYTES);
  saveKeyBytes[0] = 0xde;
  saveKeyBytes[1] = 0xad;
  let saveKeyDirty = true;
  let hscDirty = false;

  const { bridge: atariBridge, memory: atariMem } = createMockBridge("atari", {
    persistent_dirty: () => hscDirty || saveKeyDirty,
    atari_media_slot_dirty: (slotId: number) =>
      slotId === ATARI_MEDIA_SLOT.HSC_NVRAM
        ? hscDirty
        : slotId === ATARI_MEDIA_SLOT.SAVEKEY_EEPROM
          ? saveKeyDirty
          : false,
    flush_persistent_storage: () => {
      hscDirty = false;
      saveKeyDirty = false;
    },
    export_media: (slotId: number) =>
      slotId === ATARI_MEDIA_SLOT.SAVEKEY_EEPROM
        ? new Uint8Array(saveKeyBytes)
        : new Uint8Array(4096),
  });

  const atariCore = new WasmHybridCore("atari", atariMem, atariBridge);
  // Poll dirty slots BEFORE consumeBatteryDirty() calls flush_persistent_storage()
  const dirtySlots = atariCore.consumeDirtyMediaSlots();
  assert.deepEqual(dirtySlots, [ATARI_MEDIA_SLOT.SAVEKEY_EEPROM]);
  assert.equal(atariCore.consumeBatteryDirty(), true);
  assert.deepEqual(atariCore.consumeDirtyMediaSlots(), []);

  // Verify battery flush pass routes Slot 2 SaveKey to OPFS "saves" even after HSC flushes
  assert.equal(
    shouldFlushMediaSlotInBatteryPass("atari", ATARI_MEDIA_SLOT.SAVEKEY_EEPROM, {
      flushedAtariHsc: true,
    }),
    true,
  );
  assert.equal(
    isDedicatedSaveNamespaceMediaSlot("atari", ATARI_MEDIA_SLOT.SAVEKEY_EEPROM),
    true,
  );

  // Full OPFS write -> reload persistence round-trip
  const opfs = new OpfsStore();
  await opfs.init();
  const key = atariSaveKeyEepromFilename("atari-first-play.a26");
  const exported = atariCore.getMediaBytes(ATARI_MEDIA_SLOT.SAVEKEY_EEPROM);
  assert.ok(exported && exported.byteLength === ATARI_SAVEKEY_EEPROM_SIZE_BYTES);
  await opfs.writeBytes("saves", key, exported);
  const reloaded = await opfs.readBytes("saves", key);
  assert.equal(reloaded?.[0], 0xde);
  assert.equal(reloaded?.[1], 0xad);

  // Ejecting SaveKey slot must NOT disable future dirty detection for subsequent writes
  atariCore.ejectMedia(ATARI_MEDIA_SLOT.SAVEKEY_EEPROM);
  saveKeyDirty = true;
  assert.deepEqual(atariCore.consumeDirtyMediaSlots(), [ATARI_MEDIA_SLOT.SAVEKEY_EEPROM]);

  // 2) First-time ColecoVision SAVE slot dirty detection without prior mountMedia(SAVE)
  let colecoDirty = true;
  const { bridge: colecoBridge, memory: colecoMem } = createMockBridge("coleco", {
    persistent_dirty: () => colecoDirty,
    coleco_media_slot_dirty: (slotId: number) =>
      slotId === COLECO_MEDIA_SLOT.SAVE && colecoDirty,
    flush_persistent_storage: () => {
      colecoDirty = false;
    },
  });
  const colecoCore = new WasmHybridCore("coleco", colecoMem, colecoBridge);
  assert.deepEqual(colecoCore.consumeDirtyMediaSlots(), [COLECO_MEDIA_SLOT.SAVE]);
  assert.equal(colecoCore.consumeBatteryDirty(), true);
  assert.deepEqual(colecoCore.consumeDirtyMediaSlots(), []);

  // 3) First-time Atari Lynx EEPROM slot dirty detection without prior mountMedia(EEPROM)
  let lynxDirty = true;
  const { bridge: lynxBridge, memory: lynxMem } = createMockBridge("lynx", {
    persistent_dirty: () => lynxDirty,
    lynx_media_slot_dirty: (slotId: number) =>
      slotId === LYNX_MEDIA_SLOT.EEPROM && lynxDirty,
    flush_persistent_storage: () => {
      lynxDirty = false;
    },
  });
  const lynxCore = new WasmHybridCore("lynx", lynxMem, lynxBridge);
  assert.deepEqual(lynxCore.consumeDirtyMediaSlots(), [LYNX_MEDIA_SLOT.EEPROM]);
  assert.equal(lynxCore.consumeBatteryDirty(), true);
  assert.deepEqual(lynxCore.consumeDirtyMediaSlots(), []);

  // 4) Dependent slot cleanup on primary cartridge eject (clears per-game saves, preserves shared HSC)
  assert.deepEqual(
    getDependentMediaSlotsOnPrimaryEject("coleco", COLECO_MEDIA_SLOT.CARTRIDGE),
    [COLECO_MEDIA_SLOT.SAVE],
  );
  assert.deepEqual(
    getDependentMediaSlotsOnPrimaryEject("atari", ATARI_MEDIA_SLOT.CARTRIDGE),
    [ATARI_MEDIA_SLOT.SAVEKEY_EEPROM],
  );
  assert.deepEqual(
    getDependentMediaSlotsOnPrimaryEject("lynx", LYNX_MEDIA_SLOT.CART),
    [LYNX_MEDIA_SLOT.EEPROM],
  );
  assert.deepEqual(
    getDependentMediaSlotsOnPrimaryEject("atari", ATARI_MEDIA_SLOT.SAVEKEY_EEPROM),
    [],
  );

  // Confirm app-shell.ts delegates clearDependentSlotsOnPrimaryEject to shell-policy helper
  const appShellSrc = readFileSync(resolve(WEB_ROOT, "src/ui/app-shell.ts"), "utf8");
  assert.ok(appShellSrc.includes("getDependentMediaSlotsOnPrimaryEject("));
});

// ============================================================================
// P21HW-02: Atari 2600 / 7800 horizontal 4:3 CRT calibration (non-square 160px width)
// ============================================================================

test("P21HW-02: Atari 2600 (160x228/256) & 7800 160A/B (160x240) render 4:3 horizontal, not 3:4 TATE", () => {
  const atariCal = createCalibrationForSystem("atari");
  for (const h of [210, 228, 240, 256]) {
    const vp = computeDisplayViewport(1280, 720, 160, h, atariCal);
    assert.equal(vp.width, 960, `Atari 160x${h} must be 960px wide (4:3) on 1280x720`);
    assert.equal(vp.height, 720, `Atari 160x${h} must be 720px tall on 1280x720`);
  }

  // Integer scaling also preserves horizontal 4:3 aspect (width > height)
  const vpInt = computeDisplayViewport(1280, 720, 160, 228, {
    ...atariCal,
    integerScale: true,
  });
  assert.ok(vpInt.width > vpInt.height, `Atari integerScale viewport must stay horizontal (${vpInt.width}x${vpInt.height})`);

  // ColecoVision stays horizontal 4:3 as well
  const colecoVp = computeDisplayViewport(1280, 720, 256, 192, createCalibrationForSystem("coleco"));
  assert.equal(colecoVp.width, 960);
  assert.equal(colecoVp.height, 720);

  // Lynx 102x160 TATE (parMode: "1:1") remains exact 102:160 portrait
  const lynxVp = computeDisplayViewport(1280, 720, 102, 160, createCalibrationForSystem("lynx"));
  assert.ok(Math.abs(lynxVp.width / lynxVp.height - 102 / 160) < 0.01);

  // CPS vertical TATE (224x384, parMode: "4:3") still switches to 3:4 portrait
  const cpsVp = computeDisplayViewport(1280, 720, 224, 384, createCalibrationForSystem("cps"));
  assert.equal(cpsVp.width, 540);
  assert.equal(cpsVp.height, 720);
});

// ============================================================================
// P21HW-04: Atari activeModel updates on .a78 cartridge mount/eject under "auto" mode
// ============================================================================

test("P21HW-04: Mounting .a78 in 'auto' mode refreshes WasmHybridCore/MockCore descriptor, emits atari-model-updated & switches virtual pad to 2-button ProLine", () => {
  // 1) WasmHybridCore refreshes descriptor.displayName on mountMedia / ejectMedia
  let bridgeActiveModel = "atari2600";
  const { bridge, memory } = createMockBridge("atari", {
    atari_active_model: () => bridgeActiveModel,
    mount_media: (slotId: number, bytes: Uint8Array) => {
      if (slotId === ATARI_MEDIA_SLOT.CARTRIDGE && bytes.byteLength >= 10) {
        const hdr = new TextDecoder().decode(bytes.subarray(1, 10));
        bridgeActiveModel = hdr === "ATARI7800" ? "atari7800" : "atari2600";
      }
    },
    eject_media: (slotId: number) => {
      if (slotId === ATARI_MEDIA_SLOT.CARTRIDGE) {
        bridgeActiveModel = "atari2600";
      }
    },
  });

  const wasmCore = new WasmHybridCore("atari", memory, bridge);
  assert.equal(wasmCore.getAtariActiveModel(), "atari2600");

  const a78 = buildA78Rom();
  wasmCore.mountMedia(ATARI_MEDIA_SLOT.CARTRIDGE, "prosystem.a78", a78, a78.byteLength, false);
  assert.equal(wasmCore.getAtariActiveModel(), "atari7800");
  assert.equal(wasmCore.descriptor.displayName, atariProfileDisplayName("atari7800", "ntsc"));

  const mountMsg = buildAtariModelUpdateMessageAfterMediaChange(
    wasmCore,
    ATARI_MEDIA_SLOT.CARTRIDGE,
  );
  assert.ok(mountMsg && mountMsg.type === "atari-model-updated");
  assert.equal(mountMsg.model, "auto");
  assert.equal(mountMsg.activeModel, "atari7800");
  assert.equal(mountMsg.displayName, atariProfileDisplayName("atari7800", "ntsc"));

  // Non-cartridge slots do NOT emit model updates
  assert.equal(
    buildAtariModelUpdateMessageAfterMediaChange(wasmCore, ATARI_MEDIA_SLOT.SAVEKEY_EEPROM),
    null,
  );

  // Ejecting reverts activeModel back to 2600
  wasmCore.ejectMedia(ATARI_MEDIA_SLOT.CARTRIDGE);
  assert.equal(wasmCore.getAtariActiveModel(), "atari2600");
  assert.equal(wasmCore.descriptor.displayName, atariProfileDisplayName("atari2600", "ntsc"));
  const ejectMsg = buildAtariModelUpdateMessageAfterMediaChange(
    wasmCore,
    ATARI_MEDIA_SLOT.CARTRIDGE,
  );
  assert.ok(ejectMsg && ejectMsg.type === "atari-model-updated");
  assert.equal(ejectMsg.activeModel, "atari2600");

  // 2) MockCore + Virtual Touch Pad transitions from 1-button Joystick to 2-button ProLine in "auto" mode
  const mockAtari = new MockCore("atari");
  const layout2600 = deriveVirtualPadLayout(mockAtari.descriptor, {
    atariController: "joystick",
    atariActiveModel: mockAtari.getAtariActiveModel(),
  });
  assert.equal(layout2600.actionButtons.length, 1);

  mockAtari.mountMedia(ATARI_MEDIA_SLOT.CARTRIDGE, "demo.a78", a78, a78.byteLength, false);
  const mockUpdate = buildAtariModelUpdateMessageAfterMediaChange(
    mockAtari,
    ATARI_MEDIA_SLOT.CARTRIDGE,
  );
  assert.ok(mockUpdate && mockUpdate.type === "atari-model-updated");
  assert.equal(mockUpdate.activeModel, "atari7800");

  const layout7800 = deriveVirtualPadLayout(mockAtari.descriptor, {
    atariController: "joystick",
    atariActiveModel: mockUpdate.activeModel,
  });
  assert.equal(layout7800.actionButtons.length, 2);
  const svg7800 = renderVirtualPadSvgMarkup(mockAtari.descriptor, {
    atariController: "joystick",
    atariActiveModel: mockUpdate.activeModel,
  });
  assert.ok(svg7800.includes("L-F") && svg7800.includes("R-F") && svg7800.includes("PAUSE"));

  // 3) LocalServer parity helper resolves .a78 -> "atari7800" in "auto" mode
  assert.equal(resolveAtariActiveModelFromMedia("auto", "demo.a78", a78), "atari7800");
  assert.equal(resolveAtariActiveModelFromMedia("auto", "vcs.a26", new Uint8Array(4096)), "atari2600");
  assert.equal(resolveAtariActiveModelFromMedia("atari2600", "demo.a78", a78), "atari2600");

  // Confirm emulator-worker.ts calls buildAtariModelUpdateMessageAfterMediaChange on mount & eject
  const workerSrc = readFileSync(resolve(WEB_ROOT, "src/worker/emulator-worker.ts"), "utf8");
  assert.ok(workerSrc.includes("buildAtariModelUpdateMessageAfterMediaChange("));
  mockAtari.dispose();
});

// ============================================================================
// P21HW-06: .bin / .rom ColecoVision size & header collision guards
// ============================================================================

test("P21HW-06: detectSystemFromMedia enforces 8 KiB..=1 MiB Coleco bounds & prevents 2600/MD/SMS .bin/.rom collisions", () => {
  // 2 KiB & 4 KiB Atari 2600 .bin ROMs starting with TAX; EOR zp,X ($AA $55) MUST NOT detect as Coleco
  for (const sz of [2048, 4096]) {
    const vcsBin = new Uint8Array(sz);
    vcsBin[0] = 0xaa;
    vcsBin[1] = 0x55;
    assert.equal(
      detectSystemFromMedia("combat.bin", vcsBin),
      null,
      `${sz}B $AA55 Atari 2600 .bin must not misdetect as coleco`,
    );
    assert.equal(
      detectSystemFromMedia("cart.rom", vcsBin),
      "msx",
      `${sz}B $AA55 .rom must fall back to msx, not coleco`,
    );
  }

  // Mega Drive .bin starting with $AA $55 and containing "SEGA MEGA DRIVE" or generic "SEGA" at $100
  const mdStd = new Uint8Array(16384);
  mdStd[0] = 0xaa;
  mdStd[1] = 0x55;
  mdStd.set(new TextEncoder().encode("SEGA MEGA DRIVE "), 0x100);
  assert.equal(detectSystemFromMedia("genesis.bin", mdStd), "md");

  const mdGeneric = new Uint8Array(16384);
  mdGeneric[0] = 0xaa;
  mdGeneric[1] = 0x55;
  mdGeneric.set(new TextEncoder().encode("SEGA HOMEBREW"), 0x100);
  assert.equal(
    detectSystemFromMedia("homebrew.bin", mdGeneric),
    null,
    "Mega Drive .bin with generic SEGA header at $100 must not detect as coleco",
  );

  // SMS .bin starting with $AA $55 and containing "TMR SEGA" at $7FF0
  const smsBin = new Uint8Array(32768);
  smsBin[0] = 0xaa;
  smsBin[1] = 0x55;
  smsBin.set(new TextEncoder().encode("TMR SEGA"), 0x7ff0);
  assert.equal(detectSystemFromMedia("master.bin", smsBin), "sms");

  // Oversized > 1 MiB .bin starting with $AA $55 (e.g. 2 MiB file sliced to 40 KiB sample)
  const sample40k = new Uint8Array(40960);
  sample40k[0] = 0xaa;
  sample40k[1] = 0x55;
  assert.equal(
    detectSystemFromMedia("big.bin", sample40k, 2 * 1024 * 1024),
    null,
    ">1 MiB .bin with $AA55 must not misdetect as coleco",
  );

  // Valid 8 KiB, 16 KiB, and 1 MiB ColecoVision .bin/.rom/.col detect accurately
  const coleco8k = new Uint8Array(8192);
  coleco8k[0] = 0xaa;
  coleco8k[1] = 0x55;
  assert.equal(detectSystemFromMedia("valid8k.bin", coleco8k), "coleco");
  assert.equal(detectSystemFromMedia("valid8k.rom", coleco8k), "coleco");

  const colecoSkip = new Uint8Array(16384);
  colecoSkip[0] = 0x55;
  colecoSkip[1] = 0xaa;
  assert.equal(detectSystemFromMedia("mega1m.bin", colecoSkip, 1_048_576), "coleco");

  // Explicit .col, .a78, and .lnx continue to detect accurately
  assert.equal(detectSystemFromMedia("tiny.col", new Uint8Array([0xaa, 0x55, 0, 0, 0, 0, 0, 0])), "coleco");
  assert.equal(detectSystemFromMedia("game.bin", buildA78Rom()), "atari");
  assert.equal(detectSystemFromMedia("game.bin", buildLnxRom(2)), "lynx");
});

// ============================================================================
// P21HW-08 + P21HW-04 + P21HW-09: LocalServerCore load_system parity
// ============================================================================

test("P21HW-08/04/09: LocalServerCore forwards HSC + SaveKey paths and parses atariActiveModel / effective_orientation", async () => {
  const sock = new FakeServerSocket();
  sock.controlResultOverride = (req) => {
    if (req.op === "load_system" && req.params?.system === "atari") {
      return {
        system: "atari",
        mountedSlotId: 0,
        atari_active_model: "atari7800",
      };
    }
    if (req.op === "load_system" && req.params?.system === "lynx") {
      return {
        system: "lynx",
        mountedSlotId: 0,
        effective_orientation: "right-90",
      };
    }
    return undefined;
  };

  const serverCore = new LocalServerCore({
    webSocketFactory: () => {
      setTimeout(() => sock.open(), 0);
      return sock;
    },
  });
  await serverCore.connect({
    hostPort: "127.0.0.1:4243",
    token: "p21-qa-tok",
    allowNonLoopback: false,
  });

  const atariDesc = await serverCore.loadLocalServerFile("atari", "prosystem.a78", {
    savePath: "prosystem.eep",
    hscSavePath: "atari-hsc.nv",
    auxSavePaths: ["atari-hsc.nv", "prosystem.eep"],
  });
  assert.equal(atariDesc.atariActiveModel, "atari7800");
  const atariReq = sock.sentControls.find((c) => c.op === "load_system");
  assert.equal(atariReq?.params?.savePath, "prosystem.eep");
  assert.equal(atariReq?.params?.hscSavePath, "atari-hsc.nv");
  assert.deepEqual(atariReq?.params?.auxSavePaths, ["atari-hsc.nv", "prosystem.eep"]);

  const lynxDesc = await serverCore.loadLocalServerFile("lynx", "tate-right.lnx");
  assert.equal(lynxDesc.lynxEffectiveOrientation, "right-90");
  serverCore.disconnect("done");
});

// ============================================================================
// P21HW-09: MockCore Lynx TATE visual direction parity & Right-90 "auto" tracking
// ============================================================================

test("P21HW-09: MockCore('lynx') visual dot motion matches real sys-lynx TATE transform for Left-90 & Right-90", () => {
  const stepDir = (
    core: MockCore,
    buttonMask: number,
  ): { dx: number; dy: number; hwButtons: number; w: number; h: number } => {
    const surface = core.getVideoSurface(0);
    const w = surface.width;
    const h = surface.height;
    const x0 = core.readRam(0, 1)[0]!;
    const y0 = core.readRam(1, 1)[0]!;
    const inp = createEmptyInputFrame();
    inp.padButtons[0] = buttonMask;
    core.runFrame(packToNewBuf(inp));
    const x1 = core.readRam(0, 1)[0]!;
    const y1 = core.readRam(1, 1)[0]!;
    const wrapDelta = (before: number, after: number, mod: number): number => {
      let d = (after - before + mod) % mod;
      if (d > mod / 2) d -= mod;
      return d;
    };
    return {
      dx: wrapDelta(x0, x1, w),
      dy: wrapDelta(y0, y1, h),
      hwButtons: core.getLynxEffectiveButtons(),
      w,
      h,
    };
  };

  // 1) Left-90 with autoRotateControls = true -> visual UP/DOWN/LEFT/RIGHT match screen axes
  const leftCore = new MockCore("lynx");
  leftCore.mountMedia(LYNX_MEDIA_SLOT.CART, "left90.lnx", buildLnxRom(1), 320, false);
  assert.equal(leftCore.getLynxEffectiveOrientation(), "left-90");
  leftCore.runFrame(packToNewBuf(createEmptyInputFrame()));

  const lUp = stepDir(leftCore, LYNX_BUTTON_BITS.UP);
  assert.equal(lUp.w, LYNX_DISPLAY_HEIGHT); // 102
  assert.equal(lUp.h, LYNX_DISPLAY_WIDTH); // 160
  assert.equal(lUp.hwButtons, LYNX_BUTTON_BITS.RIGHT);
  assert.deepEqual([lUp.dx, lUp.dy], [0, -2]);

  const lDown = stepDir(leftCore, LYNX_BUTTON_BITS.DOWN);
  assert.equal(lDown.hwButtons, LYNX_BUTTON_BITS.LEFT);
  assert.deepEqual([lDown.dx, lDown.dy], [0, 2]);

  const lLeft = stepDir(leftCore, LYNX_BUTTON_BITS.LEFT);
  assert.equal(lLeft.hwButtons, LYNX_BUTTON_BITS.UP);
  assert.deepEqual([lLeft.dx, lLeft.dy], [-2, 0]);

  const lRight = stepDir(leftCore, LYNX_BUTTON_BITS.RIGHT);
  assert.equal(lRight.hwButtons, LYNX_BUTTON_BITS.DOWN);
  assert.deepEqual([lRight.dx, lRight.dy], [2, 0]);

  // Left-90 with autoRotateControls = false -> unrotated hardware UP moves visually LEFT (-2, 0)
  leftCore.setLynxOrientation("left-90", false);
  const lRawUp = stepDir(leftCore, LYNX_BUTTON_BITS.UP);
  assert.equal(lRawUp.hwButtons, LYNX_BUTTON_BITS.UP);
  assert.deepEqual([lRawUp.dx, lRawUp.dy], [-2, 0]);

  // 2) Right-90 with autoRotateControls = true -> visual UP/DOWN/LEFT/RIGHT match screen axes
  const rightCore = new MockCore("lynx");
  rightCore.mountMedia(LYNX_MEDIA_SLOT.CART, "right90.lnx", buildLnxRom(2), 320, false);
  assert.equal(rightCore.getLynxEffectiveOrientation(), "right-90");
  rightCore.runFrame(packToNewBuf(createEmptyInputFrame()));

  const rUp = stepDir(rightCore, LYNX_BUTTON_BITS.UP);
  assert.equal(rUp.hwButtons, LYNX_BUTTON_BITS.LEFT);
  assert.deepEqual([rUp.dx, rUp.dy], [0, -2]);

  const rDown = stepDir(rightCore, LYNX_BUTTON_BITS.DOWN);
  assert.equal(rDown.hwButtons, LYNX_BUTTON_BITS.RIGHT);
  assert.deepEqual([rDown.dx, rDown.dy], [0, 2]);

  const rLeft = stepDir(rightCore, LYNX_BUTTON_BITS.LEFT);
  assert.equal(rLeft.hwButtons, LYNX_BUTTON_BITS.DOWN);
  assert.deepEqual([rLeft.dx, rLeft.dy], [-2, 0]);

  const rRight = stepDir(rightCore, LYNX_BUTTON_BITS.RIGHT);
  assert.equal(rRight.hwButtons, LYNX_BUTTON_BITS.UP);
  assert.deepEqual([rRight.dx, rRight.dy], [2, 0]);

  // Right-90 with autoRotateControls = false -> unrotated hardware UP moves visually RIGHT (+2, 0)
  rightCore.setLynxOrientation("right-90", false);
  const rRawUp = stepDir(rightCore, LYNX_BUTTON_BITS.UP);
  assert.equal(rRawUp.hwButtons, LYNX_BUTTON_BITS.UP);
  assert.deepEqual([rRawUp.dx, rRawUp.dy], [2, 0]);

  leftCore.dispose();
  rightCore.dispose();
});

test("P21HW-09: Web 'auto' TATE tracks Right-90 from video_options_json effective_orientation with graceful fallback & preserves vpad/Alt+R", () => {
  // 1) Exact #71 sys-lynx video_options_json schema parsing
  const rustJsonRight = JSON.stringify({
    model: "lynx2",
    orientation: "auto",
    effective_orientation: "right-90",
    auto_rotate_controls: true,
    lcd_color_correction: true,
    lcd_grid: false,
    bios_mode: "auto",
  });
  assert.equal(parseLynxEffectiveOrientationFromVideoOptionsJson(rustJsonRight), "right-90");
  assert.equal(
    parseLynxEffectiveOrientationFromVideoOptionsJson('{"orientation":"auto"}'),
    null,
    "Missing effective_orientation must return null for graceful fallback",
  );
  assert.equal(parseLynxEffectiveOrientationFromVideoOptionsJson("not-json"), null);

  // 2) WasmHybridCore reads "effective_orientation" from video_options_json()
  let currentJson = rustJsonRight;
  const { bridge, memory } = createMockBridge("lynx", {
    video_options_json: () => currentJson,
    video_width: () => 102,
    video_height: () => 160,
  });
  const wasmLynx = new WasmHybridCore("lynx", memory, bridge);
  assert.equal(wasmLynx.getLynxEffectiveOrientation(), "right-90");

  // Worker control dispatcher & media change helper propagate effectiveOrientation
  const oriRes = dispatchLynxControlMessage(wasmLynx, {
    type: "set-lynx-orientation",
    orientation: "auto",
    autoRotateControls: true,
  });
  assert.equal(oriRes.response?.type, "lynx-orientation-updated");
  if (oriRes.response?.type === "lynx-orientation-updated") {
    assert.equal(oriRes.response.effectiveOrientation, "right-90");
  }

  const cartMsg = buildLynxOrientationUpdateMessageAfterMediaChange(
    wasmLynx,
    LYNX_MEDIA_SLOT.CART,
  );
  assert.ok(cartMsg && cartMsg.type === "lynx-orientation-updated");
  assert.equal(cartMsg.effectiveOrientation, "right-90");

  // 3) Graceful fallback when video_options_json omits effective_orientation: .lnx byte 58 = 2 -> "right-90"
  currentJson = JSON.stringify({
    model: "lynx2",
    orientation: "auto",
    auto_rotate_controls: true,
    lcd_color_correction: true,
    lcd_grid: false,
    bios_mode: "auto",
  });
  const rightCart = buildLnxRom(2);
  wasmLynx.mountMedia(LYNX_MEDIA_SLOT.CART, "right.lnx", rightCart, rightCart.byteLength, false);
  assert.equal(wasmLynx.getLynxEffectiveOrientation(), "right-90");

  // 4) Frame-dimension sync MUST NOT clobber Right-90 back to Left-90 when height > width in "auto" mode
  assert.equal(
    resolveLynxOrientationFromFrameDimensions(102, 160, "auto", "right-90"),
    "right-90",
  );
  assert.equal(
    resolveLynxOrientationFromFrameDimensions(102, 160, "auto", "normal"),
    "left-90",
  );
  assert.equal(
    resolveLynxOrientationFromFrameDimensions(160, 102, "auto", "right-90"),
    "normal",
  );

  // Virtual touch pad gets vpad-lynx--right90 and Alt+R cycles right-90 -> normal
  const lynxDesc = createSystemDescriptor("lynx");
  const rightSvg = renderVirtualPadSvgMarkup(lynxDesc, { lynxOrientation: "right-90" });
  assert.ok(rightSvg.includes("vpad-lynx--right90"));
  assert.equal(cycleLynxOrientation("right-90"), "normal");

  // 5) WorkerClient forwards effectiveOrientation on lynx-orientation-updated & lynx-config-updated
  const fakeWorker = {
    onmessage: null as ((ev: MessageEvent<WorkerToMainMessage>) => void) | null,
    onerror: null as ((ev: ErrorEvent) => void) | null,
    postMessage: () => {},
    terminate: () => {},
  };
  const receivedOrientations: Array<string | undefined> = [];
  const client = new EmulatorWorkerClient(
    {
      onReady: () => {},
      onFrame: () => {},
      onShaderResult: () => {},
      onOpfsLockError: () => {},
      onNotice: () => {},
      onLynxConfigUpdated: (ev) => receivedOrientations.push(ev.effectiveOrientation),
      onLynxOrientationUpdated: (ev) => receivedOrientations.push(ev.effectiveOrientation),
    },
    fakeWorker as unknown as Worker,
  );
  fakeWorker.onmessage?.({
    data: {
      type: "lynx-config-updated",
      config: { ...DEFAULT_LYNX_RUNTIME_CONFIG },
      effectiveOrientation: "right-90",
      displayName: "Atari Lynx II (Stereo)",
      nativeFpsNum: LYNX_FPS.num,
      nativeFpsDen: LYNX_FPS.den,
      recommendedRewindStride: 1,
    },
  } as MessageEvent<WorkerToMainMessage>);
  fakeWorker.onmessage?.({
    data: {
      type: "lynx-orientation-updated",
      orientation: "auto",
      autoRotateControls: true,
      effectiveOrientation: "right-90",
    },
  } as MessageEvent<WorkerToMainMessage>);
  assert.deepEqual(receivedOrientations, ["right-90", "right-90"]);
  client.dispose();
});
