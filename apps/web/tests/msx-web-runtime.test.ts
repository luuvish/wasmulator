// SPDX-License-Identifier: MIT
// Comprehensive Phase 2 MSX Web Runtime unit test suite:
// - MSX 11x8 KeyboardMatrix mapping (Intl, JIS, Korean 2-bulsik incl. Hangul/Hanja)
// - InputFrame packing of keyboard matrix + relative Mouse deltas & Pointer Lock
// - Keyboard Capture mode & Escape / Ctrl+Shift+K release
// - MSX SystemDescriptor, extension detection & slot routing (Cart A/B, Floppy A/B, Cassette)
// - Multi-slot media hot-swap, writable .dsk dirty tracking, .cas tape controls, profiles & firmware ABI
// - OPFS firmware/<system>/<slot_id> & writable .dsk persistence + firmware status classification
// - Dynamic MSX resolution (256x212 / 512x212 / 512x424 & interlace) calibration & WebGPU/WebGL2 texture reuse

import assert from "node:assert/strict";
import test from "node:test";
import {
  INPUT_FRAME_BYTES,
  isMatrixKeyPressedInFrame,
  KeyboardLayoutCode,
  keyboardLayoutFromCode,
  keyboardLayoutToCode,
  PAD_BIT,
  POINTER_FLAG,
  unpackInputFrame,
} from "../src/abi/input-frame.js";
import {
  createSystemDescriptor,
  MockCore,
  MSX_CAS_HEADER_MAGIC,
  parseCasBlockOffsets,
} from "../src/abi/mock-core.js";
import {
  DEFAULT_MSX_EXPANSION_AUDIO,
  detectMediaSlotForFilename,
  detectSystemFromFilename,
  MSX_MEDIA_SLOT,
  SystemId,
  type MsxExpansionAudioConfig,
  type VideoSurfaceView,
} from "../src/abi/types.js";
import {
  normalizeRustDescriptor,
  WasmHybridCore,
  type WasmBridgeMachineInstance,
} from "../src/abi/wasm-loader.js";
import {
  InputManager,
  KOREAN_2BULSIK_JAMO_LABELS,
  mapKeyboardCodeToMsxMatrix,
  MSX_GAMEPLAY_PASSTHROUGH_CODES,
} from "../src/input/input-manager.js";
import {
  MSX_EXPANSION_AUDIO_STORAGE_KEY,
  resolveGlobalShortcut,
  resolveMsxExpansionAudioConfig,
  shouldHardResetOnMediaMount,
} from "../src/ui/shell-policy.js";
import {
  computeDisplayViewport,
  createCalibrationForSystem,
} from "../src/renderer/calibration.js";
import { WebGl2Backend } from "../src/renderer/webgl2-backend.js";
import { WebGpuBackend } from "../src/renderer/webgpu-backend.js";
import { DebouncedFlushController } from "../src/storage/debounced-flush.js";
import { classifyFirmwareSlotStatus, OpfsStore } from "../src/storage/opfs-store.js";

test("MSX SystemDescriptor matches Phase 2 spec (512x424 4:3, 2P + 11x8 KBD + Mouse, 5 media & 10 firmware slots)", () => {
  const desc = createSystemDescriptor("msx");
  assert.equal(desc.id, SystemId.Msx);
  assert.equal(desc.slug, "msx");
  assert.equal(desc.nativeFpsNum, 60);
  assert.equal(desc.nativeFpsDen, 1);

  assert.equal(desc.displays.length, 1);
  assert.equal(desc.displays[0]!.maxWidth, 512);
  assert.equal(desc.displays[0]!.maxHeight, 424);
  assert.equal(desc.displays[0]!.aspectNum, 4);
  assert.equal(desc.displays[0]!.aspectDen, 3);

  // Input ports: 2P Gamepad + 11x8 KeyboardMatrix + relative 2-button Mouse
  assert.equal(desc.inputPorts.length, 4);
  assert.equal(desc.inputPorts[0]!.device.kind, "gamepad");
  assert.equal(desc.inputPorts[1]!.device.kind, "gamepad");
  const kbd = desc.inputPorts[2]!.device;
  assert.equal(kbd.kind, "keyboard-matrix");
  if (kbd.kind === "keyboard-matrix") {
    assert.equal(kbd.rows, 11);
    assert.equal(kbd.cols, 8);
    assert.deepEqual(kbd.layouts, ["intl", "jis", "korean-2bulsik"]);
  }
  const mouse = desc.inputPorts[3]!.device;
  assert.equal(mouse.kind, "pointer");
  if (mouse.kind === "pointer") {
    assert.equal(mouse.relative, true);
    assert.equal(mouse.buttons, 2);
  }

  // Media slots 0..4
  assert.deepEqual(
    desc.mediaSlots.map((s) => ({
      slotId: s.slotId,
      writable: s.writable,
      hotSwappable: Boolean(s.hotSwappable),
    })),
    [
      { slotId: MSX_MEDIA_SLOT.CART_A, writable: false, hotSwappable: false },
      { slotId: MSX_MEDIA_SLOT.CART_B, writable: false, hotSwappable: false },
      { slotId: MSX_MEDIA_SLOT.FLOPPY_A, writable: true, hotSwappable: true },
      { slotId: MSX_MEDIA_SLOT.FLOPPY_B, writable: true, hotSwappable: true },
      { slotId: MSX_MEDIA_SLOT.CASSETTE, writable: false, hotSwappable: true },
    ],
  );

  // Exact 10 firmware slot IDs
  assert.deepEqual(
    desc.firmwareSlots.map((f) => f.key),
    [
      "cbios_main",
      "cbios_logo",
      "cbios_sub",
      "main",
      "sub",
      "disk",
      "fmpac",
      "kanji",
      "hangul",
      "opl4_wavebank",
    ],
  );
});

test("MSX extension detection and multi-slot routing assign Cart A/B, Floppy A/B, and Cassette accurately", () => {
  for (const name of ["demo.rom", "game.mx1", "game2.mx2", "disk.dsk", "tape.cas", "UPPER.MX2"]) {
    assert.equal(detectSystemFromFilename(name), "msx");
  }

  assert.equal(detectMediaSlotForFilename("msx", "cart1.rom"), MSX_MEDIA_SLOT.CART_A);
  assert.equal(detectMediaSlotForFilename("msx", "cart1.mx1"), MSX_MEDIA_SLOT.CART_A);
  assert.equal(detectMediaSlotForFilename("msx", "cart1.mx2"), MSX_MEDIA_SLOT.CART_A);
  assert.equal(
    detectMediaSlotForFilename("msx", "cart2.rom", new Set([MSX_MEDIA_SLOT.CART_A])),
    MSX_MEDIA_SLOT.CART_B,
  );
  assert.equal(detectMediaSlotForFilename("msx", "disk1.dsk"), MSX_MEDIA_SLOT.FLOPPY_A);
  assert.equal(
    detectMediaSlotForFilename("msx", "disk2.dsk", new Set([MSX_MEDIA_SLOT.FLOPPY_A])),
    MSX_MEDIA_SLOT.FLOPPY_B,
  );
  assert.equal(detectMediaSlotForFilename("msx", "program.cas"), MSX_MEDIA_SLOT.CASSETTE);
});

test("MSX keyboard matrix mapping covers Intl, JIS, and Korean 2-bulsik (incl. Hangul/Hanja)", () => {
  // Common digits, letters, modifiers, arrows, numpad
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("Digit0", "intl"), { row: 0, col: 0 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("Digit7", "intl"), { row: 0, col: 7 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("KeyA", "intl"), { row: 2, col: 6 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("KeyZ", "intl"), { row: 5, col: 7 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("ShiftLeft", "intl"), { row: 6, col: 0 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("ControlLeft", "intl"), { row: 6, col: 1 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("F1", "intl"), { row: 6, col: 5 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("Enter", "intl"), { row: 7, col: 7 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("Space", "intl"), { row: 8, col: 0 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("ArrowRight", "intl"), { row: 8, col: 7 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("Numpad0", "intl"), { row: 9, col: 3 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("NumpadDecimal", "intl"), { row: 10, col: 7 });

  // International layout specific keys
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("Backslash", "intl"), { row: 1, col: 4 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("Backquote", "intl"), { row: 2, col: 1 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("AltLeft", "intl"), { row: 6, col: 2 }); // GRAPH
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("AltRight", "intl"), { row: 6, col: 4 }); // CODE

  // Japanese JIS layout specific keys
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("IntlYen", "jis"), { row: 1, col: 4 }); // ¥
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("BracketLeft", "jis"), { row: 1, col: 5 }); // @
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("BracketRight", "jis"), { row: 1, col: 6 }); // [
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("Quote", "jis"), { row: 2, col: 0 }); // :
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("Backslash", "jis"), { row: 2, col: 1 }); // ]
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("IntlRo", "jis"), { row: 2, col: 5 }); // _
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("KanaMode", "jis"), { row: 6, col: 4 }); // KANA
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("Convert", "jis"), { row: 6, col: 2 }); // GRAPH

  // Korean 2-bulsik (두벌식) layout incl. Hangul (한/영) -> Row 6 Col 4 & Hanja (한자) -> Row 6 Col 2
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("Lang1", "korean-2bulsik"), { row: 6, col: 4 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("HangulMode", "korean-2bulsik"), { row: 6, col: 4 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("AltRight", "korean-2bulsik"), { row: 6, col: 4 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("Lang2", "korean-2bulsik"), { row: 6, col: 2 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("Hanja", "korean-2bulsik"), { row: 6, col: 2 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("AltLeft", "korean-2bulsik"), { row: 6, col: 2 });
  assert.deepEqual(mapKeyboardCodeToMsxMatrix("Backslash", "korean-2bulsik"), { row: 1, col: 4 }); // ₩

  // Every 2-bulsik Jamo key (26 letters) resolves to a valid MSX matrix cell in rows 2..5
  assert.equal(Object.keys(KOREAN_2BULSIK_JAMO_LABELS).length, 26);
  for (const code of Object.keys(KOREAN_2BULSIK_JAMO_LABELS)) {
    const coord = mapKeyboardCodeToMsxMatrix(code, "korean-2bulsik");
    assert.ok(coord !== null, `Missing Korean 2-bulsik mapping for ${code}`);
    assert.ok(coord.row >= 2 && coord.row <= 5);
    assert.ok(coord.col >= 0 && coord.col < 8);
  }

  // Layout code round-trip
  assert.equal(keyboardLayoutToCode("intl"), KeyboardLayoutCode.Intl);
  assert.equal(keyboardLayoutToCode("jis"), KeyboardLayoutCode.Jis);
  assert.equal(keyboardLayoutToCode("korean-2bulsik"), KeyboardLayoutCode.Korean2Bulsik);
  assert.equal(keyboardLayoutFromCode(KeyboardLayoutCode.Korean2Bulsik), "korean-2bulsik");
});

test("InputManager packs MSX keyboard matrix, enforces capture mode, and accumulates/resets relative Mouse deltas", () => {
  const mgr = new InputManager(createSystemDescriptor("msx"));
  assert.equal(mgr.hasKeyboardMatrix(), true);
  assert.equal(mgr.hasRelativePointer(), true);
  assert.equal(mgr.isKeyboardCaptured(), false);

  // Capture OFF -> keyboard maps to Port A joypad and does NOT populate MSX matrix
  mgr.setKeyState("KeyX", true); // Default P1 A button
  let frame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(frame.padButtons[0] & PAD_BIT.A, PAD_BIT.A);
  assert.equal(isMatrixKeyPressedInFrame(frame, 5, 5), false); // KeyX is Row 5 Col 5

  // Capture ON + Korean 2-bulsik layout -> keyboard routes exclusively to MSX keyboard matrix
  mgr.setKeyboardLayout("korean-2bulsik");
  mgr.setKeyboardCapture(true);
  mgr.setKeyState("KeyX", true); // Row 5 Col 5 (ㅌ)
  mgr.setKeyState("Lang1", true); // Row 6 Col 4 (한/영 HANGUL/CODE)
  mgr.setKeyState("Lang2", true); // Row 6 Col 2 (한자 GRAPH)
  mgr.setKeyState("Space", true); // Row 8 Col 0

  const packed = mgr.samplePacked([]);
  assert.equal(packed.byteLength, INPUT_FRAME_BYTES);
  assert.equal(packed[88], KeyboardLayoutCode.Korean2Bulsik);
  frame = unpackInputFrame(packed);
  assert.equal(frame.padButtons[0], 0, "Joypad keyboard bindings must not fire while keyboard capture is active");
  assert.equal(isMatrixKeyPressedInFrame(frame, 5, 5), true);
  assert.equal(isMatrixKeyPressedInFrame(frame, 6, 4), true);
  assert.equal(isMatrixKeyPressedInFrame(frame, 6, 2), true);
  assert.equal(isMatrixKeyPressedInFrame(frame, 8, 0), true);
  assert.equal(frame.keyboardLayout, KeyboardLayoutCode.Korean2Bulsik);

  // Relative MSX Mouse delta accumulation + reset after frame consumption
  mgr.setPointerLockActive(true);
  mgr.accumulateRelativePointerDelta(12, -5);
  mgr.accumulateRelativePointerDelta(8, -3);
  mgr.setRelativeMouseButton("left", true);
  mgr.setRelativeMouseButton("right", true);

  frame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(frame.pointerX, 20);
  assert.equal(frame.pointerY, -8);
  assert.equal(frame.pointerButtons, 0x03);
  assert.equal(
    frame.pointerFlags & (POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE),
    POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE,
  );

  // Next frame with no movement resets relative deltas to 0 while retaining button & lock flags
  frame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(frame.pointerX, 0);
  assert.equal(frame.pointerY, 0);
  assert.equal(frame.pointerButtons, 0x03);
  assert.equal(
    frame.pointerFlags & (POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE),
    POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE,
  );

  // Releasing pointer lock clears buttons and flags
  mgr.setPointerLockActive(false);
  frame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(frame.pointerButtons, 0);
  assert.equal(frame.pointerFlags, 0);
});

test("InputManager attachKeyboard toggles capture on Ctrl+Shift+K and releases on Escape", () => {
  const mgr = new InputManager(createSystemDescriptor("msx"));
  const listeners = new Map<string, Array<(ev: unknown) => void>>();
  const fakeWindow = {
    addEventListener(type: string, fn: (ev: unknown) => void) {
      const arr = listeners.get(type) ?? [];
      arr.push(fn);
      listeners.set(type, arr);
    },
    removeEventListener() {},
  } as unknown as Window;

  const unbind = mgr.attachKeyboard(fakeWindow);
  const fireKeyDown = (ev: Record<string, unknown>) => {
    let prevented = false;
    const full = {
      target: null,
      ctrlKey: false,
      shiftKey: false,
      repeat: false,
      preventDefault: () => {
        prevented = true;
      },
      ...ev,
    };
    for (const fn of listeners.get("keydown") ?? []) fn(full);
    return prevented;
  };

  assert.equal(mgr.isKeyboardCaptured(), false);
  assert.equal(fireKeyDown({ code: "KeyK", ctrlKey: true, shiftKey: true }), true);
  assert.equal(mgr.isKeyboardCaptured(), true);

  assert.equal(fireKeyDown({ code: "KeyA" }), true);
  let frame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(isMatrixKeyPressedInFrame(frame, 2, 6), true);

  // Pressing Escape releases capture and clears stuck keys
  assert.equal(fireKeyDown({ code: "Escape" }), true);
  assert.equal(mgr.isKeyboardCaptured(), false);
  frame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(isMatrixKeyPressedInFrame(frame, 2, 6), false);

  unbind();
});

test("InputManager attachPointerLock tracks pointerlockchange, relative mousemove deltas, and L/R buttons", () => {
  const mgr = new InputManager(createSystemDescriptor("msx"));
  const docListeners = new Map<string, Array<(ev: unknown) => void>>();
  const winListeners = new Map<string, Array<(ev: unknown) => void>>();
  const canvasListeners = new Map<string, Array<(ev: unknown) => void>>();

  const makeTarget = (map: Map<string, Array<(ev: unknown) => void>>) => ({
    addEventListener(type: string, fn: (ev: unknown) => void) {
      const arr = map.get(type) ?? [];
      arr.push(fn);
      map.set(type, arr);
    },
    removeEventListener(type: string, fn: (ev: unknown) => void) {
      const arr = map.get(type);
      if (!arr) return;
      const idx = arr.indexOf(fn);
      if (idx >= 0) arr.splice(idx, 1);
    },
  });

  const fakeCanvas = makeTarget(canvasListeners) as unknown as HTMLCanvasElement;
  const fakeDoc = {
    ...makeTarget(docListeners),
    pointerLockElement: null as Element | null,
  };
  const fakeWin = makeTarget(winListeners) as unknown as Window;

  const unbind = mgr.attachPointerLock(fakeCanvas, fakeDoc as unknown as Document, fakeWin);

  const fire = (map: Map<string, Array<(ev: unknown) => void>>, type: string, ev: unknown) => {
    for (const fn of map.get(type) ?? []) fn(ev);
  };

  // Movements before lock are ignored
  fire(winListeners, "mousemove", { movementX: 15, movementY: -10 });
  let frame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(frame.pointerX, 0);
  assert.equal(frame.pointerFlags, 0);

  // Acquire Pointer Lock -> relative deltas & buttons accumulate
  fakeDoc.pointerLockElement = fakeCanvas;
  fire(docListeners, "pointerlockchange", {});
  assert.equal(mgr.isPointerLockActive(), true);

  let prevented = false;
  fire(winListeners, "mousemove", { movementX: 7, movementY: -4 });
  fire(winListeners, "mousemove", { movementX: -2, movementY: 9 });
  fire(winListeners, "mousedown", {
    button: 2,
    preventDefault: () => {
      prevented = true;
    },
  });
  assert.equal(prevented, true);

  frame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(frame.pointerX, 5);
  assert.equal(frame.pointerY, 5);
  assert.equal(frame.pointerButtons, 0x02);
  assert.equal(
    frame.pointerFlags & (POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE),
    POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE,
  );

  // Release button & unlock pointer
  fire(winListeners, "mouseup", { button: 2 });
  fakeDoc.pointerLockElement = null;
  fire(docListeners, "pointerlockchange", {});
  assert.equal(mgr.isPointerLockActive(), false);
  frame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(frame.pointerButtons, 0);
  assert.equal(frame.pointerFlags, 0);

  unbind();
});

test("MockCore MSX supports multi-slot media, floppy hot-swap & dirty writes, .cas controls, firmware, and profiles", () => {
  const core = new MockCore("msx");
  assert.equal(core.getVideoSurface().width, 256);
  assert.equal(core.getVideoSurface().height, 212);

  // Mount Cart A and step 5 frames
  core.mountMedia(MSX_MEDIA_SLOT.CART_A, "demo.mx2", new Uint8Array(32768).fill(0xab));
  const neutral = new Uint8Array(INPUT_FRAME_BYTES);
  for (let i = 0; i < 5; i++) core.runFrame(neutral);
  assert.equal(core.runFrame(neutral).frameIndex, 6);

  // Hot-swap writable Floppy A without resetting MSX frame counter
  const dskA = new Uint8Array(720 * 1024);
  dskA[0] = 0xeb;
  core.mountMedia(MSX_MEDIA_SLOT.FLOPPY_A, "work.dsk", dskA, dskA.byteLength, true);
  assert.equal(core.runFrame(neutral).frameIndex, 7, "Floppy hot-swap must not reset MSX");

  // Mutate floppy sector -> dirty tracking reports slot 2 and returns modified bytes
  assert.equal(core.writeMediaSectorByte(MSX_MEDIA_SLOT.FLOPPY_A, 512, 0x42), true);
  assert.deepEqual(core.consumeDirtyMediaSlots(), [MSX_MEDIA_SLOT.FLOPPY_A]);
  assert.deepEqual(core.consumeDirtyMediaSlots(), []);
  const readBack = core.getMediaBytes(MSX_MEDIA_SLOT.FLOPPY_A);
  assert.ok(readBack !== null);
  assert.equal(readBack[512], 0x42);

  // Build synthetic 3-block MSX .cas image using standard 8-byte header 1F A6 DE BA CC 13 7D 74
  const cas = new Uint8Array(96);
  cas.set(MSX_CAS_HEADER_MAGIC, 0);
  cas.set(MSX_CAS_HEADER_MAGIC, 32);
  cas.set(MSX_CAS_HEADER_MAGIC, 64);
  assert.deepEqual(parseCasBlockOffsets(cas), [0, 32, 64]);

  core.mountMedia(MSX_MEDIA_SLOT.CASSETTE, "tape.cas", cas);
  assert.equal(core.getCassetteStatus().loaded, true);
  assert.equal(core.getCassetteStatus().blockCount, 3);
  assert.equal(core.getCassetteStatus().blockIndex, 0);

  let st = core.cassetteControl("fast-forward");
  assert.equal(st.blockIndex, 1);
  assert.equal(st.byteOffset, 32);

  st = core.cassetteControl("seek", 2);
  assert.equal(st.blockIndex, 2);
  assert.equal(st.byteOffset, 64);

  st = core.cassetteControl("rewind");
  assert.equal(st.blockIndex, 0);
  assert.equal(st.byteOffset, 0);

  // Firmware mounting & OPL4 wavebank notice status
  assert.equal(core.getOpl4WavebankLoaded(), false);
  core.mountFirmware("opl4_wavebank", new Uint8Array(1024));
  assert.equal(core.getOpl4WavebankLoaded(), true);

  // Machine profiles & NTSC/PAL frame rate switching
  core.setMsxProfile("korean-msx2plus", "pal");
  assert.deepEqual(core.getMsxProfile(), { profile: "korean-msx2plus", region: "pal" });
  assert.equal(core.descriptor.nativeFpsNum, 50);
  assert.equal(core.descriptor.displayName, "MSX2+ (Korean)");

  core.setMsxProfile("msx1", "ntsc");
  assert.equal(core.descriptor.nativeFpsNum, 60);
  assert.equal(core.descriptor.displayName, "MSX1");
});

test("WasmHybridCore normalizes Rust MSX descriptor JSON and forwards writable media & firmware calls", () => {
  const normalized = normalizeRustDescriptor(
    "msx",
    JSON.stringify({
      display_name: "MSX2+",
      native_fps_num: 60,
      native_fps_den: 1,
      displays: [
        {
          id: 0,
          max_width: 512,
          max_height: 424,
          par_num: 1,
          par_den: 1,
          aspect_num: 4,
          aspect_den: 3,
          touch_capable: false,
        },
      ],
      input_ports: [
        {
          port_id: 2,
          label: "Keyboard",
          kind: {
            type: "KeyboardMatrix",
            rows: 11,
            cols: 8,
            layouts: ["Intl", "Jis", "Korean2Bulsik"],
          },
        },
        {
          port_id: 3,
          label: "Mouse",
          kind: { type: "Pointer", display_id: 0, relative: true, buttons: 2 },
        },
      ],
      media_slots: [
        {
          slot_id: 2,
          name: "Floppy A",
          extensions: ["dsk"],
          writable: true,
          required: false,
          hot_swappable: true,
        },
      ],
      firmware_slots: [
        {
          slot_id: 0,
          id: "cbios_main",
          display_name: "C-BIOS Main",
          required: false,
          hle_available: true,
          expected_size: 32768,
        },
        {
          slot_id: 8,
          id: "hangul",
          display_name: "Hangul ROM",
          required: false,
          hle_available: false,
          expected_size: 32768,
        },
      ],
    }),
  );

  assert.equal(normalized.mediaSlots[0]!.extensions[0], ".dsk");
  assert.equal(normalized.mediaSlots[0]!.hotSwappable, true);
  assert.equal(normalized.firmwareSlots[0]!.hleAvailable, true);
  assert.equal(normalized.firmwareSlots[0]!.category, "cbios");
  if (normalized.inputPorts[0]!.device.kind === "keyboard-matrix") {
    assert.deepEqual(normalized.inputPorts[0]!.device.layouts, ["intl", "jis", "korean-2bulsik"]);
  }

  // Verify WasmHybridCore forwards writable=true for Floppy A and mount_firmware for Hangul ROM
  const memory = new WebAssembly.Memory({ initial: 16, maximum: 20 });
  const mountedMediaCalls: Array<{ slotId: number; len: number; writable: boolean }> = [];
  const mountedFwCalls: Array<{ slotId: string; len: number }> = [];
  const profileCalls: Array<{ profile: string; region: string }> = [];
  let activeW = 512;
  let activeH = 212;
  let activeField = 0;

  const fakeBridge: WasmBridgeMachineInstance = {
    descriptor_json: () => JSON.stringify({ display_name: "MSX2+" }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 16384,
    video_buffer_len: () => 512 * 424 * 4,
    video_width: () => activeW,
    video_height: () => activeH,
    video_format: () => 0,
    video_field: () => activeField,
    audio_buffer_ptr: () => 4096,
    audio_buffer_capacity_samples: () => 256,
    audio_samples_written: () => 0,
    gpu_cmd_buffer_ptr: () => 0,
    gpu_cmd_buffer_len: () => 0,
    block_io_buffer_ptr: () => 0,
    block_io_buffer_len: () => 0,
    set_audio_sample_rate_hz: () => {},
    frame_number: () => BigInt(0),
    persistent_dirty: () => true,
    run_frame: () => 0,
    reset: () => {},
    mount_media: (slotId, bytes, writable) => {
      mountedMediaCalls.push({ slotId, len: bytes.byteLength, writable });
    },
    eject_media: () => {},
    mount_firmware: (slotId, bytes) => {
      mountedFwCalls.push({ slotId, len: bytes.byteLength });
    },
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
    set_msx_profile: (profile, region) => {
      profileCalls.push({ profile, region });
    },
  };

  const hybrid = new WasmHybridCore("msx", memory, fakeBridge);
  hybrid.mountMedia(MSX_MEDIA_SLOT.FLOPPY_A, "disk.dsk", new Uint8Array(737280));
  assert.deepEqual(mountedMediaCalls, [{ slotId: 2, len: 737280, writable: true }]);
  assert.deepEqual(hybrid.consumeDirtyMediaSlots(), [MSX_MEDIA_SLOT.FLOPPY_A]);

  hybrid.mountFirmware("hangul", new Uint8Array(32768));
  hybrid.mountFirmware("opl4_wavebank", new Uint8Array(2048));
  assert.deepEqual(mountedFwCalls, [
    { slotId: "hangul", len: 32768 },
    { slotId: "opl4_wavebank", len: 2048 },
  ]);
  assert.equal(hybrid.getOpl4WavebankLoaded(), true);

  hybrid.setMsxProfile("korean-msx2", "pal");
  assert.deepEqual(profileCalls, [{ profile: "korean-msx2", region: "pal" }]);
  assert.equal(hybrid.descriptor.nativeFpsNum, 50);

  // Verify dynamic MSX surface resize over linear memory (512x212 -> 512x424 even -> 256x212)
  assert.equal(hybrid.getVideoSurface().width, 512);
  assert.equal(hybrid.getVideoSurface().height, 212);
  assert.equal(hybrid.getVideoSurface().pixels.byteLength, 512 * 212 * 4);

  activeW = 512;
  activeH = 424;
  activeField = 1;
  const interlaced = hybrid.getVideoSurface();
  assert.equal(interlaced.width, 512);
  assert.equal(interlaced.height, 424);
  assert.equal(interlaced.interlacedField, "even");
  assert.equal(interlaced.pixels.byteLength, 512 * 424 * 4);

  activeW = 256;
  activeH = 212;
  activeField = 0;
  const standard = hybrid.getVideoSurface();
  assert.equal(standard.width, 256);
  assert.equal(standard.height, 212);
  assert.equal(standard.pixels.byteLength, 256 * 212 * 4);
});

test("OpfsStore persists MSX firmware/<system>/<slot_id> & writable .dsk images with debounced flush", async () => {
  const store = new OpfsStore();
  await store.init();

  // Firmware stored per-system under firmware/<system>/<slot_id>
  const hangulRom = new Uint8Array([0x11, 0x22, 0x33, 0x44]);
  const wavebank = new Uint8Array([0xaa, 0xbb, 0xcc]);
  await store.writeFirmware("msx", "hangul", hangulRom);
  await store.writeFirmware("msx", "opl4_wavebank", wavebank);
  await store.writeFirmware("nds", "nds-bios7", new Uint8Array([0x99]));

  assert.deepEqual(await store.readFirmware("msx", "hangul"), hangulRom);
  assert.deepEqual(await store.readFirmware("msx", "opl4_wavebank"), wavebank);
  assert.equal(await store.readFirmware("nes", "hangul"), null);

  const msxFw = await store.listFirmware("msx");
  assert.deepEqual(
    msxFw.map((e) => e.key),
    ["hangul", "opl4_wavebank"],
  );

  // Verify firmware status classification badges
  const desc = createSystemDescriptor("msx");
  const installed = new Set(msxFw.map((e) => e.key));
  const byKey = new Map(desc.firmwareSlots.map((s) => [s.key, s]));
  assert.equal(classifyFirmwareSlotStatus(byKey.get("hangul")!, installed.has("hangul")).kind, "loaded");
  assert.equal(classifyFirmwareSlotStatus(byKey.get("cbios_main")!, installed.has("cbios_main")).kind, "open-cbios");
  assert.equal(classifyFirmwareSlotStatus(byKey.get("fmpac")!, installed.has("fmpac")).kind, "hle");
  assert.equal(classifyFirmwareSlotStatus(byKey.get("main")!, installed.has("main")).kind, "missing");

  await store.deleteFirmware("msx", "hangul");
  assert.equal(await store.readFirmware("msx", "hangul"), null);

  // Writable floppy .dsk OPFS persistence with debounced auto-flush
  const dskBytes = new Uint8Array(1024);
  dskBytes[0] = 0xeb;
  dskBytes[512] = 0x77;
  const flusher = new DebouncedFlushController(async () => {
    await store.writeFloppyImage("msx-dsk-game.dsk", dskBytes);
  }, 50);

  flusher.markDirty();
  await new Promise((r) => setTimeout(r, 90));
  flusher.dispose();

  const restoredDsk = await store.readFloppyImage("msx-dsk-game.dsk");
  assert.deepEqual(restoredDsk, dskBytes);
  assert.equal((await store.listFloppyImages()).length, 1);
  await store.deleteFloppyImage("msx-dsk-game.dsk");
  assert.equal(await store.readFloppyImage("msx-dsk-game.dsk"), null);
});

test("Dynamic MSX resolutions (256x212, 512x212, 256x424, 512x424) preserve exact 4:3 aspect & reuse GPU textures", async () => {
  const msxCal = createCalibrationForSystem("msx");
  assert.equal(msxCal.parMode, "4:3");
  assert.equal(msxCal.overscanCrop, false);

  // All 4 MSX resolution / interlace modes must produce the EXACT same 4:3 viewport (zero jump)
  const modes: ReadonlyArray<readonly [number, number]> = [
    [256, 212],
    [512, 212],
    [256, 424],
    [512, 424],
  ];
  const refVp = computeDisplayViewport(1280, 720, 256, 212, msxCal);
  assert.ok(Math.abs(refVp.width / refVp.height - 4 / 3) < 0.01);
  assert.equal(refVp.uvMinY, 0);
  assert.equal(refVp.uvMaxY, 1);

  for (const [w, h] of modes) {
    const vp = computeDisplayViewport(1280, 720, w, h, msxCal);
    assert.deepEqual(vp, refVp, `MSX ${w}x${h} must keep identical 4:3 viewport`);
  }

  // Verify WebGL2 backend dynamically switches 256x212 -> 512x212 -> 512x424 -> 256x212 with texture reuse
  let texImage2DCalls = 0;
  let texSubImage2DCalls = 0;
  let glCreateTextureCalls = 0;
  const fakeGl = {
    TEXTURE_2D: 0x0de1,
    TEXTURE0: 0x84c0,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    CLAMP_TO_EDGE: 0x812f,
    NEAREST: 0x2600,
    LINEAR: 0x2601,
    UNPACK_ALIGNMENT: 0x0cf5,
    UNPACK_ROW_LENGTH: 0x0cf2,
    RGBA8: 0x8058,
    RGBA: 0x1908,
    UNSIGNED_BYTE: 0x1401,
    COLOR_BUFFER_BIT: 0x4000,
    TRIANGLES: 0x0004,
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    createVertexArray: () => ({}),
    createTexture: () => {
      glCreateTextureCalls++;
      return { id: glCreateTextureCalls };
    },
    bindTexture: () => {},
    texParameteri: () => {},
    pixelStorei: () => {},
    texImage2D: () => {
      texImage2DCalls++;
    },
    texSubImage2D: () => {
      texSubImage2DCalls++;
    },
    viewport: () => {},
    clearColor: () => {},
    clear: () => {},
    useProgram: () => {},
    bindVertexArray: () => {},
    activeTexture: () => {},
    uniform1i: () => {},
    uniform2f: () => {},
    uniform4f: () => {},
    uniform1ui: () => {},
    drawArrays: () => {},
    createShader: () => ({}),
    shaderSource: () => {},
    compileShader: () => {},
    getShaderParameter: () => true,
    getShaderInfoLog: () => "",
    deleteShader: () => {},
    createProgram: () => ({}),
    attachShader: () => {},
    linkProgram: () => {},
    getProgramParameter: () => true,
    getProgramInfoLog: () => "",
    deleteProgram: () => {},
    getUniformLocation: () => ({}),
    deleteTexture: () => {},
    deleteVertexArray: () => {},
  };

  const makeSurface = (
    width: number,
    height: number,
    interlacedField: VideoSurfaceView["interlacedField"],
  ): VideoSurfaceView => ({
    displayId: 0,
    width,
    height,
    strideBytes: width * 4,
    format: "rgba8888",
    pixels: new Uint8Array(width * height * 4),
    interlacedField,
  });

  const glCanvas = {
    width: 1280,
    height: 720,
    getContext: (kind: string) => (kind === "webgl2" ? fakeGl : null),
  } as unknown as HTMLCanvasElement;

  const glBackend = WebGl2Backend.create(glCanvas);
  assert.ok(glBackend !== null);
  glBackend.setCalibration(msxCal);

  const m1 = glBackend.present2D(makeSurface(256, 212, "progressive"), 1);
  const m2 = glBackend.present2D(makeSurface(512, 212, "progressive"), 2);
  const m3 = glBackend.present2D(makeSurface(512, 424, "even"), 3);
  const m4 = glBackend.present2D(makeSurface(512, 424, "odd"), 4);
  const m5 = glBackend.present2D(makeSurface(256, 212, "progressive"), 5);

  assert.equal(texImage2DCalls, 3, "Each unique MSX resolution allocates GL texture once");
  assert.equal(texSubImage2DCalls, 2, "Repeated and switched-back MSX resolutions reuse cached GL textures");
  assert.equal(m1.viewportWidth, m2.viewportWidth);
  assert.equal(m2.viewportWidth, m3.viewportWidth);
  assert.equal(m3.viewportHeight, m4.viewportHeight);
  assert.equal(m4.viewportHeight, m5.viewportHeight);
  glBackend.dispose();

  // Verify WebGPU backend dynamically switches 256x212 -> 512x212 -> 512x424 -> 256x212 with zero extra creates
  let gpuCreateTextureCalls = 0;
  let gpuDestroyTextureCalls = 0;
  let gpuWriteTextureCalls = 0;
  const fakeDevice = {
    queue: {
      writeBuffer: () => {},
      writeTexture: () => {
        gpuWriteTextureCalls++;
      },
      submit: () => {},
    },
    lost: new Promise(() => {}),
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createBuffer: () => ({ destroy: () => {} }),
    createTexture: () => {
      gpuCreateTextureCalls++;
      return {
        createView: () => ({}),
        destroy: () => {
          gpuDestroyTextureCalls++;
        },
      };
    },
    createSampler: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createBindGroup: () => ({}),
    createRenderPipeline: () => ({}),
    createCommandEncoder: () => ({
      beginRenderPass: () => ({
        setPipeline: () => {},
        setBindGroup: () => {},
        setViewport: () => {},
        draw: () => {},
        end: () => {},
      }),
      finish: () => ({}),
    }),
    pushErrorScope: () => {},
    popErrorScope: async () => null,
    destroy: () => {},
  };

  const g = globalThis as unknown as Record<string, unknown>;
  const prevNavDesc = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const prevBuf = g.GPUBufferUsage;
  const prevTex = g.GPUTextureUsage;
  const prevStage = g.GPUShaderStage;

  Object.defineProperty(globalThis, "navigator", {
    value: {
      gpu: {
        requestAdapter: async () => ({ requestDevice: async () => fakeDevice }),
        getPreferredCanvasFormat: () => "bgra8unorm",
      },
    },
    configurable: true,
    writable: true,
  });
  g.GPUBufferUsage = { COPY_DST: 8, UNIFORM: 64 };
  g.GPUTextureUsage = { COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 };
  g.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2 };

  try {
    const gpuCanvas = {
      width: 1280,
      height: 720,
      getContext: (kind: string) =>
        kind === "webgpu"
          ? { configure: () => {}, getCurrentTexture: () => ({ createView: () => ({}) }) }
          : null,
    } as unknown as HTMLCanvasElement;

    const gpuBackend = await WebGpuBackend.create(gpuCanvas);
    assert.ok(gpuBackend !== null);
    gpuBackend.setCalibration(msxCal);
    const initialCreates = gpuCreateTextureCalls; // 1 (initial 256x240)

    const g1 = gpuBackend.present2D(makeSurface(256, 212, "progressive"), 1);
    const g2 = gpuBackend.present2D(makeSurface(512, 212, "progressive"), 2);
    const g3 = gpuBackend.present2D(makeSurface(512, 424, "even"), 3);
    const createsAfterAll3 = gpuCreateTextureCalls;
    assert.equal(createsAfterAll3 - initialCreates, 3);
    assert.equal(gpuDestroyTextureCalls, 0, "Pool retains up to 4 active MSX sizes without destroying mid-switch");

    // Switching back to 256x212 and 512x212 triggers ZERO additional texture allocations
    const g4 = gpuBackend.present2D(makeSurface(256, 212, "progressive"), 4);
    const g5 = gpuBackend.present2D(makeSurface(512, 212, "odd"), 5);
    assert.equal(gpuCreateTextureCalls, createsAfterAll3);
    assert.equal(gpuWriteTextureCalls, 5);
    assert.equal(g1.viewportWidth, g2.viewportWidth);
    assert.equal(g2.viewportWidth, g3.viewportWidth);
    assert.equal(g3.viewportWidth, g4.viewportWidth);
    assert.equal(g4.viewportHeight, g5.viewportHeight);

    gpuBackend.dispose();
    assert.equal(gpuDestroyTextureCalls, 4, "All cached GPU textures destroyed cleanly on dispose");
  } finally {
    if (prevNavDesc) {
      Object.defineProperty(globalThis, "navigator", prevNavDesc);
    }
    g.GPUBufferUsage = prevBuf;
    g.GPUTextureUsage = prevTex;
    g.GPUShaderStage = prevStage;
  }
});

test("MSX Web UX: Space/Enter/Arrows/F1 work without Capture, Space never pauses MSX, and initial Floppy A boot vs Swap reset policy", () => {
  // 1. Global shortcuts: Space pauses NES, NEVER pauses MSX (KeyP pauses MSX when Capture OFF)
  assert.equal(resolveGlobalShortcut("Space", false, false), "toggle-pause");
  assert.equal(resolveGlobalShortcut("Space", true, false), null);
  assert.equal(resolveGlobalShortcut("KeyP", true, false), "toggle-pause");
  assert.equal(resolveGlobalShortcut("KeyP", true, true), null);
  assert.equal(resolveGlobalShortcut("F5", true, false), "quick-save");
  assert.equal(resolveGlobalShortcut("F5", true, true), null);

  // 2. MSX gameplay passthrough keys work even when Keyboard Capture is OFF
  const mgr = new InputManager(createSystemDescriptor("msx"));
  assert.equal(mgr.isKeyboardCaptured(), false);
  assert.ok(MSX_GAMEPLAY_PASSTHROUGH_CODES.has("Space"));
  assert.ok(MSX_GAMEPLAY_PASSTHROUGH_CODES.has("Enter"));
  assert.ok(MSX_GAMEPLAY_PASSTHROUGH_CODES.has("F1"));

  mgr.setKeyState("Space", true);
  mgr.setKeyState("Enter", true);
  mgr.setKeyState("ArrowRight", true);
  mgr.setKeyState("F1", true);
  mgr.setKeyState("KeyX", true);
  const frame = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(isMatrixKeyPressedInFrame(frame, 8, 0), true, "Space -> MSX Row 8 Col 0");
  assert.equal(isMatrixKeyPressedInFrame(frame, 7, 7), true, "Enter -> MSX Row 7 Col 7 (Return)");
  assert.equal(isMatrixKeyPressedInFrame(frame, 8, 7), true, "ArrowRight -> MSX Row 8 Col 7");
  assert.equal(isMatrixKeyPressedInFrame(frame, 6, 5), true, "F1 -> MSX Row 6 Col 5");
  assert.equal(frame.padButtons[0] & PAD_BIT.RIGHT, PAD_BIT.RIGHT, "ArrowRight also drives Joystick Port A");
  assert.equal(frame.padButtons[0] & PAD_BIT.A, PAD_BIT.A, "KeyX drives Joystick Port A Trigger A");
  assert.equal(isMatrixKeyPressedInFrame(frame, 5, 5), false, "Letter KeyX must not leak into MSX matrix when Capture OFF");

  // 3. Initial Floppy A boot triggers hard reset; mid-game Swap / Floppy B / Cart present stay hot-swap
  assert.equal(
    shouldHardResetOnMediaMount("msx", MSX_MEDIA_SLOT.FLOPPY_A, new Set()),
    true,
    "Mounting Floppy A into empty slot with no carts must hard-reset to boot the disk",
  );
  assert.equal(
    shouldHardResetOnMediaMount("msx", MSX_MEDIA_SLOT.FLOPPY_A, new Set([MSX_MEDIA_SLOT.FLOPPY_A])),
    false,
    "Swapping an already-mounted Floppy A (Disk 1 -> Disk 2) must stay a pure hot-swap with NO reset",
  );
  assert.equal(
    shouldHardResetOnMediaMount("msx", MSX_MEDIA_SLOT.FLOPPY_B, new Set()),
    false,
    "Mounting Floppy B must never reset",
  );
  assert.equal(
    shouldHardResetOnMediaMount("msx", MSX_MEDIA_SLOT.FLOPPY_A, new Set([MSX_MEDIA_SLOT.CART_A])),
    false,
    "Mounting Floppy A while Cart A is present must not reset the running cartridge",
  );
  assert.equal(
    shouldHardResetOnMediaMount("nes", 0, new Set()),
    false,
  );

  // 4. clearFirmware unmounts firmware on MockCore and forwards clear_firmware on WasmHybridCore
  const mock = new MockCore("msx");
  mock.mountFirmware("opl4_wavebank", new Uint8Array(64));
  assert.equal(mock.getOpl4WavebankLoaded(), true);
  mock.clearFirmware("opl4_wavebank");
  assert.equal(mock.getOpl4WavebankLoaded(), false);

  const clearedKeys: string[] = [];
  const memory = new WebAssembly.Memory({ initial: 16, maximum: 20 });
  const fakeBridge: WasmBridgeMachineInstance = {
    descriptor_json: () => JSON.stringify({ display_name: "MSX2+" }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 16384,
    video_buffer_len: () => 512 * 424 * 4,
    video_width: () => 256,
    video_height: () => 212,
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
    clear_firmware: (slotId: string) => {
      clearedKeys.push(slotId);
    },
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
  };
  const hybrid = new WasmHybridCore("msx", memory, fakeBridge);
  hybrid.mountFirmware("opl4_wavebank", new Uint8Array(64));
  assert.equal(hybrid.getOpl4WavebankLoaded(), true);
  hybrid.clearFirmware("opl4_wavebank");
  assert.deepEqual(clearedKeys, ["opl4_wavebank"]);
  assert.equal(hybrid.getOpl4WavebankLoaded(), false);
});

test("MSX Expansion Audio (MSX-AUDIO Y8950 & MoonSound OPL4): defaults, MockCore/WasmHybridCore forwarding, wavebank auto-enable & OPFS persistence", async () => {
  // 1. Default state is both OFF
  assert.deepEqual(DEFAULT_MSX_EXPANSION_AUDIO, { msxAudio: false, moonsound: false });

  // 2. MockCore default state, explicit toggling, and auto-enabling MoonSound on opl4_wavebank mount
  const mock = new MockCore("msx");
  assert.deepEqual(mock.getMsxExpansionAudio(), { msxAudio: false, moonsound: false });

  mock.setMsxExpansionAudio(true, false);
  assert.deepEqual(mock.getMsxExpansionAudio(), { msxAudio: true, moonsound: false });

  mock.setMsxExpansionAudio(false, true);
  assert.deepEqual(mock.getMsxExpansionAudio(), { msxAudio: false, moonsound: true });

  mock.setMsxExpansionAudio(false, false);
  assert.deepEqual(mock.getMsxExpansionAudio(), { msxAudio: false, moonsound: false });

  mock.mountFirmware("opl4_wavebank", new Uint8Array(128));
  assert.equal(mock.getOpl4WavebankLoaded(), true);
  assert.deepEqual(
    mock.getMsxExpansionAudio(),
    { msxAudio: false, moonsound: true },
    "Mounting opl4_wavebank must automatically enable moonsound",
  );

  // Clearing wavebank keeps MoonSound toggle active so FM/OPL3 + 512 KiB SRAM works without a wavebank
  mock.clearFirmware("opl4_wavebank");
  assert.equal(mock.getOpl4WavebankLoaded(), false);
  assert.deepEqual(mock.getMsxExpansionAudio(), { msxAudio: false, moonsound: true });

  // 3. WasmHybridCore forwards setMsxExpansionAudio -> bridge.set_expansion_audio(msxAudio, moonsound)
  const memory = new WebAssembly.Memory({ initial: 16, maximum: 20 });
  const expansionCalls: Array<{ msxAudio: boolean; moonsound: boolean }> = [];
  const makeBaseBridge = (): WasmBridgeMachineInstance => ({
    descriptor_json: () => JSON.stringify({ display_name: "MSX2+" }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 16384,
    video_buffer_len: () => 512 * 424 * 4,
    video_width: () => 256,
    video_height: () => 212,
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
    debug_memory_regions_json: () => "[]",
    debug_read_memory: () => new Uint8Array(0),
    debug_write_memory: () => 0,
  });

  const bridgeWithAudio: WasmBridgeMachineInstance = {
    ...makeBaseBridge(),
    set_expansion_audio: (msxAudio: boolean, moonsound: boolean) => {
      expansionCalls.push({ msxAudio, moonsound });
    },
  };
  const hybrid = new WasmHybridCore("msx", memory, bridgeWithAudio);
  assert.deepEqual(hybrid.getMsxExpansionAudio(), { msxAudio: false, moonsound: false });

  hybrid.setMsxExpansionAudio(true, false);
  hybrid.setMsxExpansionAudio(true, true);
  hybrid.setMsxExpansionAudio(false, true);
  assert.deepEqual(expansionCalls, [
    { msxAudio: true, moonsound: false },
    { msxAudio: true, moonsound: true },
    { msxAudio: false, moonsound: true },
  ]);
  assert.deepEqual(hybrid.getMsxExpansionAudio(), { msxAudio: false, moonsound: true });

  hybrid.setMsxExpansionAudio(false, false);
  hybrid.mountFirmware("opl4_wavebank", new Uint8Array(256));
  assert.deepEqual(hybrid.getMsxExpansionAudio(), { msxAudio: false, moonsound: true });

  // Optional chaining safety when running against older WASM without set_expansion_audio export
  const legacyHybrid = new WasmHybridCore("msx", memory, makeBaseBridge());
  legacyHybrid.setMsxExpansionAudio(true, true);
  assert.deepEqual(legacyHybrid.getMsxExpansionAudio(), { msxAudio: true, moonsound: true });

  // 4. OPFS persistence (`msx-expansion-audio`) & startup resolution policy
  assert.deepEqual(resolveMsxExpansionAudioConfig(null, false), {
    msxAudio: false,
    moonsound: false,
  });
  assert.deepEqual(resolveMsxExpansionAudioConfig(null, true), {
    msxAudio: false,
    moonsound: true,
  });
  assert.deepEqual(
    resolveMsxExpansionAudioConfig({ msxAudio: true, moonsound: false }, true),
    { msxAudio: true, moonsound: false },
  );

  const store = new OpfsStore();
  await store.init();
  assert.equal(await store.loadJson<MsxExpansionAudioConfig>(MSX_EXPANSION_AUDIO_STORAGE_KEY), null);

  const savedCfg: MsxExpansionAudioConfig = { msxAudio: true, moonsound: true };
  await store.saveJson(MSX_EXPANSION_AUDIO_STORAGE_KEY, savedCfg);
  const loadedCfg = await store.loadJson<MsxExpansionAudioConfig>(MSX_EXPANSION_AUDIO_STORAGE_KEY);
  assert.deepEqual(loadedCfg, savedCfg);
  assert.deepEqual(resolveMsxExpansionAudioConfig(loadedCfg, false), savedCfg);

  // 5. Unaligned MSX .cas block headers after offset 0 are all parsed (CAS-3 parity in MockCore)
  const unalignedCas = new Uint8Array(64);
  unalignedCas.set(MSX_CAS_HEADER_MAGIC, 0);
  unalignedCas.set(MSX_CAS_HEADER_MAGIC, 24);
  unalignedCas.set(MSX_CAS_HEADER_MAGIC, 39);
  unalignedCas.set(MSX_CAS_HEADER_MAGIC, 50);
  assert.deepEqual(parseCasBlockOffsets(unalignedCas), [0, 24, 39, 50]);
});
