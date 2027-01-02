// SPDX-License-Identifier: MIT
// Fixed-size 128-byte binary InputFrame encoder/decoder matching crates/core/api/src/input.rs
// bit-for-bit, plus backward-compatible 64-byte v1 InputFrame decoder (WMOV v1 compat).

import type { KeyboardLayoutId, SystemSlug } from "./types.js";

/** Exact Phase 4.5+ little-endian binary wire size of InputFrame (2x cache-line aligned). */
export const INPUT_FRAME_BYTES = 128;

/** Legacy Phase 1-4 little-endian binary wire size of InputFrame (WMOV v1). */
export const INPUT_FRAME_V1_BYTES = 64;

/** Maximum local gamepad ports supported in InputFrame (`0..3`). */
export const INPUT_PORT_COUNT = 4;

/** Analog axes per gamepad port (`[LX, LY, RX, RY, LT, RT]`). */
export const INPUT_AXES_PER_PORT = 6;

/** Canonical axis slot indices inside each port's 6-element axis tuple. */
export const AXIS_INDEX = {
  LX: 0,
  LY: 1,
  RX: 2,
  RY: 3,
  LT: 4,
  RT: 5,
} as const;

/** Canonical button bit definitions matching `wasmulator_core_api::button_bits` (bits 0..=24). */
export const BUTTON_BITS = {
  UP: 1 << 0,
  DOWN: 1 << 1,
  LEFT: 1 << 2,
  RIGHT: 1 << 3,
  A: 1 << 4,
  B: 1 << 5,
  X: 1 << 6,
  Y: 1 << 7,
  L: 1 << 8,
  R: 1 << 9,
  SELECT: 1 << 10,
  START: 1 << 11,
  HOME: 1 << 12,
  HOLD: 1 << 13,
  LID: 1 << 14,
  L2: 1 << 15,
  R2: 1 << 16,
  L3: 1 << 17,
  R3: 1 << 18,
  C_UP: 1 << 19,
  C_DOWN: 1 << 20,
  C_LEFT: 1 << 21,
  C_RIGHT: 1 << 22,
  Z: 1 << 23,
  MODE: 1 << 24,
} as const;

/** Alias preserved for existing apps/web call sites. */
export const PAD_BIT = BUTTON_BITS;

/**
 * Locked Phase 17 SNK Neo Geo button bit definitions (`InputFrame.pad_buttons[0..2]`, 2P).
 * Bits `0..12`: UP, DOWN, LEFT, RIGHT, A, B, C, D, START, SELECT, COIN, SERVICE (P1), TEST (P1).
 */
export const NEOGEO_BUTTON_BITS = {
  UP: 1 << 0,
  DOWN: 1 << 1,
  LEFT: 1 << 2,
  RIGHT: 1 << 3,
  A: 1 << 4,
  B: 1 << 5,
  C: 1 << 6,
  D: 1 << 7,
  START: 1 << 8,
  SELECT: 1 << 9,
  COIN: 1 << 10,
  SERVICE: 1 << 11,
  TEST: 1 << 12,
} as const;

export type NeoGeoButtonName = keyof typeof NEOGEO_BUTTON_BITS;

/**
 * Locked Phase 17 Capcom CPS-1 / CPS-2 button bit definitions (`InputFrame.pad_buttons[0..4]`, 2P/4P).
 * Bits `0..13`: UP, DOWN, LEFT, RIGHT, LP, MP, HP, LK, MK, HK, START, COIN, SERVICE (P1), TEST (P1).
 */
export const CPS_BUTTON_BITS = {
  UP: 1 << 0,
  DOWN: 1 << 1,
  LEFT: 1 << 2,
  RIGHT: 1 << 3,
  LP: 1 << 4,
  MP: 1 << 5,
  HP: 1 << 6,
  LK: 1 << 7,
  MK: 1 << 8,
  HK: 1 << 9,
  START: 1 << 10,
  COIN: 1 << 11,
  SERVICE: 1 << 12,
  TEST: 1 << 13,
} as const;

export type CpsButtonName = keyof typeof CPS_BUTTON_BITS;

/**
 * Locked Phase 18 Bandai WonderSwan / Color button bit definitions (`InputFrame.pad_buttons[0]`, 1P).
 * Bits `0..10` (`0x07FF`): X1..X4, Y1..Y4, A, B, START.
 */
export const WS_BUTTON_BITS = {
  X1: 1 << 0,
  X2: 1 << 1,
  X3: 1 << 2,
  X4: 1 << 3,
  Y1: 1 << 4,
  Y2: 1 << 5,
  Y3: 1 << 6,
  Y4: 1 << 7,
  A: 1 << 8,
  B: 1 << 9,
  START: 1 << 10,
} as const;

export type WsButtonName = keyof typeof WS_BUTTON_BITS;

/**
 * Locked Phase 18 SNK Neo Geo Pocket / Color button bit definitions (`InputFrame.pad_buttons[0]`, 1P).
 * Bits `0..6` (`0x007F`): UP, DOWN, LEFT, RIGHT, A, B, OPTION.
 */
export const NGP_BUTTON_BITS = {
  UP: 1 << 0,
  DOWN: 1 << 1,
  LEFT: 1 << 2,
  RIGHT: 1 << 3,
  A: 1 << 4,
  B: 1 << 5,
  OPTION: 1 << 6,
} as const;

export type NgpButtonName = keyof typeof NGP_BUTTON_BITS;

/**
 * Locked Phase 18 Nintendo Virtual Boy button bit definitions (`InputFrame.pad_buttons[0]`, 1P Dual-D-Pad).
 * Bits `0..13` (`0x3FFF`): L_UP..L_RIGHT, R_UP..R_RIGHT, A, B, L, R, START, SELECT.
 */
export const VB_BUTTON_BITS = {
  L_UP: 1 << 0,
  L_DOWN: 1 << 1,
  L_LEFT: 1 << 2,
  L_RIGHT: 1 << 3,
  R_UP: 1 << 4,
  R_DOWN: 1 << 5,
  R_LEFT: 1 << 6,
  R_RIGHT: 1 << 7,
  A: 1 << 8,
  B: 1 << 9,
  L: 1 << 10,
  R: 1 << 11,
  START: 1 << 12,
  SELECT: 1 << 13,
} as const;

export type VbButtonName = keyof typeof VB_BUTTON_BITS;

/**
 * Locked Phase 21 ColecoVision 20-bit button definitions (`InputFrame.pad_buttons[0..2]`, `0x000FFFFF`).
 * Bits `0..3`: UP/DOWN/LEFT/RIGHT, `4..5`: FIRE_L/FIRE_R, `6..7`: FIRE_PURPLE/FIRE_BLUE (Super Action),
 * `8..17`: KEY_0..KEY_9, `18..19`: KEY_STAR/KEY_HASH.
 */
export const COLECO_BUTTON_BITS = {
  UP: 1 << 0,
  DOWN: 1 << 1,
  LEFT: 1 << 2,
  RIGHT: 1 << 3,
  FIRE_L: 1 << 4,
  FIRE_R: 1 << 5,
  FIRE_PURPLE: 1 << 6,
  FIRE_BLUE: 1 << 7,
  KEY_0: 1 << 8,
  KEY_1: 1 << 9,
  KEY_2: 1 << 10,
  KEY_3: 1 << 11,
  KEY_4: 1 << 12,
  KEY_5: 1 << 13,
  KEY_6: 1 << 14,
  KEY_7: 1 << 15,
  KEY_8: 1 << 16,
  KEY_9: 1 << 17,
  KEY_STAR: 1 << 18,
  KEY_HASH: 1 << 19,
} as const;

export type ColecoButtonName = keyof typeof COLECO_BUTTON_BITS;

/**
 * Locked Phase 21 Atari 2600 / 7800 button bit definitions (`InputFrame.pad_buttons[0..2]`).
 * `pad0` (`0x0C3F`): UP..RIGHT, A (Fire/LeftFire/Paddle0Fire), B (RightFire 7800/Paddle1Fire),
 * SELECT (Console Select), START (2600 Reset / 7800 Pause); `pad1` (`0x003F`).
 */
export const ATARI_BUTTON_BITS = {
  UP: 1 << 0,
  DOWN: 1 << 1,
  LEFT: 1 << 2,
  RIGHT: 1 << 3,
  A: 1 << 4,
  B: 1 << 5,
  SELECT: 1 << 10,
  START: 1 << 11,
} as const;

export type AtariButtonName = keyof typeof ATARI_BUTTON_BITS;

/**
 * Locked Phase 21 Atari 2600 / 7800 console hardware switches packed into
 * `InputFrame.system_flags` (`0x003F`).
 */
export const ATARI_SYSTEM_FLAGS = {
  RESET: 1 << 0,
  SELECT: 1 << 1,
  BW_MODE: 1 << 2,
  LEFT_DIFF_A: 1 << 3,
  RIGHT_DIFF_A: 1 << 4,
  PAUSE_7800: 1 << 5,
} as const;

/**
 * Locked Phase 21 Atari Lynx 9-bit button definitions (`InputFrame.pad_buttons[0]`, `0x01FF`, 1P).
 * Bits `0..3`: UP/DOWN/LEFT/RIGHT, `4`: A, `5`: B, `6`: OPT1, `7`: OPT2, `8`: PAUSE.
 */
export const LYNX_BUTTON_BITS = {
  UP: 1 << 0,
  DOWN: 1 << 1,
  LEFT: 1 << 2,
  RIGHT: 1 << 3,
  A: 1 << 4,
  B: 1 << 5,
  OPT1: 1 << 6,
  OPT2: 1 << 7,
  PAUSE: 1 << 8,
} as const;

export type LynxButtonName = keyof typeof LYNX_BUTTON_BITS;

/** Hardware Atari Lynx screen-flip combo (`OPT2 | PAUSE = 0x0180`). */
export const LYNX_SCREEN_FLIP_COMBO = LYNX_BUTTON_BITS.OPT2 | LYNX_BUTTON_BITS.PAUSE;

export const POINTER_FLAG = {
  ACTIVE: 1 << 0,
  RELATIVE: 1 << 1,
  DISPLAY_ID_SHIFT: 2,
  DISPLAY_ID_MASK: 0b11 << 2,
} as const;

export const MIC_FLAG = {
  SYNTHETIC_BLOW: 1 << 0,
  LIVE_MIC: 1 << 1,
} as const;

export const enum KeyboardLayoutCode {
  Intl = 0,
  Jis = 1,
  Korean2Bulsik = 2,
}

export function keyboardLayoutToCode(layout: KeyboardLayoutId): KeyboardLayoutCode {
  switch (layout) {
    case "jis":
      return KeyboardLayoutCode.Jis;
    case "korean-2bulsik":
      return KeyboardLayoutCode.Korean2Bulsik;
    case "intl":
    default:
      return KeyboardLayoutCode.Intl;
  }
}

export function keyboardLayoutFromCode(code: number): KeyboardLayoutId {
  switch (code) {
    case KeyboardLayoutCode.Jis:
      return "jis";
    case KeyboardLayoutCode.Korean2Bulsik:
      return "korean-2bulsik";
    case KeyboardLayoutCode.Intl:
    default:
      return "intl";
  }
}

export type PadButtonName = keyof typeof BUTTON_BITS;

/** Six signed 16-bit analog axes per port: `[LX, LY, RX, RY, LT, RT]`. */
export type PadAxesTuple = [number, number, number, number, number, number];

export interface InputFrame {
  padButtons: [number, number, number, number];
  padAxes: [PadAxesTuple, PadAxesTuple, PadAxesTuple, PadAxesTuple];
  pointerX: number;
  pointerY: number;
  pointerButtons: number;
  pointerFlags: number;
  micLevel: number;
  micFlags: number;
  keyboardMatrix: Uint8Array; // 16 bytes (16 rows x 8 cols)
  keyboardLayout: number;
  reserved0: number;
  systemFlags: number;
}

/** Alias preserved for existing apps/web call sites. */
export type InputFrameState = InputFrame;

export function createEmptyInputFrame(): InputFrame {
  return {
    padButtons: [0, 0, 0, 0],
    padAxes: [
      [0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0],
    ],
    pointerX: 0,
    pointerY: 0,
    pointerButtons: 0,
    pointerFlags: 0,
    micLevel: 0,
    micFlags: 0,
    keyboardMatrix: new Uint8Array(16),
    keyboardLayout: KeyboardLayoutCode.Intl,
    reserved0: 0,
    systemFlags: 0,
  };
}

export function isButtonPressed(state: InputFrame, port: number, mask: number): boolean {
  if (port < 0 || port >= INPUT_PORT_COUNT) return false;
  return ((state.padButtons[port] ?? 0) & mask) !== 0;
}

export function setButtonPressed(
  state: InputFrame,
  port: number,
  mask: number,
  pressed: boolean,
): void {
  if (port < 0 || port >= INPUT_PORT_COUNT) return;
  const cur = state.padButtons[port] ?? 0;
  state.padButtons[port] = (pressed ? cur | mask : cur & ~mask) >>> 0;
}

export function getAxisValue(state: InputFrame, port: number, axisIndex: number): number {
  if (port < 0 || port >= INPUT_PORT_COUNT || axisIndex < 0 || axisIndex >= INPUT_AXES_PER_PORT) {
    return 0;
  }
  return state.padAxes[port]?.[axisIndex] ?? 0;
}

export function setAxisValue(
  state: InputFrame,
  port: number,
  axisIndex: number,
  value: number,
): void {
  if (port < 0 || port >= INPUT_PORT_COUNT || axisIndex < 0 || axisIndex >= INPUT_AXES_PER_PORT) {
    return;
  }
  const axes = state.padAxes[port];
  if (axes) {
    axes[axisIndex] = clampI16(value);
  }
}

export function setMatrixKeyInFrame(
  state: InputFrame,
  row: number,
  col: number,
  pressed: boolean,
): void {
  if (row < 0 || row >= 16 || col < 0 || col >= 8) return;
  const bit = 1 << col;
  if (pressed) {
    state.keyboardMatrix[row] = (state.keyboardMatrix[row] ?? 0) | bit;
  } else {
    state.keyboardMatrix[row] = (state.keyboardMatrix[row] ?? 0) & ~bit;
  }
}

export function isMatrixKeyPressedInFrame(
  state: InputFrame,
  row: number,
  col: number,
): boolean {
  if (row < 0 || row >= 16 || col < 0 || col >= 8) return false;
  return ((state.keyboardMatrix[row] ?? 0) & (1 << col)) !== 0;
}

function clampI16(v: number): number {
  if (v > 32767) return 32767;
  if (v < -32768) return -32768;
  return v | 0;
}

/**
 * Packs an InputFrame into the canonical 128-byte little-endian binary wire layout
 * matching `crates/core/api/src/input.rs` with zero heap allocations:
 * - `0..16`: `pad_buttons` (`[u32; 4]` LE)
 * - `16..64`: `pad_axes` (`[[i16; 6]; 4]` LE: `[LX, LY, RX, RY, LT, RT]` per port)
 * - `64..66`: `pointer_x` (`i16` LE)
 * - `66..68`: `pointer_y` (`i16` LE)
 * - `68`: `pointer_buttons` (`u8`)
 * - `69`: `pointer_flags` (`u8`)
 * - `70`: `mic_level` (`u8`)
 * - `71`: `mic_flags` (`u8`)
 * - `72..88`: `keyboard_matrix` (`[u8; 16]`, 16 rows x 8 cols)
 * - `88`: `keyboard_layout` (`u8`)
 * - `89`: `reserved0` (`u8`)
 * - `90..92`: `system_flags` (`u16` LE)
 * - `92..128`: `reserved` (`[u8; 36]`, zeroed)
 */
export function packInputFrame(
  state: InputFrame,
  target: Uint8Array,
  byteOffset = 0,
): void {
  if (target.byteLength - byteOffset < INPUT_FRAME_BYTES) {
    throw new RangeError(`InputFrame target buffer too small (need ${INPUT_FRAME_BYTES} bytes)`);
  }
  const view = new DataView(target.buffer, target.byteOffset + byteOffset, INPUT_FRAME_BYTES);
  for (let p = 0; p < INPUT_PORT_COUNT; p++) {
    view.setUint32(p * 4, (state.padButtons[p] ?? 0) >>> 0, true);
  }
  for (let p = 0; p < INPUT_PORT_COUNT; p++) {
    const axes = state.padAxes[p];
    const portBase = 16 + p * INPUT_AXES_PER_PORT * 2;
    for (let a = 0; a < INPUT_AXES_PER_PORT; a++) {
      view.setInt16(portBase + a * 2, clampI16(axes?.[a] ?? 0), true);
    }
  }
  view.setInt16(64, clampI16(state.pointerX), true);
  view.setInt16(66, clampI16(state.pointerY), true);
  view.setUint8(68, state.pointerButtons & 0xff);
  view.setUint8(69, state.pointerFlags & 0xff);
  view.setUint8(70, Math.max(0, Math.min(255, state.micLevel | 0)));
  view.setUint8(71, state.micFlags & 0xff);

  const matrixLen = Math.min(16, state.keyboardMatrix.length);
  for (let i = 0; i < matrixLen; i++) {
    target[byteOffset + 72 + i] = state.keyboardMatrix[i] ?? 0;
  }
  for (let i = matrixLen; i < 16; i++) {
    target[byteOffset + 72 + i] = 0;
  }

  view.setUint8(88, state.keyboardLayout & 0xff);
  view.setUint8(89, (state.reserved0 ?? 0) & 0xff);
  view.setUint16(90, state.systemFlags & 0xffff, true);
  for (let i = 92; i < INPUT_FRAME_BYTES; i++) {
    target[byteOffset + i] = 0;
  }
}

/**
 * Unpacks a canonical 128-byte little-endian binary InputFrame into an existing or newly created struct.
 */
export function unpackInputFrame(
  source: Uint8Array,
  byteOffset = 0,
  out: InputFrame = createEmptyInputFrame(),
): InputFrame {
  if (source.byteLength - byteOffset < INPUT_FRAME_BYTES) {
    throw new RangeError(`InputFrame source buffer too small (need ${INPUT_FRAME_BYTES} bytes)`);
  }
  const view = new DataView(source.buffer, source.byteOffset + byteOffset, INPUT_FRAME_BYTES);
  for (let p = 0; p < INPUT_PORT_COUNT; p++) {
    out.padButtons[p] = view.getUint32(p * 4, true);
  }
  for (let p = 0; p < INPUT_PORT_COUNT; p++) {
    const axes = out.padAxes[p]!;
    const portBase = 16 + p * INPUT_AXES_PER_PORT * 2;
    for (let a = 0; a < INPUT_AXES_PER_PORT; a++) {
      axes[a] = view.getInt16(portBase + a * 2, true);
    }
  }
  out.pointerX = view.getInt16(64, true);
  out.pointerY = view.getInt16(66, true);
  out.pointerButtons = view.getUint8(68);
  out.pointerFlags = view.getUint8(69);
  out.micLevel = view.getUint8(70);
  out.micFlags = view.getUint8(71);
  for (let i = 0; i < 16; i++) {
    out.keyboardMatrix[i] = source[byteOffset + 72 + i] ?? 0;
  }
  out.keyboardLayout = view.getUint8(88);
  out.reserved0 = view.getUint8(89);
  out.systemFlags = view.getUint16(90, true);
  return out;
}

/**
 * Decodes a legacy 64-byte Phase 1-4 v1 InputFrame into a canonical 128-byte v2 InputFrame,
 * zero-extending ports `2..3` and analog trigger axes `LT`/`RT` (`axes[4..5]`).
 *
 * Legacy v1 wire layout (64 bytes):
 * - `0..4`: `pad0_buttons` (`u32 LE`)
 * - `4..8`: `pad1_buttons` (`u32 LE`)
 * - `8..16`: `pad0_axes` (`[i16; 4] LE`)
 * - `16..24`: `pad1_axes` (`[i16; 4] LE`)
 * - `24..26`: `pointer_x` (`i16 LE`), `26..28`: `pointer_y` (`i16 LE`)
 * - `28`: `pointer_buttons` (`u8`), `29`: `pointer_flags` (`u8`)
 * - `30`: `mic_level` (`u8`), `31`: `mic_flags` (`u8`)
 * - `32..48`: `keyboard_matrix` (`[u8; 16]`)
 * - `48`: `keyboard_layout` (`u8`), `49`: `reserved0` (`u8`), `50..52`: `system_flags` (`u16 LE`)
 * - `52..64`: `reserved` (`[u8; 12]`)
 */
export function unpackInputFrameV1(
  bytes: Uint8Array,
  byteOffset = 0,
  out: InputFrame = createEmptyInputFrame(),
): InputFrame {
  if (bytes.byteLength - byteOffset < INPUT_FRAME_V1_BYTES) {
    throw new RangeError(
      `InputFrame v1 source buffer too small (need ${INPUT_FRAME_V1_BYTES} bytes)`,
    );
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset + byteOffset, INPUT_FRAME_V1_BYTES);
  out.padButtons[0] = view.getUint32(0, true);
  out.padButtons[1] = view.getUint32(4, true);
  out.padButtons[2] = 0;
  out.padButtons[3] = 0;

  const p0Axes = out.padAxes[0];
  const p1Axes = out.padAxes[1];
  for (let a = 0; a < 4; a++) {
    p0Axes[a] = view.getInt16(8 + a * 2, true);
    p1Axes[a] = view.getInt16(16 + a * 2, true);
  }
  p0Axes[4] = 0;
  p0Axes[5] = 0;
  p1Axes[4] = 0;
  p1Axes[5] = 0;
  out.padAxes[2].fill(0);
  out.padAxes[3].fill(0);

  out.pointerX = view.getInt16(24, true);
  out.pointerY = view.getInt16(26, true);
  out.pointerButtons = view.getUint8(28);
  out.pointerFlags = view.getUint8(29);
  out.micLevel = view.getUint8(30);
  out.micFlags = view.getUint8(31);
  for (let i = 0; i < 16; i++) {
    out.keyboardMatrix[i] = bytes[byteOffset + 32 + i] ?? 0;
  }
  out.keyboardLayout = view.getUint8(48);
  out.reserved0 = view.getUint8(49);
  out.systemFlags = view.getUint16(50, true);
  return out;
}

/**
 * Upgrades a raw 64-byte v1 InputFrame byte buffer directly into a canonical 128-byte v2 buffer.
 */
export function upgradeInputFrameV1Bytes(
  v1Bytes: Uint8Array,
  byteOffset = 0,
  target: Uint8Array = new Uint8Array(INPUT_FRAME_BYTES),
  targetOffset = 0,
): Uint8Array {
  const frame = unpackInputFrameV1(v1Bytes, byteOffset);
  packInputFrame(frame, target, targetOffset);
  return target;
}

export function padButtonBit(name: string, systemSlug?: SystemSlug): number {
  const upper = name.toUpperCase();
  if (systemSlug === "neogeo") {
    if (upper in NEOGEO_BUTTON_BITS) {
      return NEOGEO_BUTTON_BITS[upper as NeoGeoButtonName];
    }
    return 0;
  }
  if (systemSlug === "cps") {
    if (upper in CPS_BUTTON_BITS) {
      return CPS_BUTTON_BITS[upper as CpsButtonName];
    }
    return 0;
  }
  if (systemSlug === "ws") {
    if (upper in WS_BUTTON_BITS) {
      return WS_BUTTON_BITS[upper as WsButtonName];
    }
    return 0;
  }
  if (systemSlug === "ngp") {
    if (upper in NGP_BUTTON_BITS) {
      return NGP_BUTTON_BITS[upper as NgpButtonName];
    }
    return 0;
  }
  if (systemSlug === "vb") {
    if (upper in VB_BUTTON_BITS) {
      return VB_BUTTON_BITS[upper as VbButtonName];
    }
    return 0;
  }
  if (systemSlug === "coleco") {
    if (upper in COLECO_BUTTON_BITS) {
      return COLECO_BUTTON_BITS[upper as ColecoButtonName];
    }
    switch (upper) {
      case "A":
      case "FIRE":
      case "LEFT_FIRE":
      case "FIREL":
        return COLECO_BUTTON_BITS.FIRE_L;
      case "B":
      case "RIGHT_FIRE":
      case "FIRER":
        return COLECO_BUTTON_BITS.FIRE_R;
      case "X":
      case "PURPLE":
        return COLECO_BUTTON_BITS.FIRE_PURPLE;
      case "Y":
      case "BLUE":
        return COLECO_BUTTON_BITS.FIRE_BLUE;
      case "0":
        return COLECO_BUTTON_BITS.KEY_0;
      case "1":
        return COLECO_BUTTON_BITS.KEY_1;
      case "2":
        return COLECO_BUTTON_BITS.KEY_2;
      case "3":
        return COLECO_BUTTON_BITS.KEY_3;
      case "4":
        return COLECO_BUTTON_BITS.KEY_4;
      case "5":
        return COLECO_BUTTON_BITS.KEY_5;
      case "6":
        return COLECO_BUTTON_BITS.KEY_6;
      case "7":
        return COLECO_BUTTON_BITS.KEY_7;
      case "8":
        return COLECO_BUTTON_BITS.KEY_8;
      case "9":
        return COLECO_BUTTON_BITS.KEY_9;
      case "*":
      case "STAR":
        return COLECO_BUTTON_BITS.KEY_STAR;
      case "#":
      case "HASH":
      case "POUND":
        return COLECO_BUTTON_BITS.KEY_HASH;
      default:
        return 0;
    }
  }
  if (systemSlug === "atari") {
    if (upper in ATARI_BUTTON_BITS) {
      return ATARI_BUTTON_BITS[upper as AtariButtonName];
    }
    switch (upper) {
      case "FIRE":
      case "FIRE_L":
      case "LEFT_FIRE":
        return ATARI_BUTTON_BITS.A;
      case "FIRE_R":
      case "RIGHT_FIRE":
        return ATARI_BUTTON_BITS.B;
      case "PAUSE":
      case "RESET":
        return ATARI_BUTTON_BITS.START;
      default:
        return 0;
    }
  }
  if (systemSlug === "lynx") {
    if (upper in LYNX_BUTTON_BITS) {
      return LYNX_BUTTON_BITS[upper as LynxButtonName];
    }
    switch (upper) {
      case "OPTION1":
      case "OPT_1":
        return LYNX_BUTTON_BITS.OPT1;
      case "OPTION2":
      case "OPT_2":
        return LYNX_BUTTON_BITS.OPT2;
      case "START":
        return LYNX_BUTTON_BITS.PAUSE;
      default:
        return 0;
    }
  }
  if (upper === "C" && systemSlug === "saturn") {
    // Sega Saturn has 13 distinct digital buttons (A/B/C/X/Y/Z + L/R shoulders):
    // route Saturn face button C to C_RIGHT (bit 22) so it never collides with R shoulder (bit 9).
    return BUTTON_BITS.C_RIGHT;
  }
  if (upper in BUTTON_BITS) {
    return BUTTON_BITS[upper as PadButtonName];
  }
  switch (upper) {
    case "D":
      return NEOGEO_BUTTON_BITS.D;
    case "LP":
      return CPS_BUTTON_BITS.LP;
    case "MP":
      return CPS_BUTTON_BITS.MP;
    case "HP":
      return CPS_BUTTON_BITS.HP;
    case "LK":
      return CPS_BUTTON_BITS.LK;
    case "MK":
      return CPS_BUTTON_BITS.MK;
    case "HK":
      return CPS_BUTTON_BITS.HK;
    case "COIN":
      return NEOGEO_BUTTON_BITS.COIN;
    case "SERVICE":
      return NEOGEO_BUTTON_BITS.SERVICE;
    case "TEST":
      return NEOGEO_BUTTON_BITS.TEST;
    case "X1":
      return WS_BUTTON_BITS.X1;
    case "X2":
      return WS_BUTTON_BITS.X2;
    case "X3":
      return WS_BUTTON_BITS.X3;
    case "X4":
      return WS_BUTTON_BITS.X4;
    case "Y1":
      return WS_BUTTON_BITS.Y1;
    case "Y2":
      return WS_BUTTON_BITS.Y2;
    case "Y3":
      return WS_BUTTON_BITS.Y3;
    case "Y4":
      return WS_BUTTON_BITS.Y4;
    case "OPTION":
      return NGP_BUTTON_BITS.OPTION;
    case "L_UP":
      return VB_BUTTON_BITS.L_UP;
    case "L_DOWN":
      return VB_BUTTON_BITS.L_DOWN;
    case "L_LEFT":
      return VB_BUTTON_BITS.L_LEFT;
    case "L_RIGHT":
      return VB_BUTTON_BITS.L_RIGHT;
    case "R_UP":
      return VB_BUTTON_BITS.R_UP;
    case "R_DOWN":
      return VB_BUTTON_BITS.R_DOWN;
    case "R_LEFT":
      return VB_BUTTON_BITS.R_LEFT;
    case "R_RIGHT":
      return VB_BUTTON_BITS.R_RIGHT;
    case "N":
      return BUTTON_BITS.Y;
    case "S":
      return BUTTON_BITS.B;
    case "E":
      return BUTTON_BITS.A;
    case "W":
      return BUTTON_BITS.X;
    case "TRIGGERA":
      return BUTTON_BITS.A;
    case "TRIGGERB":
      return BUTTON_BITS.B;
    case "L1":
      return BUTTON_BITS.L;
    case "R1":
      return BUTTON_BITS.R;
    case "CUP":
      return BUTTON_BITS.C_UP;
    case "CDOWN":
      return BUTTON_BITS.C_DOWN;
    case "CLEFT":
      return BUTTON_BITS.C_LEFT;
    case "CRIGHT":
      return BUTTON_BITS.C_RIGHT;
    case "I":
      return BUTTON_BITS.A;
    case "II":
      return BUTTON_BITS.B;
    case "III":
      return BUTTON_BITS.X;
    case "IV":
      return BUTTON_BITS.Y;
    case "V":
      return BUTTON_BITS.L;
    case "VI":
      return BUTTON_BITS.R;
    case "RUN":
      return BUTTON_BITS.START;
    case "C":
      return BUTTON_BITS.R;
    case "1":
      return BUTTON_BITS.A;
    case "2":
      return BUTTON_BITS.B;
    case "PAUSE":
    case "PAUSE/START":
    case "PAUSE-START":
    case "PAUSE_START":
      return BUTTON_BITS.START;
    case "FIRE_L":
      return COLECO_BUTTON_BITS.FIRE_L;
    case "FIRE_R":
      return COLECO_BUTTON_BITS.FIRE_R;
    case "FIRE_PURPLE":
      return COLECO_BUTTON_BITS.FIRE_PURPLE;
    case "FIRE_BLUE":
      return COLECO_BUTTON_BITS.FIRE_BLUE;
    case "KEY_0":
      return COLECO_BUTTON_BITS.KEY_0;
    case "KEY_1":
      return COLECO_BUTTON_BITS.KEY_1;
    case "KEY_2":
      return COLECO_BUTTON_BITS.KEY_2;
    case "KEY_3":
      return COLECO_BUTTON_BITS.KEY_3;
    case "KEY_4":
      return COLECO_BUTTON_BITS.KEY_4;
    case "KEY_5":
      return COLECO_BUTTON_BITS.KEY_5;
    case "KEY_6":
      return COLECO_BUTTON_BITS.KEY_6;
    case "KEY_7":
      return COLECO_BUTTON_BITS.KEY_7;
    case "KEY_8":
      return COLECO_BUTTON_BITS.KEY_8;
    case "KEY_9":
      return COLECO_BUTTON_BITS.KEY_9;
    case "KEY_STAR":
      return COLECO_BUTTON_BITS.KEY_STAR;
    case "KEY_HASH":
      return COLECO_BUTTON_BITS.KEY_HASH;
    case "OPT1":
      return LYNX_BUTTON_BITS.OPT1;
    case "OPT2":
      return LYNX_BUTTON_BITS.OPT2;
    default:
      return 0;
  }
}
