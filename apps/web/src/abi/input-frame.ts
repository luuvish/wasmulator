// SPDX-License-Identifier: MIT
// Fixed-size 64-byte binary InputFrame encoder/decoder matching crates/core-api/src/input.rs byte-for-byte.

import type { KeyboardLayoutId } from "./types.js";

export const INPUT_FRAME_BYTES = 64;

/** Canonical button bit definitions matching `wasmulator_core_api::button_bits`. */
export const PAD_BIT = {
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
} as const;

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

export function setMatrixKeyInFrame(
  state: InputFrameState,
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
  state: InputFrameState,
  row: number,
  col: number,
): boolean {
  if (row < 0 || row >= 16 || col < 0 || col >= 8) return false;
  return ((state.keyboardMatrix[row] ?? 0) & (1 << col)) !== 0;
}

export type PadButtonName = keyof typeof PAD_BIT;

export interface InputFrameState {
  pad0Buttons: number;
  pad1Buttons: number;
  pad0Axes: [number, number, number, number]; // LX, LY, RX, RY (i16)
  pad1Axes: [number, number, number, number]; // LX, LY, RX, RY (i16)
  pointerX: number;
  pointerY: number;
  pointerButtons: number;
  pointerFlags: number;
  micLevel: number;
  micFlags: number;
  keyboardMatrix: Uint8Array; // 16 bytes (16 rows x 8 cols)
  keyboardLayout: number;
  systemFlags: number;
}

export function createEmptyInputFrame(): InputFrameState {
  return {
    pad0Buttons: 0,
    pad1Buttons: 0,
    pad0Axes: [0, 0, 0, 0],
    pad1Axes: [0, 0, 0, 0],
    pointerX: 0,
    pointerY: 0,
    pointerButtons: 0,
    pointerFlags: 0,
    micLevel: 0,
    micFlags: 0,
    keyboardMatrix: new Uint8Array(16),
    keyboardLayout: KeyboardLayoutCode.Intl,
    systemFlags: 0,
  };
}

function clampI16(v: number): number {
  if (v > 32767) return 32767;
  if (v < -32768) return -32768;
  return v | 0;
}

/**
 * Packs an InputFrameState into the canonical 64-byte little-endian binary wire layout
 * defined in `crates/core-api/src/input.rs` with zero heap allocations:
 * - 0..4: pad0_buttons (u32 LE)
 * - 4..8: pad1_buttons (u32 LE)
 * - 8..16: pad0_axes ([i16; 4] LE)
 * - 16..24: pad1_axes ([i16; 4] LE)
 * - 24..26: pointer_x (i16 LE)
 * - 26..28: pointer_y (i16 LE)
 * - 28: pointer_buttons (u8)
 * - 29: pointer_flags (u8)
 * - 30: mic_level (u8)
 * - 31: mic_flags (u8)
 * - 32..48: keyboard_matrix ([u8; 16])
 * - 48: keyboard_layout (u8)
 * - 49: reserved0 (u8 = 0)
 * - 50..52: system_flags (u16 LE)
 * - 52..64: reserved ([u8; 12] = 0)
 */
export function packInputFrame(
  state: InputFrameState,
  target: Uint8Array,
  byteOffset = 0,
): void {
  if (target.byteLength - byteOffset < INPUT_FRAME_BYTES) {
    throw new RangeError(`InputFrame target buffer too small (need ${INPUT_FRAME_BYTES} bytes)`);
  }
  const view = new DataView(target.buffer, target.byteOffset + byteOffset, INPUT_FRAME_BYTES);
  view.setUint32(0, state.pad0Buttons >>> 0, true);
  view.setUint32(4, state.pad1Buttons >>> 0, true);
  for (let i = 0; i < 4; i++) {
    view.setInt16(8 + i * 2, clampI16(state.pad0Axes[i] ?? 0), true);
    view.setInt16(16 + i * 2, clampI16(state.pad1Axes[i] ?? 0), true);
  }
  view.setInt16(24, clampI16(state.pointerX), true);
  view.setInt16(26, clampI16(state.pointerY), true);
  view.setUint8(28, state.pointerButtons & 0xff);
  view.setUint8(29, state.pointerFlags & 0xff);
  view.setUint8(30, Math.max(0, Math.min(255, state.micLevel | 0)));
  view.setUint8(31, state.micFlags & 0xff);

  const matrixLen = Math.min(16, state.keyboardMatrix.length);
  for (let i = 0; i < matrixLen; i++) {
    target[byteOffset + 32 + i] = state.keyboardMatrix[i] ?? 0;
  }
  for (let i = matrixLen; i < 16; i++) {
    target[byteOffset + 32 + i] = 0;
  }

  view.setUint8(48, state.keyboardLayout & 0xff);
  view.setUint8(49, 0);
  view.setUint16(50, state.systemFlags & 0xffff, true);
  for (let i = 52; i < INPUT_FRAME_BYTES; i++) {
    target[byteOffset + i] = 0;
  }
}

/**
 * Unpacks a canonical 64-byte little-endian binary InputFrame into an existing or newly created struct.
 */
export function unpackInputFrame(
  source: Uint8Array,
  byteOffset = 0,
  out: InputFrameState = createEmptyInputFrame(),
): InputFrameState {
  if (source.byteLength - byteOffset < INPUT_FRAME_BYTES) {
    throw new RangeError(`InputFrame source buffer too small (need ${INPUT_FRAME_BYTES} bytes)`);
  }
  const view = new DataView(source.buffer, source.byteOffset + byteOffset, INPUT_FRAME_BYTES);
  out.pad0Buttons = view.getUint32(0, true);
  out.pad1Buttons = view.getUint32(4, true);
  for (let i = 0; i < 4; i++) {
    out.pad0Axes[i] = view.getInt16(8 + i * 2, true);
    out.pad1Axes[i] = view.getInt16(16 + i * 2, true);
  }
  out.pointerX = view.getInt16(24, true);
  out.pointerY = view.getInt16(26, true);
  out.pointerButtons = view.getUint8(28);
  out.pointerFlags = view.getUint8(29);
  out.micLevel = view.getUint8(30);
  out.micFlags = view.getUint8(31);
  for (let i = 0; i < 16; i++) {
    out.keyboardMatrix[i] = source[byteOffset + 32 + i] ?? 0;
  }
  out.keyboardLayout = view.getUint8(48);
  out.systemFlags = view.getUint16(50, true);
  return out;
}

export function padButtonBit(name: string): number {
  const upper = name.toUpperCase();
  if (upper in PAD_BIT) {
    return PAD_BIT[upper as PadButtonName];
  }
  switch (upper) {
    case "N":
      return PAD_BIT.Y;
    case "S":
      return PAD_BIT.B;
    case "E":
      return PAD_BIT.A;
    case "W":
      return PAD_BIT.X;
    case "TRIGGERA":
      return PAD_BIT.A;
    case "TRIGGERB":
      return PAD_BIT.B;
    default:
      return 0;
  }
}
