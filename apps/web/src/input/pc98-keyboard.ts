// SPDX-License-Identifier: MIT
// Clean-room NEC PC-9801 / PC-9821 16-row x 8-column keyboard matrix mapping tables for
// International (QWERTY) and Japanese (JIS) keyboard layouts.
// Matrix directly encodes PC-98 hardware scan codes 0x00..=0x7F into InputFrame.keyboardMatrix[0..16]
// via `row = scanCode >> 3`, `col = scanCode & 7` (active-high: bit = 1 pressed), matching
// INT 18h AH=04h key-sense groups 0..15 and i8251 keyboard controller scan codes.

import type { KeyboardLayoutId } from "../abi/types.js";

export const PC98_KEYBOARD_ROWS = 16;
export const PC98_KEYBOARD_COLS = 8;

export type Pc98KeyboardLayoutId = "intl" | "jis";

export interface Pc98MatrixCoord {
  readonly scanCode: number;
  readonly row: number;
  readonly col: number;
}

function sc(scanCode: number): Pc98MatrixCoord {
  const code = scanCode & 0x7f;
  return { scanCode: code, row: code >> 3, col: code & 7 };
}

/**
 * Normalizes any `KeyboardLayoutId` into a supported PC-98 layout (`"intl"` or `"jis"`).
 */
export function normalizePc98KeyboardLayout(layout: KeyboardLayoutId): Pc98KeyboardLayoutId {
  return layout === "jis" ? "jis" : "intl";
}

/**
 * Standard NEC PC-9801 / PC-9821 hardware scan code constants (`0x00..=0x7F`).
 */
export const PC98_SCAN_CODE = {
  ESC: 0x00,
  DIGIT_1: 0x01,
  DIGIT_2: 0x02,
  DIGIT_3: 0x03,
  DIGIT_4: 0x04,
  DIGIT_5: 0x05,
  DIGIT_6: 0x06,
  DIGIT_7: 0x07,
  DIGIT_8: 0x08,
  DIGIT_9: 0x09,
  DIGIT_0: 0x0a,
  MINUS: 0x0b,
  CARET: 0x0c,
  YEN: 0x0d,
  BS: 0x0e,
  TAB: 0x0f,
  Q: 0x10,
  W: 0x11,
  E: 0x12,
  R: 0x13,
  T: 0x14,
  Y: 0x15,
  U: 0x16,
  I: 0x17,
  O: 0x18,
  P: 0x19,
  AT: 0x1a,
  LBRACKET: 0x1b,
  RETURN: 0x1c,
  A: 0x1d,
  S: 0x1e,
  D: 0x1f,
  F: 0x20,
  G: 0x21,
  H: 0x22,
  J: 0x23,
  K: 0x24,
  L: 0x25,
  SEMICOLON: 0x26,
  COLON: 0x27,
  RBRACKET: 0x28,
  Z: 0x29,
  X: 0x2a,
  C: 0x2b,
  V: 0x2c,
  B: 0x2d,
  N: 0x2e,
  M: 0x2f,
  COMMA: 0x30,
  PERIOD: 0x31,
  SLASH: 0x32,
  UNDERSCORE: 0x33,
  SPACE: 0x34,
  XFER: 0x35,
  ROLL_UP: 0x36,
  ROLL_DOWN: 0x37,
  INS: 0x38,
  DEL: 0x39,
  UP: 0x3a,
  LEFT: 0x3b,
  RIGHT: 0x3c,
  DOWN: 0x3d,
  HOME_CLR: 0x3e,
  HELP: 0x3f,
  KP_MINUS: 0x40,
  KP_DIV: 0x41,
  KP_7: 0x42,
  KP_8: 0x43,
  KP_9: 0x44,
  KP_MUL: 0x45,
  KP_4: 0x46,
  KP_5: 0x47,
  KP_6: 0x48,
  KP_ADD: 0x49,
  KP_1: 0x4a,
  KP_2: 0x4b,
  KP_3: 0x4c,
  KP_EQUAL: 0x4d,
  KP_0: 0x4e,
  KP_COMMA: 0x4f,
  KP_DOT: 0x50,
  NFER: 0x51,
  VF1: 0x52,
  VF2: 0x53,
  VF3: 0x54,
  VF4: 0x55,
  VF5: 0x56,
  STOP: 0x60,
  COPY: 0x61,
  F1: 0x62,
  F2: 0x63,
  F3: 0x64,
  F4: 0x65,
  F5: 0x66,
  F6: 0x67,
  F7: 0x68,
  F8: 0x69,
  F9: 0x6a,
  F10: 0x6b,
  SHIFT: 0x70,
  CAPS: 0x71,
  KANA: 0x72,
  GRPH: 0x73,
  CTRL: 0x74,
} as const;

/**
 * Common NEC PC-9801 / PC-9821 hardware scan code mappings shared across Intl and JIS layouts.
 */
const COMMON_PC98_KEYS: Readonly<Record<string, Pc98MatrixCoord>> = {
  Escape: sc(PC98_SCAN_CODE.ESC),
  Digit1: sc(PC98_SCAN_CODE.DIGIT_1),
  Digit2: sc(PC98_SCAN_CODE.DIGIT_2),
  Digit3: sc(PC98_SCAN_CODE.DIGIT_3),
  Digit4: sc(PC98_SCAN_CODE.DIGIT_4),
  Digit5: sc(PC98_SCAN_CODE.DIGIT_5),
  Digit6: sc(PC98_SCAN_CODE.DIGIT_6),
  Digit7: sc(PC98_SCAN_CODE.DIGIT_7),
  Digit8: sc(PC98_SCAN_CODE.DIGIT_8),
  Digit9: sc(PC98_SCAN_CODE.DIGIT_9),
  Digit0: sc(PC98_SCAN_CODE.DIGIT_0),
  Minus: sc(PC98_SCAN_CODE.MINUS),
  Equal: sc(PC98_SCAN_CODE.CARET),
  IntlYen: sc(PC98_SCAN_CODE.YEN),
  Backspace: sc(PC98_SCAN_CODE.BS),
  Tab: sc(PC98_SCAN_CODE.TAB),

  KeyQ: sc(PC98_SCAN_CODE.Q),
  KeyW: sc(PC98_SCAN_CODE.W),
  KeyE: sc(PC98_SCAN_CODE.E),
  KeyR: sc(PC98_SCAN_CODE.R),
  KeyT: sc(PC98_SCAN_CODE.T),
  KeyY: sc(PC98_SCAN_CODE.Y),
  KeyU: sc(PC98_SCAN_CODE.U),
  KeyI: sc(PC98_SCAN_CODE.I),
  KeyO: sc(PC98_SCAN_CODE.O),
  KeyP: sc(PC98_SCAN_CODE.P),
  Enter: sc(PC98_SCAN_CODE.RETURN),
  NumpadEnter: sc(PC98_SCAN_CODE.RETURN),

  KeyA: sc(PC98_SCAN_CODE.A),
  KeyS: sc(PC98_SCAN_CODE.S),
  KeyD: sc(PC98_SCAN_CODE.D),
  KeyF: sc(PC98_SCAN_CODE.F),
  KeyG: sc(PC98_SCAN_CODE.G),
  KeyH: sc(PC98_SCAN_CODE.H),
  KeyJ: sc(PC98_SCAN_CODE.J),
  KeyK: sc(PC98_SCAN_CODE.K),
  KeyL: sc(PC98_SCAN_CODE.L),
  Semicolon: sc(PC98_SCAN_CODE.SEMICOLON),
  Quote: sc(PC98_SCAN_CODE.COLON),

  KeyZ: sc(PC98_SCAN_CODE.Z),
  KeyX: sc(PC98_SCAN_CODE.X),
  KeyC: sc(PC98_SCAN_CODE.C),
  KeyV: sc(PC98_SCAN_CODE.V),
  KeyB: sc(PC98_SCAN_CODE.B),
  KeyN: sc(PC98_SCAN_CODE.N),
  KeyM: sc(PC98_SCAN_CODE.M),
  Comma: sc(PC98_SCAN_CODE.COMMA),
  Period: sc(PC98_SCAN_CODE.PERIOD),
  Slash: sc(PC98_SCAN_CODE.SLASH),
  IntlRo: sc(PC98_SCAN_CODE.UNDERSCORE),
  IntlBackslash: sc(PC98_SCAN_CODE.UNDERSCORE),

  Space: sc(PC98_SCAN_CODE.SPACE),
  Convert: sc(PC98_SCAN_CODE.XFER),
  PageUp: sc(PC98_SCAN_CODE.ROLL_UP),
  PageDown: sc(PC98_SCAN_CODE.ROLL_DOWN),
  Insert: sc(PC98_SCAN_CODE.INS),
  Delete: sc(PC98_SCAN_CODE.DEL),
  ArrowUp: sc(PC98_SCAN_CODE.UP),
  ArrowLeft: sc(PC98_SCAN_CODE.LEFT),
  ArrowRight: sc(PC98_SCAN_CODE.RIGHT),
  ArrowDown: sc(PC98_SCAN_CODE.DOWN),
  Home: sc(PC98_SCAN_CODE.HOME_CLR),
  Help: sc(PC98_SCAN_CODE.HELP),
  End: sc(PC98_SCAN_CODE.HELP),

  // Tenkey / Numpad (0x40..=0x50)
  NumpadSubtract: sc(PC98_SCAN_CODE.KP_MINUS),
  NumpadDivide: sc(PC98_SCAN_CODE.KP_DIV),
  Numpad7: sc(PC98_SCAN_CODE.KP_7),
  Numpad8: sc(PC98_SCAN_CODE.KP_8),
  Numpad9: sc(PC98_SCAN_CODE.KP_9),
  NumpadMultiply: sc(PC98_SCAN_CODE.KP_MUL),
  Numpad4: sc(PC98_SCAN_CODE.KP_4),
  Numpad5: sc(PC98_SCAN_CODE.KP_5),
  Numpad6: sc(PC98_SCAN_CODE.KP_6),
  NumpadAdd: sc(PC98_SCAN_CODE.KP_ADD),
  Numpad1: sc(PC98_SCAN_CODE.KP_1),
  Numpad2: sc(PC98_SCAN_CODE.KP_2),
  Numpad3: sc(PC98_SCAN_CODE.KP_3),
  NumpadEqual: sc(PC98_SCAN_CODE.KP_EQUAL),
  Numpad0: sc(PC98_SCAN_CODE.KP_0),
  NumpadComma: sc(PC98_SCAN_CODE.KP_COMMA),
  NumpadDecimal: sc(PC98_SCAN_CODE.KP_DOT),

  // NFER & VF1..VF5 (0x51..=0x56)
  NonConvert: sc(PC98_SCAN_CODE.NFER),
  F13: sc(PC98_SCAN_CODE.VF1),
  F14: sc(PC98_SCAN_CODE.VF2),
  F15: sc(PC98_SCAN_CODE.VF3),
  F16: sc(PC98_SCAN_CODE.VF4),
  F17: sc(PC98_SCAN_CODE.VF5),

  // STOP, COPY, F1..F10 (0x60..=0x6B)
  Pause: sc(PC98_SCAN_CODE.STOP),
  PrintScreen: sc(PC98_SCAN_CODE.COPY),
  F12: sc(PC98_SCAN_CODE.COPY),
  F1: sc(PC98_SCAN_CODE.F1),
  F2: sc(PC98_SCAN_CODE.F2),
  F3: sc(PC98_SCAN_CODE.F3),
  F4: sc(PC98_SCAN_CODE.F4),
  F5: sc(PC98_SCAN_CODE.F5),
  F6: sc(PC98_SCAN_CODE.F6),
  F7: sc(PC98_SCAN_CODE.F7),
  F8: sc(PC98_SCAN_CODE.F8),
  F9: sc(PC98_SCAN_CODE.F9),
  F10: sc(PC98_SCAN_CODE.F10),

  // Modifiers (0x70..=0x74)
  ShiftLeft: sc(PC98_SCAN_CODE.SHIFT),
  ShiftRight: sc(PC98_SCAN_CODE.SHIFT),
  CapsLock: sc(PC98_SCAN_CODE.CAPS),
  KanaMode: sc(PC98_SCAN_CODE.KANA),
  Lang1: sc(PC98_SCAN_CODE.KANA),
  ScrollLock: sc(PC98_SCAN_CODE.KANA),
  AltLeft: sc(PC98_SCAN_CODE.GRPH),
  ControlLeft: sc(PC98_SCAN_CODE.CTRL),
  ControlRight: sc(PC98_SCAN_CODE.CTRL),
};

/**
 * International (ANSI QWERTY) PC-98 layout overrides:
 * - Backquote = `@` (0x1A), BracketLeft = `[` (0x1B), BracketRight = `]` (0x28), Backslash = `¥`/`\` (0x0D)
 * - AltRight = XFER (0x35), ContextMenu = NFER (0x51)
 */
const INTL_PC98_OVERRIDES: Readonly<Record<string, Pc98MatrixCoord>> = {
  Backquote: sc(PC98_SCAN_CODE.AT),
  BracketLeft: sc(PC98_SCAN_CODE.LBRACKET),
  BracketRight: sc(PC98_SCAN_CODE.RBRACKET),
  Backslash: sc(PC98_SCAN_CODE.YEN),
  AltRight: sc(PC98_SCAN_CODE.XFER),
  ContextMenu: sc(PC98_SCAN_CODE.NFER),
};

/**
 * Japanese (JIS 106/109) PC-98 layout overrides:
 * - BracketLeft = `@` (0x1A), BracketRight = `[` (0x1B), Backslash = `]` (0x28), Backquote = `¥` (0x0D)
 * - AltRight = KANA (0x72), ContextMenu = HELP (0x3F)
 */
const JIS_PC98_OVERRIDES: Readonly<Record<string, Pc98MatrixCoord>> = {
  BracketLeft: sc(PC98_SCAN_CODE.AT),
  BracketRight: sc(PC98_SCAN_CODE.LBRACKET),
  Backslash: sc(PC98_SCAN_CODE.RBRACKET),
  Backquote: sc(PC98_SCAN_CODE.YEN),
  AltRight: sc(PC98_SCAN_CODE.KANA),
  ContextMenu: sc(PC98_SCAN_CODE.HELP),
};

export const PC98_LAYOUT_TABLES: Readonly<
  Record<Pc98KeyboardLayoutId, Readonly<Record<string, Pc98MatrixCoord>>>
> = {
  intl: { ...COMMON_PC98_KEYS, ...INTL_PC98_OVERRIDES },
  jis: { ...COMMON_PC98_KEYS, ...JIS_PC98_OVERRIDES },
};

export function mapKeyboardCodeToPc98Matrix(
  code: string,
  layout: KeyboardLayoutId = "intl",
): Pc98MatrixCoord | null {
  const norm = normalizePc98KeyboardLayout(layout);
  return PC98_LAYOUT_TABLES[norm][code] ?? null;
}

export function isPc98MatrixKeyCode(
  code: string,
  layout: KeyboardLayoutId = "intl",
): boolean {
  const norm = normalizePc98KeyboardLayout(layout);
  return code in PC98_LAYOUT_TABLES[norm];
}

/**
 * Packs a set of currently pressed browser `KeyboardEvent.code` values into the 16-byte
 * PC-98 keyboard matrix (`bit = 1` active-high pressed, covering scan codes `0x00..=0x7F`,
 * matching `InputFrame.keyboardMatrix[0..16]`).
 */
export function writePressedCodesToPc98Matrix(
  pressedCodes: Iterable<string>,
  layout: KeyboardLayoutId,
  outMatrix: Uint8Array,
): void {
  const norm = normalizePc98KeyboardLayout(layout);
  const table = PC98_LAYOUT_TABLES[norm];
  for (const code of pressedCodes) {
    const coord = table[code];
    if (!coord) continue;
    if (coord.row < outMatrix.length) {
      outMatrix[coord.row] = (outMatrix[coord.row] ?? 0) | (1 << coord.col);
    }
  }
}

export function getPc98LayoutDisplayName(layout: KeyboardLayoutId): string {
  return normalizePc98KeyboardLayout(layout) === "jis"
    ? "Japanese (JIS)"
    : "International (QWERTY)";
}

export function getPc98LayoutHint(layout: KeyboardLayoutId): string {
  if (normalizePc98KeyboardLayout(layout) === "jis") {
    return "AltLeft = GRPH · Convert = XFER · NonConvert = NFER · Kana/AltRight = KANA · PageUp/Down = ROLL UP/DOWN · Pause = STOP · PrintScreen/F12 = COPY · F13–F17 = VF1–VF5";
  }
  return "AltLeft = GRPH · AltRight/Convert = XFER · ContextMenu/NonConvert = NFER · ScrollLock = KANA · PageUp/Down = ROLL UP/DOWN · Home = HOME CLR · End/Help = HELP · Pause = STOP · PrintScreen/F12 = COPY";
}
