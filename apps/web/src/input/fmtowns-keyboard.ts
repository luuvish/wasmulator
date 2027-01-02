// SPDX-License-Identifier: MIT
// Clean-room Fujitsu FM Towns 16-row x 8-column keyboard matrix mapping tables for
// International (QWERTY) and Japanese (JIS) layouts.
// Matrix encodes FM Towns serial keyboard scan codes 0x01..=0x7F into InputFrame.keyboardMatrix[0..16]
// via `row = scanCode >> 3`, `col = scanCode & 7` (active-high: bit = 1 pressed).

import type { KeyboardLayoutId } from "../abi/types.js";

export const FMTOWNS_KEYBOARD_ROWS = 16;
export const FMTOWNS_KEYBOARD_COLS = 8;

export type FmTownsKeyboardLayoutId = "intl" | "jis";

export interface FmTownsMatrixCoord {
  readonly scanCode: number;
  readonly row: number;
  readonly col: number;
}

function sc(scanCode: number): FmTownsMatrixCoord {
  const code = scanCode & 0x7f;
  return { scanCode: code, row: code >> 3, col: code & 7 };
}

/**
 * Normalizes any `KeyboardLayoutId` into a supported FM Towns layout (`"intl"` or `"jis"`).
 */
export function normalizeFmTownsKeyboardLayout(layout: KeyboardLayoutId): FmTownsKeyboardLayoutId {
  return layout === "jis" ? "jis" : "intl";
}

/**
 * Standard Fujitsu FM Towns hardware keyboard make scan code constants (`0x01..=0x7F`).
 */
export const FMTOWNS_SCAN_CODE = {
  ESC: 0x01,
  DIGIT_1: 0x02,
  DIGIT_2: 0x03,
  DIGIT_3: 0x04,
  DIGIT_4: 0x05,
  DIGIT_5: 0x06,
  DIGIT_6: 0x07,
  DIGIT_7: 0x08,
  DIGIT_8: 0x09,
  DIGIT_9: 0x0a,
  DIGIT_0: 0x0b,
  MINUS: 0x0c,
  CARET: 0x0d,
  YEN: 0x0e,
  BS: 0x0f,
  TAB: 0x10,
  Q: 0x11,
  W: 0x12,
  E: 0x13,
  R: 0x14,
  T: 0x15,
  Y: 0x16,
  U: 0x17,
  I: 0x18,
  O: 0x19,
  P: 0x1a,
  AT: 0x1b,
  LBRACKET: 0x1c,
  RETURN: 0x1d,
  A: 0x1e,
  S: 0x1f,
  D: 0x20,
  F: 0x21,
  G: 0x22,
  H: 0x23,
  J: 0x24,
  K: 0x25,
  L: 0x26,
  SEMICOLON: 0x27,
  COLON: 0x28,
  RBRACKET: 0x29,
  Z: 0x2a,
  X: 0x2b,
  C: 0x2c,
  V: 0x2d,
  B: 0x2e,
  N: 0x2f,
  M: 0x30,
  COMMA: 0x31,
  PERIOD: 0x32,
  SLASH: 0x33,
  UNDERSCORE: 0x34,
  SPACE: 0x35,
  KP_MUL: 0x36,
  KP_DIV: 0x37,
  KP_ADD: 0x38,
  KP_SUB: 0x39,
  KP_7: 0x3a,
  KP_8: 0x3b,
  KP_9: 0x3c,
  KP_EQUAL: 0x3d,
  KP_4: 0x3e,
  KP_5: 0x3f,
  KP_6: 0x40,
  KP_1: 0x42,
  KP_2: 0x43,
  KP_3: 0x44,
  KP_ENTER: 0x45,
  KP_0: 0x46,
  KP_DOT: 0x47,
  INS: 0x4b,
  DEL: 0x4c,
  UP: 0x4d,
  HOME: 0x4e,
  LEFT: 0x4f,
  DOWN: 0x50,
  RIGHT: 0x51,
  CTRL: 0x52,
  SHIFT: 0x53,
  CAPS: 0x54,
  KANA: 0x55,
  ALT: 0x56,
  PF13: 0x57,
  PF14: 0x58,
  PF15: 0x59,
  PF16: 0x5a,
  KANJI: 0x5b,
  MUHENKAN: 0x5c,
  PF1: 0x5d,
  PF2: 0x5e,
  PF3: 0x5f,
  PF4: 0x60,
  PF5: 0x61,
  PF6: 0x62,
  PF7: 0x63,
  PF8: 0x64,
  PF9: 0x65,
  PF10: 0x66,
  PF11: 0x67,
  PF12: 0x68,
  COPY: 0x69,
  BREAK: 0x6a,
  ROLL_UP: 0x6b,
  ROLL_DOWN: 0x6c,
  HELP: 0x6d,
  EXECUTE: 0x6e,
  PF17: 0x70,
  PF18: 0x71,
  PF19: 0x72,
  PF20: 0x73,
} as const;

const COMMON_FMTOWNS_KEYS: Readonly<Record<string, FmTownsMatrixCoord>> = {
  Escape: sc(FMTOWNS_SCAN_CODE.ESC),
  Digit1: sc(FMTOWNS_SCAN_CODE.DIGIT_1),
  Digit2: sc(FMTOWNS_SCAN_CODE.DIGIT_2),
  Digit3: sc(FMTOWNS_SCAN_CODE.DIGIT_3),
  Digit4: sc(FMTOWNS_SCAN_CODE.DIGIT_4),
  Digit5: sc(FMTOWNS_SCAN_CODE.DIGIT_5),
  Digit6: sc(FMTOWNS_SCAN_CODE.DIGIT_6),
  Digit7: sc(FMTOWNS_SCAN_CODE.DIGIT_7),
  Digit8: sc(FMTOWNS_SCAN_CODE.DIGIT_8),
  Digit9: sc(FMTOWNS_SCAN_CODE.DIGIT_9),
  Digit0: sc(FMTOWNS_SCAN_CODE.DIGIT_0),
  Minus: sc(FMTOWNS_SCAN_CODE.MINUS),
  Equal: sc(FMTOWNS_SCAN_CODE.CARET),
  IntlYen: sc(FMTOWNS_SCAN_CODE.YEN),
  Backspace: sc(FMTOWNS_SCAN_CODE.BS),
  Tab: sc(FMTOWNS_SCAN_CODE.TAB),

  KeyQ: sc(FMTOWNS_SCAN_CODE.Q),
  KeyW: sc(FMTOWNS_SCAN_CODE.W),
  KeyE: sc(FMTOWNS_SCAN_CODE.E),
  KeyR: sc(FMTOWNS_SCAN_CODE.R),
  KeyT: sc(FMTOWNS_SCAN_CODE.T),
  KeyY: sc(FMTOWNS_SCAN_CODE.Y),
  KeyU: sc(FMTOWNS_SCAN_CODE.U),
  KeyI: sc(FMTOWNS_SCAN_CODE.I),
  KeyO: sc(FMTOWNS_SCAN_CODE.O),
  KeyP: sc(FMTOWNS_SCAN_CODE.P),
  Enter: sc(FMTOWNS_SCAN_CODE.RETURN),

  KeyA: sc(FMTOWNS_SCAN_CODE.A),
  KeyS: sc(FMTOWNS_SCAN_CODE.S),
  KeyD: sc(FMTOWNS_SCAN_CODE.D),
  KeyF: sc(FMTOWNS_SCAN_CODE.F),
  KeyG: sc(FMTOWNS_SCAN_CODE.G),
  KeyH: sc(FMTOWNS_SCAN_CODE.H),
  KeyJ: sc(FMTOWNS_SCAN_CODE.J),
  KeyK: sc(FMTOWNS_SCAN_CODE.K),
  KeyL: sc(FMTOWNS_SCAN_CODE.L),
  Semicolon: sc(FMTOWNS_SCAN_CODE.SEMICOLON),
  Quote: sc(FMTOWNS_SCAN_CODE.COLON),

  KeyZ: sc(FMTOWNS_SCAN_CODE.Z),
  KeyX: sc(FMTOWNS_SCAN_CODE.X),
  KeyC: sc(FMTOWNS_SCAN_CODE.C),
  KeyV: sc(FMTOWNS_SCAN_CODE.V),
  KeyB: sc(FMTOWNS_SCAN_CODE.B),
  KeyN: sc(FMTOWNS_SCAN_CODE.N),
  KeyM: sc(FMTOWNS_SCAN_CODE.M),
  Comma: sc(FMTOWNS_SCAN_CODE.COMMA),
  Period: sc(FMTOWNS_SCAN_CODE.PERIOD),
  Slash: sc(FMTOWNS_SCAN_CODE.SLASH),
  IntlRo: sc(FMTOWNS_SCAN_CODE.UNDERSCORE),
  IntlBackslash: sc(FMTOWNS_SCAN_CODE.UNDERSCORE),
  Space: sc(FMTOWNS_SCAN_CODE.SPACE),

  NumpadMultiply: sc(FMTOWNS_SCAN_CODE.KP_MUL),
  NumpadDivide: sc(FMTOWNS_SCAN_CODE.KP_DIV),
  NumpadAdd: sc(FMTOWNS_SCAN_CODE.KP_ADD),
  NumpadSubtract: sc(FMTOWNS_SCAN_CODE.KP_SUB),
  Numpad7: sc(FMTOWNS_SCAN_CODE.KP_7),
  Numpad8: sc(FMTOWNS_SCAN_CODE.KP_8),
  Numpad9: sc(FMTOWNS_SCAN_CODE.KP_9),
  NumpadEqual: sc(FMTOWNS_SCAN_CODE.KP_EQUAL),
  Numpad4: sc(FMTOWNS_SCAN_CODE.KP_4),
  Numpad5: sc(FMTOWNS_SCAN_CODE.KP_5),
  Numpad6: sc(FMTOWNS_SCAN_CODE.KP_6),
  Numpad1: sc(FMTOWNS_SCAN_CODE.KP_1),
  Numpad2: sc(FMTOWNS_SCAN_CODE.KP_2),
  Numpad3: sc(FMTOWNS_SCAN_CODE.KP_3),
  NumpadEnter: sc(FMTOWNS_SCAN_CODE.KP_ENTER),
  Numpad0: sc(FMTOWNS_SCAN_CODE.KP_0),
  NumpadDecimal: sc(FMTOWNS_SCAN_CODE.KP_DOT),

  Insert: sc(FMTOWNS_SCAN_CODE.INS),
  Delete: sc(FMTOWNS_SCAN_CODE.DEL),
  ArrowUp: sc(FMTOWNS_SCAN_CODE.UP),
  Home: sc(FMTOWNS_SCAN_CODE.HOME),
  ArrowLeft: sc(FMTOWNS_SCAN_CODE.LEFT),
  ArrowDown: sc(FMTOWNS_SCAN_CODE.DOWN),
  ArrowRight: sc(FMTOWNS_SCAN_CODE.RIGHT),

  ControlLeft: sc(FMTOWNS_SCAN_CODE.CTRL),
  ControlRight: sc(FMTOWNS_SCAN_CODE.CTRL),
  ShiftLeft: sc(FMTOWNS_SCAN_CODE.SHIFT),
  ShiftRight: sc(FMTOWNS_SCAN_CODE.SHIFT),
  CapsLock: sc(FMTOWNS_SCAN_CODE.CAPS),
  KanaMode: sc(FMTOWNS_SCAN_CODE.KANA),
  Lang1: sc(FMTOWNS_SCAN_CODE.KANA),
  ScrollLock: sc(FMTOWNS_SCAN_CODE.KANA),
  AltLeft: sc(FMTOWNS_SCAN_CODE.ALT),

  Convert: sc(FMTOWNS_SCAN_CODE.KANJI),
  NonConvert: sc(FMTOWNS_SCAN_CODE.MUHENKAN),
  F1: sc(FMTOWNS_SCAN_CODE.PF1),
  F2: sc(FMTOWNS_SCAN_CODE.PF2),
  F3: sc(FMTOWNS_SCAN_CODE.PF3),
  F4: sc(FMTOWNS_SCAN_CODE.PF4),
  F5: sc(FMTOWNS_SCAN_CODE.PF5),
  F6: sc(FMTOWNS_SCAN_CODE.PF6),
  F7: sc(FMTOWNS_SCAN_CODE.PF7),
  F8: sc(FMTOWNS_SCAN_CODE.PF8),
  F9: sc(FMTOWNS_SCAN_CODE.PF9),
  F10: sc(FMTOWNS_SCAN_CODE.PF10),
  F11: sc(FMTOWNS_SCAN_CODE.PF11),
  F12: sc(FMTOWNS_SCAN_CODE.PF12),
  F13: sc(FMTOWNS_SCAN_CODE.PF13),
  F14: sc(FMTOWNS_SCAN_CODE.PF14),
  F15: sc(FMTOWNS_SCAN_CODE.PF15),
  F16: sc(FMTOWNS_SCAN_CODE.PF16),
  F17: sc(FMTOWNS_SCAN_CODE.PF17),
  F18: sc(FMTOWNS_SCAN_CODE.PF18),
  F19: sc(FMTOWNS_SCAN_CODE.PF19),
  F20: sc(FMTOWNS_SCAN_CODE.PF20),

  PrintScreen: sc(FMTOWNS_SCAN_CODE.COPY),
  Pause: sc(FMTOWNS_SCAN_CODE.BREAK),
  PageUp: sc(FMTOWNS_SCAN_CODE.ROLL_UP),
  PageDown: sc(FMTOWNS_SCAN_CODE.ROLL_DOWN),
  Help: sc(FMTOWNS_SCAN_CODE.HELP),
  End: sc(FMTOWNS_SCAN_CODE.HELP),
};

const INTL_FMTOWNS_OVERRIDES: Readonly<Record<string, FmTownsMatrixCoord>> = {
  Backquote: sc(FMTOWNS_SCAN_CODE.AT),
  BracketLeft: sc(FMTOWNS_SCAN_CODE.LBRACKET),
  BracketRight: sc(FMTOWNS_SCAN_CODE.RBRACKET),
  Backslash: sc(FMTOWNS_SCAN_CODE.YEN),
  AltRight: sc(FMTOWNS_SCAN_CODE.EXECUTE),
  ContextMenu: sc(FMTOWNS_SCAN_CODE.KANJI),
};

const JIS_FMTOWNS_OVERRIDES: Readonly<Record<string, FmTownsMatrixCoord>> = {
  BracketLeft: sc(FMTOWNS_SCAN_CODE.AT),
  BracketRight: sc(FMTOWNS_SCAN_CODE.LBRACKET),
  Backslash: sc(FMTOWNS_SCAN_CODE.RBRACKET),
  Backquote: sc(FMTOWNS_SCAN_CODE.YEN),
  AltRight: sc(FMTOWNS_SCAN_CODE.KANA),
  ContextMenu: sc(FMTOWNS_SCAN_CODE.EXECUTE),
};

export const FMTOWNS_LAYOUT_TABLES: Readonly<
  Record<FmTownsKeyboardLayoutId, Readonly<Record<string, FmTownsMatrixCoord>>>
> = {
  intl: { ...COMMON_FMTOWNS_KEYS, ...INTL_FMTOWNS_OVERRIDES },
  jis: { ...COMMON_FMTOWNS_KEYS, ...JIS_FMTOWNS_OVERRIDES },
};

export function mapKeyboardCodeToFmTownsMatrix(
  code: string,
  layout: KeyboardLayoutId = "intl",
): FmTownsMatrixCoord | null {
  const norm = normalizeFmTownsKeyboardLayout(layout);
  return FMTOWNS_LAYOUT_TABLES[norm][code] ?? null;
}

export function isFmTownsMatrixKeyCode(
  code: string,
  layout: KeyboardLayoutId = "intl",
): boolean {
  const norm = normalizeFmTownsKeyboardLayout(layout);
  return code in FMTOWNS_LAYOUT_TABLES[norm];
}

/**
 * Packs a set of currently pressed browser `KeyboardEvent.code` values into the 16-byte
 * Fujitsu FM Towns keyboard matrix (`bit = 1` active-high pressed, covering scan codes
 * `0x01..=0x7F`, matching `InputFrame.keyboardMatrix[0..16]`).
 */
export function writePressedCodesToFmTownsMatrix(
  pressedCodes: Iterable<string>,
  layout: KeyboardLayoutId,
  outMatrix: Uint8Array,
): void {
  const norm = normalizeFmTownsKeyboardLayout(layout);
  const table = FMTOWNS_LAYOUT_TABLES[norm];
  for (const code of pressedCodes) {
    const coord = table[code];
    if (!coord) continue;
    if (coord.row < outMatrix.length) {
      outMatrix[coord.row] = (outMatrix[coord.row] ?? 0) | (1 << coord.col);
    }
  }
}

export function getFmTownsLayoutDisplayName(layout: KeyboardLayoutId): string {
  return normalizeFmTownsKeyboardLayout(layout) === "jis"
    ? "Japanese (FM Towns JIS)"
    : "International (QWERTY)";
}

export function getFmTownsLayoutHint(layout: KeyboardLayoutId): string {
  if (normalizeFmTownsKeyboardLayout(layout) === "jis") {
    return "F1–F12 = PF1–PF12 · Convert = KANJI · NonConvert = MUHENKAN · AltRight/Kana = KANA · ContextMenu = EXECUTE · PageUp/Down = ROLL UP/DOWN · Pause = BREAK · PrintScreen = COPY";
  }
  return "F1–F12 = PF1–PF12 · AltRight = EXECUTE · ContextMenu/Convert = KANJI · NonConvert = MUHENKAN · ScrollLock = KANA · PageUp/Down = ROLL UP/DOWN · End = HELP · Pause = BREAK · PrintScreen = COPY";
}
