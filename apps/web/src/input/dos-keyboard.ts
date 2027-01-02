// SPDX-License-Identifier: MIT
// Clean-room IBM PC XT/AT (MS-DOS) 16-row x 8-column keyboard matrix mapping tables for
// International (US ANSI QWERTY) and Japanese (JIS) layouts.
// Matrix encodes XT/AT Set 1 make scan codes 0x01..=0x7F into InputFrame.keyboardMatrix[0..16]
// via `row = scanCode >> 3`, `col = scanCode & 7` (active-high: bit = 1 pressed).
// Extended navigation/numpad/modifier keys map deterministically to reserved Set-1 slots 0x60..=0x6F
// so `sys-dos` can emit exact 0xE0-prefixed i8042/INT 16h scan codes with zero collisions.

import type { KeyboardLayoutId } from "../abi/types.js";

export const DOS_KEYBOARD_ROWS = 16;
export const DOS_KEYBOARD_COLS = 8;

export type DosKeyboardLayoutId = "intl" | "jis";

export interface DosMatrixCoord {
  readonly scanCode: number;
  readonly row: number;
  readonly col: number;
}

function sc(scanCode: number): DosMatrixCoord {
  const code = scanCode & 0x7f;
  return { scanCode: code, row: code >> 3, col: code & 7 };
}

/**
 * Normalizes any `KeyboardLayoutId` into a supported IBM PC / MS-DOS layout (`"intl"` or `"jis"`).
 */
export function normalizeDosKeyboardLayout(layout: KeyboardLayoutId): DosKeyboardLayoutId {
  return layout === "jis" ? "jis" : "intl";
}

/**
 * Standard IBM PC XT/AT Set 1 hardware make scan code constants (`0x01..=0x7F`).
 */
export const DOS_SCAN_CODE = {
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
  EQUAL: 0x0d,
  BACKSPACE: 0x0e,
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
  LBRACKET: 0x1a,
  RBRACKET: 0x1b,
  ENTER: 0x1c,
  LCTRL: 0x1d,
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
  APOSTROPHE: 0x28,
  GRAVE: 0x29,
  LSHIFT: 0x2a,
  BACKSLASH: 0x2b,
  Z: 0x2c,
  X: 0x2d,
  C: 0x2e,
  V: 0x2f,
  B: 0x30,
  N: 0x31,
  M: 0x32,
  COMMA: 0x33,
  PERIOD: 0x34,
  SLASH: 0x35,
  RSHIFT: 0x36,
  KP_MUL: 0x37,
  LALT: 0x38,
  SPACE: 0x39,
  CAPS_LOCK: 0x3a,
  F1: 0x3b,
  F2: 0x3c,
  F3: 0x3d,
  F4: 0x3e,
  F5: 0x3f,
  F6: 0x40,
  F7: 0x41,
  F8: 0x42,
  F9: 0x43,
  F10: 0x44,
  NUM_LOCK: 0x45,
  SCROLL_LOCK: 0x46,
  KP_7: 0x47,
  KP_8: 0x48,
  KP_9: 0x49,
  KP_MINUS: 0x4a,
  KP_4: 0x4b,
  KP_5: 0x4c,
  KP_6: 0x4d,
  KP_PLUS: 0x4e,
  KP_1: 0x4f,
  KP_2: 0x50,
  KP_3: 0x51,
  KP_0: 0x52,
  KP_DOT: 0x53,
  INTL_BACKSLASH: 0x56,
  F11: 0x57,
  F12: 0x58,
  // Extended 0xE0 keys encoded in unused 0x60..=0x6F matrix slots
  UP: 0x60,
  DOWN: 0x61,
  LEFT: 0x62,
  RIGHT: 0x63,
  INSERT: 0x64,
  DELETE: 0x65,
  HOME: 0x66,
  END: 0x67,
  PAGE_UP: 0x68,
  PAGE_DOWN: 0x69,
  KP_ENTER: 0x6a,
  KP_DIV: 0x6b,
  RCTRL: 0x6c,
  RALT: 0x6d,
  PRINT_SCREEN: 0x6e,
  PAUSE: 0x6f,
  // JIS 106/109 hardware Set 1 scan codes
  KANA: 0x70,
  INTL_RO: 0x73,
  CONVERT: 0x79,
  NON_CONVERT: 0x7b,
  INTL_YEN: 0x7d,
} as const;

const COMMON_DOS_KEYS: Readonly<Record<string, DosMatrixCoord>> = {
  Escape: sc(DOS_SCAN_CODE.ESC),
  Digit1: sc(DOS_SCAN_CODE.DIGIT_1),
  Digit2: sc(DOS_SCAN_CODE.DIGIT_2),
  Digit3: sc(DOS_SCAN_CODE.DIGIT_3),
  Digit4: sc(DOS_SCAN_CODE.DIGIT_4),
  Digit5: sc(DOS_SCAN_CODE.DIGIT_5),
  Digit6: sc(DOS_SCAN_CODE.DIGIT_6),
  Digit7: sc(DOS_SCAN_CODE.DIGIT_7),
  Digit8: sc(DOS_SCAN_CODE.DIGIT_8),
  Digit9: sc(DOS_SCAN_CODE.DIGIT_9),
  Digit0: sc(DOS_SCAN_CODE.DIGIT_0),
  Minus: sc(DOS_SCAN_CODE.MINUS),
  Equal: sc(DOS_SCAN_CODE.EQUAL),
  Backspace: sc(DOS_SCAN_CODE.BACKSPACE),
  Tab: sc(DOS_SCAN_CODE.TAB),

  KeyQ: sc(DOS_SCAN_CODE.Q),
  KeyW: sc(DOS_SCAN_CODE.W),
  KeyE: sc(DOS_SCAN_CODE.E),
  KeyR: sc(DOS_SCAN_CODE.R),
  KeyT: sc(DOS_SCAN_CODE.T),
  KeyY: sc(DOS_SCAN_CODE.Y),
  KeyU: sc(DOS_SCAN_CODE.U),
  KeyI: sc(DOS_SCAN_CODE.I),
  KeyO: sc(DOS_SCAN_CODE.O),
  KeyP: sc(DOS_SCAN_CODE.P),
  BracketLeft: sc(DOS_SCAN_CODE.LBRACKET),
  BracketRight: sc(DOS_SCAN_CODE.RBRACKET),
  Enter: sc(DOS_SCAN_CODE.ENTER),

  ControlLeft: sc(DOS_SCAN_CODE.LCTRL),
  KeyA: sc(DOS_SCAN_CODE.A),
  KeyS: sc(DOS_SCAN_CODE.S),
  KeyD: sc(DOS_SCAN_CODE.D),
  KeyF: sc(DOS_SCAN_CODE.F),
  KeyG: sc(DOS_SCAN_CODE.G),
  KeyH: sc(DOS_SCAN_CODE.H),
  KeyJ: sc(DOS_SCAN_CODE.J),
  KeyK: sc(DOS_SCAN_CODE.K),
  KeyL: sc(DOS_SCAN_CODE.L),
  Semicolon: sc(DOS_SCAN_CODE.SEMICOLON),
  Quote: sc(DOS_SCAN_CODE.APOSTROPHE),
  Backquote: sc(DOS_SCAN_CODE.GRAVE),

  ShiftLeft: sc(DOS_SCAN_CODE.LSHIFT),
  Backslash: sc(DOS_SCAN_CODE.BACKSLASH),
  KeyZ: sc(DOS_SCAN_CODE.Z),
  KeyX: sc(DOS_SCAN_CODE.X),
  KeyC: sc(DOS_SCAN_CODE.C),
  KeyV: sc(DOS_SCAN_CODE.V),
  KeyB: sc(DOS_SCAN_CODE.B),
  KeyN: sc(DOS_SCAN_CODE.N),
  KeyM: sc(DOS_SCAN_CODE.M),
  Comma: sc(DOS_SCAN_CODE.COMMA),
  Period: sc(DOS_SCAN_CODE.PERIOD),
  Slash: sc(DOS_SCAN_CODE.SLASH),
  ShiftRight: sc(DOS_SCAN_CODE.RSHIFT),

  NumpadMultiply: sc(DOS_SCAN_CODE.KP_MUL),
  AltLeft: sc(DOS_SCAN_CODE.LALT),
  Space: sc(DOS_SCAN_CODE.SPACE),
  CapsLock: sc(DOS_SCAN_CODE.CAPS_LOCK),

  F1: sc(DOS_SCAN_CODE.F1),
  F2: sc(DOS_SCAN_CODE.F2),
  F3: sc(DOS_SCAN_CODE.F3),
  F4: sc(DOS_SCAN_CODE.F4),
  F5: sc(DOS_SCAN_CODE.F5),
  F6: sc(DOS_SCAN_CODE.F6),
  F7: sc(DOS_SCAN_CODE.F7),
  F8: sc(DOS_SCAN_CODE.F8),
  F9: sc(DOS_SCAN_CODE.F9),
  F10: sc(DOS_SCAN_CODE.F10),
  NumLock: sc(DOS_SCAN_CODE.NUM_LOCK),
  ScrollLock: sc(DOS_SCAN_CODE.SCROLL_LOCK),

  Numpad7: sc(DOS_SCAN_CODE.KP_7),
  Numpad8: sc(DOS_SCAN_CODE.KP_8),
  Numpad9: sc(DOS_SCAN_CODE.KP_9),
  NumpadSubtract: sc(DOS_SCAN_CODE.KP_MINUS),
  Numpad4: sc(DOS_SCAN_CODE.KP_4),
  Numpad5: sc(DOS_SCAN_CODE.KP_5),
  Numpad6: sc(DOS_SCAN_CODE.KP_6),
  NumpadAdd: sc(DOS_SCAN_CODE.KP_PLUS),
  Numpad1: sc(DOS_SCAN_CODE.KP_1),
  Numpad2: sc(DOS_SCAN_CODE.KP_2),
  Numpad3: sc(DOS_SCAN_CODE.KP_3),
  Numpad0: sc(DOS_SCAN_CODE.KP_0),
  NumpadDecimal: sc(DOS_SCAN_CODE.KP_DOT),
  IntlBackslash: sc(DOS_SCAN_CODE.INTL_BACKSLASH),
  F11: sc(DOS_SCAN_CODE.F11),
  F12: sc(DOS_SCAN_CODE.F12),

  ArrowUp: sc(DOS_SCAN_CODE.UP),
  ArrowDown: sc(DOS_SCAN_CODE.DOWN),
  ArrowLeft: sc(DOS_SCAN_CODE.LEFT),
  ArrowRight: sc(DOS_SCAN_CODE.RIGHT),
  Insert: sc(DOS_SCAN_CODE.INSERT),
  Delete: sc(DOS_SCAN_CODE.DELETE),
  Home: sc(DOS_SCAN_CODE.HOME),
  End: sc(DOS_SCAN_CODE.END),
  PageUp: sc(DOS_SCAN_CODE.PAGE_UP),
  PageDown: sc(DOS_SCAN_CODE.PAGE_DOWN),
  NumpadEnter: sc(DOS_SCAN_CODE.KP_ENTER),
  NumpadDivide: sc(DOS_SCAN_CODE.KP_DIV),
  ControlRight: sc(DOS_SCAN_CODE.RCTRL),
  AltRight: sc(DOS_SCAN_CODE.RALT),
  PrintScreen: sc(DOS_SCAN_CODE.PRINT_SCREEN),
  Pause: sc(DOS_SCAN_CODE.PAUSE),

  KanaMode: sc(DOS_SCAN_CODE.KANA),
  IntlRo: sc(DOS_SCAN_CODE.INTL_RO),
  Convert: sc(DOS_SCAN_CODE.CONVERT),
  NonConvert: sc(DOS_SCAN_CODE.NON_CONVERT),
  IntlYen: sc(DOS_SCAN_CODE.INTL_YEN),
};

const JIS_DOS_OVERRIDES: Readonly<Record<string, DosMatrixCoord>> = {
  Backquote: sc(DOS_SCAN_CODE.GRAVE),
  IntlYen: sc(DOS_SCAN_CODE.INTL_YEN),
  IntlRo: sc(DOS_SCAN_CODE.INTL_RO),
  Lang1: sc(DOS_SCAN_CODE.KANA),
};

export const DOS_LAYOUT_TABLES: Readonly<
  Record<DosKeyboardLayoutId, Readonly<Record<string, DosMatrixCoord>>>
> = {
  intl: { ...COMMON_DOS_KEYS },
  jis: { ...COMMON_DOS_KEYS, ...JIS_DOS_OVERRIDES },
};

export function mapKeyboardCodeToDosMatrix(
  code: string,
  layout: KeyboardLayoutId = "intl",
): DosMatrixCoord | null {
  const norm = normalizeDosKeyboardLayout(layout);
  return DOS_LAYOUT_TABLES[norm][code] ?? null;
}

export function isDosMatrixKeyCode(
  code: string,
  layout: KeyboardLayoutId = "intl",
): boolean {
  const norm = normalizeDosKeyboardLayout(layout);
  return code in DOS_LAYOUT_TABLES[norm];
}

/**
 * Packs a set of currently pressed browser `KeyboardEvent.code` values into the 16-byte
 * IBM PC XT/AT keyboard matrix (`bit = 1` active-high pressed, covering Set 1 scan codes
 * `0x01..=0x7F`, matching `InputFrame.keyboardMatrix[0..16]`).
 */
export function writePressedCodesToDosMatrix(
  pressedCodes: Iterable<string>,
  layout: KeyboardLayoutId,
  outMatrix: Uint8Array,
): void {
  const norm = normalizeDosKeyboardLayout(layout);
  const table = DOS_LAYOUT_TABLES[norm];
  for (const code of pressedCodes) {
    const coord = table[code];
    if (!coord) continue;
    if (coord.row < outMatrix.length) {
      outMatrix[coord.row] = (outMatrix[coord.row] ?? 0) | (1 << coord.col);
    }
  }
}

export function getDosLayoutDisplayName(layout: KeyboardLayoutId): string {
  return normalizeDosKeyboardLayout(layout) === "jis"
    ? "Japanese (JIS 106/109)"
    : "US / International (PC AT 101/104)";
}

export function getDosLayoutHint(layout: KeyboardLayoutId): string {
  if (normalizeDosKeyboardLayout(layout) === "jis") {
    return "Full 128-key PC/AT JIS Set 1 matrix (F1–F12, Arrows, Tenkey, Ctrl/Alt/Shift, Kana/Henkan/Muhenkan/Yen/Ro). Shift+Esc or Ctrl+Shift+K releases capture.";
  }
  return "Full 128-key US/Intl PC/AT Set 1 matrix (F1–F12, Arrows, Ins/Del/Home/End/PgUp/PgDn, Tenkey, Ctrl/Alt/Shift). Shift+Esc or Ctrl+Shift+K releases capture.";
}
