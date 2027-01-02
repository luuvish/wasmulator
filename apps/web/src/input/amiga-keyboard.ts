// SPDX-License-Identifier: MIT
// Clean-room Commodore Amiga 500 / 1200 CIAA raw keyboard scan-code matrix mapping tables.
// Encodes hardware Amiga raw key codes (`$00..=$67`, including Help `$5F`, Del `$46`,
// Left/Right Amiga `$66/$67`, and full NumPad) directly into `InputFrame.keyboardMatrix[0..16]`
// via `row = scanCode >>> 3`, `col = scanCode & 7` (13 active rows x 8 cols, active-high bit = 1).

import type { KeyboardLayoutId } from "../abi/types.js";

export const AMIGA_KEYBOARD_ROWS = 13;
export const AMIGA_KEYBOARD_COLS = 8;

export type AmigaKeyboardLayoutId = "intl" | "jis";

export interface AmigaMatrixCoord {
  readonly scanCode: number;
  readonly row: number;
  readonly col: number;
}

/**
 * Converts a canonical Amiga raw key scan code (`0x00..=0x67`) into its
 * `InputFrame.keyboardMatrix` coordinate (`row = scanCode >>> 3`, `col = scanCode & 7`).
 */
export function amigaScanCodeToMatrix(scanCode: number): AmigaMatrixCoord {
  const code = scanCode & 0x7f;
  return {
    scanCode: code,
    row: code >>> 3,
    col: code & 7,
  };
}

/**
 * Reconstructs the canonical Amiga raw key scan code from a matrix `(row, col)` coordinate.
 */
export function amigaMatrixToScanCode(row: number, col: number): number {
  return ((row & 0x0f) << 3) | (col & 0x07);
}

/**
 * Normalizes any `KeyboardLayoutId` into a supported Amiga layout (`"intl"` or `"jis"`).
 */
export function normalizeAmigaKeyboardLayout(layout: KeyboardLayoutId): AmigaKeyboardLayoutId {
  return layout === "jis" ? "jis" : "intl";
}

function sc(scanCode: number): AmigaMatrixCoord {
  return amigaScanCodeToMatrix(scanCode);
}

/**
 * Standard Commodore Amiga CIAA raw key scan-code constants (`$00..=$67`).
 */
export const AMIGA_SCAN_CODE = {
  BACKQUOTE: 0x00,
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
  EQUAL: 0x0c,
  BACKSLASH: 0x0d,
  KP_0: 0x0f,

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
  KP_1: 0x1d,
  KP_2: 0x1e,
  KP_3: 0x1f,

  A: 0x20,
  S: 0x21,
  D: 0x22,
  F: 0x23,
  G: 0x24,
  H: 0x25,
  J: 0x26,
  K: 0x27,
  L: 0x28,
  SEMICOLON: 0x29,
  APOSTROPHE: 0x2a,
  ISO_EXTRA_2B: 0x2b,
  KP_4: 0x2d,
  KP_5: 0x2e,
  KP_6: 0x2f,

  ISO_EXTRA_30: 0x30,
  Z: 0x31,
  X: 0x32,
  C: 0x33,
  V: 0x34,
  B: 0x35,
  N: 0x36,
  M: 0x37,
  COMMA: 0x38,
  PERIOD: 0x39,
  SLASH: 0x3a,
  KP_DOT: 0x3c,
  KP_7: 0x3d,
  KP_8: 0x3e,
  KP_9: 0x3f,

  SPACE: 0x40,
  BACKSPACE: 0x41,
  TAB: 0x42,
  KP_ENTER: 0x43,
  RETURN: 0x44,
  ESC: 0x45,
  DEL: 0x46,
  KP_MINUS: 0x4a,
  UP: 0x4c,
  DOWN: 0x4d,
  RIGHT: 0x4e,
  LEFT: 0x4f,

  F1: 0x50,
  F2: 0x51,
  F3: 0x52,
  F4: 0x53,
  F5: 0x54,
  F6: 0x55,
  F7: 0x56,
  F8: 0x57,
  F9: 0x58,
  F10: 0x59,
  KP_LPAREN: 0x5a,
  KP_RPAREN: 0x5b,
  KP_DIV: 0x5c,
  KP_MUL: 0x5d,
  KP_PLUS: 0x5e,
  HELP: 0x5f,

  LSHIFT: 0x60,
  RSHIFT: 0x61,
  CAPS_LOCK: 0x62,
  CTRL: 0x63,
  LALT: 0x64,
  RALT: 0x65,
  LAMIGA: 0x66,
  RAMIGA: 0x67,
} as const;

const COMMON_AMIGA_KEYS: Readonly<Record<string, AmigaMatrixCoord>> = {
  Backquote: sc(AMIGA_SCAN_CODE.BACKQUOTE),
  Digit1: sc(AMIGA_SCAN_CODE.DIGIT_1),
  Digit2: sc(AMIGA_SCAN_CODE.DIGIT_2),
  Digit3: sc(AMIGA_SCAN_CODE.DIGIT_3),
  Digit4: sc(AMIGA_SCAN_CODE.DIGIT_4),
  Digit5: sc(AMIGA_SCAN_CODE.DIGIT_5),
  Digit6: sc(AMIGA_SCAN_CODE.DIGIT_6),
  Digit7: sc(AMIGA_SCAN_CODE.DIGIT_7),
  Digit8: sc(AMIGA_SCAN_CODE.DIGIT_8),
  Digit9: sc(AMIGA_SCAN_CODE.DIGIT_9),
  Digit0: sc(AMIGA_SCAN_CODE.DIGIT_0),
  Minus: sc(AMIGA_SCAN_CODE.MINUS),
  Equal: sc(AMIGA_SCAN_CODE.EQUAL),
  Backslash: sc(AMIGA_SCAN_CODE.BACKSLASH),
  IntlYen: sc(AMIGA_SCAN_CODE.BACKSLASH),

  KeyQ: sc(AMIGA_SCAN_CODE.Q),
  KeyW: sc(AMIGA_SCAN_CODE.W),
  KeyE: sc(AMIGA_SCAN_CODE.E),
  KeyR: sc(AMIGA_SCAN_CODE.R),
  KeyT: sc(AMIGA_SCAN_CODE.T),
  KeyY: sc(AMIGA_SCAN_CODE.Y),
  KeyU: sc(AMIGA_SCAN_CODE.U),
  KeyI: sc(AMIGA_SCAN_CODE.I),
  KeyO: sc(AMIGA_SCAN_CODE.O),
  KeyP: sc(AMIGA_SCAN_CODE.P),
  BracketLeft: sc(AMIGA_SCAN_CODE.LBRACKET),
  BracketRight: sc(AMIGA_SCAN_CODE.RBRACKET),

  KeyA: sc(AMIGA_SCAN_CODE.A),
  KeyS: sc(AMIGA_SCAN_CODE.S),
  KeyD: sc(AMIGA_SCAN_CODE.D),
  KeyF: sc(AMIGA_SCAN_CODE.F),
  KeyG: sc(AMIGA_SCAN_CODE.G),
  KeyH: sc(AMIGA_SCAN_CODE.H),
  KeyJ: sc(AMIGA_SCAN_CODE.J),
  KeyK: sc(AMIGA_SCAN_CODE.K),
  KeyL: sc(AMIGA_SCAN_CODE.L),
  Semicolon: sc(AMIGA_SCAN_CODE.SEMICOLON),
  Quote: sc(AMIGA_SCAN_CODE.APOSTROPHE),

  IntlBackslash: sc(AMIGA_SCAN_CODE.ISO_EXTRA_30),
  IntlRo: sc(AMIGA_SCAN_CODE.ISO_EXTRA_2B),
  KeyZ: sc(AMIGA_SCAN_CODE.Z),
  KeyX: sc(AMIGA_SCAN_CODE.X),
  KeyC: sc(AMIGA_SCAN_CODE.C),
  KeyV: sc(AMIGA_SCAN_CODE.V),
  KeyB: sc(AMIGA_SCAN_CODE.B),
  KeyN: sc(AMIGA_SCAN_CODE.N),
  KeyM: sc(AMIGA_SCAN_CODE.M),
  Comma: sc(AMIGA_SCAN_CODE.COMMA),
  Period: sc(AMIGA_SCAN_CODE.PERIOD),
  Slash: sc(AMIGA_SCAN_CODE.SLASH),

  Space: sc(AMIGA_SCAN_CODE.SPACE),
  Backspace: sc(AMIGA_SCAN_CODE.BACKSPACE),
  Tab: sc(AMIGA_SCAN_CODE.TAB),
  Enter: sc(AMIGA_SCAN_CODE.RETURN),
  Escape: sc(AMIGA_SCAN_CODE.ESC),
  Delete: sc(AMIGA_SCAN_CODE.DEL),

  ArrowUp: sc(AMIGA_SCAN_CODE.UP),
  ArrowDown: sc(AMIGA_SCAN_CODE.DOWN),
  ArrowRight: sc(AMIGA_SCAN_CODE.RIGHT),
  ArrowLeft: sc(AMIGA_SCAN_CODE.LEFT),

  F1: sc(AMIGA_SCAN_CODE.F1),
  F2: sc(AMIGA_SCAN_CODE.F2),
  F3: sc(AMIGA_SCAN_CODE.F3),
  F4: sc(AMIGA_SCAN_CODE.F4),
  F5: sc(AMIGA_SCAN_CODE.F5),
  F6: sc(AMIGA_SCAN_CODE.F6),
  F7: sc(AMIGA_SCAN_CODE.F7),
  F8: sc(AMIGA_SCAN_CODE.F8),
  F9: sc(AMIGA_SCAN_CODE.F9),
  F10: sc(AMIGA_SCAN_CODE.F10),

  // Help ($5F)
  Help: sc(AMIGA_SCAN_CODE.HELP),
  PageDown: sc(AMIGA_SCAN_CODE.HELP),
  Insert: sc(AMIGA_SCAN_CODE.HELP),
  F11: sc(AMIGA_SCAN_CODE.HELP),

  // Full Amiga NumPad (including KP '(' / ')')
  Numpad0: sc(AMIGA_SCAN_CODE.KP_0),
  Numpad1: sc(AMIGA_SCAN_CODE.KP_1),
  Numpad2: sc(AMIGA_SCAN_CODE.KP_2),
  Numpad3: sc(AMIGA_SCAN_CODE.KP_3),
  Numpad4: sc(AMIGA_SCAN_CODE.KP_4),
  Numpad5: sc(AMIGA_SCAN_CODE.KP_5),
  Numpad6: sc(AMIGA_SCAN_CODE.KP_6),
  Numpad7: sc(AMIGA_SCAN_CODE.KP_7),
  Numpad8: sc(AMIGA_SCAN_CODE.KP_8),
  Numpad9: sc(AMIGA_SCAN_CODE.KP_9),
  NumpadDecimal: sc(AMIGA_SCAN_CODE.KP_DOT),
  NumpadEnter: sc(AMIGA_SCAN_CODE.KP_ENTER),
  NumpadSubtract: sc(AMIGA_SCAN_CODE.KP_MINUS),
  NumpadAdd: sc(AMIGA_SCAN_CODE.KP_PLUS),
  NumpadDivide: sc(AMIGA_SCAN_CODE.KP_DIV),
  NumpadMultiply: sc(AMIGA_SCAN_CODE.KP_MUL),
  NumLock: sc(AMIGA_SCAN_CODE.KP_LPAREN),
  ScrollLock: sc(AMIGA_SCAN_CODE.KP_RPAREN),
  NumpadParenLeft: sc(AMIGA_SCAN_CODE.KP_LPAREN),
  NumpadParenRight: sc(AMIGA_SCAN_CODE.KP_RPAREN),

  // Modifiers (L/R Shift, Caps Lock, Ctrl, L/R Alt, Left/Right Amiga)
  ShiftLeft: sc(AMIGA_SCAN_CODE.LSHIFT),
  ShiftRight: sc(AMIGA_SCAN_CODE.RSHIFT),
  CapsLock: sc(AMIGA_SCAN_CODE.CAPS_LOCK),
  ControlLeft: sc(AMIGA_SCAN_CODE.CTRL),
  ControlRight: sc(AMIGA_SCAN_CODE.CTRL),
  AltLeft: sc(AMIGA_SCAN_CODE.LALT),
  AltRight: sc(AMIGA_SCAN_CODE.RALT),
  MetaLeft: sc(AMIGA_SCAN_CODE.LAMIGA),
  Home: sc(AMIGA_SCAN_CODE.LAMIGA),
  MetaRight: sc(AMIGA_SCAN_CODE.RAMIGA),
  End: sc(AMIGA_SCAN_CODE.RAMIGA),
  ContextMenu: sc(AMIGA_SCAN_CODE.RAMIGA),
};

export const AMIGA_LAYOUT_TABLES: Readonly<
  Record<AmigaKeyboardLayoutId, Readonly<Record<string, AmigaMatrixCoord>>>
> = {
  intl: { ...COMMON_AMIGA_KEYS },
  jis: { ...COMMON_AMIGA_KEYS },
};

/**
 * Essential Amiga gameplay/boot keys forwarded to the CIAA scan-code matrix even when full
 * Keyboard Capture is OFF (`Space`, `Enter`, `Escape`, Arrows, Numpad, `Delete`,
 * `Help`/`PageDown`/`Insert`, Left/Right Amiga, and `F1`–`F5`).
 */
export const AMIGA_GAMEPLAY_PASSTHROUGH_CODES: ReadonlySet<string> = new Set([
  "Space",
  "Enter",
  "NumpadEnter",
  "Escape",
  "ArrowUp",
  "ArrowDown",
  "ArrowLeft",
  "ArrowRight",
  "F1",
  "F2",
  "F3",
  "F4",
  "F5",
  "Numpad0",
  "Numpad1",
  "Numpad2",
  "Numpad3",
  "Numpad4",
  "Numpad5",
  "Numpad6",
  "Numpad7",
  "Numpad8",
  "Numpad9",
  "NumpadDecimal",
  "NumpadAdd",
  "NumpadSubtract",
  "NumpadMultiply",
  "NumpadDivide",
  "NumpadParenLeft",
  "NumpadParenRight",
  "Help",
  "PageDown",
  "Insert",
  "Delete",
  "MetaLeft",
  "MetaRight",
  "Home",
  "End",
]);

export function mapKeyboardCodeToAmigaMatrix(
  code: string,
  layout: KeyboardLayoutId = "intl",
): AmigaMatrixCoord | null {
  const norm = normalizeAmigaKeyboardLayout(layout);
  return AMIGA_LAYOUT_TABLES[norm][code] ?? null;
}

export function isAmigaMatrixKeyCode(
  code: string,
  layout: KeyboardLayoutId = "intl",
): boolean {
  const norm = normalizeAmigaKeyboardLayout(layout);
  return code in AMIGA_LAYOUT_TABLES[norm];
}

/**
 * Packs currently pressed browser `KeyboardEvent.code` values into the 16-byte Amiga
 * CIAA scan-code matrix (`bit = 1` active-high pressed, rows `0..12`, matching `InputFrame` bytes `72..88`).
 */
export function writePressedCodesToAmigaMatrix(
  pressedCodes: Iterable<string>,
  layout: KeyboardLayoutId,
  outMatrix: Uint8Array,
): void {
  const norm = normalizeAmigaKeyboardLayout(layout);
  const table = AMIGA_LAYOUT_TABLES[norm];
  for (const code of pressedCodes) {
    const coord = table[code];
    if (!coord) continue;
    if (coord.row < outMatrix.length) {
      outMatrix[coord.row] = (outMatrix[coord.row] ?? 0) | (1 << coord.col);
    }
  }
}

export function getAmigaLayoutDisplayName(layout: KeyboardLayoutId): string {
  return normalizeAmigaKeyboardLayout(layout) === "jis"
    ? "Amiga Keyboard (JIS / Intl)"
    : "Amiga 500 / 1200 (US / Intl)";
}

export function getAmigaLayoutHint(_layout: KeyboardLayoutId): string {
  return "Full Amiga CIAA scan-code matrix ($00–$67): Help = Help/Insert/PgDn · Del = Delete · Left/Right Amiga = MetaLeft/MetaRight (or Home/End) · Full NumPad · Shift+Esc or Ctrl+Shift+K releases capture.";
}
