// SPDX-License-Identifier: MIT
// Clean-room Sharp X68000 / X68030 keyboard scan-code matrix mapping tables for International
// (ANSI QWERTY) and Japanese (JIS) layouts.
// Encodes hardware MFP USART make scan codes $01..=$73 directly into InputFrame.keyboardMatrix[0..16]
// (15 active rows x 8 cols, active-high bit = 1): row = scanCode >>> 3, col = scanCode & 7.

import type { KeyboardLayoutId } from "../abi/types.js";

export const X68K_KEYBOARD_ROWS = 15;
export const X68K_KEYBOARD_COLS = 8;

export type X68kKeyboardLayoutId = "intl" | "jis";

export interface X68kMatrixCoord {
  readonly scanCode: number;
  readonly row: number;
  readonly col: number;
}

/**
 * Converts a canonical X68000 keyboard make scan code (`0x01..=0x73`) into its
 * `InputFrame.keyboardMatrix` coordinate (`row = scanCode >>> 3`, `col = scanCode & 7`).
 */
export function x68kScanCodeToMatrix(scanCode: number): X68kMatrixCoord {
  const code = scanCode & 0x7f;
  return {
    scanCode: code,
    row: code >>> 3,
    col: code & 7,
  };
}

/**
 * Reconstructs the canonical X68000 keyboard make scan code from a matrix `(row, col)` coordinate.
 */
export function x68kMatrixToScanCode(row: number, col: number): number {
  return ((row & 0x0f) << 3) | (col & 0x07);
}

/**
 * Normalizes any `KeyboardLayoutId` into a supported X68000 layout (`"intl"` or `"jis"`).
 */
export function normalizeX68kKeyboardLayout(layout: KeyboardLayoutId): X68kKeyboardLayoutId {
  return layout === "jis" ? "jis" : "intl";
}

function key(scanCode: number): X68kMatrixCoord {
  return x68kScanCodeToMatrix(scanCode);
}

/**
 * Common Sharp X68000 hardware keys (`$01..=$73`) shared across International (QWERTY) & JIS layouts:
 * - `$01`: ESC, `$02..$0B`: 1..0, `$0C`: -, `$0D`: ^, `$0F`: BS, `$10`: TAB
 * - `$11..$1A`: Q..P, `$1D`: RETURN, `$1E..$26`: A..L, `$27`: ;, `$28`: :
 * - `$2A..$30`: Z..M, `$31..$34`: , . / _, `$35`: SPACE
 * - `$36..$3E`: HOME, DEL, ROLL UP, ROLL DOWN, UNDO, LEFT, UP, RIGHT, DOWN
 * - `$3F..$51`: Tenkey (CLR, /, *, -, 7..9, +, 4..6, =, 1..3, ENTER, 0, ,, .)
 * - `$52..$62`: Symbol, Register, HELP, XF1..XF5, KANA, ROMAJI, CODE, CAPS, INS, HIRAGANA, ZENKAKU, BREAK, COPY
 * - `$63..$6C`: F1..F10
 * - `$70..$73`: SHIFT, CTRL, OPT.1, OPT.2
 */
const COMMON_X68K_KEYS: Readonly<Record<string, X68kMatrixCoord>> = {
  Escape: key(0x01),
  Digit1: key(0x02),
  Digit2: key(0x03),
  Digit3: key(0x04),
  Digit4: key(0x05),
  Digit5: key(0x06),
  Digit6: key(0x07),
  Digit7: key(0x08),
  Digit8: key(0x09),
  Digit9: key(0x0a),
  Digit0: key(0x0b),
  Minus: key(0x0c),
  Equal: key(0x0d), // '^'
  Backspace: key(0x0f),

  Tab: key(0x10),
  KeyQ: key(0x11),
  KeyW: key(0x12),
  KeyE: key(0x13),
  KeyR: key(0x14),
  KeyT: key(0x15),
  KeyY: key(0x16),
  KeyU: key(0x17),
  KeyI: key(0x18),
  KeyO: key(0x19),
  KeyP: key(0x1a),
  Enter: key(0x1d),

  KeyA: key(0x1e),
  KeyS: key(0x1f),
  KeyD: key(0x20),
  KeyF: key(0x21),
  KeyG: key(0x22),
  KeyH: key(0x23),
  KeyJ: key(0x24),
  KeyK: key(0x25),
  KeyL: key(0x26),
  Semicolon: key(0x27), // ';'
  Quote: key(0x28), // ':'

  KeyZ: key(0x2a),
  KeyX: key(0x2b),
  KeyC: key(0x2c),
  KeyV: key(0x2d),
  KeyB: key(0x2e),
  KeyN: key(0x2f),
  KeyM: key(0x30),
  Comma: key(0x31),
  Period: key(0x32),
  Slash: key(0x33),
  IntlRo: key(0x34), // '_'
  IntlBackslash: key(0x34),
  Space: key(0x35),

  // Editing & cursor cluster
  Home: key(0x36),
  Delete: key(0x37),
  PageUp: key(0x38), // ROLL UP
  PageDown: key(0x39), // ROLL DOWN
  End: key(0x3a), // UNDO
  ArrowLeft: key(0x3b),
  ArrowUp: key(0x3c),
  ArrowRight: key(0x3d),
  ArrowDown: key(0x3e),

  // Tenkey / Numpad
  NumLock: key(0x3f), // CLR
  NumpadDivide: key(0x40),
  NumpadMultiply: key(0x41),
  NumpadSubtract: key(0x42),
  Numpad7: key(0x43),
  Numpad8: key(0x44),
  Numpad9: key(0x45),
  NumpadAdd: key(0x46),
  Numpad4: key(0x47),
  Numpad5: key(0x48),
  Numpad6: key(0x49),
  NumpadEqual: key(0x4a),
  Numpad1: key(0x4b),
  Numpad2: key(0x4c),
  Numpad3: key(0x4d),
  NumpadEnter: key(0x4e),
  Numpad0: key(0x4f),
  NumpadComma: key(0x50),
  NumpadDecimal: key(0x51),

  // Special X68000 keys
  F11: key(0x52), // 記号入力 (Symbol)
  F12: key(0x53), // 登録 (Register)
  Help: key(0x54),
  ContextMenu: key(0x54), // HELP fallback
  NonConvert: key(0x55), // XF1
  Convert: key(0x56), // XF2
  KanaMode: key(0x57), // XF3
  Lang1: key(0x57), // XF3 / Kana
  Lang2: key(0x58), // XF4
  ScrollLock: key(0x5a), // かな (KANA)
  CapsLock: key(0x5d),
  Insert: key(0x5e), // INS
  Pause: key(0x61), // BREAK
  PrintScreen: key(0x62), // COPY

  // Function keys F1..F10
  F1: key(0x63),
  F2: key(0x64),
  F3: key(0x65),
  F4: key(0x66),
  F5: key(0x67),
  F6: key(0x68),
  F7: key(0x69),
  F8: key(0x6a),
  F9: key(0x6b),
  F10: key(0x6c),

  // Modifiers (SHIFT, CTRL, OPT.1, OPT.2)
  ShiftLeft: key(0x70),
  ShiftRight: key(0x70),
  ControlLeft: key(0x71),
  ControlRight: key(0x71),
  AltLeft: key(0x72), // OPT.1
  AltRight: key(0x73), // OPT.2
};

/**
 * International (ANSI QWERTY) X68000 punctuation overrides:
 * Keeps `[`, `\`, `]` on physical ANSI brackets/backslash and places `@` on Backquote.
 */
const INTL_X68K_OVERRIDES: Readonly<Record<string, X68kMatrixCoord>> = {
  Backquote: key(0x1b), // '@'
  BracketLeft: key(0x1c), // '['
  Backslash: key(0x0e), // '\' / '¥'
  IntlYen: key(0x0e), // '¥'
  BracketRight: key(0x29), // ']'
};

/**
 * Japanese JIS 106/109 X68000 overrides:
 * Aligns physical JIS `@`, `[`, `]`, `¥`, and `全角/半角` (`Backquote` -> `$60` ZENKAKU).
 */
const JIS_X68K_OVERRIDES: Readonly<Record<string, X68kMatrixCoord>> = {
  IntlYen: key(0x0e), // '¥'
  BracketLeft: key(0x1b), // '@'
  BracketRight: key(0x1c), // '['
  Backslash: key(0x29), // ']'
  Backquote: key(0x60), // 全角 (ZENKAKU)
};

export const X68K_LAYOUT_TABLES: Readonly<
  Record<X68kKeyboardLayoutId, Readonly<Record<string, X68kMatrixCoord>>>
> = {
  intl: { ...COMMON_X68K_KEYS, ...INTL_X68K_OVERRIDES },
  jis: { ...COMMON_X68K_KEYS, ...JIS_X68K_OVERRIDES },
};

export function mapKeyboardCodeToX68kMatrix(
  code: string,
  layout: KeyboardLayoutId = "intl",
): X68kMatrixCoord | null {
  const norm = normalizeX68kKeyboardLayout(layout);
  return X68K_LAYOUT_TABLES[norm][code] ?? null;
}

export function isX68kMatrixKeyCode(
  code: string,
  layout: KeyboardLayoutId = "intl",
): boolean {
  const norm = normalizeX68kKeyboardLayout(layout);
  return code in X68K_LAYOUT_TABLES[norm];
}

/**
 * Packs a set of currently pressed browser `KeyboardEvent.code` values into an X68000
 * keyboard matrix buffer (`bit = 1` active-high pressed, rows `0..14`, matching `InputFrame` bytes `72..88`).
 */
export function writePressedCodesToX68kMatrix(
  pressedCodes: Iterable<string>,
  layout: KeyboardLayoutId,
  outMatrix: Uint8Array,
): void {
  const norm = normalizeX68kKeyboardLayout(layout);
  const table = X68K_LAYOUT_TABLES[norm];
  for (const code of pressedCodes) {
    const coord = table[code];
    if (!coord) continue;
    if (coord.row < outMatrix.length) {
      outMatrix[coord.row] = (outMatrix[coord.row] ?? 0) | (1 << coord.col);
    }
  }
}

export function getX68kLayoutDisplayName(layout: KeyboardLayoutId): string {
  return normalizeX68kKeyboardLayout(layout) === "jis"
    ? "Japanese (JIS)"
    : "International (QWERTY)";
}

export function getX68kLayoutHint(layout: KeyboardLayoutId): string {
  if (normalizeX68kKeyboardLayout(layout) === "jis") {
    return "AltLeft = OPT.1 · AltRight = OPT.2 · Pause = BREAK · PrintScreen = COPY · End = UNDO · PageUp/Down = ROLL UP/DOWN · NonConvert/Convert/Kana = XF1–XF3 · Backquote = 全角";
  }
  return "AltLeft = OPT.1 · AltRight = OPT.2 · Pause = BREAK · PrintScreen = COPY · End = UNDO · PageUp/Down = ROLL UP/DOWN · Home = HOME · Backquote = @";
}
