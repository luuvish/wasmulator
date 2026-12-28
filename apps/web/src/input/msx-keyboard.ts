// SPDX-License-Identifier: MIT
// Clean-room MSX 11-row x 8-column keyboard matrix mapping tables for International (QWERTY),
// Japanese (JIS), and Korean 2-bulsik (두벌식) keyboard layouts.
// Matrix layout matches standard MSX PPI 8255 Port C (rows 0..10) / Port B (cols 0..7) hardware
// specification and packs directly into InputFrame bytes 32..48.

import type { KeyboardLayoutId } from "../abi/types.js";

export const MSX_KEYBOARD_ROWS = 11;
export const MSX_KEYBOARD_COLS = 8;

export interface MsxMatrixCoord {
  readonly row: number;
  readonly col: number;
}

/**
 * Common MSX hardware matrix keys shared identically across International, JIS, and Korean 2-bulsik.
 * Row 0: 0..7
 * Row 1: 8, 9, -, (layout-specific cols 3..6), ;
 * Row 2: (layout-specific cols 0..1), ',', '.', '/', (layout-specific col 5), A, B
 * Row 3: C..J
 * Row 4: K..R
 * Row 5: S..Z
 * Row 6: SHIFT, CTRL, GRAPH, CAPS, CODE/KANA/HANGUL, F1, F2, F3
 * Row 7: F4, F5, ESC, TAB, STOP, BS, SELECT, RETURN
 * Row 8: SPACE, HOME/CLS, INS, DEL, LEFT, UP, DOWN, RIGHT
 * Row 9: NUM *, +, /, 0..4
 * Row 10: NUM 5..9, -, ',', '.'
 */
const COMMON_MSX_KEYS: Readonly<Record<string, MsxMatrixCoord>> = {
  // Row 0: Digits 0..7
  Digit0: { row: 0, col: 0 },
  Digit1: { row: 0, col: 1 },
  Digit2: { row: 0, col: 2 },
  Digit3: { row: 0, col: 3 },
  Digit4: { row: 0, col: 4 },
  Digit5: { row: 0, col: 5 },
  Digit6: { row: 0, col: 6 },
  Digit7: { row: 0, col: 7 },

  // Row 1: Digits 8, 9, '-', ';'
  Digit8: { row: 1, col: 0 },
  Digit9: { row: 1, col: 1 },
  Minus: { row: 1, col: 2 },
  Semicolon: { row: 1, col: 7 },

  // Row 2: ',', '.', '/', A, B
  Comma: { row: 2, col: 2 },
  Period: { row: 2, col: 3 },
  Slash: { row: 2, col: 4 },
  KeyA: { row: 2, col: 6 },
  KeyB: { row: 2, col: 7 },

  // Row 3: C..J
  KeyC: { row: 3, col: 0 },
  KeyD: { row: 3, col: 1 },
  KeyE: { row: 3, col: 2 },
  KeyF: { row: 3, col: 3 },
  KeyG: { row: 3, col: 4 },
  KeyH: { row: 3, col: 5 },
  KeyI: { row: 3, col: 6 },
  KeyJ: { row: 3, col: 7 },

  // Row 4: K..R
  KeyK: { row: 4, col: 0 },
  KeyL: { row: 4, col: 1 },
  KeyM: { row: 4, col: 2 },
  KeyN: { row: 4, col: 3 },
  KeyO: { row: 4, col: 4 },
  KeyP: { row: 4, col: 5 },
  KeyQ: { row: 4, col: 6 },
  KeyR: { row: 4, col: 7 },

  // Row 5: S..Z
  KeyS: { row: 5, col: 0 },
  KeyT: { row: 5, col: 1 },
  KeyU: { row: 5, col: 2 },
  KeyV: { row: 5, col: 3 },
  KeyW: { row: 5, col: 4 },
  KeyX: { row: 5, col: 5 },
  KeyY: { row: 5, col: 6 },
  KeyZ: { row: 5, col: 7 },

  // Row 6: SHIFT, CTRL, GRAPH, CAPS, CODE/KANA/HANGUL, F1..F3
  ShiftLeft: { row: 6, col: 0 },
  ShiftRight: { row: 6, col: 0 },
  ControlLeft: { row: 6, col: 1 },
  ControlRight: { row: 6, col: 1 },
  AltLeft: { row: 6, col: 2 },
  CapsLock: { row: 6, col: 3 },
  AltRight: { row: 6, col: 4 },
  F1: { row: 6, col: 5 },
  F2: { row: 6, col: 6 },
  F3: { row: 6, col: 7 },

  // Row 7: F4, F5, ESC, TAB, STOP, BS, SELECT, RETURN
  F4: { row: 7, col: 0 },
  F5: { row: 7, col: 1 },
  Escape: { row: 7, col: 2 },
  Tab: { row: 7, col: 3 },
  Pause: { row: 7, col: 4 },
  F6: { row: 7, col: 4 },
  Backspace: { row: 7, col: 5 },
  End: { row: 7, col: 6 },
  F7: { row: 7, col: 6 },
  ContextMenu: { row: 7, col: 6 },
  Enter: { row: 7, col: 7 },
  NumpadEnter: { row: 7, col: 7 },

  // Row 8: SPACE, HOME/CLS, INS, DEL, LEFT, UP, DOWN, RIGHT
  Space: { row: 8, col: 0 },
  Home: { row: 8, col: 1 },
  Insert: { row: 8, col: 2 },
  Delete: { row: 8, col: 3 },
  ArrowLeft: { row: 8, col: 4 },
  ArrowUp: { row: 8, col: 5 },
  ArrowDown: { row: 8, col: 6 },
  ArrowRight: { row: 8, col: 7 },

  // Row 9: Numeric Keypad (*, +, /, 0..4)
  NumpadMultiply: { row: 9, col: 0 },
  NumpadAdd: { row: 9, col: 1 },
  NumpadDivide: { row: 9, col: 2 },
  Numpad0: { row: 9, col: 3 },
  Numpad1: { row: 9, col: 4 },
  Numpad2: { row: 9, col: 5 },
  Numpad3: { row: 9, col: 6 },
  Numpad4: { row: 9, col: 7 },

  // Row 10: Numeric Keypad (5..9, -, ',', '.')
  Numpad5: { row: 10, col: 0 },
  Numpad6: { row: 10, col: 1 },
  Numpad7: { row: 10, col: 2 },
  Numpad8: { row: 10, col: 3 },
  Numpad9: { row: 10, col: 4 },
  NumpadSubtract: { row: 10, col: 5 },
  NumpadComma: { row: 10, col: 6 },
  NumpadDecimal: { row: 10, col: 7 },
};

/**
 * International (US/EU QWERTY) MSX layout overrides.
 */
const INTL_OVERRIDES: Readonly<Record<string, MsxMatrixCoord>> = {
  Equal: { row: 1, col: 3 }, // '='
  Backslash: { row: 1, col: 4 }, // '\'
  IntlYen: { row: 1, col: 4 },
  BracketLeft: { row: 1, col: 5 }, // '['
  BracketRight: { row: 1, col: 6 }, // ']'
  Quote: { row: 2, col: 0 }, // '\''
  Backquote: { row: 2, col: 1 }, // '`'
  IntlBackslash: { row: 2, col: 5 }, // Dead / Accent key
  IntlRo: { row: 2, col: 5 },
  F8: { row: 6, col: 4 }, // CODE fallback
  F9: { row: 6, col: 2 }, // GRAPH fallback
};

/**
 * Japanese JIS 106/109 MSX layout overrides.
 * Aligns physical JIS punctuation (`^`, `¥`, `@`, `[`, `:`, `]`, `_`), KANA, and GRAPH keys.
 */
const JIS_OVERRIDES: Readonly<Record<string, MsxMatrixCoord>> = {
  Equal: { row: 1, col: 3 }, // '^' / '~'
  IntlYen: { row: 1, col: 4 }, // '¥' / '|'
  Backquote: { row: 1, col: 4 }, // ANSI fallback for '¥'
  BracketLeft: { row: 1, col: 5 }, // '@' / '`'
  BracketRight: { row: 1, col: 6 }, // '[' / '{'
  Quote: { row: 2, col: 0 }, // ':' / '*'
  Backslash: { row: 2, col: 1 }, // ']' / '}' (JIS physical position next to Enter)
  IntlRo: { row: 2, col: 5 }, // '\' / '_' (JIS Ro key)
  IntlBackslash: { row: 2, col: 5 },
  Convert: { row: 6, col: 2 }, // GRAPH
  NonConvert: { row: 6, col: 2 }, // GRAPH
  KanaMode: { row: 6, col: 4 }, // KANA
  Lang1: { row: 6, col: 4 }, // KANA
  F8: { row: 6, col: 4 }, // KANA fallback
  F9: { row: 6, col: 2 }, // GRAPH fallback
};

/**
 * Korean 2-bulsik (두벌식) MSX layout overrides (Daewoo / GoldStar / Samsung Korean MSX).
 * - Hangul (한/영): Lang1 / HangulMode / AltRight / F8 -> MSX Row 6 Col 4 (HANGUL / CODE)
 * - Hanja (한자): Lang2 / Hanja / AltLeft / F9 -> MSX Row 6 Col 2 (GRAPH / HANJA)
 * - Won sign (₩): Backslash / IntlYen -> MSX Row 1 Col 4
 * - Letter keys A..Z map 1:1 to standard MSX matrix rows 2..5 for Korean BIOS/Hangul ROM 2-bulsik decoding.
 */
const KOREAN_2BULSIK_OVERRIDES: Readonly<Record<string, MsxMatrixCoord>> = {
  Equal: { row: 1, col: 3 }, // '='
  Backslash: { row: 1, col: 4 }, // '₩' / '\'
  IntlYen: { row: 1, col: 4 },
  BracketLeft: { row: 1, col: 5 }, // '['
  BracketRight: { row: 1, col: 6 }, // ']'
  Quote: { row: 2, col: 0 }, // '\''
  Backquote: { row: 2, col: 1 }, // '`'
  IntlBackslash: { row: 2, col: 5 },
  IntlRo: { row: 2, col: 5 },
  // Hangul (한/영) -> MSX HANGUL / CODE key (Row 6, Col 4)
  Lang1: { row: 6, col: 4 },
  HangulMode: { row: 6, col: 4 },
  KanaMode: { row: 6, col: 4 },
  F8: { row: 6, col: 4 },
  // Hanja (한자) -> MSX GRAPH key (Row 6, Col 2)
  Lang2: { row: 6, col: 2 },
  Hanja: { row: 6, col: 2 },
  F9: { row: 6, col: 2 },
};

/**
 * Standard Korean 2-bulsik (KS X 5002 두벌식) Jamo reference for QWERTY letter keys.
 */
export const KOREAN_2BULSIK_JAMO_LABELS: Readonly<Record<string, string>> = {
  KeyQ: "ㅂ/ㅃ",
  KeyW: "ㅈ/ㅉ",
  KeyE: "ㄷ/ㄸ",
  KeyR: "ㄱ/ㄲ",
  KeyT: "ㅅ/ㅆ",
  KeyY: "ㅛ",
  KeyU: "ㅕ",
  KeyI: "ㅑ",
  KeyO: "ㅐ/ㅒ",
  KeyP: "ㅔ/ㅖ",
  KeyA: "ㅁ",
  KeyS: "ㄴ",
  KeyD: "ㅇ",
  KeyF: "ㄹ",
  KeyG: "ㅎ",
  KeyH: "ㅗ",
  KeyJ: "ㅓ",
  KeyK: "ㅏ",
  KeyL: "ㅣ",
  KeyZ: "ㅋ",
  KeyX: "ㅌ",
  KeyC: "ㅊ",
  KeyV: "ㅍ",
  KeyB: "ㅠ",
  KeyN: "ㅜ",
  KeyM: "ㅡ",
};

export const MSX_LAYOUT_TABLES: Readonly<
  Record<KeyboardLayoutId, Readonly<Record<string, MsxMatrixCoord>>>
> = {
  intl: { ...COMMON_MSX_KEYS, ...INTL_OVERRIDES },
  jis: { ...COMMON_MSX_KEYS, ...JIS_OVERRIDES },
  "korean-2bulsik": { ...COMMON_MSX_KEYS, ...KOREAN_2BULSIK_OVERRIDES },
};

export function mapKeyboardCodeToMsxMatrix(
  code: string,
  layout: KeyboardLayoutId,
): MsxMatrixCoord | null {
  return MSX_LAYOUT_TABLES[layout][code] ?? null;
}

export function isMsxMatrixKeyCode(code: string, layout: KeyboardLayoutId): boolean {
  return code in MSX_LAYOUT_TABLES[layout];
}

/**
 * Packs a set of currently pressed browser KeyboardEvent.code values into an 11-row (16-byte)
 * MSX keyboard matrix buffer (`bit = 1` indicates pressed, matching InputFrame bytes 32..48).
 */
export function writePressedCodesToMsxMatrix(
  pressedCodes: Iterable<string>,
  layout: KeyboardLayoutId,
  outMatrix: Uint8Array,
): void {
  const table = MSX_LAYOUT_TABLES[layout];
  for (const code of pressedCodes) {
    const coord = table[code];
    if (!coord) continue;
    if (coord.row < outMatrix.length) {
      outMatrix[coord.row] = (outMatrix[coord.row] ?? 0) | (1 << coord.col);
    }
  }
}

export function getMsxLayoutDisplayName(layout: KeyboardLayoutId): string {
  switch (layout) {
    case "intl":
      return "International (QWERTY)";
    case "jis":
      return "Japanese (JIS)";
    case "korean-2bulsik":
      return "Korean 2-bulsik (두벌식)";
  }
}

export function getMsxLayoutHint(layout: KeyboardLayoutId): string {
  switch (layout) {
    case "intl":
      return "AltLeft = GRAPH · AltRight/F8 = CODE · F6/Pause = STOP · F7/End = SELECT";
    case "jis":
      return "AltLeft/Convert = GRAPH · Kana/AltRight/F8 = KANA · IntlYen = ¥ · Backslash = ] · IntlRo = _";
    case "korean-2bulsik":
      return "한/영 (Lang1/AltRight/F8) = HANGUL/CODE · 한자 (Lang2/AltLeft/F9) = GRAPH · 두벌식 Q–M = ㅂ–ㅡ";
  }
}
