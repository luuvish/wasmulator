// SPDX-License-Identifier: MIT
// Clean-room NEC PC-8801 12-row x 8-column keyboard matrix mapping tables for International
// (QWERTY) and Japanese (JIS) keyboard layouts.
// Matrix layout matches standard NEC PC-8801 hardware ports $00..=$0B (bits 0..=7) plus
// PC-8801mkII SR/MA extended ports $0C..=$0E (F6..F10, BS/INS/DEL, Main/Tenkey Return,
// Left/Right Shift), stored active-high (1 = pressed) in InputFrame.keyboardMatrix[0..16].

import type { KeyboardLayoutId } from "../abi/types.js";

export const PC88_KEYBOARD_ROWS = 12;
export const PC88_KEYBOARD_COLS = 8;

export type Pc88KeyboardLayoutId = "intl" | "jis";

export interface Pc88MatrixCoord {
  readonly row: number;
  readonly col: number;
  /** Optional extra matrix coordinates (e.g. SHIFT chord or SR+ extended ports $0C..=$0E). */
  readonly extra?: readonly { readonly row: number; readonly col: number }[];
}

/**
 * Normalizes any `KeyboardLayoutId` into a supported PC-8801 layout (`"intl"` or `"jis"`).
 */
export function normalizePc88KeyboardLayout(layout: KeyboardLayoutId): Pc88KeyboardLayoutId {
  return layout === "jis" ? "jis" : "intl";
}

/**
 * Common NEC PC-8801 hardware matrix keys shared across International (QWERTY) and JIS layouts.
 * - Row 0 ($00): Tenkey 0, 1, 2, 3, 4, 5, 6, 7
 * - Row 1 ($01): Tenkey 8, 9, *, +, =, ,, ., RETURN (Main & Tenkey)
 * - Row 2 ($02): (layout '@'), A, B, C, D, E, F, G
 * - Row 3 ($03): H, I, J, K, L, M, N, O
 * - Row 4 ($04): P, Q, R, S, T, U, V, W
 * - Row 5 ($05): X, Y, Z, (layout '[', '\', ']'), ^, -
 * - Row 6 ($06): 0, 1, 2, 3, 4, 5, 6, 7
 * - Row 7 ($07): 8, 9, :, ;, ,, ., /, _
 * - Row 8 ($08): HOME CLR, UP, RIGHT, INS/DEL, GRPH, KANA, SHIFT, CTRL
 * - Row 9 ($09): STOP, F1, F2, F3, F4, F5, SPACE, ESC
 * - Row 10 ($0A): TAB, DOWN, LEFT, HELP, COPY, -(Num), /(Num), CAPS
 * - Row 11 ($0B): ROLL UP, ROLL DOWN, (unused 2..7)
 */
const COMMON_PC88_KEYS: Readonly<Record<string, Pc88MatrixCoord>> = {
  // Row 0 ($00): Tenkey 0..7
  Numpad0: { row: 0, col: 0 },
  Numpad1: { row: 0, col: 1 },
  Numpad2: { row: 0, col: 2 },
  Numpad3: { row: 0, col: 3 },
  Numpad4: { row: 0, col: 4 },
  Numpad5: { row: 0, col: 5 },
  Numpad6: { row: 0, col: 6 },
  Numpad7: { row: 0, col: 7 },

  // Row 1 ($01): Tenkey 8, 9, *, +, =, ,, ., RETURN
  Numpad8: { row: 1, col: 0 },
  Numpad9: { row: 1, col: 1 },
  NumpadMultiply: { row: 1, col: 2 },
  NumpadAdd: { row: 1, col: 3 },
  NumpadEqual: { row: 1, col: 4 },
  NumpadComma: { row: 1, col: 5 },
  NumpadDecimal: { row: 1, col: 6 },
  Enter: { row: 1, col: 7, extra: [{ row: 14, col: 0 }] },
  NumpadEnter: { row: 1, col: 7, extra: [{ row: 14, col: 1 }] },

  // Row 2 ($02): (@ layout-specific col 0), A..G
  KeyA: { row: 2, col: 1 },
  KeyB: { row: 2, col: 2 },
  KeyC: { row: 2, col: 3 },
  KeyD: { row: 2, col: 4 },
  KeyE: { row: 2, col: 5 },
  KeyF: { row: 2, col: 6 },
  KeyG: { row: 2, col: 7 },

  // Row 3 ($03): H..O
  KeyH: { row: 3, col: 0 },
  KeyI: { row: 3, col: 1 },
  KeyJ: { row: 3, col: 2 },
  KeyK: { row: 3, col: 3 },
  KeyL: { row: 3, col: 4 },
  KeyM: { row: 3, col: 5 },
  KeyN: { row: 3, col: 6 },
  KeyO: { row: 3, col: 7 },

  // Row 4 ($04): P..W
  KeyP: { row: 4, col: 0 },
  KeyQ: { row: 4, col: 1 },
  KeyR: { row: 4, col: 2 },
  KeyS: { row: 4, col: 3 },
  KeyT: { row: 4, col: 4 },
  KeyU: { row: 4, col: 5 },
  KeyV: { row: 4, col: 6 },
  KeyW: { row: 4, col: 7 },

  // Row 5 ($05): X, Y, Z, ([ \ ] layout-specific cols 3..5), ^, -
  KeyX: { row: 5, col: 0 },
  KeyY: { row: 5, col: 1 },
  KeyZ: { row: 5, col: 2 },
  Equal: { row: 5, col: 6 }, // '^'
  Minus: { row: 5, col: 7 }, // '-'

  // Row 6 ($06): Main digits 0..7
  Digit0: { row: 6, col: 0 },
  Digit1: { row: 6, col: 1 },
  Digit2: { row: 6, col: 2 },
  Digit3: { row: 6, col: 3 },
  Digit4: { row: 6, col: 4 },
  Digit5: { row: 6, col: 5 },
  Digit6: { row: 6, col: 6 },
  Digit7: { row: 6, col: 7 },

  // Row 7 ($07): 8, 9, :, ;, ,, ., /, _
  Digit8: { row: 7, col: 0 },
  Digit9: { row: 7, col: 1 },
  Quote: { row: 7, col: 2 }, // ':'
  Semicolon: { row: 7, col: 3 }, // ';'
  Comma: { row: 7, col: 4 }, // ','
  Period: { row: 7, col: 5 }, // '.'
  Slash: { row: 7, col: 6 }, // '/'
  IntlRo: { row: 7, col: 7 }, // '_'
  IntlBackslash: { row: 7, col: 7 }, // '_'

  // Row 8 ($08): HOME CLR, UP, RIGHT, INS/DEL, GRPH, KANA, SHIFT, CTRL
  Home: { row: 8, col: 0 },
  ArrowUp: { row: 8, col: 1 },
  ArrowRight: { row: 8, col: 2 },
  Backspace: { row: 8, col: 3, extra: [{ row: 12, col: 5 }] },
  Insert: { row: 8, col: 3, extra: [{ row: 12, col: 6 }] },
  Delete: { row: 8, col: 3, extra: [{ row: 12, col: 7 }] },
  AltLeft: { row: 8, col: 4 }, // GRPH
  AltRight: { row: 8, col: 5 }, // KANA
  KanaMode: { row: 8, col: 5 }, // KANA
  Lang1: { row: 8, col: 5 }, // KANA
  ShiftLeft: { row: 8, col: 6, extra: [{ row: 14, col: 2 }] },
  ShiftRight: { row: 8, col: 6, extra: [{ row: 14, col: 3 }] },
  ControlLeft: { row: 8, col: 7 },
  ControlRight: { row: 8, col: 7 },

  // Row 9 ($09): STOP, F1, F2, F3, F4, F5, SPACE, ESC
  Pause: { row: 9, col: 0 }, // STOP
  End: { row: 9, col: 0 }, // STOP
  F1: { row: 9, col: 1, extra: [{ row: 13, col: 0 }] },
  F2: { row: 9, col: 2, extra: [{ row: 13, col: 1 }] },
  F3: { row: 9, col: 3, extra: [{ row: 13, col: 2 }] },
  F4: { row: 9, col: 4, extra: [{ row: 13, col: 3 }] },
  F5: { row: 9, col: 5, extra: [{ row: 13, col: 4 }] },
  Space: { row: 9, col: 6 },
  Escape: { row: 9, col: 7 },

  // F6..F10: base hardware Shift+F1..F5 (Row 9 col 1..5 + Row 8 col 6) + SR+ extended Row 12 col 0..4
  F6: {
    row: 9,
    col: 1,
    extra: [
      { row: 8, col: 6 },
      { row: 12, col: 0 },
    ],
  },
  F7: {
    row: 9,
    col: 2,
    extra: [
      { row: 8, col: 6 },
      { row: 12, col: 1 },
    ],
  },
  F8: {
    row: 9,
    col: 3,
    extra: [
      { row: 8, col: 6 },
      { row: 12, col: 2 },
    ],
  },
  F9: {
    row: 9,
    col: 4,
    extra: [
      { row: 8, col: 6 },
      { row: 12, col: 3 },
    ],
  },
  F10: {
    row: 9,
    col: 5,
    extra: [
      { row: 8, col: 6 },
      { row: 12, col: 4 },
    ],
  },

  // Row 10 ($0A): TAB, DOWN, LEFT, HELP, COPY, -(Num), /(Num), CAPS
  Tab: { row: 10, col: 0 },
  ArrowDown: { row: 10, col: 1 },
  ArrowLeft: { row: 10, col: 2 },
  Help: { row: 10, col: 3 },
  ContextMenu: { row: 10, col: 3 },
  PrintScreen: { row: 10, col: 4 }, // COPY
  F12: { row: 10, col: 4 }, // COPY fallback on compact keyboards
  NumpadSubtract: { row: 10, col: 5 }, // Tenkey '-'
  NumpadDivide: { row: 10, col: 6 }, // Tenkey '/'
  CapsLock: { row: 10, col: 7 },

  // Row 11 ($0B): ROLL UP, ROLL DOWN
  PageUp: { row: 11, col: 0 }, // ROLL UP
  PageDown: { row: 11, col: 1 }, // ROLL DOWN
};

/**
 * International (US/EU ANSI QWERTY) PC-8801 layout overrides.
 * Keeps `[`, `\`, `]` on physical ANSI brackets/backslash and places `@` on Backquote.
 */
const INTL_PC88_OVERRIDES: Readonly<Record<string, Pc88MatrixCoord>> = {
  Backquote: { row: 2, col: 0 }, // '@'
  BracketLeft: { row: 5, col: 3 }, // '['
  Backslash: { row: 5, col: 4 }, // '\' (¥)
  IntlYen: { row: 5, col: 4 }, // '¥'
  BracketRight: { row: 5, col: 5 }, // ']'
};

/**
 * Japanese JIS 106/109 PC-8801 layout overrides.
 * Aligns physical JIS punctuation (`@`, `[`, `¥`, `]`) and IME modifier keys (`GRPH`/`KANA`).
 */
const JIS_PC88_OVERRIDES: Readonly<Record<string, Pc88MatrixCoord>> = {
  BracketLeft: { row: 2, col: 0 }, // '@'
  BracketRight: { row: 5, col: 3 }, // '['
  IntlYen: { row: 5, col: 4 }, // '¥'
  Backquote: { row: 5, col: 4 }, // ANSI fallback for '¥'
  Backslash: { row: 5, col: 5 }, // ']'
  Convert: { row: 8, col: 4, extra: [{ row: 13, col: 5 }] }, // GRPH / 変換
  NonConvert: { row: 8, col: 4, extra: [{ row: 13, col: 6 }] }, // GRPH / 決定
};

export const PC88_LAYOUT_TABLES: Readonly<
  Record<Pc88KeyboardLayoutId, Readonly<Record<string, Pc88MatrixCoord>>>
> = {
  intl: { ...COMMON_PC88_KEYS, ...INTL_PC88_OVERRIDES },
  jis: { ...COMMON_PC88_KEYS, ...JIS_PC88_OVERRIDES },
};

export function mapKeyboardCodeToPc88Matrix(
  code: string,
  layout: KeyboardLayoutId = "intl",
): Pc88MatrixCoord | null {
  const norm = normalizePc88KeyboardLayout(layout);
  return PC88_LAYOUT_TABLES[norm][code] ?? null;
}

export function isPc88MatrixKeyCode(
  code: string,
  layout: KeyboardLayoutId = "intl",
): boolean {
  const norm = normalizePc88KeyboardLayout(layout);
  return code in PC88_LAYOUT_TABLES[norm];
}

/**
 * Packs a set of currently pressed browser `KeyboardEvent.code` values into a PC-8801
 * keyboard matrix buffer (`bit = 1` active-high pressed, base rows `0..11` plus optional
 * SR+ extended rows `12..14` when `outMatrix.length > 12`, matching `InputFrame` bytes `72..88`).
 */
export function writePressedCodesToPc88Matrix(
  pressedCodes: Iterable<string>,
  layout: KeyboardLayoutId,
  outMatrix: Uint8Array,
): void {
  const norm = normalizePc88KeyboardLayout(layout);
  const table = PC88_LAYOUT_TABLES[norm];
  for (const code of pressedCodes) {
    const coord = table[code];
    if (!coord) continue;
    if (coord.row < outMatrix.length) {
      outMatrix[coord.row] = (outMatrix[coord.row] ?? 0) | (1 << coord.col);
    }
    if (coord.extra) {
      for (const ex of coord.extra) {
        if (ex.row < outMatrix.length) {
          outMatrix[ex.row] = (outMatrix[ex.row] ?? 0) | (1 << ex.col);
        }
      }
    }
  }
}

export function getPc88LayoutDisplayName(layout: KeyboardLayoutId): string {
  return normalizePc88KeyboardLayout(layout) === "jis"
    ? "Japanese (JIS)"
    : "International (QWERTY)";
}

export function getPc88LayoutHint(layout: KeyboardLayoutId): string {
  if (normalizePc88KeyboardLayout(layout) === "jis") {
    return "AltLeft/Convert = GRPH · Kana/AltRight = KANA · Pause/End = STOP · PageUp/Down = ROLL UP/DOWN · PrintScreen/F12 = COPY · BracketLeft = @";
  }
  return "AltLeft = GRPH · AltRight = KANA · Pause/End = STOP · PageUp/Down = ROLL UP/DOWN · Home = HOME CLR · PrintScreen/F12 = COPY · Backquote = @";
}
