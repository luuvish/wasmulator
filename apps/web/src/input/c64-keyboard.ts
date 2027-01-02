// SPDX-License-Identifier: MIT
// Clean-room Commodore 64 CIA1 8x8 keyboard matrix + RESTORE NMI mapping tables supporting
// both Positional (physical C64 key positions) and Symbolic (host printed symbols) modes.
//
// Locked 128-byte InputFrame.keyboardMatrix layout for `sys-c64`:
// - Rows `0..=7`, Cols `0..=7` (`keyboardMatrix[0..8]`): exact CIA1 Port A (row) x Port B (col)
//   active-high bitmask (`bit = 1` pressed; `sys-c64` inverts to active-low on CIA1 $DC00/$DC01).
// - Row `8`, Col `0` (`keyboardMatrix[8] & 0x01`): dedicated `RESTORE` NMI key (edge-triggered
//   on falling/rising press edge inside `sys-c64` CIA2 NMI line). Also mirrored into
//   `InputFrame.systemFlags` bit 0 (`C64_SYSTEM_FLAG_RESTORE_NMI`) for explicit inspection.

import type { KeyboardLayoutId } from "../abi/types.js";

export const C64_KEYBOARD_ROWS = 8;
export const C64_KEYBOARD_COLS = 8;

/** Dedicated matrix row/col for the C64 RESTORE NMI key (outside the 8x8 CIA1 matrix). */
export const C64_RESTORE_MATRIX_ROW = 8;
export const C64_RESTORE_MATRIX_COL = 0;

/** Bit in `InputFrame.systemFlags` set while the C64 RESTORE NMI key is held. */
export const C64_SYSTEM_FLAG_RESTORE_NMI = 1 << 0;

export type C64KeyboardMode = "positional" | "symbolic";

export interface C64MatrixCoord {
  readonly row: number;
  readonly col: number;
  /** Optional Right Shift synthesis (e.g., ArrowUp -> RSHIFT + CRSR_UD, F2 -> RSHIFT + F1, or Symbolic `'` -> RSHIFT + DIGIT_7). */
  readonly shift?: boolean;
  /** Suppresses physical host Shift in Symbolic mode when the C64 key is unshifted (e.g., `+`, `*`, `:`, `@`, `^`). */
  readonly unshift?: boolean;
  /** True for the dedicated RESTORE NMI key (`row = 8, col = 0`). */
  readonly restoreNmi?: boolean;
}

/**
 * Exact Commodore 64 CIA1 Port A (row 0..7) x Port B (col 0..7) hardware matrix coordinates.
 */
export const C64_KEY = {
  // Row 0 (PA0)
  INST_DEL: { row: 0, col: 0 },
  RETURN: { row: 0, col: 1 },
  CRSR_LR: { row: 0, col: 2 },
  F7: { row: 0, col: 3 },
  F1: { row: 0, col: 4 },
  F3: { row: 0, col: 5 },
  F5: { row: 0, col: 6 },
  CRSR_UD: { row: 0, col: 7 },
  // Row 1 (PA1)
  DIGIT_3: { row: 1, col: 0 },
  W: { row: 1, col: 1 },
  A: { row: 1, col: 2 },
  DIGIT_4: { row: 1, col: 3 },
  Z: { row: 1, col: 4 },
  S: { row: 1, col: 5 },
  E: { row: 1, col: 6 },
  LSHIFT: { row: 1, col: 7 },
  // Row 2 (PA2)
  DIGIT_5: { row: 2, col: 0 },
  R: { row: 2, col: 1 },
  D: { row: 2, col: 2 },
  DIGIT_6: { row: 2, col: 3 },
  C: { row: 2, col: 4 },
  F: { row: 2, col: 5 },
  T: { row: 2, col: 6 },
  X: { row: 2, col: 7 },
  // Row 3 (PA3)
  DIGIT_7: { row: 3, col: 0 },
  Y: { row: 3, col: 1 },
  G: { row: 3, col: 2 },
  DIGIT_8: { row: 3, col: 3 },
  B: { row: 3, col: 4 },
  H: { row: 3, col: 5 },
  U: { row: 3, col: 6 },
  V: { row: 3, col: 7 },
  // Row 4 (PA4)
  DIGIT_9: { row: 4, col: 0 },
  I: { row: 4, col: 1 },
  J: { row: 4, col: 2 },
  DIGIT_0: { row: 4, col: 3 },
  M: { row: 4, col: 4 },
  K: { row: 4, col: 5 },
  O: { row: 4, col: 6 },
  N: { row: 4, col: 7 },
  // Row 5 (PA5)
  PLUS: { row: 5, col: 0 },
  P: { row: 5, col: 1 },
  L: { row: 5, col: 2 },
  MINUS: { row: 5, col: 3 },
  PERIOD: { row: 5, col: 4 },
  COLON: { row: 5, col: 5 },
  AT: { row: 5, col: 6 },
  COMMA: { row: 5, col: 7 },
  // Row 6 (PA6)
  POUND: { row: 6, col: 0 },
  ASTERISK: { row: 6, col: 1 },
  SEMICOLON: { row: 6, col: 2 },
  CLR_HOME: { row: 6, col: 3 },
  RSHIFT: { row: 6, col: 4 },
  EQUAL: { row: 6, col: 5 },
  UP_ARROW: { row: 6, col: 6 },
  SLASH: { row: 6, col: 7 },
  // Row 7 (PA7)
  DIGIT_1: { row: 7, col: 0 },
  LEFT_ARROW: { row: 7, col: 1 },
  CTRL: { row: 7, col: 2 },
  DIGIT_2: { row: 7, col: 3 },
  SPACE: { row: 7, col: 4 },
  CBM: { row: 7, col: 5 },
  Q: { row: 7, col: 6 },
  RUN_STOP: { row: 7, col: 7 },
  // Dedicated NMI line (not in 8x8 CIA1 matrix)
  RESTORE: {
    row: C64_RESTORE_MATRIX_ROW,
    col: C64_RESTORE_MATRIX_COL,
    restoreNmi: true,
  },
} as const satisfies Record<string, C64MatrixCoord>;

const COMMON_C64_KEYS: Readonly<Record<string, C64MatrixCoord>> = {
  Digit1: C64_KEY.DIGIT_1,
  Digit2: C64_KEY.DIGIT_2,
  Digit3: C64_KEY.DIGIT_3,
  Digit4: C64_KEY.DIGIT_4,
  Digit5: C64_KEY.DIGIT_5,
  Digit6: C64_KEY.DIGIT_6,
  Digit7: C64_KEY.DIGIT_7,
  Digit8: C64_KEY.DIGIT_8,
  Digit9: C64_KEY.DIGIT_9,
  Digit0: C64_KEY.DIGIT_0,

  KeyA: C64_KEY.A,
  KeyB: C64_KEY.B,
  KeyC: C64_KEY.C,
  KeyD: C64_KEY.D,
  KeyE: C64_KEY.E,
  KeyF: C64_KEY.F,
  KeyG: C64_KEY.G,
  KeyH: C64_KEY.H,
  KeyI: C64_KEY.I,
  KeyJ: C64_KEY.J,
  KeyK: C64_KEY.K,
  KeyL: C64_KEY.L,
  KeyM: C64_KEY.M,
  KeyN: C64_KEY.N,
  KeyO: C64_KEY.O,
  KeyP: C64_KEY.P,
  KeyQ: C64_KEY.Q,
  KeyR: C64_KEY.R,
  KeyS: C64_KEY.S,
  KeyT: C64_KEY.T,
  KeyU: C64_KEY.U,
  KeyV: C64_KEY.V,
  KeyW: C64_KEY.W,
  KeyX: C64_KEY.X,
  KeyY: C64_KEY.Y,
  KeyZ: C64_KEY.Z,

  Comma: C64_KEY.COMMA,
  Period: C64_KEY.PERIOD,
  Slash: C64_KEY.SLASH,
  Space: C64_KEY.SPACE,
  Enter: C64_KEY.RETURN,
  NumpadEnter: C64_KEY.RETURN,
  Backspace: C64_KEY.INST_DEL,
  Home: C64_KEY.CLR_HOME,
  Escape: C64_KEY.RUN_STOP,
  Tab: C64_KEY.CTRL,
  ControlLeft: C64_KEY.CTRL,
  ControlRight: C64_KEY.CTRL,
  ShiftLeft: C64_KEY.LSHIFT,
  ShiftRight: C64_KEY.RSHIFT,
  AltLeft: C64_KEY.CBM,
  MetaLeft: C64_KEY.CBM,

  // Cursor cluster (Up/Left synthesize RSHIFT + CRSR_UD/CRSR_LR as on C64 hardware)
  ArrowDown: C64_KEY.CRSR_UD,
  ArrowUp: { ...C64_KEY.CRSR_UD, shift: true },
  ArrowRight: C64_KEY.CRSR_LR,
  ArrowLeft: { ...C64_KEY.CRSR_LR, shift: true },

  // Function keys F1..F8 (even F-keys synthesize RSHIFT + odd F-key)
  F1: C64_KEY.F1,
  F2: { ...C64_KEY.F1, shift: true },
  F3: C64_KEY.F3,
  F4: { ...C64_KEY.F3, shift: true },
  F5: C64_KEY.F5,
  F6: { ...C64_KEY.F5, shift: true },
  F7: C64_KEY.F7,
  F8: { ...C64_KEY.F7, shift: true },

  // Dedicated RESTORE NMI key
  PageUp: C64_KEY.RESTORE,
  F12: C64_KEY.RESTORE,
  Pause: C64_KEY.RESTORE,
};

/**
 * Positional mapping: matches the physical keycaps of a real Commodore 64 breadbin/C64C keyboard.
 */
const POSITIONAL_C64_OVERRIDES: Readonly<Record<string, C64MatrixCoord>> = {
  Backquote: C64_KEY.LEFT_ARROW,
  Minus: C64_KEY.PLUS,
  Equal: C64_KEY.MINUS,
  Insert: C64_KEY.POUND,
  BracketLeft: C64_KEY.AT,
  BracketRight: C64_KEY.ASTERISK,
  Delete: C64_KEY.UP_ARROW,
  Semicolon: C64_KEY.COLON,
  Quote: C64_KEY.SEMICOLON,
  Backslash: C64_KEY.EQUAL,
  End: C64_KEY.UP_ARROW,
};

/**
 * Symbolic unshifted mapping (`shiftHeld === false`): matches the printed unshifted symbols on a
 * modern US/Intl keyboard (`-`, `=`, `;`, `'` -> Shift+7, `[` -> Shift+:, `]` -> Shift+;).
 */
const SYMBOLIC_C64_OVERRIDES: Readonly<Record<string, C64MatrixCoord>> = {
  Backquote: { ...C64_KEY.LEFT_ARROW, unshift: true },
  Minus: { ...C64_KEY.MINUS, unshift: true },
  Equal: { ...C64_KEY.EQUAL, unshift: true },
  Insert: C64_KEY.POUND,
  BracketLeft: { ...C64_KEY.COLON, shift: true },
  BracketRight: { ...C64_KEY.SEMICOLON, shift: true },
  Delete: C64_KEY.UP_ARROW,
  Semicolon: { ...C64_KEY.SEMICOLON, unshift: true },
  Quote: { ...C64_KEY.DIGIT_7, shift: true },
  Backslash: C64_KEY.ASTERISK,
  End: C64_KEY.UP_ARROW,
  NumpadAdd: { ...C64_KEY.PLUS, unshift: true },
  NumpadSubtract: { ...C64_KEY.MINUS, unshift: true },
  NumpadMultiply: { ...C64_KEY.ASTERISK, unshift: true },
  NumpadDivide: { ...C64_KEY.SLASH, unshift: true },
};

/**
 * Symbolic shifted mapping (`shiftHeld === true`): maps US shifted punctuation/symbols to the
 * exact C64 PETSCII key + shift state matching `apps/cli/src/tui/state.rs::map_crossterm_to_c64_key`.
 */
const SYMBOLIC_C64_SHIFTED_OVERRIDES: Readonly<Record<string, C64MatrixCoord>> = {
  Digit1: { ...C64_KEY.DIGIT_1, shift: true }, // !
  Digit2: { ...C64_KEY.AT, unshift: true }, // @
  Digit3: { ...C64_KEY.DIGIT_3, shift: true }, // #
  Digit4: { ...C64_KEY.DIGIT_4, shift: true }, // $
  Digit5: { ...C64_KEY.DIGIT_5, shift: true }, // %
  Digit6: { ...C64_KEY.UP_ARROW, unshift: true }, // ^
  Digit7: { ...C64_KEY.DIGIT_6, shift: true }, // &
  Digit8: { ...C64_KEY.ASTERISK, unshift: true }, // *
  Digit9: { ...C64_KEY.DIGIT_8, shift: true }, // (
  Digit0: { ...C64_KEY.DIGIT_9, shift: true }, // )
  Equal: { ...C64_KEY.PLUS, unshift: true }, // +
  Minus: { ...C64_KEY.LEFT_ARROW, unshift: true }, // _ -> PETSCII left-arrow
  Semicolon: { ...C64_KEY.COLON, unshift: true }, // :
  Quote: { ...C64_KEY.DIGIT_2, shift: true }, // "
  BracketLeft: { ...C64_KEY.COLON, shift: true }, // { -> [
  BracketRight: { ...C64_KEY.SEMICOLON, shift: true }, // } -> ]
  Comma: { ...C64_KEY.COMMA, shift: true }, // <
  Period: { ...C64_KEY.PERIOD, shift: true }, // >
  Slash: { ...C64_KEY.SLASH, shift: true }, // ?
  Backquote: { ...C64_KEY.UP_ARROW, shift: true }, // ~ -> π
  NumpadAdd: { ...C64_KEY.PLUS, unshift: true },
  NumpadSubtract: { ...C64_KEY.MINUS, unshift: true },
  NumpadMultiply: { ...C64_KEY.ASTERISK, unshift: true },
  NumpadDivide: { ...C64_KEY.SLASH, unshift: true },
};

/**
 * Character-level Symbolic lookup (`KeyboardEvent.key`) matching `map_crossterm_to_c64_key` 1:1
 * so both US and non-US/ISO/JIS keyboards emit exact C64 PETSCII symbols.
 */
const SYMBOLIC_C64_CHAR_MAP: Readonly<Record<string, C64MatrixCoord>> = {
  "1": { ...C64_KEY.DIGIT_1, unshift: true },
  "!": { ...C64_KEY.DIGIT_1, shift: true },
  "2": { ...C64_KEY.DIGIT_2, unshift: true },
  '"': { ...C64_KEY.DIGIT_2, shift: true },
  "3": { ...C64_KEY.DIGIT_3, unshift: true },
  "#": { ...C64_KEY.DIGIT_3, shift: true },
  "4": { ...C64_KEY.DIGIT_4, unshift: true },
  $: { ...C64_KEY.DIGIT_4, shift: true },
  "5": { ...C64_KEY.DIGIT_5, unshift: true },
  "%": { ...C64_KEY.DIGIT_5, shift: true },
  "6": { ...C64_KEY.DIGIT_6, unshift: true },
  "&": { ...C64_KEY.DIGIT_6, shift: true },
  "7": { ...C64_KEY.DIGIT_7, unshift: true },
  "'": { ...C64_KEY.DIGIT_7, shift: true },
  "8": { ...C64_KEY.DIGIT_8, unshift: true },
  "(": { ...C64_KEY.DIGIT_8, shift: true },
  "9": { ...C64_KEY.DIGIT_9, unshift: true },
  ")": { ...C64_KEY.DIGIT_9, shift: true },
  "0": { ...C64_KEY.DIGIT_0, unshift: true },
  "+": { ...C64_KEY.PLUS, unshift: true },
  "-": { ...C64_KEY.MINUS, unshift: true },
  "=": { ...C64_KEY.EQUAL, unshift: true },
  "@": { ...C64_KEY.AT, unshift: true },
  "*": { ...C64_KEY.ASTERISK, unshift: true },
  ":": { ...C64_KEY.COLON, unshift: true },
  "[": { ...C64_KEY.COLON, shift: true },
  ";": { ...C64_KEY.SEMICOLON, unshift: true },
  "]": { ...C64_KEY.SEMICOLON, shift: true },
  ",": { ...C64_KEY.COMMA, unshift: true },
  "<": { ...C64_KEY.COMMA, shift: true },
  ".": { ...C64_KEY.PERIOD, unshift: true },
  ">": { ...C64_KEY.PERIOD, shift: true },
  "/": { ...C64_KEY.SLASH, unshift: true },
  "?": { ...C64_KEY.SLASH, shift: true },
  "`": { ...C64_KEY.LEFT_ARROW, unshift: true },
  "^": { ...C64_KEY.UP_ARROW, unshift: true },
  "£": { ...C64_KEY.POUND, unshift: true },
};

const SYMBOLIC_C64_LETTER_MAP: Readonly<Record<string, C64MatrixCoord>> = {
  a: C64_KEY.A,
  b: C64_KEY.B,
  c: C64_KEY.C,
  d: C64_KEY.D,
  e: C64_KEY.E,
  f: C64_KEY.F,
  g: C64_KEY.G,
  h: C64_KEY.H,
  i: C64_KEY.I,
  j: C64_KEY.J,
  k: C64_KEY.K,
  l: C64_KEY.L,
  m: C64_KEY.M,
  n: C64_KEY.N,
  o: C64_KEY.O,
  p: C64_KEY.P,
  q: C64_KEY.Q,
  r: C64_KEY.R,
  s: C64_KEY.S,
  t: C64_KEY.T,
  u: C64_KEY.U,
  v: C64_KEY.V,
  w: C64_KEY.W,
  x: C64_KEY.X,
  y: C64_KEY.Y,
  z: C64_KEY.Z,
};

export function mapSymbolicCharToC64Matrix(key: string): C64MatrixCoord | null {
  if (key.length !== 1) return null;
  const symbol = SYMBOLIC_C64_CHAR_MAP[key];
  if (symbol) return symbol;
  const lower = key.toLowerCase();
  return SYMBOLIC_C64_LETTER_MAP[lower] ?? null;
}

export const C64_LAYOUT_TABLES: Readonly<
  Record<C64KeyboardMode, Readonly<Record<string, C64MatrixCoord>>>
> = {
  positional: { ...COMMON_C64_KEYS, ...POSITIONAL_C64_OVERRIDES },
  symbolic: { ...COMMON_C64_KEYS, ...SYMBOLIC_C64_OVERRIDES },
};

/**
 * Essential C64 gameplay/BASIC keys forwarded to the keyboard matrix even when full
 * Keyboard Capture is OFF (`Space`, `Enter`, `Escape` RUN/STOP, Arrows, `F1`–`F4`, `PageUp` RESTORE).
 */
export const C64_GAMEPLAY_PASSTHROUGH_CODES: ReadonlySet<string> = new Set([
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
  "PageUp",
]);

/**
 * Normalizes a `KeyboardLayoutId` or `C64KeyboardMode` into `"positional"` or `"symbolic"`.
 * Maps `"jis"` -> `"symbolic"` when selected via the generic `KeyboardLayoutId` dropdown so
 * users can switch seamlessly between Positional (default `"intl"`) and Symbolic layouts.
 */
export function normalizeC64KeyboardMode(
  modeOrLayout: KeyboardLayoutId | C64KeyboardMode | string,
): C64KeyboardMode {
  return modeOrLayout === "symbolic" || modeOrLayout === "jis" ? "symbolic" : "positional";
}

export function mapKeyboardCodeToC64Matrix(
  code: string,
  modeOrLayout: KeyboardLayoutId | C64KeyboardMode = "positional",
  shiftHeld = false,
  key?: string,
): C64MatrixCoord | null {
  const mode = normalizeC64KeyboardMode(modeOrLayout);
  if (mode === "symbolic") {
    if (key && key.length === 1) {
      const charCoord = mapSymbolicCharToC64Matrix(key);
      if (charCoord) {
        return charCoord;
      }
    }
    if (shiftHeld) {
      const shifted = SYMBOLIC_C64_SHIFTED_OVERRIDES[code];
      if (shifted) return shifted;
    }
  }
  return C64_LAYOUT_TABLES[mode][code] ?? null;
}

export function isC64MatrixKeyCode(
  code: string,
  modeOrLayout: KeyboardLayoutId | C64KeyboardMode = "positional",
): boolean {
  const mode = normalizeC64KeyboardMode(modeOrLayout);
  return code in C64_LAYOUT_TABLES[mode];
}

/**
 * Packs currently pressed browser `KeyboardEvent.code` values into the 16-byte C64
 * `InputFrame.keyboardMatrix` buffer (`rows 0..7` = CIA1 8x8 matrix active-high,
 * `row 8 col 0` = RESTORE NMI). Returns `true` if `RESTORE` NMI is asserted.
 *
 * In Symbolic mode, inspects `keyByCode` (`KeyboardEvent.key`) and `(code, shiftHeld)` to
 * synthesize or suppress C64 Shift so shifted symbols (`"`, `'`, `(`, `)`, `+`, `*`, `:`,
 * `@`, `&`, `[`, `]`, `=`, `;`, `<`, `>`, `?`, `^`) emit exact C64 PETSCII characters.
 */
export function writePressedCodesToC64Matrix(
  pressedCodes: Iterable<string>,
  modeOrLayout: KeyboardLayoutId | C64KeyboardMode,
  outMatrix: Uint8Array,
  keyByCode?: ReadonlyMap<string, string>,
): boolean {
  const mode = normalizeC64KeyboardMode(modeOrLayout);
  if (mode === "positional") {
    const table = C64_LAYOUT_TABLES.positional;
    let restorePressed = false;
    for (const code of pressedCodes) {
      const coord = table[code];
      if (!coord) continue;
      if (coord.row < outMatrix.length) {
        outMatrix[coord.row] = (outMatrix[coord.row] ?? 0) | (1 << coord.col);
      }
      if (coord.shift && C64_KEY.RSHIFT.row < outMatrix.length) {
        outMatrix[C64_KEY.RSHIFT.row] =
          (outMatrix[C64_KEY.RSHIFT.row] ?? 0) | (1 << C64_KEY.RSHIFT.col);
      }
      if (coord.restoreNmi) {
        restorePressed = true;
      }
    }
    return restorePressed;
  }

  const codes = Array.isArray(pressedCodes) ? pressedCodes : Array.from(pressedCodes);
  const leftShiftHeld = codes.includes("ShiftLeft");
  const rightShiftHeld = codes.includes("ShiftRight");
  const shiftHeld = leftShiftHeld || rightShiftHeld;
  let synthShift = false;
  let suppressShift = false;
  let restorePressed = false;

  for (const code of codes) {
    if (code === "ShiftLeft" || code === "ShiftRight") continue;
    const coord = mapKeyboardCodeToC64Matrix(code, "symbolic", shiftHeld, keyByCode?.get(code));
    if (!coord) continue;
    if (coord.row < outMatrix.length) {
      outMatrix[coord.row] = (outMatrix[coord.row] ?? 0) | (1 << coord.col);
    }
    if (coord.shift) {
      synthShift = true;
    } else if (coord.unshift) {
      suppressShift = true;
    }
    if (coord.restoreNmi) {
      restorePressed = true;
    }
  }

  if (synthShift) {
    const shiftKey = leftShiftHeld ? C64_KEY.LSHIFT : C64_KEY.RSHIFT;
    if (shiftKey.row < outMatrix.length) {
      outMatrix[shiftKey.row] = (outMatrix[shiftKey.row] ?? 0) | (1 << shiftKey.col);
    }
  } else if (suppressShift) {
    if (C64_KEY.LSHIFT.row < outMatrix.length) {
      outMatrix[C64_KEY.LSHIFT.row] = (outMatrix[C64_KEY.LSHIFT.row] ?? 0) & ~(1 << C64_KEY.LSHIFT.col);
    }
    if (C64_KEY.RSHIFT.row < outMatrix.length) {
      outMatrix[C64_KEY.RSHIFT.row] = (outMatrix[C64_KEY.RSHIFT.row] ?? 0) & ~(1 << C64_KEY.RSHIFT.col);
    }
  } else {
    if (leftShiftHeld && C64_KEY.LSHIFT.row < outMatrix.length) {
      outMatrix[C64_KEY.LSHIFT.row] =
        (outMatrix[C64_KEY.LSHIFT.row] ?? 0) | (1 << C64_KEY.LSHIFT.col);
    }
    if (rightShiftHeld && C64_KEY.RSHIFT.row < outMatrix.length) {
      outMatrix[C64_KEY.RSHIFT.row] =
        (outMatrix[C64_KEY.RSHIFT.row] ?? 0) | (1 << C64_KEY.RSHIFT.col);
    }
  }

  return restorePressed;
}

export function getC64LayoutDisplayName(layout: KeyboardLayoutId | C64KeyboardMode): string {
  return normalizeC64KeyboardMode(layout) === "symbolic"
    ? "C64 Symbolic (Modern Symbols)"
    : "C64 Positional (Breadbin / C64C)";
}

export function getC64LayoutHint(layout: KeyboardLayoutId | C64KeyboardMode): string {
  if (normalizeC64KeyboardMode(layout) === "symbolic") {
    return "Symbolic C64 8×8 matrix: Esc = RUN/STOP · PageUp/F12 = RESTORE (NMI) · Tab/Ctrl = CTRL · AltLeft = CBM · Home = CLR/HOME · Alt+J = Swap Joy Ports 1/2.";
  }
  return "Positional C64 8×8 matrix: Esc = RUN/STOP · PageUp/F12 = RESTORE (NMI) · Tab/Ctrl = CTRL · AltLeft = CBM · Home = CLR/HOME · Minus = + · Equal = - · Alt+J = Swap Joy Ports 1/2.";
}
