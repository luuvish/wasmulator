// SPDX-License-Identifier: MIT
// Device-descriptor-driven dynamic input mapper supporting local 4P (up to 4 Web Gamepads with
// 6 axes [LX, LY, RX, RY, LT, RT], extended buttons L2/R2/L3/R3/C-buttons/Z/Mode, and dual-rumble
// vibrationActuator haptics, plus split keyboard), virtual touch pad state, analog deadzone
// clamping, and zero-alloc 128-byte InputFrame packing.

import {
  ATARI_BUTTON_BITS,
  ATARI_SYSTEM_FLAGS,
  AXIS_INDEX,
  BUTTON_BITS,
  COLECO_BUTTON_BITS,
  createEmptyInputFrame,
  INPUT_AXES_PER_PORT,
  INPUT_FRAME_BYTES,
  INPUT_PORT_COUNT,
  keyboardLayoutToCode,
  LYNX_BUTTON_BITS,
  MIC_FLAG,
  NGP_BUTTON_BITS,
  packInputFrame,
  PAD_BIT,
  padButtonBit,
  POINTER_FLAG,
  VB_BUTTON_BITS,
  WS_BUTTON_BITS,
  type InputFrameState,
} from "../abi/input-frame.js";
import {
  createZeroRumbleState,
  DEFAULT_ATARI_CONSOLE_SWITCHES,
  type AtariConsoleSwitches,
  type InputPortDescriptor,
  type KeyboardLayoutId,
  type RumbleState,
  type SystemDescriptor,
} from "../abi/types.js";
import {
  mapClientPointToDualScreenTouch,
  type CalibrationConfig,
} from "../renderer/calibration.js";
import {
  isMsxMatrixKeyCode,
  writePressedCodesToMsxMatrix,
} from "./msx-keyboard.js";
import {
  isPc88MatrixKeyCode,
  normalizePc88KeyboardLayout,
  writePressedCodesToPc88Matrix,
} from "./pc88-keyboard.js";
import {
  isPc98MatrixKeyCode,
  normalizePc98KeyboardLayout,
  writePressedCodesToPc98Matrix,
} from "./pc98-keyboard.js";
import {
  isX68kMatrixKeyCode,
  normalizeX68kKeyboardLayout,
  writePressedCodesToX68kMatrix,
} from "./x68k-keyboard.js";
import {
  isDosMatrixKeyCode,
  normalizeDosKeyboardLayout,
  writePressedCodesToDosMatrix,
} from "./dos-keyboard.js";
import {
  isFmTownsMatrixKeyCode,
  normalizeFmTownsKeyboardLayout,
  writePressedCodesToFmTownsMatrix,
} from "./fmtowns-keyboard.js";
import {
  C64_GAMEPLAY_PASSTHROUGH_CODES,
  C64_RESTORE_MATRIX_COL,
  C64_RESTORE_MATRIX_ROW,
  C64_SYSTEM_FLAG_RESTORE_NMI,
  isC64MatrixKeyCode,
  normalizeC64KeyboardMode,
  writePressedCodesToC64Matrix,
} from "./c64-keyboard.js";
import {
  AMIGA_GAMEPLAY_PASSTHROUGH_CODES,
  isAmigaMatrixKeyCode,
  normalizeAmigaKeyboardLayout,
  writePressedCodesToAmigaMatrix,
} from "./amiga-keyboard.js";

export {
  getMsxLayoutDisplayName,
  getMsxLayoutHint,
  isMsxMatrixKeyCode,
  KOREAN_2BULSIK_JAMO_LABELS,
  mapKeyboardCodeToMsxMatrix,
  MSX_KEYBOARD_COLS,
  MSX_KEYBOARD_ROWS,
  MSX_LAYOUT_TABLES,
  writePressedCodesToMsxMatrix,
  type MsxMatrixCoord,
} from "./msx-keyboard.js";

export {
  getPc88LayoutDisplayName,
  getPc88LayoutHint,
  isPc88MatrixKeyCode,
  mapKeyboardCodeToPc88Matrix,
  normalizePc88KeyboardLayout,
  PC88_KEYBOARD_COLS,
  PC88_KEYBOARD_ROWS,
  PC88_LAYOUT_TABLES,
  writePressedCodesToPc88Matrix,
  type Pc88KeyboardLayoutId,
  type Pc88MatrixCoord,
} from "./pc88-keyboard.js";

export {
  getPc98LayoutDisplayName,
  getPc98LayoutHint,
  isPc98MatrixKeyCode,
  mapKeyboardCodeToPc98Matrix,
  normalizePc98KeyboardLayout,
  PC98_KEYBOARD_COLS,
  PC98_KEYBOARD_ROWS,
  PC98_LAYOUT_TABLES,
  PC98_SCAN_CODE,
  writePressedCodesToPc98Matrix,
  type Pc98KeyboardLayoutId,
  type Pc98MatrixCoord,
} from "./pc98-keyboard.js";

export {
  getX68kLayoutDisplayName,
  getX68kLayoutHint,
  isX68kMatrixKeyCode,
  mapKeyboardCodeToX68kMatrix,
  normalizeX68kKeyboardLayout,
  writePressedCodesToX68kMatrix,
  X68K_KEYBOARD_COLS,
  X68K_KEYBOARD_ROWS,
  X68K_LAYOUT_TABLES,
  x68kMatrixToScanCode,
  x68kScanCodeToMatrix,
  type X68kKeyboardLayoutId,
  type X68kMatrixCoord,
} from "./x68k-keyboard.js";

export {
  DOS_KEYBOARD_COLS,
  DOS_KEYBOARD_ROWS,
  DOS_LAYOUT_TABLES,
  DOS_SCAN_CODE,
  getDosLayoutDisplayName,
  getDosLayoutHint,
  isDosMatrixKeyCode,
  mapKeyboardCodeToDosMatrix,
  normalizeDosKeyboardLayout,
  writePressedCodesToDosMatrix,
  type DosKeyboardLayoutId,
  type DosMatrixCoord,
} from "./dos-keyboard.js";

export {
  C64_GAMEPLAY_PASSTHROUGH_CODES,
  C64_KEY,
  C64_KEYBOARD_COLS,
  C64_KEYBOARD_ROWS,
  C64_LAYOUT_TABLES,
  C64_RESTORE_MATRIX_COL,
  C64_RESTORE_MATRIX_ROW,
  C64_SYSTEM_FLAG_RESTORE_NMI,
  getC64LayoutDisplayName,
  getC64LayoutHint,
  isC64MatrixKeyCode,
  mapKeyboardCodeToC64Matrix,
  normalizeC64KeyboardMode,
  writePressedCodesToC64Matrix,
  type C64KeyboardMode,
  type C64MatrixCoord,
} from "./c64-keyboard.js";

export {
  AMIGA_GAMEPLAY_PASSTHROUGH_CODES,
  AMIGA_KEYBOARD_COLS,
  AMIGA_KEYBOARD_ROWS,
  AMIGA_LAYOUT_TABLES,
  AMIGA_SCAN_CODE,
  amigaMatrixToScanCode,
  amigaScanCodeToMatrix,
  getAmigaLayoutDisplayName,
  getAmigaLayoutHint,
  isAmigaMatrixKeyCode,
  mapKeyboardCodeToAmigaMatrix,
  normalizeAmigaKeyboardLayout,
  writePressedCodesToAmigaMatrix,
  type AmigaKeyboardLayoutId,
  type AmigaMatrixCoord,
} from "./amiga-keyboard.js";

export {
  FMTOWNS_KEYBOARD_COLS,
  FMTOWNS_KEYBOARD_ROWS,
  FMTOWNS_LAYOUT_TABLES,
  FMTOWNS_SCAN_CODE,
  getFmTownsLayoutDisplayName,
  getFmTownsLayoutHint,
  isFmTownsMatrixKeyCode,
  mapKeyboardCodeToFmTownsMatrix,
  normalizeFmTownsKeyboardLayout,
  writePressedCodesToFmTownsMatrix,
  type FmTownsKeyboardLayoutId,
  type FmTownsMatrixCoord,
} from "./fmtowns-keyboard.js";

export interface PortKeyBindings {
  readonly portId: number;
  readonly label: string;
  readonly buttons: Record<string, string>; // ButtonName -> KeyboardEvent.code
}

export interface AnalogKeyBindings {
  up: string;
  down: string;
  left: string;
  right: string;
}

export interface InputBindingsSnapshot {
  readonly systemSlug: string;
  readonly ports: PortKeyBindings[];
  readonly analogDeadzone: number;
  readonly analogCircularityClamp?: boolean;
  readonly analogKeys?: AnalogKeyBindings;
  readonly keyboardLayout?: KeyboardLayoutId;
}

/**
 * Essential MSX gameplay/control keys forwarded into the MSX 11x8 keyboard matrix even when
 * full Keyboard Capture mode is OFF (so Space, Return/Enter, cursor arrows, F1..F4, and Escape
 * work out of the box for disk/action games like Ys II without interfering with letter joypad
 * bindings like KeyX/KeyZ or quick-save F5/F7).
 */
export const MSX_GAMEPLAY_PASSTHROUGH_CODES: ReadonlySet<string> = new Set([
  "Space",
  "Enter",
  "NumpadEnter",
  "ArrowUp",
  "ArrowDown",
  "ArrowLeft",
  "ArrowRight",
  "F1",
  "F2",
  "F3",
  "F4",
  "Escape",
]);

/**
 * Essential PC-8801 gameplay/control keys forwarded into the PC-8801 12x8 keyboard matrix
 * even when full Keyboard Capture mode is OFF (so Space, Return/Enter, arrows, Numpad
 * movement keys, Esc, and F1..F5 work out of the box without interfering with letter joypad
 * bindings).
 */
export const PC88_GAMEPLAY_PASSTHROUGH_CODES: ReadonlySet<string> = new Set([
  "Space",
  "Enter",
  "NumpadEnter",
  "ArrowUp",
  "ArrowDown",
  "ArrowLeft",
  "ArrowRight",
  "Escape",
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
  "Home",
  "PageUp",
  "PageDown",
  "Pause",
  "End",
]);

/**
 * Essential NEC PC-9801 / PC-9821 gameplay/control keys forwarded into the 16x8 scan-code
 * keyboard matrix even when full Keyboard Capture mode is OFF (preserving F5 passthrough,
 * Numpad 8-way controls, ROLL UP/DOWN, INS/DEL, HELP, STOP, Space, Return, and Esc without
 * clobbering letter joypad bindings like KeyZ/KeyX).
 */
export const PC98_GAMEPLAY_PASSTHROUGH_CODES: ReadonlySet<string> = new Set([
  "Space",
  "Enter",
  "NumpadEnter",
  "ArrowUp",
  "ArrowDown",
  "ArrowLeft",
  "ArrowRight",
  "Escape",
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
  "NumpadAdd",
  "NumpadSubtract",
  "NumpadMultiply",
  "NumpadDivide",
  "NumpadDecimal",
  "Home",
  "PageUp",
  "PageDown",
  "Insert",
  "Delete",
  "Help",
  "Pause",
  "End",
]);

/**
 * Essential Sharp X68000 / X68030 gameplay & boot keys forwarded into the X68000 scan-code
 * matrix even when full Keyboard Capture mode is OFF (Space, Return/Enter, arrows, Numpad,
 * Esc, OPT.1/OPT.2 via AltLeft/AltRight, Home, Roll Up/Down, Undo, Break, and F1..F4/F6/F8..F10
 * while keeping F5/F7 available for quick-save/load until Capture is enabled).
 */
export const X68K_GAMEPLAY_PASSTHROUGH_CODES: ReadonlySet<string> = new Set([
  "Space",
  "Enter",
  "NumpadEnter",
  "ArrowUp",
  "ArrowDown",
  "ArrowLeft",
  "ArrowRight",
  "Escape",
  "F1",
  "F2",
  "F3",
  "F4",
  "F6",
  "F8",
  "F9",
  "F10",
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
  "Home",
  "PageUp",
  "PageDown",
  "Pause",
  "End",
  "AltLeft",
  "AltRight",
]);

/**
 * Essential IBM PC / MS-DOS gameplay & control keys forwarded into the 16x8 XT/AT Set 1
 * keyboard matrix even when full Keyboard Capture mode is OFF (preserving Space, Return/Enter,
 * Arrows, Esc, F1..F5, Numpad, Ins/Del/Home/End/PgUp/PgDn, Ctrl/Alt without clobbering
 * letter gameport bindings or F6/F7 quick-save/load).
 */
export const DOS_GAMEPLAY_PASSTHROUGH_CODES: ReadonlySet<string> = new Set([
  "Space",
  "Enter",
  "NumpadEnter",
  "ArrowUp",
  "ArrowDown",
  "ArrowLeft",
  "ArrowRight",
  "Escape",
  "F1",
  "F2",
  "F3",
  "F4",
  "F5",
  "F8",
  "F9",
  "F10",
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
  "Insert",
  "Delete",
  "Home",
  "End",
  "PageUp",
  "PageDown",
  "ControlLeft",
  "ControlRight",
  "AltLeft",
  "AltRight",
]);

/**
 * Essential Fujitsu FM Towns gameplay & control keys forwarded into the 16x8 keyboard matrix
 * even when full Keyboard Capture mode is OFF.
 */
export const FMTOWNS_GAMEPLAY_PASSTHROUGH_CODES: ReadonlySet<string> = new Set([
  "Space",
  "Enter",
  "NumpadEnter",
  "ArrowUp",
  "ArrowDown",
  "ArrowLeft",
  "ArrowRight",
  "Escape",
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
  "Home",
  "PageUp",
  "PageDown",
  "Insert",
  "Delete",
  "Pause",
  "End",
]);

const DEFAULT_P1_KEYS: Record<string, string> = {
  UP: "ArrowUp",
  DOWN: "ArrowDown",
  LEFT: "ArrowLeft",
  RIGHT: "ArrowRight",
  B: "KeyZ",
  A: "KeyX",
  Y: "KeyA",
  X: "KeyS",
  L: "KeyQ",
  R: "KeyE",
  L1: "KeyQ",
  R1: "KeyE",
  L2: "Digit1",
  R2: "Digit3",
  L3: "Digit2",
  R3: "Digit4",
  C_UP: "KeyT",
  C_DOWN: "KeyG",
  C_LEFT: "KeyF",
  C_RIGHT: "KeyH",
  Z: "KeyC",
  MODE: "KeyV",
  SELECT: "ShiftRight",
  START: "Enter",
  RUN: "Enter",
  I: "KeyX",
  II: "KeyZ",
  III: "KeyS",
  IV: "KeyA",
  V: "KeyQ",
  VI: "KeyE",
  N: "KeyS",
  S: "KeyZ",
  E: "KeyX",
  W: "KeyA",
  HOME: "KeyH",
  HOLD: "KeyO",
  LID: "KeyL",
  C: "KeyC",
  "1": "KeyZ",
  "2": "KeyX",
  PAUSE: "Enter",
};

const MD_P1_KEYS: Record<string, string> = {
  UP: "ArrowUp",
  DOWN: "ArrowDown",
  LEFT: "ArrowLeft",
  RIGHT: "ArrowRight",
  A: "KeyZ",
  B: "KeyX",
  C: "KeyC",
  X: "KeyA",
  Y: "KeyS",
  Z: "KeyD",
  START: "Enter",
  MODE: "ShiftRight",
};

const MD_P2_KEYS: Record<string, string> = {
  UP: "KeyI",
  DOWN: "KeyK",
  LEFT: "KeyJ",
  RIGHT: "KeyL",
  A: "KeyU",
  B: "KeyO",
  C: "KeyP",
  X: "Digit7",
  Y: "Digit8",
  Z: "Digit9",
  START: "KeyM",
  MODE: "KeyN",
};

const N64_P1_KEYS: Record<string, string> = {
  UP: "ArrowUp",
  DOWN: "ArrowDown",
  LEFT: "ArrowLeft",
  RIGHT: "ArrowRight",
  A: "KeyX",
  B: "KeyZ",
  Z: "KeyC",
  L: "KeyQ",
  R: "KeyE",
  START: "Enter",
  C_UP: "KeyT",
  C_DOWN: "KeyG",
  C_LEFT: "KeyF",
  C_RIGHT: "KeyH",
};

const N64_P2_KEYS: Record<string, string> = {
  UP: "KeyI",
  DOWN: "KeyK",
  LEFT: "KeyJ",
  RIGHT: "KeyL",
  A: "KeyO",
  B: "KeyU",
  Z: "BracketLeft",
  L: "Digit7",
  R: "Digit9",
  START: "KeyM",
  C_UP: "Numpad8",
  C_DOWN: "Numpad5",
  C_LEFT: "Numpad4",
  C_RIGHT: "Numpad6",
};

const N64_ANALOG_KEYS: AnalogKeyBindings = {
  up: "KeyW",
  down: "KeyS",
  left: "KeyA",
  right: "KeyD",
};

const DC_P1_KEYS: Record<string, string> = {
  UP: "ArrowUp",
  DOWN: "ArrowDown",
  LEFT: "ArrowLeft",
  RIGHT: "ArrowRight",
  A: "KeyX",
  B: "KeyZ",
  X: "KeyC",
  Y: "KeyV",
  L: "KeyQ",
  R: "KeyE",
  START: "Enter",
};

const DC_P2_KEYS: Record<string, string> = {
  UP: "KeyI",
  DOWN: "KeyK",
  LEFT: "KeyJ",
  RIGHT: "KeyL",
  A: "KeyO",
  B: "KeyU",
  X: "KeyP",
  Y: "BracketLeft",
  L: "Digit7",
  R: "Digit9",
  START: "KeyM",
};

const DC_ANALOG_KEYS: AnalogKeyBindings = {
  up: "KeyW",
  down: "KeyS",
  left: "KeyA",
  right: "KeyD",
};

const SATURN_P1_KEYS: Record<string, string> = {
  UP: "ArrowUp",
  DOWN: "ArrowDown",
  LEFT: "ArrowLeft",
  RIGHT: "ArrowRight",
  A: "KeyZ",
  B: "KeyX",
  C: "KeyC",
  X: "KeyF",
  Y: "KeyG",
  Z: "KeyH",
  L: "KeyQ",
  R: "KeyE",
  START: "Enter",
};

const SATURN_P2_KEYS: Record<string, string> = {
  UP: "KeyI",
  DOWN: "KeyK",
  LEFT: "KeyJ",
  RIGHT: "KeyL",
  A: "KeyU",
  B: "KeyO",
  C: "KeyP",
  X: "Digit7",
  Y: "Digit8",
  Z: "Digit9",
  L: "BracketLeft",
  R: "BracketRight",
  START: "KeyM",
};

const SATURN_ANALOG_KEYS: AnalogKeyBindings = {
  up: "KeyW",
  down: "KeyS",
  left: "KeyA",
  right: "KeyD",
};

const NEOGEO_P1_KEYS: Record<string, string> = {
  UP: "ArrowUp",
  DOWN: "ArrowDown",
  LEFT: "ArrowLeft",
  RIGHT: "ArrowRight",
  A: "KeyZ",
  B: "KeyX",
  C: "KeyC",
  D: "KeyV",
  START: "Enter",
  SELECT: "ShiftRight",
  COIN: "Digit5",
  SERVICE: "Digit0",
  TEST: "F2",
};

const NEOGEO_P2_KEYS: Record<string, string> = {
  UP: "KeyI",
  DOWN: "KeyK",
  LEFT: "KeyJ",
  RIGHT: "KeyL",
  A: "KeyU",
  B: "KeyO",
  C: "KeyP",
  D: "BracketLeft",
  START: "KeyM",
  SELECT: "KeyN",
  COIN: "Digit6",
};

const CPS_P1_KEYS: Record<string, string> = {
  UP: "ArrowUp",
  DOWN: "ArrowDown",
  LEFT: "ArrowLeft",
  RIGHT: "ArrowRight",
  LP: "KeyA",
  MP: "KeyS",
  HP: "KeyD",
  LK: "KeyZ",
  MK: "KeyX",
  HK: "KeyC",
  START: "Enter",
  COIN: "Digit5",
  SERVICE: "Digit0",
  TEST: "F2",
};

const CPS_P2_KEYS: Record<string, string> = {
  UP: "KeyI",
  DOWN: "KeyK",
  LEFT: "KeyJ",
  RIGHT: "KeyL",
  LP: "Digit7",
  MP: "Digit8",
  HP: "Digit9",
  LK: "KeyU",
  MK: "KeyO",
  HK: "KeyP",
  START: "KeyM",
  COIN: "Digit6",
};

const WS_P1_KEYS: Record<string, string> = {
  X1: "ArrowUp",
  X2: "ArrowRight",
  X3: "ArrowDown",
  X4: "ArrowLeft",
  Y1: "KeyW",
  Y2: "KeyD",
  Y3: "KeyS",
  Y4: "KeyA",
  A: "KeyX",
  B: "KeyZ",
  START: "Enter",
};

const NGP_P1_KEYS: Record<string, string> = {
  UP: "ArrowUp",
  DOWN: "ArrowDown",
  LEFT: "ArrowLeft",
  RIGHT: "ArrowRight",
  A: "KeyZ",
  B: "KeyX",
  OPTION: "Enter",
};

const VB_P1_KEYS: Record<string, string> = {
  L_UP: "KeyW",
  L_DOWN: "KeyS",
  L_LEFT: "KeyA",
  L_RIGHT: "KeyD",
  R_UP: "ArrowUp",
  R_DOWN: "ArrowDown",
  R_LEFT: "ArrowLeft",
  R_RIGHT: "ArrowRight",
  A: "KeyX",
  B: "KeyZ",
  L: "KeyQ",
  R: "KeyE",
  START: "Enter",
  SELECT: "ShiftRight",
};

const DOS_P1_KEYS: Record<string, string> = {
  UP: "ArrowUp",
  DOWN: "ArrowDown",
  LEFT: "ArrowLeft",
  RIGHT: "ArrowRight",
  A: "KeyZ",
  B: "KeyX",
  X: "KeyA",
  Y: "KeyS",
  START: "Enter",
};

const DOS_P2_KEYS: Record<string, string> = {
  UP: "KeyI",
  DOWN: "KeyK",
  LEFT: "KeyJ",
  RIGHT: "KeyL",
  A: "KeyU",
  B: "KeyO",
};

const DOS_ANALOG_KEYS: AnalogKeyBindings = {
  up: "KeyW",
  down: "KeyS",
  left: "KeyA",
  right: "KeyD",
};

const FMTOWNS_P1_KEYS: Record<string, string> = {
  UP: "ArrowUp",
  DOWN: "ArrowDown",
  LEFT: "ArrowLeft",
  RIGHT: "ArrowRight",
  A: "KeyZ",
  B: "KeyX",
  C: "KeyC",
  X: "KeyA",
  Y: "KeyS",
  Z: "KeyD",
  SELECT: "ShiftRight",
  RUN: "Enter",
};

const FMTOWNS_P2_KEYS: Record<string, string> = {
  UP: "KeyI",
  DOWN: "KeyK",
  LEFT: "KeyJ",
  RIGHT: "KeyL",
  A: "KeyU",
  B: "KeyO",
  C: "KeyP",
  X: "Digit7",
  Y: "Digit8",
  Z: "Digit9",
  SELECT: "KeyN",
  RUN: "KeyM",
};

const COLECO_P1_KEYS: Record<string, string> = {
  UP: "ArrowUp",
  DOWN: "ArrowDown",
  LEFT: "ArrowLeft",
  RIGHT: "ArrowRight",
  FIRE_L: "KeyZ",
  FIRE_R: "KeyX",
  FIRE_PURPLE: "KeyA",
  FIRE_BLUE: "KeyS",
  KEY_0: "Digit0",
  KEY_1: "Digit1",
  KEY_2: "Digit2",
  KEY_3: "Digit3",
  KEY_4: "Digit4",
  KEY_5: "Digit5",
  KEY_6: "Digit6",
  KEY_7: "Digit7",
  KEY_8: "Digit8",
  KEY_9: "Digit9",
  KEY_STAR: "Minus",
  KEY_HASH: "Equal",
};

const COLECO_P2_KEYS: Record<string, string> = {
  UP: "KeyI",
  DOWN: "KeyK",
  LEFT: "KeyJ",
  RIGHT: "KeyL",
  FIRE_L: "KeyU",
  FIRE_R: "KeyO",
  FIRE_PURPLE: "KeyY",
  FIRE_BLUE: "KeyP",
  KEY_0: "Numpad0",
  KEY_1: "Numpad1",
  KEY_2: "Numpad2",
  KEY_3: "Numpad3",
  KEY_4: "Numpad4",
  KEY_5: "Numpad5",
  KEY_6: "Numpad6",
  KEY_7: "Numpad7",
  KEY_8: "Numpad8",
  KEY_9: "Numpad9",
  KEY_STAR: "NumpadMultiply",
  KEY_HASH: "NumpadDivide",
};

const ATARI_P1_KEYS: Record<string, string> = {
  UP: "ArrowUp",
  DOWN: "ArrowDown",
  LEFT: "ArrowLeft",
  RIGHT: "ArrowRight",
  A: "KeyZ",
  B: "KeyX",
  SELECT: "ShiftRight",
  START: "Enter",
};

const ATARI_P2_KEYS: Record<string, string> = {
  UP: "KeyI",
  DOWN: "KeyK",
  LEFT: "KeyJ",
  RIGHT: "KeyL",
  A: "KeyU",
  B: "KeyO",
};

const ATARI_PADDLE_KEYS: AnalogKeyBindings = {
  up: "KeyW",
  down: "KeyS",
  left: "KeyA",
  right: "KeyD",
};

const LYNX_P1_KEYS: Record<string, string> = {
  UP: "ArrowUp",
  DOWN: "ArrowDown",
  LEFT: "ArrowLeft",
  RIGHT: "ArrowRight",
  A: "KeyX",
  B: "KeyZ",
  OPT1: "KeyQ",
  OPT2: "KeyE",
  PAUSE: "Enter",
};

const DEFAULT_ANALOG_KEYS: AnalogKeyBindings = {
  up: "KeyI",
  down: "KeyK",
  left: "KeyJ",
  right: "KeyL",
};

const DEFAULT_P2_KEYS: Record<string, string> = {
  UP: "KeyI",
  DOWN: "KeyK",
  LEFT: "KeyJ",
  RIGHT: "KeyL",
  B: "KeyU",
  A: "KeyO",
  Y: "KeyY",
  X: "KeyP",
  L: "Digit7",
  R: "Digit9",
  L1: "Digit7",
  R1: "Digit9",
  L2: "Digit6",
  R2: "Digit0",
  L3: "Digit8",
  R3: "Minus",
  Z: "BracketLeft",
  MODE: "BracketRight",
  SELECT: "KeyN",
  START: "KeyM",
  RUN: "KeyM",
  I: "KeyO",
  II: "KeyU",
  III: "KeyP",
  IV: "KeyY",
  V: "Digit7",
  VI: "Digit9",
  C: "KeyP",
  "1": "KeyU",
  "2": "KeyO",
  PAUSE: "KeyM",
};

// Standard W3C Gamepad button index mapping (https://w3c.github.io/gamepad/#remapping)
// plus extended slots 17..22 for Mode / Z / C-buttons when exposed by controllers.
// Note: On Sega Saturn (`slug === "saturn"`), standard 16-button Xbox/PlayStation W3C pads
// remap shoulders/triggers ergonomically so all 6 face buttons + L/R + analog LT/RT work
// simultaneously without needing extended slots 18/22:
//   - buttons[0..3] (South/East/West/North) -> A / B / X / Y
//   - buttons[5] (R1/RB) -> C (C_RIGHT, bit 22)
//   - buttons[4] (L1/LB) -> Z (bit 23)
//   - buttons[6] (L2/LT) -> L shoulder (bit 8) + 3D Pad analog LT (axis 4)
//   - buttons[7] (R2/RT) -> R shoulder (bit 9) + 3D Pad analog RT (axis 5)
//   - buttons[9] -> START; buttons[12..15] -> D-Pad; extended buttons[18]/[22] still map Z/C.
const GAMEPAD_STANDARD_BUTTONS: ReadonlyArray<readonly [number, string]> = [
  [0, "A"],
  [1, "B"],
  [2, "X"],
  [3, "Y"],
  [4, "L"],
  [5, "R"],
  [6, "L2"],
  [7, "R2"],
  [8, "SELECT"],
  [9, "START"],
  [10, "L3"],
  [11, "R3"],
  [12, "UP"],
  [13, "DOWN"],
  [14, "LEFT"],
  [15, "RIGHT"],
  [16, "HOME"],
  [17, "MODE"],
  [18, "Z"],
  [19, "C_UP"],
  [20, "C_DOWN"],
  [21, "C_LEFT"],
  [22, "C_RIGHT"],
];

export function buildDefaultBindings(descriptor: SystemDescriptor): InputBindingsSnapshot {
  const ports: PortKeyBindings[] = [];
  let gamepadIndex = 0;
  for (const port of descriptor.inputPorts) {
    if (port.device.kind !== "gamepad") continue;
    const defaults =
      descriptor.slug === "md" || descriptor.slug === "32x" || descriptor.slug === "mcd"
        ? gamepadIndex === 0
          ? MD_P1_KEYS
          : gamepadIndex === 1
            ? MD_P2_KEYS
            : {}
        : descriptor.slug === "dos"
          ? gamepadIndex === 0
            ? DOS_P1_KEYS
            : gamepadIndex === 1
              ? DOS_P2_KEYS
              : {}
          : descriptor.slug === "fmtowns"
            ? gamepadIndex === 0
              ? FMTOWNS_P1_KEYS
              : gamepadIndex === 1
                ? FMTOWNS_P2_KEYS
                : {}
        : descriptor.slug === "saturn"
          ? gamepadIndex === 0
            ? SATURN_P1_KEYS
            : gamepadIndex === 1
              ? SATURN_P2_KEYS
              : {}
          : descriptor.slug === "neogeo"
            ? gamepadIndex === 0
              ? NEOGEO_P1_KEYS
              : gamepadIndex === 1
                ? NEOGEO_P2_KEYS
                : {}
            : descriptor.slug === "cps"
              ? gamepadIndex === 0
                ? CPS_P1_KEYS
                : gamepadIndex === 1
                  ? CPS_P2_KEYS
                  : {}
              : descriptor.slug === "ws"
                ? gamepadIndex === 0
                  ? WS_P1_KEYS
                  : {}
                : descriptor.slug === "ngp"
                  ? gamepadIndex === 0
                    ? NGP_P1_KEYS
                    : {}
                  : descriptor.slug === "vb"
                    ? gamepadIndex === 0
                      ? VB_P1_KEYS
                      : {}
                    : descriptor.slug === "coleco"
                      ? gamepadIndex === 0
                        ? COLECO_P1_KEYS
                        : gamepadIndex === 1
                          ? COLECO_P2_KEYS
                          : {}
                      : descriptor.slug === "atari"
                        ? gamepadIndex === 0
                          ? ATARI_P1_KEYS
                          : gamepadIndex === 1
                            ? ATARI_P2_KEYS
                            : {}
                        : descriptor.slug === "lynx"
                          ? gamepadIndex === 0
                            ? LYNX_P1_KEYS
                            : {}
                          : descriptor.slug === "n64"
            ? gamepadIndex === 0
              ? N64_P1_KEYS
              : gamepadIndex === 1
                ? N64_P2_KEYS
                : {}
            : descriptor.slug === "dc"
              ? gamepadIndex === 0
                ? DC_P1_KEYS
                : gamepadIndex === 1
                  ? DC_P2_KEYS
                  : {}
              : gamepadIndex === 0
                ? DEFAULT_P1_KEYS
                : gamepadIndex === 1
                  ? DEFAULT_P2_KEYS
                  : {};
    const buttons: Record<string, string> = {};
    for (const btn of port.device.buttons) {
      buttons[btn] = defaults[btn] ?? "";
    }
    ports.push({
      portId: port.portId,
      label: port.label,
      buttons,
    });
    gamepadIndex++;
  }
  const hasAxes = descriptor.inputPorts.some(
    (p) => p.device.kind === "gamepad" && p.device.axes.length >= 2,
  );
  const defaultAnalog =
    descriptor.slug === "n64"
      ? N64_ANALOG_KEYS
      : descriptor.slug === "dc"
        ? DC_ANALOG_KEYS
        : descriptor.slug === "saturn"
          ? SATURN_ANALOG_KEYS
          : descriptor.slug === "dos"
            ? DOS_ANALOG_KEYS
            : descriptor.slug === "atari"
              ? ATARI_PADDLE_KEYS
              : DEFAULT_ANALOG_KEYS;
  return {
    systemSlug: descriptor.slug,
    ports,
    analogDeadzone: 0.15,
    analogCircularityClamp: true,
    ...(hasAxes ? { analogKeys: { ...defaultAnalog } } : {}),
  };
}

/**
 * Applies radial deadzone and optional circularity clamping to normalized 2-axis stick input
 * (`x, y in [-1, 1]`), returning signed 16-bit `InputFrame` axis coordinates (`[-32768, 32767]`).
 */
export function applyAnalogDeadzone(
  x: number,
  y: number,
  deadzone = 0.15,
  circularityClamp = true,
): readonly [number, number] {
  const safeDz = Math.max(0, Math.min(0.95, Number.isFinite(deadzone) ? deadzone : 0.15));
  const rawX = Number.isFinite(x) ? x : 0;
  const rawY = Number.isFinite(y) ? y : 0;
  const mag = Math.hypot(rawX, rawY);
  if (mag < safeDz || mag === 0) return [0, 0];

  let nx: number;
  let ny: number;
  if (circularityClamp) {
    const clampedMag = Math.min(1, mag);
    const scaled = (clampedMag - safeDz) / Math.max(0.001, 1 - safeDz);
    nx = (rawX / mag) * scaled;
    ny = (rawY / mag) * scaled;
  } else {
    const scaled = (mag - safeDz) / Math.max(0.001, 1 - safeDz);
    nx = Math.max(-1, Math.min(1, (rawX / mag) * scaled));
    ny = Math.max(-1, Math.min(1, (rawY / mag) * scaled));
  }

  return [
    Math.max(-32768, Math.min(32767, Math.round(nx * 32767))),
    Math.max(-32768, Math.min(32767, Math.round(ny * 32767))),
  ];
}

/**
 * Applies radial deadzone and N64 octagonal-gate clamping (`|x| <= 1`, `|y| <= 1`,
 * `|x| + |y| <= Math.SQRT2`) to normalized 2-axis stick input (`x, y in [-1, 1]`),
 * returning signed 16-bit `InputFrame` axis coordinates (`[-32768, 32767]`).
 * Cardinal axes reach `±32767` while 45° diagonals clamp cleanly to `±23170` (`~0.7071`).
 */
export function clampN64OctagonalGate(
  x: number,
  y: number,
  deadzone = 0.15,
): readonly [number, number] {
  const safeDz = Math.max(0, Math.min(0.95, Number.isFinite(deadzone) ? deadzone : 0.15));
  const rawX = Number.isFinite(x) ? x : 0;
  const rawY = Number.isFinite(y) ? y : 0;
  const mag = Math.hypot(rawX, rawY);
  if (mag <= safeDz || mag === 0) return [0, 0];

  const absX = Math.abs(rawX);
  const absY = Math.abs(rawY);
  const octNorm = Math.max(absX, absY, (absX + absY) / Math.SQRT2);
  const rBound = octNorm > 0 ? mag / octNorm : 1;
  const clampedMag = Math.min(mag, rBound);
  const denom = Math.max(0.001, rBound - safeDz);
  const scaledMag = ((clampedMag - safeDz) / denom) * rBound;

  const nx = Math.max(-1, Math.min(1, (rawX / mag) * scaledMag));
  const ny = Math.max(-1, Math.min(1, (rawY / mag) * scaledMag));

  return [
    Math.max(-32768, Math.min(32767, Math.round(nx * 32767))),
    Math.max(-32768, Math.min(32767, Math.round(ny * 32767))),
  ];
}

/** Converts a signed 16-bit `InputFrame` axis (`-32768..32767`) to N64 hardware signed 8-bit stick range (`-85..85` default). */
export function analogAxisToN64I8(axisI16: number, maxRange = 85): number {
  const clamped = Math.max(-32768, Math.min(32767, axisI16 | 0));
  const safeMax = Math.max(1, Math.min(127, Math.round(maxRange)));
  const scaled = Math.round((clamped / 32767) * safeMax);
  return Math.max(-128, Math.min(127, scaled));
}

/** Converts a normalized analog trigger value (`[0, 1]`) into signed 16-bit `InputFrame` axis (`0..32767`). */
export function analogTriggerToI16(value: number): number {
  if (!Number.isFinite(value) || value <= 0) return 0;
  if (value >= 1) return 32767;
  return Math.round(value * 32767);
}

/** Converts a signed 16-bit `InputFrame` axis (`-32768..32767`) to PSP 8-bit `sceCtrl` axis (`0..255`, center `128`). */
export function analogAxisToPspU8(axisI16: number): number {
  const clamped = Math.max(-32768, Math.min(32767, axisI16 | 0));
  return Math.max(0, Math.min(255, Math.round(((clamped + 32768) / 65535) * 255)));
}

/** Converts a signed 16-bit `InputFrame` axis (`-32768..32767`) to Dreamcast Maple 8-bit stick axis (`0..255`, center `128`). */
export function analogAxisToDcU8(axisI16: number): number {
  return analogAxisToPspU8(axisI16);
}

/** Converts a signed 16-bit `InputFrame` trigger axis (`0..32767`) to Dreamcast Maple 8-bit analog trigger (`0..255`). */
export function analogTriggerToDcU8(triggerI16: number): number {
  const clamped = Math.max(0, Math.min(32767, triggerI16 | 0));
  return Math.max(0, Math.min(255, Math.round((clamped / 32767) * 255)));
}

/** Converts a signed 16-bit `InputFrame` axis (`-32768..32767`) to Saturn 3D Control Pad SMPC 8-bit axis (`0..255`, center `128`). */
export function analogAxisToSaturnU8(axisI16: number): number {
  return analogAxisToPspU8(axisI16);
}

/** Converts a signed 16-bit `InputFrame` trigger axis (`0..32767`) to Saturn 3D Control Pad SMPC 8-bit analog trigger (`0..255`). */
export function analogTriggerToSaturnU8(triggerI16: number): number {
  return analogTriggerToDcU8(triggerI16);
}

export interface DualRumbleEffectParams {
  readonly startDelay: number;
  readonly duration: number;
  readonly strongMagnitude: number;
  readonly weakMagnitude: number;
}

export interface GamepadHapticActuatorLike {
  readonly type?: string;
  playEffect?(type: "dual-rumble", params: DualRumbleEffectParams): Promise<unknown> | unknown;
  reset?(): Promise<unknown> | unknown;
}

export interface GamepadLike {
  readonly buttons: ReadonlyArray<{ readonly pressed: boolean; readonly value: number }>;
  readonly axes: ReadonlyArray<number>;
  readonly vibrationActuator?: GamepadHapticActuatorLike | null;
}

function getHostGamepads(
  gamepadsOverride?: ReadonlyArray<GamepadLike | null>,
): GamepadLike[] {
  const raw =
    gamepadsOverride ??
    (typeof navigator !== "undefined" && typeof navigator.getGamepads === "function"
      ? (navigator.getGamepads() as ReadonlyArray<GamepadLike | null>)
      : []);
  const connected: GamepadLike[] = [];
  for (let i = 0; i < raw.length && connected.length < INPUT_PORT_COUNT; i++) {
    const gp = raw[i];
    if (gp) connected.push(gp);
  }
  return connected;
}

/**
 * Safe Web Gamepad dual-rumble haptic actuator dispatcher for up to 4 local ports.
 * Invokes `gamepad.vibrationActuator.playEffect("dual-rumble", ...)` only when non-zero rumble
 * changes (or needs sustained refresh), and silently no-ops in browsers/Node environments
 * without `vibrationActuator`.
 */
export class GamepadRumbleController {
  private readonly lastRumble: RumbleState = createZeroRumbleState();
  private readonly lastDispatchedMs: [number, number, number, number] = [0, 0, 0, 0];
  private readonly durationMs: number;
  private readonly refreshIntervalMs: number;

  constructor(durationMs = 200, refreshIntervalMs = 150) {
    this.durationMs = Math.max(16, durationMs | 0);
    this.refreshIntervalMs = Math.max(16, Math.min(this.durationMs, refreshIntervalMs | 0));
  }

  applyRumble(
    rumble: RumbleState,
    gamepadsOverride?: ReadonlyArray<GamepadLike | null>,
    nowMs = typeof performance !== "undefined" ? performance.now() : Date.now(),
  ): number {
    const connected = getHostGamepads(gamepadsOverride);
    let dispatched = 0;

    for (let port = 0; port < INPUT_PORT_COUNT; port++) {
      const pair = rumble[port];
      const low = Math.max(0, Math.min(255, Math.round(pair?.[0] ?? 0)));
      const high = Math.max(0, Math.min(255, Math.round(pair?.[1] ?? 0)));
      const prev = this.lastRumble[port]!;
      const changed = prev[0] !== low || prev[1] !== high;
      const isNonZero = low > 0 || high > 0;
      const needsRefresh =
        isNonZero &&
        !changed &&
        nowMs - this.lastDispatchedMs[port]! >= this.refreshIntervalMs;

      if (!changed && !needsRefresh) {
        continue;
      }

      prev[0] = low;
      prev[1] = high;

      const actuator = connected[port]?.vibrationActuator;
      if (!actuator) {
        continue;
      }

      if (isNonZero) {
        if (typeof actuator.playEffect !== "function") continue;
        this.lastDispatchedMs[port] = nowMs;
        try {
          const result = actuator.playEffect("dual-rumble", {
            startDelay: 0,
            duration: this.durationMs,
            strongMagnitude: low / 255,
            weakMagnitude: high / 255,
          });
          if (result && typeof (result as PromiseLike<unknown>).then === "function") {
            void Promise.resolve(result).catch(() => {});
          }
          dispatched++;
        } catch {
          // Guard against unsupported browser haptic implementations
        }
      } else {
        this.lastDispatchedMs[port] = 0;
        try {
          let result: unknown;
          if (typeof actuator.reset === "function") {
            result = actuator.reset();
            dispatched++;
          } else if (typeof actuator.playEffect === "function") {
            result = actuator.playEffect("dual-rumble", {
              startDelay: 0,
              duration: 0,
              strongMagnitude: 0,
              weakMagnitude: 0,
            });
            dispatched++;
          }
          if (result && typeof (result as PromiseLike<unknown>).then === "function") {
            void Promise.resolve(result).catch(() => {});
          }
        } catch {
          // Guard against unsupported browser haptic implementations
        }
      }
    }

    return dispatched;
  }

  stopAll(gamepadsOverride?: ReadonlyArray<GamepadLike | null>): number {
    return this.applyRumble(createZeroRumbleState(), gamepadsOverride);
  }
}

export class InputManager {
  private descriptor: SystemDescriptor;
  private bindings: InputBindingsSnapshot;
  private readonly pressedKeys = new Set<string>();
  private readonly pressedKeyChars = new Map<string, string>();
  private virtualPad0Mask = 0;
  private virtualAxis0X = 0;
  private virtualAxis0Y = 0;
  private virtualAxis0RX = 0;
  private virtualAxis0RY = 0;
  private virtualTrigger0L = 0;
  private virtualTrigger0R = 0;
  private pointerX = 0;
  private pointerY = 0;
  private pointerButtons = 0;
  private pointerDisplayId = 1;
  private mouseLocked = false;
  private relativeDeltaX = 0;
  private relativeDeltaY = 0;
  private relativeMouseButtons = 0;
  private keyboardLayout: KeyboardLayoutId = "intl";
  private keyboardCaptureEnabled = false;
  private readonly manualMatrix = new Uint8Array(16);
  private micLevel = 0;
  private micFlags = 0;
  private lidClosed = false;
  private atariConsoleSwitches: AtariConsoleSwitches = { ...DEFAULT_ATARI_CONSOLE_SWITCHES };
  private atariMomentaryFlags = 0;
  private frameSeq = 0;

  private readonly frameState: InputFrameState = createEmptyInputFrame();
  private readonly packedBuffer = new Uint8Array(INPUT_FRAME_BYTES);
  private readonly rumbleController = new GamepadRumbleController();
  private readonly listeners = new Set<() => void>();
  private keyDownBound: ((ev: KeyboardEvent) => void) | null = null;
  private keyUpBound: ((ev: KeyboardEvent) => void) | null = null;
  private blurBound: (() => void) | null = null;
  private visibilityBound: (() => void) | null = null;

  constructor(descriptor: SystemDescriptor) {
    this.descriptor = descriptor;
    this.bindings = buildDefaultBindings(descriptor);
  }

  setDescriptor(descriptor: SystemDescriptor, savedBindings?: InputBindingsSnapshot | null): void {
    this.descriptor = descriptor;
    if (savedBindings && savedBindings.systemSlug === descriptor.slug) {
      const defaults = buildDefaultBindings(descriptor);
      this.bindings = {
        systemSlug: descriptor.slug,
        analogDeadzone: savedBindings.analogDeadzone,
        analogCircularityClamp:
          savedBindings.analogCircularityClamp ?? defaults.analogCircularityClamp ?? true,
        analogKeys: savedBindings.analogKeys
          ? { ...savedBindings.analogKeys }
          : defaults.analogKeys,
        keyboardLayout: savedBindings.keyboardLayout,
        ports: savedBindings.ports.map((p) => ({
          portId: p.portId,
          label: p.label,
          buttons: { ...p.buttons },
        })),
      };
      if (savedBindings.keyboardLayout) {
        this.keyboardLayout = savedBindings.keyboardLayout;
      }
    } else {
      this.bindings = buildDefaultBindings(descriptor);
    }
    this.virtualAxis0X = 0;
    this.virtualAxis0Y = 0;
    this.virtualAxis0RX = 0;
    this.virtualAxis0RY = 0;
    this.virtualTrigger0L = 0;
    this.virtualTrigger0R = 0;
    if (!this.hasKeyboardMatrix()) {
      this.keyboardCaptureEnabled = false;
      this.manualMatrix.fill(0);
    } else if (descriptor.slug === "pc88") {
      this.keyboardLayout = normalizePc88KeyboardLayout(this.keyboardLayout);
    } else if (descriptor.slug === "pc98") {
      this.keyboardLayout = normalizePc98KeyboardLayout(this.keyboardLayout);
    } else if (descriptor.slug === "x68k") {
      this.keyboardLayout = normalizeX68kKeyboardLayout(this.keyboardLayout);
    } else if (descriptor.slug === "dos") {
      this.keyboardLayout = normalizeDosKeyboardLayout(this.keyboardLayout);
    } else if (descriptor.slug === "fmtowns") {
      this.keyboardLayout = normalizeFmTownsKeyboardLayout(this.keyboardLayout);
    } else if (descriptor.slug === "c64") {
      this.keyboardLayout =
        normalizeC64KeyboardMode(this.keyboardLayout) === "symbolic" ? "jis" : "intl";
    } else if (descriptor.slug === "amiga") {
      this.keyboardLayout = normalizeAmigaKeyboardLayout(this.keyboardLayout);
    }
    if (!this.hasRelativePointer()) {
      this.mouseLocked = false;
      this.relativeDeltaX = 0;
      this.relativeDeltaY = 0;
      this.relativeMouseButtons = 0;
    }
    if (!this.hasAbsoluteTouch()) {
      this.pointerButtons = 0;
    }
    if (!this.hasMicrophone()) {
      this.micLevel = 0;
      this.micFlags = 0;
    }
    this.lidClosed = false;
    this.atariMomentaryFlags = 0;
    this.emitChange();
  }

  /** Sets latching Atari 2600/7800 console hardware switches (`BW_MODE`, `LEFT_DIFF_A`, `RIGHT_DIFF_A`). */
  setAtariConsoleSwitches(patch: Partial<AtariConsoleSwitches>): void {
    this.atariConsoleSwitches = {
      bwMode:
        typeof patch.bwMode === "boolean" ? patch.bwMode : this.atariConsoleSwitches.bwMode,
      leftDifficultyA:
        typeof patch.leftDifficultyA === "boolean"
          ? patch.leftDifficultyA
          : this.atariConsoleSwitches.leftDifficultyA,
      rightDifficultyA:
        typeof patch.rightDifficultyA === "boolean"
          ? patch.rightDifficultyA
          : this.atariConsoleSwitches.rightDifficultyA,
    };
    this.emitChange();
  }

  getAtariConsoleSwitches(): AtariConsoleSwitches {
    return { ...this.atariConsoleSwitches };
  }

  /** Sets or clears a momentary Atari console switch (`RESET`, `SELECT`, `PAUSE_7800`). */
  setAtariMomentarySwitch(
    flag: "reset" | "select" | "pause7800",
    pressed: boolean,
  ): void {
    const bit =
      flag === "reset"
        ? ATARI_SYSTEM_FLAGS.RESET
        : flag === "select"
          ? ATARI_SYSTEM_FLAGS.SELECT
          : ATARI_SYSTEM_FLAGS.PAUSE_7800;
    this.atariMomentaryFlags = pressed
      ? (this.atariMomentaryFlags | bit) & 0x003f
      : (this.atariMomentaryFlags & ~bit) & 0x003f;
  }

  /** Computes the packed 6-bit Atari console switch bitmask (`0x003F`) for `InputFrame.systemFlags`. */
  getAtariSystemFlags(): number {
    let flags = this.atariMomentaryFlags & 0x003f;
    if (this.atariConsoleSwitches.bwMode) flags |= ATARI_SYSTEM_FLAGS.BW_MODE;
    if (this.atariConsoleSwitches.leftDifficultyA) flags |= ATARI_SYSTEM_FLAGS.LEFT_DIFF_A;
    if (this.atariConsoleSwitches.rightDifficultyA) flags |= ATARI_SYSTEM_FLAGS.RIGHT_DIFF_A;
    return flags & 0x003f;
  }

  getDescriptor(): SystemDescriptor {
    return this.descriptor;
  }

  getBindings(): InputBindingsSnapshot {
    return {
      ...this.bindings,
      ...(this.hasKeyboardMatrix() ? { keyboardLayout: this.keyboardLayout } : {}),
    };
  }

  hasKeyboardMatrix(): boolean {
    return this.descriptor.inputPorts.some((p) => p.device.kind === "keyboard-matrix");
  }

  hasRelativePointer(): boolean {
    return this.descriptor.inputPorts.some(
      (p) => p.device.kind === "pointer" && p.device.relative,
    );
  }

  hasAbsoluteTouch(): boolean {
    const absPort = this.descriptor.inputPorts.find(
      (p) => p.device.kind === "pointer" && !p.device.relative,
    );
    if (!absPort || absPort.device.kind !== "pointer") return false;
    const targetDisplayId = absPort.device.displayId;
    const display = this.descriptor.displays.find((d) => d.id === targetDisplayId);
    if (display && !display.touchCapable) return false;
    return true;
  }

  hasMicrophone(): boolean {
    return this.descriptor.inputPorts.some((p) => p.device.kind === "microphone");
  }

  hasAnalogStick(): boolean {
    return this.descriptor.inputPorts.some(
      (p) => p.device.kind === "gamepad" && p.device.axes.length >= 2,
    );
  }

  setAnalogCircularityClamp(enabled: boolean): void {
    this.bindings = {
      ...this.bindings,
      analogCircularityClamp: Boolean(enabled),
    };
    this.emitChange();
  }

  getAnalogCircularityClamp(): boolean {
    return this.bindings.analogCircularityClamp ?? true;
  }

  rebindAnalogKey(direction: keyof AnalogKeyBindings, code: string): void {
    const cur = this.bindings.analogKeys ?? { ...DEFAULT_ANALOG_KEYS };
    this.bindings = {
      ...this.bindings,
      analogKeys: {
        ...cur,
        [direction]: code,
      },
    };
    this.emitChange();
  }

  isLidClosed(): boolean {
    return this.lidClosed;
  }

  setLidClosed(closed: boolean): void {
    const next = Boolean(closed);
    if (this.lidClosed === next) return;
    this.lidClosed = next;
    this.emitChange();
  }

  getKeyboardLayout(): KeyboardLayoutId {
    return this.keyboardLayout;
  }

  setKeyboardLayout(layout: KeyboardLayoutId): void {
    if (this.keyboardLayout === layout) return;
    this.keyboardLayout = layout;
    this.bindings = { ...this.bindings, keyboardLayout: layout };
    this.emitChange();
  }

  isKeyboardCaptured(): boolean {
    return this.keyboardCaptureEnabled && this.hasKeyboardMatrix();
  }

  setKeyboardCapture(enabled: boolean): void {
    const next = enabled && this.hasKeyboardMatrix();
    if (this.keyboardCaptureEnabled === next) return;
    this.keyboardCaptureEnabled = next;
    if (!next) {
      this.pressedKeys.clear();
      this.manualMatrix.fill(0);
    }
    this.emitChange();
  }

  setMatrixKey(row: number, col: number, pressed: boolean): void {
    if (row < 0 || row >= 16 || col < 0 || col >= 8) return;
    const bit = 1 << col;
    if (pressed) {
      this.manualMatrix[row] = (this.manualMatrix[row] ?? 0) | bit;
    } else {
      this.manualMatrix[row] = (this.manualMatrix[row] ?? 0) & ~bit;
    }
  }

  clearMatrixKeys(): void {
    this.manualMatrix.fill(0);
  }

  isPointerLockActive(): boolean {
    return this.mouseLocked && this.hasRelativePointer();
  }

  setPointerLockActive(active: boolean): void {
    const next = active && this.hasRelativePointer();
    if (this.mouseLocked === next) return;
    this.mouseLocked = next;
    if (!next) {
      this.relativeDeltaX = 0;
      this.relativeDeltaY = 0;
      this.relativeMouseButtons = 0;
    }
    this.emitChange();
  }

  accumulateRelativePointerDelta(dx: number, dy: number): void {
    if (!Number.isFinite(dx) || !Number.isFinite(dy)) return;
    this.relativeDeltaX = Math.max(-32768, Math.min(32767, this.relativeDeltaX + dx));
    this.relativeDeltaY = Math.max(-32768, Math.min(32767, this.relativeDeltaY + dy));
  }

  setRelativePointerButtons(buttonsMask: number): void {
    this.relativeMouseButtons = buttonsMask & 0xff;
  }

  setRelativeMouseButton(button: "left" | "right" | "middle", pressed: boolean): void {
    const bit = button === "left" ? 1 : button === "right" ? 2 : 4;
    if (pressed) {
      this.relativeMouseButtons |= bit;
    } else {
      this.relativeMouseButtons &= ~bit;
    }
  }

  rebindKey(portId: number, button: string, code: string): void {
    const port = this.bindings.ports.find((p) => p.portId === portId);
    if (!port) return;
    port.buttons[button] = code;
    this.emitChange();
  }

  setAnalogDeadzone(deadzone: number): void {
    this.bindings = {
      ...this.bindings,
      analogDeadzone: Math.max(0, Math.min(0.5, deadzone)),
    };
    this.emitChange();
  }

  resetBindings(): void {
    this.bindings = buildDefaultBindings(this.descriptor);
    this.emitChange();
  }

  onChange(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  attachKeyboard(target: Window = window, docArg?: Document): () => void {
    const doc =
      docArg ??
      (target as Window & { document?: Document }).document ??
      (typeof document !== "undefined" ? document : undefined);
    const modifierCodes: ReadonlySet<string> = new Set([
      "ShiftLeft",
      "ShiftRight",
      "ControlLeft",
      "ControlRight",
      "AltLeft",
      "AltRight",
      "MetaLeft",
      "MetaRight",
    ]);
    const recordKeyChar = (ev: KeyboardEvent): void => {
      if (
        typeof ev.key === "string" &&
        ev.key.length === 1 &&
        !ev.ctrlKey &&
        !ev.metaKey &&
        (!ev.altKey ||
          this.pressedKeys.has("AltRight") ||
          Boolean(typeof ev.getModifierState === "function" && ev.getModifierState("AltGraph")))
      ) {
        this.pressedKeyChars.set(ev.code, ev.key);
      }
    };
    this.keyDownBound = (ev: KeyboardEvent) => {
      if (this.isEditableTarget(ev.target)) return;

      // Ctrl+Shift+K toggles keyboard-capture mode on systems with a KeyboardMatrix port
      if (
        this.hasKeyboardMatrix() &&
        ev.ctrlKey &&
        ev.shiftKey &&
        ev.code === "KeyK" &&
        !ev.repeat
      ) {
        ev.preventDefault();
        this.setKeyboardCapture(!this.keyboardCaptureEnabled);
        return;
      }

      // On Commodore 64, Alt+J is the host global Joystick Port 1/2 Swap shortcut handled by
      // app-shell.ts; suppress KeyJ here so it never leaks CBM+J (Capture ON) or P2 Left (Capture OFF).
      if (this.descriptor.slug === "c64" && ev.altKey && ev.code === "KeyJ") {
        ev.preventDefault();
        return;
      }

      if (this.keyboardCaptureEnabled && this.hasKeyboardMatrix()) {
        // Release keyboard capture cleanly so the user regains host/emulator shortcuts:
        // - PC-8801: Shift+Escape releases capture (plain Escape sends unshifted PC-88 ESC!)
        // - PC-8801 & PC-9801/PC-9821: Shift+Escape releases capture (plain Escape sends unshifted ESC!)
        // - Other matrix systems (MSX): plain Escape releases capture.
        if (
          this.descriptor.slug === "pc88" ||
          this.descriptor.slug === "pc98" ||
          this.descriptor.slug === "dos" ||
          this.descriptor.slug === "fmtowns" ||
          this.descriptor.slug === "c64" ||
          this.descriptor.slug === "amiga"
        ) {
          if (ev.code === "Escape" && ev.shiftKey) {
            ev.preventDefault();
            this.setKeyboardCapture(false);
            return;
          }
        } else if (ev.code === "Escape" && !ev.shiftKey) {
          ev.preventDefault();
          this.setKeyboardCapture(false);
          return;
        }
        const isMatrixCode =
          this.descriptor.slug === "pc98"
            ? isPc98MatrixKeyCode(ev.code, this.keyboardLayout)
            : this.descriptor.slug === "pc88"
              ? isPc88MatrixKeyCode(ev.code, this.keyboardLayout)
              : this.descriptor.slug === "x68k"
                ? isX68kMatrixKeyCode(ev.code, this.keyboardLayout)
                : this.descriptor.slug === "dos"
                  ? isDosMatrixKeyCode(ev.code, this.keyboardLayout)
                  : this.descriptor.slug === "fmtowns"
                    ? isFmTownsMatrixKeyCode(ev.code, this.keyboardLayout)
                    : this.descriptor.slug === "c64"
                      ? isC64MatrixKeyCode(ev.code, this.keyboardLayout)
                      : this.descriptor.slug === "amiga"
                        ? isAmigaMatrixKeyCode(ev.code, this.keyboardLayout)
                        : isMsxMatrixKeyCode(ev.code, this.keyboardLayout);
        if (isMatrixCode) {
          ev.preventDefault();
        }
        this.pressedKeys.add(ev.code);
        recordKeyChar(ev);
        return;
      }

      const passthroughCodes =
        this.descriptor.slug === "pc98"
          ? PC98_GAMEPLAY_PASSTHROUGH_CODES
          : this.descriptor.slug === "pc88"
            ? PC88_GAMEPLAY_PASSTHROUGH_CODES
            : this.descriptor.slug === "x68k"
              ? X68K_GAMEPLAY_PASSTHROUGH_CODES
              : this.descriptor.slug === "dos"
                ? DOS_GAMEPLAY_PASSTHROUGH_CODES
                : this.descriptor.slug === "fmtowns"
                  ? FMTOWNS_GAMEPLAY_PASSTHROUGH_CODES
                  : this.descriptor.slug === "c64"
                    ? C64_GAMEPLAY_PASSTHROUGH_CODES
                    : this.descriptor.slug === "amiga"
                      ? AMIGA_GAMEPLAY_PASSTHROUGH_CODES
                      : MSX_GAMEPLAY_PASSTHROUGH_CODES;
      if (
        this.isBoundCode(ev.code) ||
        (this.hasKeyboardMatrix() && passthroughCodes.has(ev.code))
      ) {
        ev.preventDefault();
      }
      this.pressedKeys.add(ev.code);
      recordKeyChar(ev);
    };
    this.keyUpBound = (ev: KeyboardEvent) => {
      this.pressedKeys.delete(ev.code);
      this.pressedKeyChars.delete(ev.code);
      if (ev.code === "MetaLeft" || ev.code === "MetaRight") {
        // macOS drops keyup events for non-modifier keys pressed while Cmd (Meta) is held,
        // which otherwise sticks guest keys (e.g. C64 CBM / Amiga LAMIGA/RAMIGA).
        for (const heldCode of Array.from(this.pressedKeys)) {
          if (!modifierCodes.has(heldCode)) {
            this.pressedKeys.delete(heldCode);
            this.pressedKeyChars.delete(heldCode);
          }
        }
      }
    };
    this.blurBound = () => {
      this.pressedKeys.clear();
      this.pressedKeyChars.clear();
      this.manualMatrix.fill(0);
      this.virtualPad0Mask = 0;
      this.virtualAxis0X = 0;
      this.virtualAxis0Y = 0;
      this.virtualAxis0RX = 0;
      this.virtualAxis0RY = 0;
      this.virtualTrigger0L = 0;
      this.virtualTrigger0R = 0;
      this.relativeDeltaX = 0;
      this.relativeDeltaY = 0;
      this.relativeMouseButtons = 0;
    };
    this.visibilityBound = () => {
      if (doc && (doc.visibilityState === "hidden" || doc.hidden)) {
        this.blurBound?.();
      }
    };
    target.addEventListener("keydown", this.keyDownBound);
    target.addEventListener("keyup", this.keyUpBound);
    target.addEventListener("blur", this.blurBound);
    if (doc && typeof doc.addEventListener === "function") {
      doc.addEventListener("visibilitychange", this.visibilityBound);
    }
    return () => {
      if (this.keyDownBound) target.removeEventListener("keydown", this.keyDownBound);
      if (this.keyUpBound) target.removeEventListener("keyup", this.keyUpBound);
      if (this.blurBound) target.removeEventListener("blur", this.blurBound);
      if (this.visibilityBound && doc && typeof doc.removeEventListener === "function") {
        doc.removeEventListener("visibilitychange", this.visibilityBound);
      }
    };
  }

  attachPointerLock(
    canvas: HTMLCanvasElement,
    doc: Document = document,
    win: Window = window,
  ): () => void {
    const onPointerLockChange = (): void => {
      this.setPointerLockActive(doc.pointerLockElement === canvas);
    };
    const onMouseMove = (ev: MouseEvent): void => {
      if (!this.mouseLocked || !this.hasRelativePointer()) return;
      this.accumulateRelativePointerDelta(ev.movementX, ev.movementY);
    };
    const onMouseDown = (ev: MouseEvent): void => {
      if (!this.mouseLocked || !this.hasRelativePointer()) return;
      if (ev.button === 0) {
        ev.preventDefault();
        this.setRelativeMouseButton("left", true);
      } else if (ev.button === 1) {
        ev.preventDefault();
        this.setRelativeMouseButton("middle", true);
      } else if (ev.button === 2) {
        ev.preventDefault();
        this.setRelativeMouseButton("right", true);
      }
    };
    const onMouseUp = (ev: MouseEvent): void => {
      if (!this.mouseLocked || !this.hasRelativePointer()) return;
      if (ev.button === 0) {
        this.setRelativeMouseButton("left", false);
      } else if (ev.button === 1) {
        this.setRelativeMouseButton("middle", false);
      } else if (ev.button === 2) {
        this.setRelativeMouseButton("right", false);
      }
    };
    const onContextMenu = (ev: MouseEvent): void => {
      if (this.mouseLocked && this.hasRelativePointer()) {
        ev.preventDefault();
      }
    };

    doc.addEventListener("pointerlockchange", onPointerLockChange);
    win.addEventListener("mousemove", onMouseMove);
    win.addEventListener("mousedown", onMouseDown);
    win.addEventListener("mouseup", onMouseUp);
    canvas.addEventListener("contextmenu", onContextMenu);

    return () => {
      doc.removeEventListener("pointerlockchange", onPointerLockChange);
      win.removeEventListener("mousemove", onMouseMove);
      win.removeEventListener("mousedown", onMouseDown);
      win.removeEventListener("mouseup", onMouseUp);
      canvas.removeEventListener("contextmenu", onContextMenu);
    };
  }

  setKeyState(code: string, pressed: boolean, key?: string): void {
    if (pressed) {
      this.pressedKeys.add(code);
      if (typeof key === "string" && key.length === 1) {
        this.pressedKeyChars.set(code, key);
      }
    } else {
      this.pressedKeys.delete(code);
      this.pressedKeyChars.delete(code);
    }
  }

  setVirtualButton(buttonName: string, pressed: boolean): void {
    const bit = padButtonBit(buttonName, this.descriptor.slug);
    if (bit === 0) return;
    if (pressed) {
      this.virtualPad0Mask |= bit;
    } else {
      this.virtualPad0Mask &= ~bit;
    }
  }

  setVirtualMask(mask: number): void {
    this.virtualPad0Mask = mask >>> 0;
  }

  setVirtualAnalog(x: number, y: number): void {
    const [ax, ay] =
      this.descriptor.slug === "n64"
        ? clampN64OctagonalGate(x, y, this.bindings.analogDeadzone)
        : applyAnalogDeadzone(
            x,
            y,
            this.bindings.analogDeadzone,
            this.bindings.analogCircularityClamp ?? true,
          );
    this.virtualAxis0X = ax;
    this.virtualAxis0Y = ay;
  }

  setVirtualRightAnalog(x: number, y: number): void {
    const [ax, ay] = applyAnalogDeadzone(
      x,
      y,
      this.bindings.analogDeadzone,
      this.bindings.analogCircularityClamp ?? true,
    );
    this.virtualAxis0RX = ax;
    this.virtualAxis0RY = ay;
  }

  /** Sets normalized analog triggers `[0, 1]` for virtual touch or test injection (`axes[LT/RT]`). */
  setVirtualTriggers(lt: number, rt: number): void {
    this.virtualTrigger0L = analogTriggerToI16(lt);
    this.virtualTrigger0R = analogTriggerToI16(rt);
  }

  setPointer(x: number, y: number, buttons: number, displayId?: number): void {
    this.pointerX = x | 0;
    this.pointerY = y | 0;
    this.pointerButtons = buttons & 0xff;
    if (displayId !== undefined) {
      this.pointerDisplayId = displayId & 0b11;
    }
  }

  /**
   * Sets absolute touch coordinates clamped strictly to the target touch-capable display bounds
   * (e.g. `0..255, 0..191` on NDS Display 1). Silently rejects touch activation when the target
   * display declares `touchCapable === false` (e.g. Dreamcast VMU `48x32` auxiliary LCD).
   */
  setAbsoluteTouch(x: number, y: number, active: boolean, displayId = 1): void {
    const targetDisplay = this.descriptor.displays.find((d) => d.id === displayId);
    if (targetDisplay && !targetDisplay.touchCapable) {
      this.pointerButtons = 0;
      return;
    }
    const maxX = Math.max(0, (targetDisplay?.maxWidth ?? 256) - 1);
    const maxY = Math.max(0, (targetDisplay?.maxHeight ?? 192) - 1);
    this.pointerX = Math.max(0, Math.min(maxX, Math.round(x)));
    this.pointerY = Math.max(0, Math.min(maxY, Math.round(y)));
    this.pointerButtons = active ? 1 : 0;
    this.pointerDisplayId = displayId & 0b11;
  }

  /**
   * Attaches pointer/touch event listeners to the emulator canvas to project coordinates through
   * the active dual-screen layout (`stacked` / `side-by-side` / `hybrid`) + hinge gap strictly
   * onto a touch-capable Display 1. Non-touch auxiliary LCDs (`touchCapable === false`) never
   * capture touch events.
   */
  attachAbsoluteTouch(
    canvas: HTMLCanvasElement,
    getCalibration: () => Pick<CalibrationConfig, "dualScreenLayout" | "hingeGapPx" | "integerScale">,
    getCanvasPixelSize?: () => { readonly width: number; readonly height: number },
    win: Window = window,
  ): () => void {
    let activePointerId: number | null = null;

    const project = (ev: PointerEvent, dragActive: boolean) => {
      const rect = canvas.getBoundingClientRect();
      const pixelSize = getCanvasPixelSize?.() ?? {
        width: Math.max(1, canvas.width || Math.round(rect.width)),
        height: Math.max(1, canvas.height || Math.round(rect.height)),
      };
      const primaryDisplay = this.descriptor.displays.find((d) => d.id === 0);
      const secondaryDisplay = this.descriptor.displays.find((d) => d.id === 1);
      return mapClientPointToDualScreenTouch(
        ev.clientX,
        ev.clientY,
        rect,
        pixelSize.width,
        pixelSize.height,
        getCalibration(),
        dragActive,
        secondaryDisplay,
        primaryDisplay,
      );
    };

    const onPointerDown = (ev: PointerEvent): void => {
      if (!this.hasAbsoluteTouch()) return;
      if (ev.pointerType === "mouse" && ev.button !== 0) return;
      const hit = project(ev, false);
      if (!hit.insideDisplay1) return;
      ev.preventDefault();
      activePointerId = ev.pointerId;
      canvas.setPointerCapture?.(ev.pointerId);
      this.setAbsoluteTouch(hit.x, hit.y, true, hit.displayId);
    };

    const onPointerMove = (ev: PointerEvent): void => {
      if (activePointerId === null || ev.pointerId !== activePointerId) return;
      if (!this.hasAbsoluteTouch()) return;
      const hit = project(ev, true);
      this.setAbsoluteTouch(hit.x, hit.y, true, hit.displayId);
    };

    const onPointerEnd = (ev: PointerEvent): void => {
      if (activePointerId === null || ev.pointerId !== activePointerId) return;
      activePointerId = null;
      this.setAbsoluteTouch(this.pointerX, this.pointerY, false, 1);
    };

    canvas.addEventListener("pointerdown", onPointerDown);
    win.addEventListener("pointermove", onPointerMove);
    win.addEventListener("pointerup", onPointerEnd);
    win.addEventListener("pointercancel", onPointerEnd);

    return () => {
      canvas.removeEventListener("pointerdown", onPointerDown);
      win.removeEventListener("pointermove", onPointerMove);
      win.removeEventListener("pointerup", onPointerEnd);
      win.removeEventListener("pointercancel", onPointerEnd);
      if (activePointerId !== null) {
        activePointerId = null;
        this.setAbsoluteTouch(this.pointerX, this.pointerY, false, 1);
      }
    };
  }

  setMicLevel(level: number): void {
    this.micLevel = Math.max(0, Math.min(255, level | 0));
    this.micFlags = this.micLevel > 0 ? MIC_FLAG.SYNTHETIC_BLOW : 0;
  }

  setMicState(level: number, flags: number): void {
    this.micLevel = Math.max(0, Math.min(255, level | 0));
    this.micFlags = flags & 0xff;
  }

  /**
   * Dispatches 4-player dual-rumble haptic feedback to connected Web Gamepads safely.
   */
  applyRumble(
    rumble: RumbleState,
    gamepadsOverride?: ReadonlyArray<GamepadLike | null>,
    nowMs?: number,
  ): number {
    return this.rumbleController.applyRumble(rumble, gamepadsOverride, nowMs);
  }

  /**
   * Stops any active haptic feedback across all 4 gamepad ports (e.g. pause / system switch).
   */
  stopAllRumble(gamepadsOverride?: ReadonlyArray<GamepadLike | null>): number {
    return this.rumbleController.stopAll(gamepadsOverride);
  }

  /**
   * Samples keyboard + up to 4 local Web Gamepads (6 axes + extended buttons) + virtual touch
   * controls and returns the packed 128-byte InputFrame buffer (zero allocations).
   */
  samplePacked(gamepadsOverride?: ReadonlyArray<GamepadLike | null>): Uint8Array {
    const padButtons: [number, number, number, number] = [this.virtualPad0Mask, 0, 0, 0];
    const padAxes = this.frameState.padAxes;
    for (let p = 0; p < INPUT_PORT_COUNT; p++) {
      const axes = padAxes[p]!;
      for (let a = 0; a < INPUT_AXES_PER_PORT; a++) {
        axes[a] = 0;
      }
    }
    padAxes[0][AXIS_INDEX.LX] = this.virtualAxis0X;
    padAxes[0][AXIS_INDEX.LY] = this.virtualAxis0Y;
    padAxes[0][AXIS_INDEX.RX] = this.virtualAxis0RX;
    padAxes[0][AXIS_INDEX.RY] = this.virtualAxis0RY;
    padAxes[0][AXIS_INDEX.LT] = this.virtualTrigger0L;
    padAxes[0][AXIS_INDEX.RT] = this.virtualTrigger0R;

    // 1. Keyboard bindings (Ports 0..3 local split keyboard)
    // When keyboard-capture mode is active for a KeyboardMatrix system (e.g. MSX),
    // physical keyboard input routes exclusively to the keyboard matrix instead of joypads.
    if (!this.isKeyboardCaptured()) {
      for (let idx = 0; idx < this.bindings.ports.length && idx < INPUT_PORT_COUNT; idx++) {
        const port = this.bindings.ports[idx]!;
        let mask = 0;
        for (const [btn, code] of Object.entries(port.buttons)) {
          if (code && this.pressedKeys.has(code)) {
            mask |= padButtonBit(btn, this.descriptor.slug);
          }
        }
        padButtons[idx] = (padButtons[idx]! | mask) >>> 0;
      }

      // Keyboard analog stick emulation (for analog-capable systems like PSP/N64/DC)
      if (this.hasAnalogStick() && this.bindings.analogKeys) {
        const ak = this.bindings.analogKeys;
        const kbX = (ak.right && this.pressedKeys.has(ak.right) ? 1 : 0) -
          (ak.left && this.pressedKeys.has(ak.left) ? 1 : 0);
        const kbY = (ak.down && this.pressedKeys.has(ak.down) ? 1 : 0) -
          (ak.up && this.pressedKeys.has(ak.up) ? 1 : 0);
        if (kbX !== 0 || kbY !== 0) {
          const [kx, ky] =
            this.descriptor.slug === "n64"
              ? clampN64OctagonalGate(kbX, kbY, 0)
              : applyAnalogDeadzone(
                  kbX,
                  kbY,
                  0,
                  this.bindings.analogCircularityClamp ?? true,
                );
          padAxes[0][AXIS_INDEX.LX] = kx;
          padAxes[0][AXIS_INDEX.LY] = ky;
        }
      }
    }

    // 2. Local 4P Web Gamepads (Gamepad 0..3 -> Ports 0..3)
    const connected = getHostGamepads(gamepadsOverride);
    for (let port = 0; port < connected.length && port < INPUT_PORT_COUNT; port++) {
      const r = this.sampleGamepad(connected[port]!, port);
      padButtons[port] = (padButtons[port]! | r.mask) >>> 0;
      const axes = padAxes[port]!;
      if (port === 0) {
        if (r.lx !== 0 || r.ly !== 0) {
          axes[AXIS_INDEX.LX] = r.lx;
          axes[AXIS_INDEX.LY] = r.ly;
        }
        if (r.rx !== 0 || r.ry !== 0) {
          axes[AXIS_INDEX.RX] = r.rx;
          axes[AXIS_INDEX.RY] = r.ry;
        }
      } else {
        axes[AXIS_INDEX.LX] = r.lx;
        axes[AXIS_INDEX.LY] = r.ly;
        axes[AXIS_INDEX.RX] = r.rx;
        axes[AXIS_INDEX.RY] = r.ry;
      }
      axes[AXIS_INDEX.LT] = port === 0 ? Math.max(axes[AXIS_INDEX.LT]!, r.lt) : r.lt;
      axes[AXIS_INDEX.RT] = port === 0 ? Math.max(axes[AXIS_INDEX.RT]!, r.rt) : r.rt;
    }

    // Dreamcast Maple & Saturn 3D Control Pad analog L/R triggers: mirror digital L/R
    // (keyboard or virtual touch pad) onto LT/RT analog axes (0..32767) whenever an analog
    // trigger isn't already pulling harder, and mirror analog trigger pull >= 50% onto digital
    // L/R bits for compatibility.
    if (this.descriptor.slug === "dc" || this.descriptor.slug === "saturn") {
      for (let p = 0; p < INPUT_PORT_COUNT; p++) {
        const axes = padAxes[p]!;
        const btns = padButtons[p]!;
        if ((btns & (BUTTON_BITS.L | BUTTON_BITS.L2)) !== 0 && axes[AXIS_INDEX.LT] === 0) {
          axes[AXIS_INDEX.LT] = 32767;
        }
        if ((btns & (BUTTON_BITS.R | BUTTON_BITS.R2)) !== 0 && axes[AXIS_INDEX.RT] === 0) {
          axes[AXIS_INDEX.RT] = 32767;
        }
        if (axes[AXIS_INDEX.LT] >= 16384) {
          padButtons[p] = (padButtons[p]! | BUTTON_BITS.L) >>> 0;
        }
        if (axes[AXIS_INDEX.RT] >= 16384) {
          padButtons[p] = (padButtons[p]! | BUTTON_BITS.R) >>> 0;
        }
      }
    }

    if (this.lidClosed) {
      padButtons[0] = (padButtons[0] | PAD_BIT.LID) >>> 0;
    }

    for (let p = 0; p < INPUT_PORT_COUNT; p++) {
      this.frameState.padButtons[p] = padButtons[p]! >>> 0;
    }
    // 3. Pointer / Relative Mouse (MSX Pointer Lock) or Absolute Touch (touch-capable Display 1)
    const relativePort = this.descriptor.inputPorts.find(
      (p) => p.device.kind === "pointer" && p.device.relative,
    );
    if (relativePort && relativePort.device.kind === "pointer") {
      const hasActivity =
        this.mouseLocked ||
        this.relativeDeltaX !== 0 ||
        this.relativeDeltaY !== 0 ||
        this.relativeMouseButtons !== 0;
      if (hasActivity) {
        const displayId = relativePort.device.displayId & 0b11;
        this.frameState.pointerX = Math.max(-32768, Math.min(32767, Math.round(this.relativeDeltaX)));
        this.frameState.pointerY = Math.max(-32768, Math.min(32767, Math.round(this.relativeDeltaY)));
        this.frameState.pointerButtons = this.relativeMouseButtons & 0xff;
        this.frameState.pointerFlags =
          POINTER_FLAG.ACTIVE |
          POINTER_FLAG.RELATIVE |
          (displayId << POINTER_FLAG.DISPLAY_ID_SHIFT);
        // Reset accumulated relative deltas immediately after frame consumption
        this.relativeDeltaX = 0;
        this.relativeDeltaY = 0;
      } else {
        this.frameState.pointerX = 0;
        this.frameState.pointerY = 0;
        this.frameState.pointerButtons = 0;
        this.frameState.pointerFlags = 0;
      }
    } else {
      const absPort = this.descriptor.inputPorts.find(
        (p) => p.device.kind === "pointer" && !p.device.relative,
      );
      const displayId =
        absPort && absPort.device.kind === "pointer"
          ? absPort.device.displayId & 0b11
          : this.pointerDisplayId & 0b11;
      this.frameState.pointerX = this.pointerX;
      this.frameState.pointerY = this.pointerY;
      this.frameState.pointerButtons = this.pointerButtons;
      this.frameState.pointerFlags =
        this.pointerButtons !== 0
          ? POINTER_FLAG.ACTIVE | (displayId << POINTER_FLAG.DISPLAY_ID_SHIFT)
          : 0;
    }

    // 4. Keyboard Matrix (16x8 rows packed into bytes 72..88 + layout byte 88)
    this.frameState.keyboardMatrix.set(this.manualMatrix);
    if (this.descriptor.slug === "pc98") {
      if (this.isKeyboardCaptured()) {
        writePressedCodesToPc98Matrix(
          this.pressedKeys,
          this.keyboardLayout,
          this.frameState.keyboardMatrix,
        );
      } else if (this.hasKeyboardMatrix()) {
        for (const code of this.pressedKeys) {
          if (PC98_GAMEPLAY_PASSTHROUGH_CODES.has(code)) {
            writePressedCodesToPc98Matrix(
              [code],
              this.keyboardLayout,
              this.frameState.keyboardMatrix,
            );
          }
        }
      }
    } else if (this.descriptor.slug === "pc88") {
      if (this.isKeyboardCaptured()) {
        writePressedCodesToPc88Matrix(
          this.pressedKeys,
          this.keyboardLayout,
          this.frameState.keyboardMatrix,
        );
      } else if (this.hasKeyboardMatrix()) {
        // Pass essential PC-8801 gameplay keys (Space, Return/Enter, Arrows, Numpad, Esc, F1..F5)
        // through to the keyboard matrix even when full Keyboard Capture is OFF.
        for (const code of this.pressedKeys) {
          if (PC88_GAMEPLAY_PASSTHROUGH_CODES.has(code)) {
            writePressedCodesToPc88Matrix(
              [code],
              this.keyboardLayout,
              this.frameState.keyboardMatrix,
            );
          }
        }
      }
    } else if (this.descriptor.slug === "x68k") {
      if (this.isKeyboardCaptured()) {
        writePressedCodesToX68kMatrix(
          this.pressedKeys,
          this.keyboardLayout,
          this.frameState.keyboardMatrix,
        );
      } else if (this.hasKeyboardMatrix()) {
        // Pass essential X68000 gameplay & boot keys (Space, Enter, Arrows, Numpad, Esc, OPT.1/2)
        // through to the scan-code matrix even when full Keyboard Capture is OFF.
        for (const code of this.pressedKeys) {
          if (X68K_GAMEPLAY_PASSTHROUGH_CODES.has(code)) {
            writePressedCodesToX68kMatrix(
              [code],
              this.keyboardLayout,
              this.frameState.keyboardMatrix,
            );
          }
        }
      }
    } else if (this.descriptor.slug === "dos") {
      if (this.isKeyboardCaptured()) {
        writePressedCodesToDosMatrix(
          this.pressedKeys,
          this.keyboardLayout,
          this.frameState.keyboardMatrix,
        );
      } else if (this.hasKeyboardMatrix()) {
        for (const code of this.pressedKeys) {
          if (DOS_GAMEPLAY_PASSTHROUGH_CODES.has(code)) {
            writePressedCodesToDosMatrix(
              [code],
              this.keyboardLayout,
              this.frameState.keyboardMatrix,
            );
          }
        }
      }
    } else if (this.descriptor.slug === "fmtowns") {
      if (this.isKeyboardCaptured()) {
        writePressedCodesToFmTownsMatrix(
          this.pressedKeys,
          this.keyboardLayout,
          this.frameState.keyboardMatrix,
        );
      } else if (this.hasKeyboardMatrix()) {
        for (const code of this.pressedKeys) {
          if (FMTOWNS_GAMEPLAY_PASSTHROUGH_CODES.has(code)) {
            writePressedCodesToFmTownsMatrix(
              [code],
              this.keyboardLayout,
              this.frameState.keyboardMatrix,
            );
          }
        }
      }
    } else if (this.descriptor.slug === "c64") {
      if (this.isKeyboardCaptured()) {
        writePressedCodesToC64Matrix(
          this.pressedKeys,
          this.keyboardLayout,
          this.frameState.keyboardMatrix,
          this.pressedKeyChars,
        );
      } else if (this.hasKeyboardMatrix()) {
        for (const code of this.pressedKeys) {
          if (C64_GAMEPLAY_PASSTHROUGH_CODES.has(code)) {
            writePressedCodesToC64Matrix(
              [code],
              this.keyboardLayout,
              this.frameState.keyboardMatrix,
              this.pressedKeyChars,
            );
          }
        }
      }
    } else if (this.descriptor.slug === "amiga") {
      if (this.isKeyboardCaptured()) {
        writePressedCodesToAmigaMatrix(
          this.pressedKeys,
          this.keyboardLayout,
          this.frameState.keyboardMatrix,
        );
      } else if (this.hasKeyboardMatrix()) {
        for (const code of this.pressedKeys) {
          if (AMIGA_GAMEPLAY_PASSTHROUGH_CODES.has(code)) {
            writePressedCodesToAmigaMatrix(
              [code],
              this.keyboardLayout,
              this.frameState.keyboardMatrix,
            );
          }
        }
      }
    } else if (this.isKeyboardCaptured()) {
      writePressedCodesToMsxMatrix(
        this.pressedKeys,
        this.keyboardLayout,
        this.frameState.keyboardMatrix,
      );
    } else if (this.hasKeyboardMatrix()) {
      // Pass essential MSX gameplay keys (Space, Enter/Return, Arrows, F1..F4, Escape) through to
      // the keyboard matrix even when full Keyboard Capture is OFF so MSX games work immediately.
      for (const code of this.pressedKeys) {
        if (MSX_GAMEPLAY_PASSTHROUGH_CODES.has(code)) {
          writePressedCodesToMsxMatrix(
            [code],
            this.keyboardLayout,
            this.frameState.keyboardMatrix,
          );
        }
      }
    }
    this.frameState.keyboardLayout = keyboardLayoutToCode(this.keyboardLayout);
    this.frameState.reserved0 = 0;
    this.frameState.micLevel = this.micLevel;
    this.frameState.micFlags = this.micFlags;
    const c64RestoreHeld =
      this.descriptor.slug === "c64" &&
      ((this.frameState.keyboardMatrix[C64_RESTORE_MATRIX_ROW] ?? 0) &
        (1 << C64_RESTORE_MATRIX_COL)) !==
        0;
    this.frameState.systemFlags =
      this.descriptor.slug === "atari"
        ? this.getAtariSystemFlags()
        : c64RestoreHeld
          ? C64_SYSTEM_FLAG_RESTORE_NMI
          : 0;
    void (++this.frameSeq);

    packInputFrame(this.frameState, this.packedBuffer, 0);
    return this.packedBuffer;
  }

  getConnectedGamepadNames(): string[] {
    if (typeof navigator === "undefined" || typeof navigator.getGamepads !== "function") {
      return [];
    }
    const names: string[] = [];
    for (const gp of navigator.getGamepads()) {
      if (gp && names.length < INPUT_PORT_COUNT) {
        names.push(gp.id || `Gamepad ${gp.index + 1}`);
      }
    }
    return names;
  }

  getPortDescriptors(): readonly InputPortDescriptor[] {
    return this.descriptor.inputPorts;
  }

  private sampleGamepad(
    gp: GamepadLike,
    portId: number,
  ): {
    mask: number;
    lx: number;
    ly: number;
    rx: number;
    ry: number;
    lt: number;
    rt: number;
  } {
    const gamepadPorts = this.descriptor.inputPorts.filter((p) => p.device.kind === "gamepad");
    const portDesc =
      gamepadPorts.find((p) => p.portId === portId) ?? gamepadPorts[portId];
    const btnSet = portDesc && portDesc.device.kind === "gamepad" ? portDesc.device.buttons : null;
    // Systems declaring neutral compass face buttons ("S" South / "E" East, e.g. PSP) align
    // W3C Standard Gamepad buttons[0] (South) -> S (Cross) and buttons[1] (East) -> E (Circle),
    // while keeping A/B/X/Y systems (NES/MSX/SNES/NDS/GBA/GB) untouched.
    const usesCompassFaceButtons = Boolean(btnSet && btnSet.includes("S") && btnSet.includes("E"));
    // Sega Saturn 6-button + 3D Control Pad ergonomic W3C 16-button mapping:
    //   R1/RB (5) -> C (C_RIGHT), L1/LB (4) -> Z, L2/LT (6) -> L + analog LT, R2/RT (7) -> R + analog RT.
    // Extended 6-button USB controllers exposing buttons[18] (Z) and buttons[22] (C_RIGHT) also
    // continue to work directly via GAMEPAD_STANDARD_BUTTONS.
    const isSaturnGamepad = this.descriptor.slug === "saturn";
    const isNeoGeoGamepad = this.descriptor.slug === "neogeo";
    const isCpsGamepad = this.descriptor.slug === "cps";
    const isWsGamepad = this.descriptor.slug === "ws";
    const isNgpGamepad = this.descriptor.slug === "ngp";
    const isVbGamepad = this.descriptor.slug === "vb";
    const isColecoGamepad = this.descriptor.slug === "coleco";
    const isAtariGamepad = this.descriptor.slug === "atari";
    const isLynxGamepad = this.descriptor.slug === "lynx";

    let mask = 0;
    for (const [idx, defaultBtnName] of GAMEPAD_STANDARD_BUTTONS) {
      const btn = gp.buttons[idx];
      if (!btn) continue;
      if (btn.pressed || ((idx === 6 || idx === 7) && btn.value >= 0.5)) {
        let btnName = defaultBtnName;
        if (usesCompassFaceButtons) {
          if (idx === 0) btnName = "S";
          else if (idx === 1) btnName = "E";
          else if (idx === 2) btnName = "W";
          else if (idx === 3) btnName = "N";
        } else if (isSaturnGamepad) {
          if (idx === 4) btnName = "Z";
          else if (idx === 5) btnName = "C";
          else if (idx === 6) btnName = "L";
          else if (idx === 7) btnName = "R";
        } else if (isNeoGeoGamepad) {
          if (idx === 0) btnName = "A";
          else if (idx === 1) btnName = "B";
          else if (idx === 2) btnName = "C";
          else if (idx === 3) btnName = "D";
          else if (idx === 4) btnName = "COIN";
          else if (idx === 8) btnName = "SELECT";
          else if (idx === 9) btnName = "START";
          else if (idx === 10 && portId === 0) btnName = "SERVICE";
          else if (idx === 11 && portId === 0) btnName = "TEST";
          else if (idx < 12 || idx > 15) btnName = "";
        } else if (isCpsGamepad) {
          if (idx === 2) btnName = "LP";
          else if (idx === 3) btnName = "MP";
          else if (idx === 5) btnName = "HP";
          else if (idx === 0) btnName = "LK";
          else if (idx === 1) btnName = "MK";
          else if (idx === 7) btnName = "HK";
          else if (idx === 8) btnName = "COIN";
          else if (idx === 9) btnName = "START";
          else if (idx === 10 && portId === 0) btnName = "SERVICE";
          else if (idx === 11 && portId === 0) btnName = "TEST";
          else if (idx < 12 || idx > 15) btnName = "";
        } else if (isWsGamepad) {
          if (idx === 0) btnName = "A";
          else if (idx === 1) btnName = "B";
          else if (idx === 9) btnName = "START";
          else if (idx === 12) btnName = "X1";
          else if (idx === 13) btnName = "X3";
          else if (idx === 14) btnName = "X4";
          else if (idx === 15) btnName = "X2";
          else btnName = "";
        } else if (isNgpGamepad) {
          if (idx === 0) btnName = "A";
          else if (idx === 1) btnName = "B";
          else if (idx === 8 || idx === 9) btnName = "OPTION";
          else if (idx < 12 || idx > 15) btnName = "";
        } else if (isVbGamepad) {
          if (idx === 0) btnName = "A";
          else if (idx === 1) btnName = "B";
          else if (idx === 4 || idx === 6) btnName = "L";
          else if (idx === 5 || idx === 7) btnName = "R";
          else if (idx === 8) btnName = "SELECT";
          else if (idx === 9) btnName = "START";
          else if (idx === 12) btnName = "L_UP";
          else if (idx === 13) btnName = "L_DOWN";
          else if (idx === 14) btnName = "L_LEFT";
          else if (idx === 15) btnName = "L_RIGHT";
          else btnName = "";
        } else if (isColecoGamepad) {
          if (idx === 0) btnName = "FIRE_L";
          else if (idx === 1) btnName = "FIRE_R";
          else if (idx === 2) btnName = "FIRE_PURPLE";
          else if (idx === 3) btnName = "FIRE_BLUE";
          else if (idx === 8) btnName = "KEY_STAR";
          else if (idx === 9) btnName = "KEY_1";
          else if (idx === 4) btnName = "KEY_HASH";
          else if (idx === 5) btnName = "KEY_0";
          else if (idx < 12 || idx > 15) btnName = "";
        } else if (isAtariGamepad) {
          if (idx === 0) btnName = "A";
          else if (idx === 1) btnName = "B";
          else if (idx === 8 && portId === 0) btnName = "SELECT";
          else if (idx === 9 && portId === 0) btnName = "START";
          else if (idx < 12 || idx > 15) btnName = "";
        } else if (isLynxGamepad) {
          if (idx === 0) btnName = "A";
          else if (idx === 1) btnName = "B";
          else if (idx === 4 || idx === 8) btnName = "OPT1";
          else if (idx === 5) btnName = "OPT2";
          else if (idx === 9) btnName = "PAUSE";
          else if (idx < 12 || idx > 15) btnName = "";
        }
        if (btnName) {
          mask |= padButtonBit(btnName, this.descriptor.slug);
        }
      }
    }

    const deadzone = this.bindings.analogDeadzone;
    const circularity = this.bindings.analogCircularityClamp ?? true;

    const rawLX = gp.axes[0] ?? 0;
    const rawLY = gp.axes[1] ?? 0;
    const [lx, ly] =
      this.descriptor.slug === "n64"
        ? clampN64OctagonalGate(rawLX, rawLY, deadzone)
        : applyAnalogDeadzone(rawLX, rawLY, deadzone, circularity);

    const rawRX = gp.axes[2] ?? 0;
    const rawRY = gp.axes[3] ?? 0;
    const [rx, ry] = applyAnalogDeadzone(rawRX, rawRY, deadzone, circularity);

    // Analog triggers LT/RT: standard W3C Gamepad buttons[6].value / buttons[7].value
    // with clean fallback to axes[4] / axes[5] only when buttons[6..7] are absent.
    const rawLT =
      gp.buttons[6] !== undefined
        ? gp.buttons[6].value
        : gp.axes.length > 4
          ? (gp.axes[4] ?? 0)
          : 0;
    const rawRT =
      gp.buttons[7] !== undefined
        ? gp.buttons[7].value
        : gp.axes.length > 5
          ? (gp.axes[5] ?? 0)
          : 0;
    const lt = analogTriggerToI16(rawLT);
    const rt = analogTriggerToI16(rawRT);

    // Map left/right analog stick tilt cleanly for handhelds with system-specific bitmasks
    // (WonderSwan X1–X4 / Y1–Y4, NGP D-Pad, Virtual Boy L-Pad & Right Stick -> R-Pad)
    // and digital-only systems; analog-capable systems (PSP/PS1/N64/DC) keep left stick independent.
    if (isWsGamepad) {
      if (rawLY < -0.45) mask |= WS_BUTTON_BITS.X1;
      else if (rawLY > 0.45) mask |= WS_BUTTON_BITS.X3;
      if (rawLX > 0.45) mask |= WS_BUTTON_BITS.X2;
      else if (rawLX < -0.45) mask |= WS_BUTTON_BITS.X4;
      if (rawRY < -0.45) mask |= WS_BUTTON_BITS.Y1;
      else if (rawRY > 0.45) mask |= WS_BUTTON_BITS.Y3;
      if (rawRX > 0.45) mask |= WS_BUTTON_BITS.Y2;
      else if (rawRX < -0.45) mask |= WS_BUTTON_BITS.Y4;
    } else if (isNgpGamepad) {
      if (rawLX < -0.45) mask |= NGP_BUTTON_BITS.LEFT;
      else if (rawLX > 0.45) mask |= NGP_BUTTON_BITS.RIGHT;
      if (rawLY < -0.45) mask |= NGP_BUTTON_BITS.UP;
      else if (rawLY > 0.45) mask |= NGP_BUTTON_BITS.DOWN;
    } else if (isVbGamepad) {
      if (rawLX < -0.45) mask |= VB_BUTTON_BITS.L_LEFT;
      else if (rawLX > 0.45) mask |= VB_BUTTON_BITS.L_RIGHT;
      if (rawLY < -0.45) mask |= VB_BUTTON_BITS.L_UP;
      else if (rawLY > 0.45) mask |= VB_BUTTON_BITS.L_DOWN;
      if (rawRX < -0.45) mask |= VB_BUTTON_BITS.R_LEFT;
      else if (rawRX > 0.45) mask |= VB_BUTTON_BITS.R_RIGHT;
      if (rawRY < -0.45) mask |= VB_BUTTON_BITS.R_UP;
      else if (rawRY > 0.45) mask |= VB_BUTTON_BITS.R_DOWN;
    } else if (isColecoGamepad) {
      if (rawLX < -0.45) mask |= COLECO_BUTTON_BITS.LEFT;
      else if (rawLX > 0.45) mask |= COLECO_BUTTON_BITS.RIGHT;
      if (rawLY < -0.45) mask |= COLECO_BUTTON_BITS.UP;
      else if (rawLY > 0.45) mask |= COLECO_BUTTON_BITS.DOWN;
    } else if (isLynxGamepad) {
      if (rawLX < -0.45) mask |= LYNX_BUTTON_BITS.LEFT;
      else if (rawLX > 0.45) mask |= LYNX_BUTTON_BITS.RIGHT;
      if (rawLY < -0.45) mask |= LYNX_BUTTON_BITS.UP;
      else if (rawLY > 0.45) mask |= LYNX_BUTTON_BITS.DOWN;
    } else if (isAtariGamepad) {
      if (rawLX < -0.45) mask |= ATARI_BUTTON_BITS.LEFT;
      else if (rawLX > 0.45) mask |= ATARI_BUTTON_BITS.RIGHT;
      if (rawLY < -0.45) mask |= ATARI_BUTTON_BITS.UP;
      else if (rawLY > 0.45) mask |= ATARI_BUTTON_BITS.DOWN;
    } else if (!this.hasAnalogStick()) {
      if (rawLX < -0.45) mask |= BUTTON_BITS.LEFT;
      else if (rawLX > 0.45) mask |= BUTTON_BITS.RIGHT;
      if (rawLY < -0.45) mask |= BUTTON_BITS.UP;
      else if (rawLY > 0.45) mask |= BUTTON_BITS.DOWN;
    }

    // For systems declaring C-buttons or Z (e.g. N64), map right stick deflection -> C-buttons
    // and L2 trigger -> Z automatically when Z is declared without L2.
    if (btnSet) {
      if (
        btnSet.includes("C_UP") ||
        btnSet.includes("C_DOWN") ||
        btnSet.includes("C_LEFT") ||
        btnSet.includes("C_RIGHT")
      ) {
        if (rawRX < -0.45) mask |= BUTTON_BITS.C_LEFT;
        else if (rawRX > 0.45) mask |= BUTTON_BITS.C_RIGHT;
        if (rawRY < -0.45) mask |= BUTTON_BITS.C_UP;
        else if (rawRY > 0.45) mask |= BUTTON_BITS.C_DOWN;
      }
      if (
        this.descriptor.slug !== "saturn" &&
        btnSet.includes("Z") &&
        !btnSet.includes("L2") &&
        (mask & BUTTON_BITS.L2) !== 0
      ) {
        mask |= BUTTON_BITS.Z;
      }
      if (btnSet.includes("Z") && !btnSet.includes("L") && (mask & BUTTON_BITS.L) !== 0) {
        mask = (mask & ~BUTTON_BITS.L) | BUTTON_BITS.Z;
      }
      if (btnSet.includes("MODE") && !btnSet.includes("SELECT") && (mask & BUTTON_BITS.SELECT) !== 0) {
        mask |= BUTTON_BITS.MODE;
      }
    }

    return { mask: mask >>> 0, lx, ly, rx, ry, lt, rt };
  }

  private isBoundCode(code: string): boolean {
    for (const port of this.bindings.ports) {
      for (const bound of Object.values(port.buttons)) {
        if (bound === code) return true;
      }
    }
    if (this.bindings.analogKeys) {
      const ak = this.bindings.analogKeys;
      if (code === ak.up || code === ak.down || code === ak.left || code === ak.right) {
        return true;
      }
    }
    return false;
  }

  private isEditableTarget(target: EventTarget | null): boolean {
    if (!target || typeof HTMLElement === "undefined") return false;
    if (!(target instanceof HTMLElement)) return false;
    const tag = target.tagName;
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable;
  }

  private emitChange(): void {
    for (const fn of this.listeners) fn();
  }
}
