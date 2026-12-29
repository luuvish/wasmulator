// SPDX-License-Identifier: MIT
// Device-descriptor-driven dynamic input mapper supporting local 2P (2 Web Gamepads or split keyboard),
// virtual touch pad state, analog deadzone clamping, and zero-alloc 64-byte InputFrame packing.

import {
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  keyboardLayoutToCode,
  MIC_FLAG,
  packInputFrame,
  PAD_BIT,
  padButtonBit,
  POINTER_FLAG,
  type InputFrameState,
} from "../abi/input-frame.js";
import type {
  InputPortDescriptor,
  KeyboardLayoutId,
  SystemDescriptor,
} from "../abi/types.js";
import {
  mapClientPointToDualScreenTouch,
  type CalibrationConfig,
} from "../renderer/calibration.js";
import {
  isMsxMatrixKeyCode,
  writePressedCodesToMsxMatrix,
} from "./msx-keyboard.js";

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
  SELECT: "ShiftRight",
  START: "Enter",
  N: "KeyS",
  S: "KeyZ",
  E: "KeyX",
  W: "KeyA",
  HOME: "KeyH",
  HOLD: "KeyO",
  LID: "KeyL",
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
  SELECT: "KeyN",
  START: "KeyM",
};

// Standard W3C Gamepad button index mapping (https://w3c.github.io/gamepad/#remapping)
const GAMEPAD_STANDARD_BUTTONS: ReadonlyArray<readonly [number, string]> = [
  [0, "A"],
  [1, "B"],
  [2, "X"],
  [3, "Y"],
  [4, "L"],
  [5, "R"],
  [8, "SELECT"],
  [9, "START"],
  [12, "UP"],
  [13, "DOWN"],
  [14, "LEFT"],
  [15, "RIGHT"],
  [16, "HOME"],
];

export function buildDefaultBindings(descriptor: SystemDescriptor): InputBindingsSnapshot {
  const ports: PortKeyBindings[] = [];
  for (const port of descriptor.inputPorts) {
    if (port.device.kind !== "gamepad") continue;
    const defaults = port.portId === 0 ? DEFAULT_P1_KEYS : DEFAULT_P2_KEYS;
    const buttons: Record<string, string> = {};
    for (const btn of port.device.buttons) {
      buttons[btn] = defaults[btn] ?? "";
    }
    ports.push({
      portId: port.portId,
      label: port.label,
      buttons,
    });
  }
  const hasAxes = descriptor.inputPorts.some(
    (p) => p.device.kind === "gamepad" && p.device.axes.length >= 2,
  );
  return {
    systemSlug: descriptor.slug,
    ports,
    analogDeadzone: 0.15,
    analogCircularityClamp: true,
    ...(hasAxes ? { analogKeys: { ...DEFAULT_ANALOG_KEYS } } : {}),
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

/** Converts a signed 16-bit `InputFrame` axis (`-32768..32767`) to PSP 8-bit `sceCtrl` axis (`0..255`, center `128`). */
export function analogAxisToPspU8(axisI16: number): number {
  const clamped = Math.max(-32768, Math.min(32767, axisI16 | 0));
  return Math.max(0, Math.min(255, Math.round(((clamped + 32768) / 65535) * 255)));
}

export interface GamepadLike {
  readonly buttons: ReadonlyArray<{ readonly pressed: boolean; readonly value: number }>;
  readonly axes: ReadonlyArray<number>;
}

export class InputManager {
  private descriptor: SystemDescriptor;
  private bindings: InputBindingsSnapshot;
  private readonly pressedKeys = new Set<string>();
  private virtualPad0Mask = 0;
  private virtualAxis0X = 0;
  private virtualAxis0Y = 0;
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
  private frameSeq = 0;

  private readonly frameState: InputFrameState = createEmptyInputFrame();
  private readonly packedBuffer = new Uint8Array(INPUT_FRAME_BYTES);
  private readonly listeners = new Set<() => void>();
  private keyDownBound: ((ev: KeyboardEvent) => void) | null = null;
  private keyUpBound: ((ev: KeyboardEvent) => void) | null = null;
  private blurBound: (() => void) | null = null;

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
    if (!this.hasKeyboardMatrix()) {
      this.keyboardCaptureEnabled = false;
      this.manualMatrix.fill(0);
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
    this.emitChange();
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
    return this.descriptor.inputPorts.some(
      (p) => p.device.kind === "pointer" && !p.device.relative,
    );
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

  setRelativeMouseButton(button: "left" | "right", pressed: boolean): void {
    const bit = button === "left" ? 1 : 2;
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

  attachKeyboard(target: Window = window): () => void {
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

      if (this.keyboardCaptureEnabled && this.hasKeyboardMatrix()) {
        // Escape releases keyboard capture cleanly so user regains host/emulator shortcuts
        if (ev.code === "Escape" && !ev.shiftKey) {
          ev.preventDefault();
          this.setKeyboardCapture(false);
          return;
        }
        if (isMsxMatrixKeyCode(ev.code, this.keyboardLayout)) {
          ev.preventDefault();
        }
        this.pressedKeys.add(ev.code);
        return;
      }

      if (
        this.isBoundCode(ev.code) ||
        (this.hasKeyboardMatrix() && MSX_GAMEPLAY_PASSTHROUGH_CODES.has(ev.code))
      ) {
        ev.preventDefault();
      }
      this.pressedKeys.add(ev.code);
    };
    this.keyUpBound = (ev: KeyboardEvent) => {
      this.pressedKeys.delete(ev.code);
    };
    this.blurBound = () => {
      this.pressedKeys.clear();
      this.manualMatrix.fill(0);
      this.virtualPad0Mask = 0;
      this.virtualAxis0X = 0;
      this.virtualAxis0Y = 0;
      this.relativeDeltaX = 0;
      this.relativeDeltaY = 0;
      this.relativeMouseButtons = 0;
    };
    target.addEventListener("keydown", this.keyDownBound);
    target.addEventListener("keyup", this.keyUpBound);
    target.addEventListener("blur", this.blurBound);
    return () => {
      if (this.keyDownBound) target.removeEventListener("keydown", this.keyDownBound);
      if (this.keyUpBound) target.removeEventListener("keyup", this.keyUpBound);
      if (this.blurBound) target.removeEventListener("blur", this.blurBound);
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
      } else if (ev.button === 2) {
        ev.preventDefault();
        this.setRelativeMouseButton("right", true);
      }
    };
    const onMouseUp = (ev: MouseEvent): void => {
      if (!this.mouseLocked || !this.hasRelativePointer()) return;
      if (ev.button === 0) {
        this.setRelativeMouseButton("left", false);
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

  setKeyState(code: string, pressed: boolean): void {
    if (pressed) this.pressedKeys.add(code);
    else this.pressedKeys.delete(code);
  }

  setVirtualButton(buttonName: string, pressed: boolean): void {
    const bit = padButtonBit(buttonName);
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
    const [ax, ay] = applyAnalogDeadzone(
      x,
      y,
      this.bindings.analogDeadzone,
      this.bindings.analogCircularityClamp ?? true,
    );
    this.virtualAxis0X = ax;
    this.virtualAxis0Y = ay;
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
   * Sets absolute NDS Display 1 touch coordinates clamped strictly to `0..255, 0..191`
   * (`relative = false`, `pointer_flags = ACTIVE | (displayId << DISPLAY_ID_SHIFT)`).
   */
  setAbsoluteTouch(x: number, y: number, active: boolean, displayId = 1): void {
    this.pointerX = Math.max(0, Math.min(255, Math.round(x)));
    this.pointerY = Math.max(0, Math.min(191, Math.round(y)));
    this.pointerButtons = active ? 1 : 0;
    this.pointerDisplayId = displayId & 0b11;
  }

  /**
   * Attaches pointer/touch event listeners to the emulator canvas to project coordinates through
   * the active dual-screen layout (`stacked` / `side-by-side` / `hybrid`) + hinge gap strictly
   * onto Display 1 (`0..255, 0..191`).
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
      return mapClientPointToDualScreenTouch(
        ev.clientX,
        ev.clientY,
        rect,
        pixelSize.width,
        pixelSize.height,
        getCalibration(),
        dragActive,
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
   * Samples keyboard + up to 2 local Web Gamepads + virtual touch controls
   * and returns the packed 64-byte InputFrame buffer (zero allocations).
   */
  samplePacked(gamepadsOverride?: ReadonlyArray<GamepadLike | null>): Uint8Array {
    let pad0 = this.virtualPad0Mask;
    let pad1 = 0;
    let axis0X = this.virtualAxis0X;
    let axis0Y = this.virtualAxis0Y;
    let axis1X = 0;
    let axis1Y = 0;

    // 1. Keyboard bindings (Port 0 & Port 1 local split keyboard)
    // When keyboard-capture mode is active for a KeyboardMatrix system (e.g. MSX),
    // physical keyboard input routes exclusively to the keyboard matrix instead of joypads.
    if (!this.isKeyboardCaptured()) {
      for (const port of this.bindings.ports) {
        let mask = 0;
        for (const [btn, code] of Object.entries(port.buttons)) {
          if (code && this.pressedKeys.has(code)) {
            mask |= padButtonBit(btn);
          }
        }
        if (port.portId === 0) pad0 |= mask;
        else if (port.portId === 1) pad1 |= mask;
      }

      // Keyboard analog stick emulation (for analog-capable systems like PSP)
      if (this.hasAnalogStick() && this.bindings.analogKeys) {
        const ak = this.bindings.analogKeys;
        const kbX = (ak.right && this.pressedKeys.has(ak.right) ? 1 : 0) -
          (ak.left && this.pressedKeys.has(ak.left) ? 1 : 0);
        const kbY = (ak.down && this.pressedKeys.has(ak.down) ? 1 : 0) -
          (ak.up && this.pressedKeys.has(ak.up) ? 1 : 0);
        if (kbX !== 0 || kbY !== 0) {
          const [kx, ky] = applyAnalogDeadzone(
            kbX,
            kbY,
            0,
            this.bindings.analogCircularityClamp ?? true,
          );
          axis0X = kx;
          axis0Y = ky;
        }
      }
    }

    // 2. Local 2P Web Gamepads (Gamepad 0 -> Port 0, Gamepad 1 -> Port 1)
    const pads =
      gamepadsOverride ??
      (typeof navigator !== "undefined" && typeof navigator.getGamepads === "function"
        ? navigator.getGamepads()
        : []);

    const connected: GamepadLike[] = [];
    for (let i = 0; i < pads.length && connected.length < 2; i++) {
      const gp = pads[i];
      if (gp) connected.push(gp);
    }

    if (connected[0]) {
      const r = this.sampleGamepad(connected[0]);
      pad0 |= r.mask;
      if (r.ax !== 0 || r.ay !== 0) {
        axis0X = r.ax;
        axis0Y = r.ay;
      }
    }
    if (connected[1]) {
      const r = this.sampleGamepad(connected[1]);
      pad1 |= r.mask;
      axis1X = r.ax;
      axis1Y = r.ay;
    }

    if (this.lidClosed) {
      pad0 |= PAD_BIT.LID;
    }

    this.frameState.pad0Buttons = pad0 >>> 0;
    this.frameState.pad1Buttons = pad1 >>> 0;
    this.frameState.pad0Axes[0] = axis0X;
    this.frameState.pad0Axes[1] = axis0Y;
    this.frameState.pad0Axes[2] = 0;
    this.frameState.pad0Axes[3] = 0;
    this.frameState.pad1Axes[0] = axis1X;
    this.frameState.pad1Axes[1] = axis1Y;
    this.frameState.pad1Axes[2] = 0;
    this.frameState.pad1Axes[3] = 0;
    // 3. Pointer / Relative Mouse (MSX Pointer Lock) or Absolute Touch (NDS)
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

    // 4. Keyboard Matrix (11x8 MSX rows 0..10 packed into bytes 32..48 + layout byte 48)
    this.frameState.keyboardMatrix.set(this.manualMatrix);
    if (this.isKeyboardCaptured()) {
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

    this.frameState.micLevel = this.micLevel;
    this.frameState.micFlags = this.micFlags;
    this.frameState.systemFlags = 0;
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
      if (gp) names.push(gp.id || `Gamepad ${gp.index + 1}`);
    }
    return names;
  }

  getPortDescriptors(): readonly InputPortDescriptor[] {
    return this.descriptor.inputPorts;
  }

  private sampleGamepad(gp: GamepadLike): { mask: number; ax: number; ay: number } {
    let mask = 0;
    for (const [idx, btnName] of GAMEPAD_STANDARD_BUTTONS) {
      if (gp.buttons[idx]?.pressed) {
        mask |= padButtonBit(btnName);
      }
    }
    const rawX = gp.axes[0] ?? 0;
    const rawY = gp.axes[1] ?? 0;
    const [ax, ay] = applyAnalogDeadzone(
      rawX,
      rawY,
      this.bindings.analogDeadzone,
      this.bindings.analogCircularityClamp ?? true,
    );
    // Map left stick tilt to D-Pad ONLY on digital-only systems (8/16-bit/NDS);
    // analog-capable systems (PSP) keep left stick and D-Pad cleanly independent.
    if (!this.hasAnalogStick()) {
      if (rawX < -0.45) mask |= padButtonBit("LEFT");
      else if (rawX > 0.45) mask |= padButtonBit("RIGHT");
      if (rawY < -0.45) mask |= padButtonBit("UP");
      else if (rawY > 0.45) mask |= padButtonBit("DOWN");
    }
    return { mask, ax, ay };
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
