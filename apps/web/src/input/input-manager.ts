// SPDX-License-Identifier: MIT
// Device-descriptor-driven dynamic input mapper supporting local 2P (2 Web Gamepads or split keyboard),
// virtual touch pad state, analog deadzone clamping, and zero-alloc 64-byte InputFrame packing.

import {
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  packInputFrame,
  padButtonBit,
  type InputFrameState,
} from "../abi/input-frame.js";
import type { InputPortDescriptor, SystemDescriptor } from "../abi/types.js";

export interface PortKeyBindings {
  readonly portId: number;
  readonly label: string;
  readonly buttons: Record<string, string>; // ButtonName -> KeyboardEvent.code
}

export interface InputBindingsSnapshot {
  readonly systemSlug: string;
  readonly ports: PortKeyBindings[];
  readonly analogDeadzone: number;
}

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
  LID: "KeyL",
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
  return {
    systemSlug: descriptor.slug,
    ports,
    analogDeadzone: 0.15,
  };
}

export function applyAnalogDeadzone(
  x: number,
  y: number,
  deadzone = 0.15,
): readonly [number, number] {
  const mag = Math.hypot(x, y);
  if (mag < deadzone || mag === 0) return [0, 0];
  const clampedMag = Math.min(1, mag);
  const scaled = (clampedMag - deadzone) / Math.max(0.001, 1 - deadzone);
  const nx = (x / mag) * scaled;
  const ny = (y / mag) * scaled;
  return [
    Math.max(-32768, Math.min(32767, Math.round(nx * 32767))),
    Math.max(-32768, Math.min(32767, Math.round(ny * 32767))),
  ];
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
  private micLevel = 0;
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
      this.bindings = {
        systemSlug: descriptor.slug,
        analogDeadzone: savedBindings.analogDeadzone,
        ports: savedBindings.ports.map((p) => ({
          portId: p.portId,
          label: p.label,
          buttons: { ...p.buttons },
        })),
      };
    } else {
      this.bindings = buildDefaultBindings(descriptor);
    }
    this.emitChange();
  }

  getDescriptor(): SystemDescriptor {
    return this.descriptor;
  }

  getBindings(): InputBindingsSnapshot {
    return this.bindings;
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
      if (this.isBoundCode(ev.code)) {
        ev.preventDefault();
      }
      this.pressedKeys.add(ev.code);
    };
    this.keyUpBound = (ev: KeyboardEvent) => {
      this.pressedKeys.delete(ev.code);
    };
    this.blurBound = () => {
      this.pressedKeys.clear();
      this.virtualPad0Mask = 0;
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
    const [ax, ay] = applyAnalogDeadzone(x, y, this.bindings.analogDeadzone);
    this.virtualAxis0X = ax;
    this.virtualAxis0Y = ay;
  }

  setPointer(x: number, y: number, buttons: number): void {
    this.pointerX = x | 0;
    this.pointerY = y | 0;
    this.pointerButtons = buttons & 0xff;
  }

  setMicLevel(level: number): void {
    this.micLevel = Math.max(0, Math.min(255, level | 0));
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
    this.frameState.pointerX = this.pointerX;
    this.frameState.pointerY = this.pointerY;
    this.frameState.pointerButtons = this.pointerButtons;
    this.frameState.pointerFlags = this.pointerButtons !== 0 ? 1 : 0;
    this.frameState.micLevel = this.micLevel;
    this.frameState.micFlags = this.micLevel > 0 ? 1 : 0;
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
    const [ax, ay] = applyAnalogDeadzone(rawX, rawY, this.bindings.analogDeadzone);
    // Also map left stick tilt cleanly to D-Pad for 8/16-bit digital pads
    if (rawX < -0.45) mask |= padButtonBit("LEFT");
    else if (rawX > 0.45) mask |= padButtonBit("RIGHT");
    if (rawY < -0.45) mask |= padButtonBit("UP");
    else if (rawY > 0.45) mask |= padButtonBit("DOWN");
    return { mask, ax, ay };
  }

  private isBoundCode(code: string): boolean {
    for (const port of this.bindings.ports) {
      for (const bound of Object.values(port.buttons)) {
        if (bound === code) return true;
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
