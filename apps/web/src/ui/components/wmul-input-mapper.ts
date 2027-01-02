// SPDX-License-Identifier: MIT
// <wmul-input-mapper> Web Component: auto-built dynamically from SystemDescriptor.inputPorts,
// supporting local 4P split keyboard rebinding, up to 4 Web Gamepads (6 axes + rumble haptics),
// deadzone slider, virtual pad toggle, MSX KeyboardMatrix layout selector (Intl / JIS /
// Korean 2-bulsik) + keyboard-capture toggle, and relative Mouse Pointer Lock controls.

import {
  DEFAULT_ATARI_CONSOLE_SWITCHES,
  DEFAULT_DC_RUNTIME_CONFIG,
  DEFAULT_N64_RUNTIME_CONFIG,
  DEFAULT_PCE_PAD_CONFIG,
  type AtariConsoleSwitches,
  type AtariControllerMode,
  type ColecoControllerMode,
  type CpsPlayers,
  type CpsRotation,
  type DcMaplePorts,
  type DcMapleSlotKind,
  type KeyboardLayoutId,
  type LynxOrientation,
  type McdPadMode,
  type MdPadMode,
  type N64ControllerPaks,
  type N64PakKind,
  type NeoGeoMachineMode,
  type PcePadConfig,
  type PcePadMode,
  type PsxControllerMode,
  type SaturnPadMode,
  type Sega32xPadMode,
  type SnesMousePort,
  type SystemDescriptor,
  type WsOrientation,
  type X68kJoypadMode,
} from "../../abi/types.js";
import {
  getAmigaLayoutDisplayName,
  getAmigaLayoutHint,
  getC64LayoutDisplayName,
  getC64LayoutHint,
  getDosLayoutDisplayName,
  getDosLayoutHint,
  getFmTownsLayoutDisplayName,
  getFmTownsLayoutHint,
  getMsxLayoutDisplayName,
  getMsxLayoutHint,
  getPc88LayoutDisplayName,
  getPc88LayoutHint,
  getPc98LayoutDisplayName,
  getPc98LayoutHint,
  getX68kLayoutDisplayName,
  getX68kLayoutHint,
  type AnalogKeyBindings,
  type InputBindingsSnapshot,
} from "../../input/input-manager.js";

export interface InputMapperExtraState {
  readonly descriptor?: SystemDescriptor;
  readonly keyboardLayout?: KeyboardLayoutId;
  readonly keyboardCaptured?: boolean;
  readonly pointerLocked?: boolean;
  readonly snesMousePort?: SnesMousePort;
  readonly psxControllerMode?: PsxControllerMode;
  readonly liveMicActive?: boolean;
  readonly syntheticBlowActive?: boolean;
  readonly lidClosed?: boolean;
  readonly pcePadConfig?: PcePadConfig;
  readonly mdPadMode?: MdPadMode;
  readonly x68kJoypadMode?: X68kJoypadMode;
  readonly n64ControllerPaks?: N64ControllerPaks;
  readonly dcMaplePorts?: DcMaplePorts;
  readonly saturnPadMode?: SaturnPadMode;
  readonly sega32xPadMode?: Sega32xPadMode;
  readonly neogeoMachineMode?: NeoGeoMachineMode;
  readonly cpsPlayers?: CpsPlayers;
  readonly cpsRotation?: CpsRotation;
  readonly cpsTateRotateControls?: boolean;
  readonly wsOrientation?: WsOrientation;
  readonly wsAutoRotateControls?: boolean;
  readonly mcdPadMode?: McdPadMode;
  readonly c64JoySwap?: boolean;
  readonly c64Mouse1351?: boolean;
  readonly amigaCd32Pad?: boolean;
  readonly colecoController?: ColecoControllerMode;
  readonly atariController?: AtariControllerMode;
  readonly atariConsoleSwitches?: AtariConsoleSwitches;
  readonly atariActiveModel?: "atari2600" | "atari7800";
  readonly lynxOrientation?: LynxOrientation;
  readonly lynxAutoRotateControls?: boolean;
}

export class WmulInputMapperElement extends HTMLElement {
  private bindings: InputBindingsSnapshot | null = null;
  private gamepads: string[] = [];
  private vpadVisible = false;
  private descriptor: SystemDescriptor | null = null;
  private keyboardLayout: KeyboardLayoutId = "intl";
  private keyboardCaptured = false;
  private pointerLocked = false;
  private snesMousePort: SnesMousePort = -1;
  private psxControllerMode: PsxControllerMode = "dualshock";
  private liveMicActive = false;
  private syntheticBlowActive = false;
  private lidClosed = false;
  private pcePadConfig: PcePadConfig = { ...DEFAULT_PCE_PAD_CONFIG };
  private mdPadMode: MdPadMode = "6button";
  private x68kJoypadMode: X68kJoypadMode = "6-button";
  private n64ControllerPaks: N64ControllerPaks = [
    ...DEFAULT_N64_RUNTIME_CONFIG.controllerPaks,
  ] as N64ControllerPaks;
  private dcMaplePorts: DcMaplePorts = [
    ...DEFAULT_DC_RUNTIME_CONFIG.maplePorts,
  ] as DcMaplePorts;
  private saturnPadMode: SaturnPadMode = "standard-6btn";
  private sega32xPadMode: Sega32xPadMode = "6button";
  private neogeoMachineMode: NeoGeoMachineMode = "aes";
  private cpsPlayers: CpsPlayers = 2;
  private cpsRotation: CpsRotation = "normal";
  private cpsTateRotateControls = true;
  private wsOrientation: WsOrientation = "auto";
  private wsAutoRotateControls = true;
  private mcdPadMode: McdPadMode = "6button";
  private c64JoySwap = false;
  private c64Mouse1351 = false;
  private amigaCd32Pad = false;
  private colecoController: ColecoControllerMode = "standard";
  private atariController: AtariControllerMode = "joystick";
  private atariConsoleSwitches: AtariConsoleSwitches = { ...DEFAULT_ATARI_CONSOLE_SWITCHES };
  private atariActiveModel: "atari2600" | "atari7800" = "atari2600";
  private lynxOrientation: LynxOrientation = "auto";
  private lynxAutoRotateControls = true;
  private capturing: { portId: number; button: string } | null = null;
  private capturingAnalogDir: keyof AnalogKeyBindings | null = null;
  private keyCaptureHandler: ((ev: KeyboardEvent) => void) | null = null;

  update(
    bindings: InputBindingsSnapshot,
    gamepads: string[],
    vpadVisible: boolean,
    extra?: InputMapperExtraState,
  ): void {
    this.bindings = bindings;
    this.gamepads = gamepads;
    this.vpadVisible = vpadVisible;
    if (extra) {
      if (extra.descriptor !== undefined) this.descriptor = extra.descriptor;
      if (extra.keyboardLayout !== undefined) this.keyboardLayout = extra.keyboardLayout;
      if (extra.keyboardCaptured !== undefined) this.keyboardCaptured = extra.keyboardCaptured;
      if (extra.pointerLocked !== undefined) this.pointerLocked = extra.pointerLocked;
      if (extra.snesMousePort !== undefined) this.snesMousePort = extra.snesMousePort;
      if (extra.psxControllerMode !== undefined) this.psxControllerMode = extra.psxControllerMode;
      if (extra.liveMicActive !== undefined) this.liveMicActive = extra.liveMicActive;
      if (extra.syntheticBlowActive !== undefined) this.syntheticBlowActive = extra.syntheticBlowActive;
      if (extra.lidClosed !== undefined) this.lidClosed = extra.lidClosed;
      if (extra.pcePadConfig !== undefined) this.pcePadConfig = { ...extra.pcePadConfig };
      if (extra.mdPadMode !== undefined) this.mdPadMode = extra.mdPadMode;
      if (extra.x68kJoypadMode !== undefined) this.x68kJoypadMode = extra.x68kJoypadMode;
      if (extra.n64ControllerPaks !== undefined) {
        this.n64ControllerPaks = [...extra.n64ControllerPaks] as N64ControllerPaks;
      }
      if (extra.dcMaplePorts !== undefined) {
        this.dcMaplePorts = [...extra.dcMaplePorts] as DcMaplePorts;
      }
      if (extra.saturnPadMode !== undefined) {
        this.saturnPadMode = extra.saturnPadMode;
      }
      if (extra.sega32xPadMode !== undefined) {
        this.sega32xPadMode = extra.sega32xPadMode;
      }
      if (extra.neogeoMachineMode !== undefined) {
        this.neogeoMachineMode = extra.neogeoMachineMode;
      }
      if (extra.cpsPlayers !== undefined) {
        this.cpsPlayers = extra.cpsPlayers;
      }
      if (extra.cpsRotation !== undefined) {
        this.cpsRotation = extra.cpsRotation;
      }
      if (extra.cpsTateRotateControls !== undefined) {
        this.cpsTateRotateControls = extra.cpsTateRotateControls;
      }
      if (extra.wsOrientation !== undefined) {
        this.wsOrientation = extra.wsOrientation;
      }
      if (extra.wsAutoRotateControls !== undefined) {
        this.wsAutoRotateControls = extra.wsAutoRotateControls;
      }
      if (extra.mcdPadMode !== undefined) {
        this.mcdPadMode = extra.mcdPadMode;
      }
      if (extra.c64JoySwap !== undefined) {
        this.c64JoySwap = extra.c64JoySwap;
      }
      if (extra.c64Mouse1351 !== undefined) {
        this.c64Mouse1351 = extra.c64Mouse1351;
      }
      if (extra.amigaCd32Pad !== undefined) {
        this.amigaCd32Pad = extra.amigaCd32Pad;
      }
      if (extra.colecoController !== undefined) {
        this.colecoController = extra.colecoController;
      }
      if (extra.atariController !== undefined) {
        this.atariController = extra.atariController;
      }
      if (extra.atariConsoleSwitches !== undefined) {
        this.atariConsoleSwitches = { ...extra.atariConsoleSwitches };
      }
      if (extra.atariActiveModel !== undefined) {
        this.atariActiveModel = extra.atariActiveModel;
      }
      if (extra.lynxOrientation !== undefined) {
        this.lynxOrientation = extra.lynxOrientation;
      }
      if (extra.lynxAutoRotateControls !== undefined) {
        this.lynxAutoRotateControls = extra.lynxAutoRotateControls;
      }
    } else if (bindings.keyboardLayout) {
      this.keyboardLayout = bindings.keyboardLayout;
    }
    this.render();
  }

  disconnectedCallback(): void {
    this.cancelCapture();
  }

  private emit<T>(name: string, detail?: T): void {
    this.dispatchEvent(new CustomEvent(name, { detail, bubbles: true }));
  }

  private cancelCapture(): void {
    if (this.keyCaptureHandler) {
      window.removeEventListener("keydown", this.keyCaptureHandler, true);
      this.keyCaptureHandler = null;
    }
    this.capturing = null;
    this.capturingAnalogDir = null;
  }

  private startAnalogCapture(dir: keyof AnalogKeyBindings): void {
    this.cancelCapture();
    this.capturingAnalogDir = dir;
    this.render();

    this.keyCaptureHandler = (ev: KeyboardEvent) => {
      ev.preventDefault();
      ev.stopPropagation();
      const code = ev.code === "Escape" ? "" : ev.code;
      const targetDir = this.capturingAnalogDir;
      this.cancelCapture();
      if (targetDir && code) {
        this.emit("wmul:rebind-analog-key", { direction: targetDir, code });
      } else {
        this.render();
      }
    };
    window.addEventListener("keydown", this.keyCaptureHandler, true);
  }

  private startCapture(portId: number, button: string): void {
    this.cancelCapture();
    this.capturing = { portId, button };
    this.render();

    this.keyCaptureHandler = (ev: KeyboardEvent) => {
      ev.preventDefault();
      ev.stopPropagation();
      const code = ev.code === "Escape" ? "" : ev.code;
      const cap = this.capturing;
      this.cancelCapture();
      if (cap && code) {
        this.emit("wmul:rebind-key", { portId: cap.portId, button: cap.button, code });
      } else {
        this.render();
      }
    };
    window.addEventListener("keydown", this.keyCaptureHandler, true);
  }

  private render(): void {
    if (!this.bindings) {
      this.innerHTML = `<section class="wmul-panel"><h3 class="wmul-panel-title">Input Mapper</h3><p class="wmul-hint">Loading ports...</p></section>`;
      return;
    }

    const gpText =
      this.gamepads.length > 0
        ? this.gamepads.map((g, i) => `P${i + 1}: ${g}`).join(" • ")
        : "No Web Gamepads detected (connect up to 4 pads with 6 axes & rumble, or use split keyboard)";

    const portsHtml = this.bindings.ports
      .map((port) => {
        const rows = Object.entries(port.buttons)
          .map(([btn, code]) => {
            const isCap =
              this.capturing?.portId === port.portId && this.capturing?.button === btn;
            return `
              <div class="wmul-bind-row">
                <span class="wmul-bind-name">${btn}</span>
                <button type="button" class="wmul-btn wmul-bind-btn ${isCap ? "is-active" : ""}" data-port="${port.portId}" data-btn="${btn}">
                  ${isCap ? "Press any key..." : code || "Unbound"}
                </button>
              </div>
            `;
          })
          .join("");
        return `
          <div class="wmul-port-card">
            <h4>${port.label}</h4>
            <div class="wmul-bind-list">${rows}</div>
          </div>
        `;
      })
      .join("");

    const kbdPort = this.descriptor?.inputPorts.find((p) => p.device.kind === "keyboard-matrix");
    const relMousePort = this.descriptor?.inputPorts.find(
      (p) => p.device.kind === "pointer" && p.device.relative,
    );

    const isPc88 = this.descriptor?.slug === "pc88";
    const isPc98 = this.descriptor?.slug === "pc98";
    const isX68k = this.descriptor?.slug === "x68k";
    const isDos = this.descriptor?.slug === "dos";
    const isFmTowns = this.descriptor?.slug === "fmtowns";
    const isC64 = this.descriptor?.slug === "c64";
    const isAmiga = this.descriptor?.slug === "amiga";
    const layoutDisplayName = (layout: KeyboardLayoutId): string =>
      isC64
        ? getC64LayoutDisplayName(layout)
        : isAmiga
          ? getAmigaLayoutDisplayName(layout)
          : isDos
            ? getDosLayoutDisplayName(layout)
            : isFmTowns
              ? getFmTownsLayoutDisplayName(layout)
              : isPc98
                ? getPc98LayoutDisplayName(layout)
                : isPc88
                  ? getPc88LayoutDisplayName(layout)
                  : isX68k
                    ? getX68kLayoutDisplayName(layout)
                    : getMsxLayoutDisplayName(layout);
    const layoutHint = isC64
      ? getC64LayoutHint(this.keyboardLayout)
      : isAmiga
        ? getAmigaLayoutHint(this.keyboardLayout)
        : isDos
          ? getDosLayoutHint(this.keyboardLayout)
          : isFmTowns
            ? getFmTownsLayoutHint(this.keyboardLayout)
            : isPc98
              ? getPc98LayoutHint(this.keyboardLayout)
              : isPc88
                ? getPc88LayoutHint(this.keyboardLayout)
                : isX68k
                  ? getX68kLayoutHint(this.keyboardLayout)
                  : getMsxLayoutHint(this.keyboardLayout);
    const kbdPassthroughHint = isC64
      ? "Space, Return, RUN/STOP (Esc), Cursor Keys, F1–F4, and RESTORE (PageUp NMI) work in C64 immediately (press P to Pause, F6 to Quick-Save, Alt+J to swap Joy Ports 1/2). Enable Capture for full 8×8 CIA1 typing (press Shift+Esc or Ctrl+Shift+K to release)."
      : isAmiga
        ? "Space, Return, Esc, Arrows, Numpad, Del, Help (PageDown/Insert), Left/Right Amiga, and F1–F5 work in Amiga immediately (press P to Pause, F6 to Quick-Save). Enable Capture for full CIAA keyboard matrix typing (press Shift+Esc or Ctrl+Shift+K to release)."
        : isDos
          ? "Space, Enter, Arrows, Ctrl/Alt, Esc, and F1–F5 work in MS-DOS immediately (press P to Pause, F6 to Quick-Save). Enable Capture for full 128-key XT/AT typing & unshifted Esc (press Shift+Esc or Ctrl+Shift+K to release)."
          : isFmTowns
            ? "Space, Enter, Arrows, Numpad, Esc, and F1–F5 work in FM Towns immediately (press P to Pause, F6 to Quick-Save). Enable Capture for full JIS/Intl typing (PF1–PF20, Kana/Kanji/Break) & unshifted Esc (press Shift+Esc or Ctrl+Shift+K to release)."
            : isPc98
              ? "Space, Enter, Arrows, Numpad, Esc, and F1–F5 work in PC-98 software immediately (press P to Pause, F6 to Quick-Save). Enable Capture for full 16×8 PC-98 typing (NFER/XFER/VF1–5/ROLL/HELP/COPY) & unshifted Esc (press Shift+Esc or Ctrl+Shift+K to release)."
              : isPc88
                ? "Space, Enter, Arrows, Numpad, Esc, and F1–F5 work in PC-8801 games immediately (press P to Pause, F6 to Quick-Save). Enable Capture for full A–Z/0–9/JIS typing & unshifted Esc (press Shift+Esc or Ctrl+Shift+K to release)."
                : isX68k
                  ? "Space, Enter, Arrows, Numpad, Esc, OPT.1/OPT.2 (Alt), and Function keys work in X68000 games immediately (press P to Pause). Enable Capture to route full A–Z/0–9/JIS typing into X68000."
                  : "Space, Enter, Arrows, and F1–F4 work in MSX games immediately (press P to Pause). Enable Capture to route full A–Z/0–9/IME typing into MSX.";
    const kbdCaptureOnLabel =
      isPc88 || isPc98 || isDos || isFmTowns || isC64 || isAmiga
        ? "Keyboard Capture: ON (Shift+Esc or Ctrl+Shift+K to release)"
        : "Keyboard Capture: ON (Esc to release)";

    const kbdMatrixHtml =
      kbdPort && kbdPort.device.kind === "keyboard-matrix"
        ? `
          <div class="wmul-port-card" data-el="kbd-matrix-card">
            <h4>${kbdPort.label} (${kbdPort.device.rows}×${kbdPort.device.cols} Matrix)</h4>
            <div class="wmul-field">
              <label for="wmul-kbd-layout">Keyboard Layout</label>
              <select id="wmul-kbd-layout" class="wmul-select" data-el="kbd-layout">
                ${kbdPort.device.layouts
                  .map(
                    (layout) =>
                      `<option value="${layout}" ${layout === this.keyboardLayout ? "selected" : ""}>${layoutDisplayName(layout)}</option>`,
                  )
                  .join("")}
              </select>
            </div>
            <div class="wmul-row">
              <button
                type="button"
                class="wmul-btn ${this.keyboardCaptured ? "wmul-btn--accent is-active" : ""}"
                data-el="kbd-capture-toggle"
              >
                ${this.keyboardCaptured ? kbdCaptureOnLabel : "Enable Keyboard Capture (Ctrl+Shift+K)"}
              </button>
            </div>
            <p class="wmul-hint">${layoutHint}</p>
            <p class="wmul-hint">${kbdPassthroughHint}</p>
          </div>
        `
        : "";

    const isSnes = this.descriptor?.slug === "snes";
    const snesMousePortSelectHtml = isSnes
      ? `
            <div class="wmul-field">
              <label for="wmul-snes-mouse-port">SNES Mouse Port</label>
              <select id="wmul-snes-mouse-port" class="wmul-select" data-el="snes-mouse-port">
                <option value="-1" ${this.snesMousePort === -1 ? "selected" : ""}>Auto / Off (attach on Pointer Lock)</option>
                <option value="0" ${this.snesMousePort === 0 ? "selected" : ""}>Port 1 (Player 1)</option>
                <option value="1" ${this.snesMousePort === 1 ? "selected" : ""}>Port 2 (Player 2)</option>
              </select>
            </div>
      `
      : "";

    const mouseHtml =
      relMousePort && relMousePort.device.kind === "pointer"
        ? `
          <div class="wmul-port-card" data-el="mouse-lock-card">
            <h4>${relMousePort.label} (${relMousePort.device.buttons}-Button Relative)</h4>
            ${snesMousePortSelectHtml}
            <div class="wmul-row">
              <button
                type="button"
                class="wmul-btn ${this.pointerLocked ? "wmul-btn--accent is-active" : ""}"
                data-el="mouse-lock-btn"
              >
                ${this.pointerLocked ? "Mouse Locked (Press Esc to release)" : "Lock Mouse to Display (Pointer Lock)"}
              </button>
            </div>
            <p class="wmul-hint">Streams relative X/Y movement deltas and Left/Right buttons via browser Pointer Lock.</p>
          </div>
        `
        : "";

    const isNds = this.descriptor?.slug === "nds";
    const ndsControlsHtml = isNds
      ? `
          <div class="wmul-port-card" data-el="nds-controls-card">
            <h4>NDS Touch, Microphone &amp; Lid</h4>
            <p class="wmul-hint">Click or touch directly on the Bottom Screen (Display 1) for absolute 256×192 stylus input.</p>
            <div class="wmul-row wmul-mt">
              <button
                type="button"
                class="wmul-btn ${this.syntheticBlowActive ? "wmul-btn--accent is-active" : ""}"
                data-el="nds-mic-blow"
              >
                ${this.syntheticBlowActive ? "Blowing (Hold)" : "Synthetic Blow (Hold)"}
              </button>
              <button
                type="button"
                class="wmul-btn ${this.liveMicActive ? "wmul-btn--accent is-active" : ""}"
                data-el="nds-live-mic"
              >
                ${this.liveMicActive ? "Live Mic: ON" : "Enable Live Mic"}
              </button>
            </div>
            <label class="wmul-check wmul-mt">
              <input type="checkbox" data-el="nds-lid-close" ${this.lidClosed ? "checked" : ""} />
              <span>Lid Closed (Handheld Sleep Switch)</span>
            </label>
          </div>
        `
      : "";

    const isGb = this.descriptor?.slug === "gb";
    const gbControlsHtml = isGb
      ? `
          <div class="wmul-port-card" data-el="gb-controls-card">
            <h4>GB / GBC Handheld &amp; MBC5 Rumble</h4>
            <p class="wmul-hint">1P Handheld Pad (D-Pad, A, B, Start, Select) with neutral MIT SVG touch overlay. MBC5 Rumble cartridges drive connected Web Gamepad haptic motors automatically via <code>vibrationActuator</code>.</p>
          </div>
        `
      : "";

    const isPsx = this.descriptor?.slug === "psx";
    const psxControlsHtml = isPsx
      ? `
          <div class="wmul-port-card" data-el="psx-controls-card">
            <h4>PSX 4P DualShock &amp; Rumble</h4>
            <div class="wmul-field">
              <label for="wmul-input-psx-ctrl-mode">Controller Mode</label>
              <select id="wmul-input-psx-ctrl-mode" class="wmul-select" data-el="input-psx-ctrl-mode">
                <option value="dualshock" ${this.psxControllerMode === "dualshock" ? "selected" : ""}>DualShock (Dual Analog LX/LY/RX/RY + Rumble)</option>
                <option value="digital" ${this.psxControllerMode === "digital" ? "selected" : ""}>Digital Pad (Classic)</option>
              </select>
            </div>
            <p class="wmul-hint">Supports up to 4P Multitap DualShock controllers (D-Pad, N/S/E/W, L1/L2/L3, R1/R2/R3, Dual Analog) with dual-motor haptic Rumble via Web Gamepad API.</p>
          </div>
        `
      : "";

    const isPce = this.descriptor?.slug === "pce";
    const x68kControlsHtml = isX68k
      ? `
          <div class="wmul-port-card" data-el="x68k-controls-card">
            <h4>X68000 2P Joypads (Atari / 6-Button / CyberStick)</h4>
            <div class="wmul-field">
              <label for="wmul-x68k-joypad-mode">Joypad / Virtual Pad Profile</label>
              <select id="wmul-x68k-joypad-mode" class="wmul-select" data-el="x68k-joypad-mode">
                <option value="6-button" ${this.x68kJoypadMode === "6-button" ? "selected" : ""}>6-Button Joypad (A/B/X/Y/L/R + Mode)</option>
                <option value="atari-2btn" ${this.x68kJoypadMode === "atari-2btn" ? "selected" : ""}>Atari 2-Button Joystick (A/B)</option>
                <option value="cyberstick" ${this.x68kJoypadMode === "cyberstick" ? "selected" : ""}>Analog CyberStick (Dual Axis + Throttle)</option>
              </select>
            </div>
            <p class="wmul-hint">Supports 2P i8255 PPI joypads, 2-button SCC Bus Mouse (Pointer Lock), and full MFP USART JIS/Intl keyboard matrix over 128B InputFrame.</p>
          </div>
        `
      : "";
    const pceControlsHtml = isPce
      ? `
          <div class="wmul-port-card" data-el="pce-controls-card">
            <h4>PCE 4P Multitap, Avenue Pad 6 &amp; Turbo</h4>
            <div class="wmul-field">
              <label for="wmul-pce-pad-mode">Controller Mode</label>
              <select id="wmul-pce-pad-mode" class="wmul-select" data-el="pce-pad-mode">
                <option value="2-button" ${this.pcePadConfig.mode === "2-button" ? "selected" : ""}>2-Button Pad (I, II, Select, Run)</option>
                <option value="6-button" ${this.pcePadConfig.mode === "6-button" ? "selected" : ""}>6-Button Avenue Pad 6 (I–VI, Select, Run)</option>
              </select>
            </div>
            <label class="wmul-check">
              <input type="checkbox" data-el="pce-turbo-i" ${this.pcePadConfig.turboI ? "checked" : ""} />
              <span>Turbo I (Rapid-Fire Button I)</span>
            </label>
            <label class="wmul-check">
              <input type="checkbox" data-el="pce-turbo-ii" ${this.pcePadConfig.turboII ? "checked" : ""} />
              <span>Turbo II (Rapid-Fire Button II)</span>
            </label>
            <p class="wmul-hint">Supports up to 4P local Multitap over 128B InputFrame (D-Pad, I–VI, Run, Select). Switching 2-Button / 6-Button updates the neutral MIT SVG touch pad immediately.</p>
          </div>
        `
      : "";

    const isMd = this.descriptor?.slug === "md";
    const mdControlsHtml = isMd
      ? `
          <div class="wmul-port-card" data-el="md-controls-card">
            <h4>Mega Drive 4P Multitap &amp; 3/6-Button Pad</h4>
            <div class="wmul-field">
              <label for="wmul-md-pad-mode">Controller Mode</label>
              <select id="wmul-md-pad-mode" class="wmul-select" data-el="md-pad-mode">
                <option value="6button" ${this.mdPadMode === "6button" ? "selected" : ""}>6-Button Pad (A/B/C/X/Y/Z, Start, Mode)</option>
                <option value="3button" ${this.mdPadMode === "3button" ? "selected" : ""}>3-Button Pad (A/B/C, Start)</option>
              </select>
            </div>
            <p class="wmul-hint">Supports up to 4P local Team Player / 4-Way Play over 128B InputFrame. Switching 3/6-Button updates the neutral MIT SVG touch pad immediately.</p>
          </div>
        `
      : "";

    const isSms = this.descriptor?.slug === "sms";
    const smsControlsHtml = isSms
      ? `
          <div class="wmul-port-card" data-el="sms-controls-card">
            <h4>SMS / Game Gear 2P Pad</h4>
            <p class="wmul-hint">2P Gamepad on Master System (D-Pad, 1, 2, Pause NMI) and 1P on Game Gear (D-Pad, 1, 2, Start) with neutral MIT SVG touch overlay.</p>
          </div>
        `
      : "";

    const isN64 = this.descriptor?.slug === "n64";
    const n64ControlsHtml = isN64
      ? `
          <div class="wmul-port-card" data-el="n64-controls-card">
            <h4>N64 4P Controllers, Octagonal Gate &amp; Paks</h4>
            ${[0, 1, 2, 3]
              .map((portIdx) => {
                const pak = this.n64ControllerPaks[portIdx] ?? "mempak";
                return `
                  <div class="wmul-field">
                    <label for="wmul-n64-pak-${portIdx}">Port ${portIdx + 1} Expansion Pak</label>
                    <select id="wmul-n64-pak-${portIdx}" class="wmul-select" data-n64-pak-port="${portIdx}">
                      <option value="mempak" ${pak === "mempak" ? "selected" : ""}>Controller Pak (32 KiB OPFS)</option>
                      <option value="rumble" ${pak === "rumble" ? "selected" : ""}>Rumble Pak (Web Gamepad Haptics)</option>
                      <option value="none" ${pak === "none" ? "selected" : ""}>None</option>
                    </select>
                  </div>
                `;
              })
              .join("")}
            <p class="wmul-hint">4P N64 pads apply octagonal-gate analog clamping (cardinal ±1.0, 45° diagonal ±0.707) and route 4P Rumble Pak motor telemetry to connected Web Gamepads via <code>vibrationActuator</code>.</p>
          </div>
        `
      : "";

    const isDc = this.descriptor?.slug === "dc";
    const dcControlsHtml = isDc
      ? `
          <div class="wmul-port-card" data-el="dc-controls-card">
            <h4>Dreamcast 4P Maple Bus (Analog L/R Triggers, VMU &amp; Jump Pack Rumble)</h4>
            ${[0, 1, 2, 3]
              .map((portIdx) => {
                const slot = this.dcMaplePorts[portIdx] ?? "vmu-rumble";
                const letter = ["A", "B", "C", "D"][portIdx] ?? String(portIdx + 1);
                return `
                  <div class="wmul-field">
                    <label for="wmul-dc-maple-${portIdx}">Port ${letter} (P${portIdx + 1}) Maple Accessories</label>
                    <select id="wmul-dc-maple-${portIdx}" class="wmul-select" data-dc-maple-port="${portIdx}">
                      <option value="vmu-rumble" ${slot === "vmu-rumble" ? "selected" : ""}>VMU (128 KiB + 48×32 LCD) + Jump Pack Rumble</option>
                      <option value="vmu-only" ${slot === "vmu-only" ? "selected" : ""}>VMU Only (128 KiB OPFS + LCD)</option>
                      <option value="rumble-only" ${slot === "rumble-only" ? "selected" : ""}>Jump Pack Rumble Only</option>
                      <option value="none" ${slot === "none" ? "selected" : ""}>None (Controller Only)</option>
                    </select>
                  </div>
                `;
              })
              .join("")}
            <p class="wmul-hint">Maps 4P D-Pad, A/B/X/Y/Start, Analog Stick (LX/LY), and <strong>Analog L &amp; R Triggers (LT/RT)</strong> directly onto the 128B InputFrame, routing 4P Jump Pack Rumble to connected Web Gamepads via <code>vibrationActuator</code>.</p>
          </div>
        `
      : "";

    const isSaturn = this.descriptor?.slug === "saturn";
    const saturnControlsHtml = isSaturn
      ? `
          <div class="wmul-port-card" data-el="saturn-controls-card">
            <h4>Sega Saturn 2P Control Pad &amp; 3D Control Pad</h4>
            <div class="wmul-field">
              <label for="wmul-saturn-pad-mode">Controller Mode</label>
              <select id="wmul-saturn-pad-mode" class="wmul-select" data-el="saturn-pad-mode">
                <option value="standard-6btn" ${this.saturnPadMode === "standard-6btn" ? "selected" : ""}>Standard 6-Button Pad (A/B/C/X/Y/Z, L/R, Start)</option>
                <option value="3d-pad" ${this.saturnPadMode === "3d-pad" ? "selected" : ""}>3D Control Pad (Analog LX/LY + Analog LT/RT)</option>
              </select>
            </div>
            <p class="wmul-hint">Maps 2P D-Pad, 6 face buttons (A/B/C/X/Y/Z), L/R shoulders, Start, and <strong>3D Control Pad analog thumbstick + LT/RT triggers</strong> over the 128B InputFrame. Switching modes updates the neutral MIT SVG touch pad immediately.</p>
          </div>
        `
      : "";

    const is32x = this.descriptor?.slug === "32x";
    const sega32xControlsHtml = is32x
      ? `
          <div class="wmul-port-card" data-el="32x-controls-card">
            <h4>Sega 32X 4P Multitap &amp; 3/6-Button Pad</h4>
            <div class="wmul-field">
              <label for="wmul-32x-pad-mode">Controller Mode</label>
              <select id="wmul-32x-pad-mode" class="wmul-select" data-el="32x-pad-mode">
                <option value="6button" ${this.sega32xPadMode === "6button" ? "selected" : ""}>6-Button Pad (A/B/C/X/Y/Z, Start, Mode)</option>
                <option value="3button" ${this.sega32xPadMode === "3button" ? "selected" : ""}>3-Button Pad (A/B/C, Start)</option>
              </select>
            </div>
            <p class="wmul-hint">Supports 2P/4P Mega Drive / 32X 3-button and 6-button pads over 128B InputFrame. Switching modes updates the neutral MIT SVG touch pad immediately.</p>
          </div>
        `
      : "";

    const isNeoGeo = this.descriptor?.slug === "neogeo";
    const neogeoControlsHtml = isNeoGeo
      ? `
          <div class="wmul-port-card" data-el="neogeo-controls-card">
            <h4>SNK Neo Geo 2P Arcade Stick (${this.neogeoMachineMode.toUpperCase()})</h4>
            <p class="wmul-hint">2P 8-way arcade stick + 4 action buttons (A/B/C/D) + Start + Select/Coin + P1 MVS Service &amp; Test/Soft-DIP switches mapped over the 128B InputFrame with neutral MIT SVG touch overlay.</p>
          </div>
        `
      : "";

    const isCps = this.descriptor?.slug === "cps";
    const cpsControlsHtml = isCps
      ? `
          <div class="wmul-port-card" data-el="cps-controls-card">
            <h4>Capcom CPS-1 / CPS-2 Arcade Controls (2P 6-Btn / 4P)</h4>
            <div class="wmul-field">
              <label for="wmul-cps-input-players">Player Layout</label>
              <select id="wmul-cps-input-players" class="wmul-select" data-el="cps-input-players">
                <option value="2" ${this.cpsPlayers === 2 ? "selected" : ""}>2P 6-Button Fighting (LP/MP/HP + LK/MK/HK)</option>
                <option value="4" ${this.cpsPlayers === 4 ? "selected" : ""}>4P Arcade Co-Op (Ports 1–4)</option>
              </select>
            </div>
            <label class="wmul-check">
              <input type="checkbox" data-el="cps-input-tate-rotate-controls" ${this.cpsTateRotateControls ? "checked" : ""} />
              <span>Rotate D-Pad Axes in TATE Vertical Mode (${this.cpsRotation})</span>
            </label>
            <p class="wmul-hint">Supports 2P 6-button fighting and 4P beat-'em-up layouts (Coin, Start, P1 Service &amp; Test) over 128B InputFrame with neutral MIT SVG 6-button touch overlay.</p>
          </div>
        `
      : "";

    const isWs = this.descriptor?.slug === "ws";
    const wsControlsHtml = isWs
      ? `
          <div class="wmul-port-card" data-el="ws-controls-card">
            <h4>Bandai WonderSwan Dual-D-Pad Controls (${this.wsOrientation})</h4>
            <label class="wmul-check">
              <input type="checkbox" data-el="ws-input-auto-rotate-controls" ${this.wsAutoRotateControls ? "checked" : ""} />
              <span>Auto-Rotate X1–X4 / Y1–Y4 in Vertical TATE 90° CCW Mode</span>
            </label>
            <p class="wmul-hint">1P Dual-D-Pad (X1–X4, Y1–Y4, A, B, Start) mapped over 128B InputFrame. Gamepad Left Stick drives X1–X4 and Right Stick drives Y1–Y4; adaptive neutral MIT SVG touch overlay updates on orientation changes.</p>
          </div>
        `
      : "";

    const isNgp = this.descriptor?.slug === "ngp";
    const ngpControlsHtml = isNgp
      ? `
          <div class="wmul-port-card" data-el="ngp-controls-card">
            <h4>SNK Neo Geo Pocket 8-Way Thumbstick Controls</h4>
            <p class="wmul-hint">1P 8-way thumbstick D-Pad + A, B &amp; Option mapped over 128B InputFrame with neutral MIT SVG touch overlay.</p>
          </div>
        `
      : "";

    const isVb = this.descriptor?.slug === "vb";
    const vbControlsHtml = isVb
      ? `
          <div class="wmul-port-card" data-el="vb-controls-card">
            <h4>Nintendo Virtual Boy Dual-D-Pad Controls (L-Pad + R-Pad)</h4>
            <p class="wmul-hint">1P Dual-D-Pad (L-Pad + R-Pad, A, B, L, R, Start, Select) mapped over 128B InputFrame. Modern W3C Gamepad Right Analog Stick automatically drives R-Pad (R_UP/R_DOWN/R_LEFT/R_RIGHT).</p>
          </div>
        `
      : "";

    const dosControlsHtml = isDos
      ? `
          <div class="wmul-port-card" data-el="dos-controls-card">
            <h4>MS-DOS 2P Gameport Joystick &amp; PS/2 / Serial 3-Button Mouse</h4>
            <p class="wmul-hint">Supports 128-key US/Intl PC keyboard matrix, 3-button relative PS/2 / Serial mouse (Pointer Lock), and 2P analog Gameport joysticks (LX/LY + 4 buttons) with neutral MIT SVG touch overlay.</p>
          </div>
        `
      : "";

    const fmtownsControlsHtml = isFmTowns
      ? `
          <div class="wmul-port-card" data-el="fmtowns-controls-card">
            <h4>FM Towns 2P 6-Button Towns Pad &amp; Bus Mouse</h4>
            <p class="wmul-hint">Supports 2P 6-button Towns Pads (A/B/C/X/Y/Z, SELECT, RUN), 2-button Bus Mouse (Pointer Lock), and JIS/Intl keyboard matrix over 128B InputFrame with neutral MIT SVG touch overlay.</p>
          </div>
        `
      : "";

    const isMcd = this.descriptor?.slug === "mcd";
    const mcdControlsHtml = isMcd
      ? `
          <div class="wmul-port-card" data-el="mcd-controls-card">
            <h4>Sega Mega-CD 2P/4P 3-Button &amp; 6-Button Pad</h4>
            <div class="wmul-field">
              <label for="wmul-mcd-pad-mode">Controller Mode</label>
              <select id="wmul-mcd-pad-mode" class="wmul-select" data-el="mcd-pad-mode">
                <option value="6button" ${this.mcdPadMode === "6button" ? "selected" : ""}>6-Button Pad (A/B/C/X/Y/Z, Start, Mode)</option>
                <option value="3button" ${this.mcdPadMode === "3button" ? "selected" : ""}>3-Button Pad (A/B/C, Start)</option>
              </select>
            </div>
            <p class="wmul-hint">Supports 2P/4P Mega Drive / Mega-CD 3-button and 6-button pads over 128B InputFrame. Switching modes updates the neutral MIT SVG touch pad immediately.</p>
          </div>
        `
      : "";

    const c64ControlsHtml = isC64
      ? `
          <div class="wmul-port-card" data-el="c64-controls-card">
            <h4>Commodore 64 Control Ports 1/2 &amp; 1351 Mouse</h4>
            <div class="wmul-row">
              <button
                type="button"
                class="wmul-btn ${this.c64JoySwap ? "wmul-btn--accent is-active" : ""}"
                data-el="c64-joy-swap-btn"
                title="Swap C64 Control Ports 1 and 2 (Alt+J)"
              >
                ${this.c64JoySwap ? "Joystick Ports Swapped (Port 1 Primary · Alt+J)" : "Swap Joystick Ports 1/2 (Port 2 Primary · Alt+J)"}
              </button>
            </div>
            <label class="wmul-check wmul-mt">
              <input type="checkbox" data-el="c64-input-mouse-1351" ${this.c64Mouse1351 ? "checked" : ""} />
              <span>Commodore 1351 Proportional Mouse (SID POTX/POTY)</span>
            </label>
            <p class="wmul-hint">Most C64 games use Control Port 2 by default. Press <strong>Alt+J</strong> anytime to toggle Port 1/2 swap without opening settings. RESTORE NMI is mapped to <code>PageUp</code>.</p>
          </div>
        `
      : "";

    const amigaControlsHtml = isAmiga
      ? `
          <div class="wmul-port-card" data-el="amiga-controls-card">
            <h4>Amiga Bus Mouse (Port 0), 2P Joysticks &amp; CD32 Pad (Port 1)</h4>
            <label class="wmul-check">
              <input type="checkbox" data-el="amiga-input-cd32-pad" ${this.amigaCd32Pad ? "checked" : ""} />
              <span>CD32 7-Button Pad Mode (Red/Blue/Green/Yellow, Play, Rew, Fwd)</span>
            </label>
            <p class="wmul-hint">Port 0 streams 3-button quadrature Bus Mouse (L/M/R) via Pointer Lock; Port 1 maps primary joystick or CD32 7-button pad. Switching CD32 mode updates the neutral MIT SVG touch pad immediately.</p>
          </div>
        `
      : "";

    const isColeco = this.descriptor?.slug === "coleco";
    const colecoControlsHtml = isColeco
      ? `
          <div class="wmul-port-card" data-el="coleco-controls-card">
            <h4>ColecoVision 2P Joysticks, 12-Key Keypad &amp; Roller</h4>
            <div class="wmul-field">
              <label for="wmul-coleco-input-controller">Controller Profile</label>
              <select id="wmul-coleco-input-controller" class="wmul-select" data-el="coleco-input-controller">
                <option value="standard" ${this.colecoController === "standard" ? "selected" : ""}>Standard 2-Button + 12-Key Keypad</option>
                <option value="super-action" ${this.colecoController === "super-action" ? "selected" : ""}>Super Action (4 Fire + Spinner + Keypad)</option>
                <option value="roller" ${this.colecoController === "roller" ? "selected" : ""}>Roller Controller (Trackball / Pointer Lock)</option>
              </select>
            </div>
            <p class="wmul-hint">2P 8-way joystick + Left/Right fire (+ Purple/Blue on Super Action) + full 12-key keypad (<code>0–9</code>, <code>*</code>, <code>#</code>). Enable the Virtual Touch Pad to open the compact toggleable <code>123</code> keypad drawer; lock mouse for Roller Controller X/Y deltas.</p>
          </div>
        `
      : "";

    const isAtari = this.descriptor?.slug === "atari";
    const atariControlsHtml = isAtari
      ? `
          <div class="wmul-port-card" data-el="atari-controls-card">
            <h4>Atari 2600 / 7800 Controllers, Paddles &amp; Console Switches</h4>
            <div class="wmul-field">
              <label for="wmul-atari-input-controller">Controller Profile</label>
              <select id="wmul-atari-input-controller" class="wmul-select" data-el="atari-input-controller">
                <option value="joystick" ${this.atariController === "joystick" ? "selected" : ""}>CX40 1-Button Joystick (2600 / 7800)</option>
                <option value="proline" ${this.atariController === "proline" ? "selected" : ""}>CX24 ProLine 2-Button Joystick (7800)</option>
                <option value="paddle" ${this.atariController === "paddle" ? "selected" : ""}>CX30 Analog Paddles (Axes / Pointer Lock)</option>
              </select>
            </div>
            <div class="wmul-row wmul-mt">
              <button type="button" class="wmul-btn" data-atari-momentary="reset" title="Hold Atari Console Reset Switch">Console Reset</button>
              <button type="button" class="wmul-btn" data-atari-momentary="select" title="Hold Atari Game Select Switch">Game Select</button>
              <button type="button" class="wmul-btn" data-atari-momentary="pause7800" title="Hold Atari 7800 Pause Button"${this.atariActiveModel === "atari2600" ? ' data-atari-7800-hint="true"' : ""}>7800 Pause</button>
            </div>
            <label class="wmul-check wmul-mt">
              <input type="checkbox" data-el="atari-switch-bw" ${this.atariConsoleSwitches.bwMode ? "checked" : ""} />
              <span>TV Type: B&amp;W Mode (unchecked = Color)</span>
            </label>
            <label class="wmul-check">
              <input type="checkbox" data-el="atari-switch-left-diff" ${this.atariConsoleSwitches.leftDifficultyA ? "checked" : ""} />
              <span>Left Difficulty: A / Pro (unchecked = B / Novice)</span>
            </label>
            <label class="wmul-check">
              <input type="checkbox" data-el="atari-switch-right-diff" ${this.atariConsoleSwitches.rightDifficultyA ? "checked" : ""} />
              <span>Right Difficulty: A / Pro (unchecked = B / Novice)</span>
            </label>
            <p class="wmul-hint">Paddles stream via gamepad analog axes (P1/P2 LX/LY), keyboard stick keys, or Pointer Lock. Console switches drive <code>InputFrame.system_flags</code> directly.</p>
          </div>
        `
      : "";

    const isLynx = this.descriptor?.slug === "lynx";
    const lynxControlsHtml = isLynx
      ? `
          <div class="wmul-port-card" data-el="lynx-controls-card">
            <h4>Atari Lynx TATE Controls &amp; Screen-Flip (${this.lynxOrientation})</h4>
            <div class="wmul-field">
              <label for="wmul-lynx-input-orientation">Orientation</label>
              <div class="wmul-row">
                <select id="wmul-lynx-input-orientation" class="wmul-select" data-el="lynx-input-orientation">
                  <option value="auto" ${this.lynxOrientation === "auto" ? "selected" : ""}>Auto (.lnx Header)</option>
                  <option value="normal" ${this.lynxOrientation === "normal" ? "selected" : ""}>Normal (160×102)</option>
                  <option value="left-90" ${this.lynxOrientation === "left-90" ? "selected" : ""}>TATE Left-90 (102×160)</option>
                  <option value="right-90" ${this.lynxOrientation === "right-90" ? "selected" : ""}>TATE Right-90 (102×160)</option>
                </select>
                <button type="button" class="wmul-btn" data-el="lynx-input-rotate-btn" title="Cycle Lynx TATE Orientation (Alt+R)">Alt+R</button>
              </div>
            </div>
            <label class="wmul-check">
              <input type="checkbox" data-el="lynx-input-auto-rotate" ${this.lynxAutoRotateControls ? "checked" : ""} />
              <span>Auto-Rotate D-Pad Axes in Left-90 / Right-90 TATE Mode</span>
            </label>
            <p class="wmul-hint">1P D-Pad, A, B, OPT1, OPT2, PAUSE over 128B InputFrame. Hold <strong>OPT2 + PAUSE</strong> for the authentic Lynx left-handed screen-flip combo; virtual touch layout adapts automatically to Normal/TATE.</p>
          </div>
        `
      : "";

    const hasAnalog = Boolean(this.bindings.analogKeys);
    const circularityOn = this.bindings.analogCircularityClamp ?? true;
    const analogCardHtml =
      hasAnalog && this.bindings.analogKeys
        ? `
          <div class="wmul-port-card" data-el="analog-stick-card">
            <h4>2-Axis Analog Stick (Keyboard + Gamepad + Touch)</h4>
            <label class="wmul-check">
              <input type="checkbox" data-el="circularity-clamp" ${circularityOn ? "checked" : ""} />
              <span>Circularity Clamping (unit-circle gate)</span>
            </label>
            <div class="wmul-bind-list wmul-mt">
              ${(["up", "down", "left", "right"] as const)
                .map((dir) => {
                  const isCap = this.capturingAnalogDir === dir;
                  const code = this.bindings!.analogKeys![dir];
                  return `
                    <div class="wmul-bind-row">
                      <span class="wmul-bind-name">STICK_${dir.toUpperCase()}</span>
                      <button type="button" class="wmul-btn wmul-bind-btn ${isCap ? "is-active" : ""}" data-analog-dir="${dir}">
                        ${isCap ? "Press key..." : code || "Unbound"}
                      </button>
                    </div>
                  `;
                })
                .join("")}
            </div>
            <p class="wmul-hint">Gamepad left stick &amp; virtual SVG thumbstick drive analog axes independently from the D-Pad.</p>
          </div>
        `
        : "";

    this.innerHTML = `
      <section class="wmul-panel">
        <div class="wmul-panel-head">
          <h3 class="wmul-panel-title">Dynamic Input Mapper (${this.bindings.systemSlug.toUpperCase()})</h3>
          <button type="button" class="wmul-btn" data-el="reset-keys">Defaults</button>
        </div>

        <p class="wmul-hint">${gpText}</p>

        <label class="wmul-check">
          <input type="checkbox" data-el="vpad-toggle" ${this.vpadVisible ? "checked" : ""} />
          <span>Show Neutral SVG Virtual Touch Pad</span>
        </label>

        <label class="wmul-slider-row">
          <span>Analog Deadzone: <strong>${Math.round(this.bindings.analogDeadzone * 100)}%</strong></span>
          <input type="range" min="0" max="0.45" step="0.01" value="${this.bindings.analogDeadzone}" data-el="deadzone" />
        </label>

        ${analogCardHtml}
        ${kbdMatrixHtml}
        ${mouseHtml}
        ${ndsControlsHtml}
        ${gbControlsHtml}
        ${psxControlsHtml}
        ${pceControlsHtml}
        ${mdControlsHtml}
        ${smsControlsHtml}
        ${x68kControlsHtml}
        ${n64ControlsHtml}
        ${dcControlsHtml}
        ${saturnControlsHtml}
        ${sega32xControlsHtml}
        ${neogeoControlsHtml}
        ${cpsControlsHtml}
        ${wsControlsHtml}
        ${ngpControlsHtml}
        ${vbControlsHtml}
        ${dosControlsHtml}
        ${fmtownsControlsHtml}
        ${mcdControlsHtml}
        ${c64ControlsHtml}
        ${amigaControlsHtml}
        ${colecoControlsHtml}
        ${atariControlsHtml}
        ${lynxControlsHtml}
        ${portsHtml}
      </section>
    `;

    this.querySelector<HTMLSelectElement>('[data-el="kbd-layout"]')?.addEventListener("change", (ev) => {
      const layout = (ev.target as HTMLSelectElement).value as KeyboardLayoutId;
      this.keyboardLayout = layout;
      this.emit("wmul:kbd-layout-change", { layout });
    });

    this.querySelector<HTMLButtonElement>('[data-el="kbd-capture-toggle"]')?.addEventListener("click", () => {
      this.emit("wmul:kbd-capture-toggle", { enabled: !this.keyboardCaptured });
    });

    this.querySelector<HTMLSelectElement>('[data-el="snes-mouse-port"]')?.addEventListener("change", (ev) => {
      const raw = Number((ev.target as HTMLSelectElement).value);
      const port: SnesMousePort = raw === 0 || raw === 1 ? raw : -1;
      this.snesMousePort = port;
      this.emit("wmul:snes-mouse-port-change", { port });
    });

    this.querySelector<HTMLSelectElement>('[data-el="input-psx-ctrl-mode"]')?.addEventListener("change", (ev) => {
      const mode = (ev.target as HTMLSelectElement).value as PsxControllerMode;
      this.psxControllerMode = mode;
      this.emit("wmul:psx-controller-mode-change", { mode });
    });

    this.querySelector<HTMLButtonElement>('[data-el="mouse-lock-btn"]')?.addEventListener("click", () => {
      this.emit("wmul:mouse-lock-toggle", { lock: !this.pointerLocked });
    });

    const ndsBlow = this.querySelector<HTMLButtonElement>('[data-el="nds-mic-blow"]');
    if (ndsBlow) {
      ndsBlow.addEventListener("pointerdown", (ev) => {
        ev.preventDefault();
        this.emit("wmul:mic-blow-set", { active: true });
      });
      const stop = (): void => this.emit("wmul:mic-blow-set", { active: false });
      ndsBlow.addEventListener("pointerup", stop);
      ndsBlow.addEventListener("pointercancel", stop);
      ndsBlow.addEventListener("pointerleave", stop);
    }

    this.querySelector<HTMLButtonElement>('[data-el="nds-live-mic"]')?.addEventListener("click", () => {
      this.emit("wmul:toggle-live-mic");
    });

    this.querySelector<HTMLInputElement>('[data-el="nds-lid-close"]')?.addEventListener("change", (ev) => {
      this.emit("wmul:lid-set", { closed: (ev.target as HTMLInputElement).checked });
    });

    const pceModeSel = this.querySelector<HTMLSelectElement>('[data-el="pce-pad-mode"]');
    const pceTurboI = this.querySelector<HTMLInputElement>('[data-el="pce-turbo-i"]');
    const pceTurboII = this.querySelector<HTMLInputElement>('[data-el="pce-turbo-ii"]');
    const emitPcePad = (): void => {
      if (!pceModeSel || !pceTurboI || !pceTurboII) return;
      this.pcePadConfig = {
        mode: pceModeSel.value as PcePadMode,
        turboI: pceTurboI.checked,
        turboII: pceTurboII.checked,
      };
      this.emit("wmul:pce-pad-mode-change", { config: { ...this.pcePadConfig } });
    };
    pceModeSel?.addEventListener("change", emitPcePad);
    pceTurboI?.addEventListener("change", emitPcePad);
    pceTurboII?.addEventListener("change", emitPcePad);

    this.querySelector<HTMLSelectElement>('[data-el="md-pad-mode"]')?.addEventListener("change", (ev) => {
      const mode = (ev.target as HTMLSelectElement).value as MdPadMode;
      this.mdPadMode = mode;
      this.emit("wmul:md-pad-mode-change", { mode });
    });

    this.querySelector<HTMLSelectElement>('[data-el="x68k-joypad-mode"]')?.addEventListener("change", (ev) => {
      const mode = (ev.target as HTMLSelectElement).value as X68kJoypadMode;
      this.x68kJoypadMode = mode;
      this.emit("wmul:x68k-joypad-mode-change", { mode });
    });

    this.querySelectorAll<HTMLSelectElement>("[data-n64-pak-port]").forEach((sel) => {
      sel.addEventListener("change", () => {
        const port = Number(sel.dataset.n64PakPort);
        const pak = sel.value as N64PakKind;
        if (port >= 0 && port <= 3) {
          this.n64ControllerPaks[port] = pak;
          this.emit("wmul:n64-controller-pak-change", { port, pak });
        }
      });
    });

    this.querySelectorAll<HTMLSelectElement>("[data-dc-maple-port]").forEach((sel) => {
      sel.addEventListener("change", () => {
        const port = Number(sel.dataset.dcMaplePort);
        const slot = sel.value as DcMapleSlotKind;
        if (port >= 0 && port <= 3) {
          this.dcMaplePorts[port] = slot;
          this.emit("wmul:dc-maple-port-change", { port, slot });
        }
      });
    });

    this.querySelector<HTMLSelectElement>('[data-el="saturn-pad-mode"]')?.addEventListener("change", (ev) => {
      const padMode = (ev.target as HTMLSelectElement).value as SaturnPadMode;
      this.saturnPadMode = padMode;
      this.emit("wmul:saturn-pad-mode-change", { padMode });
    });

    this.querySelector<HTMLSelectElement>('[data-el="32x-pad-mode"]')?.addEventListener("change", (ev) => {
      const mode = (ev.target as HTMLSelectElement).value as Sega32xPadMode;
      this.sega32xPadMode = mode;
      this.emit("wmul:32x-pad-mode-change", { mode });
    });

    this.querySelector<HTMLSelectElement>('[data-el="mcd-pad-mode"]')?.addEventListener("change", (ev) => {
      const mode = (ev.target as HTMLSelectElement).value as McdPadMode;
      this.mcdPadMode = mode;
      this.emit("wmul:mcd-pad-mode-change", { mode });
    });

    this.querySelector<HTMLButtonElement>('[data-el="c64-joy-swap-btn"]')?.addEventListener("click", () => {
      const joySwap = !this.c64JoySwap;
      this.c64JoySwap = joySwap;
      this.emit("wmul:c64-joy-swap-change", { joySwap });
    });

    this.querySelector<HTMLInputElement>('[data-el="c64-input-mouse-1351"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      this.c64Mouse1351 = enabled;
      this.emit("wmul:c64-mouse-1351-change", { enabled });
    });

    this.querySelector<HTMLInputElement>('[data-el="amiga-input-cd32-pad"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      this.amigaCd32Pad = enabled;
      this.emit("wmul:amiga-cd32-pad-change", { enabled });
    });

    this.querySelector<HTMLSelectElement>('[data-el="coleco-input-controller"]')?.addEventListener("change", (ev) => {
      const controller = (ev.target as HTMLSelectElement).value as ColecoControllerMode;
      this.colecoController = controller;
      this.emit("wmul:coleco-controller-change", { controller });
    });

    this.querySelector<HTMLSelectElement>('[data-el="atari-input-controller"]')?.addEventListener("change", (ev) => {
      const controller = (ev.target as HTMLSelectElement).value as AtariControllerMode;
      this.atariController = controller;
      this.emit("wmul:atari-controller-change", { controller });
    });

    const emitAtariSwitches = (): void => {
      this.emit("wmul:atari-switches-change", {
        switches: { ...this.atariConsoleSwitches },
      });
    };

    this.querySelector<HTMLInputElement>('[data-el="atari-switch-bw"]')?.addEventListener("change", (ev) => {
      this.atariConsoleSwitches = {
        ...this.atariConsoleSwitches,
        bwMode: (ev.target as HTMLInputElement).checked,
      };
      emitAtariSwitches();
    });

    this.querySelector<HTMLInputElement>('[data-el="atari-switch-left-diff"]')?.addEventListener("change", (ev) => {
      this.atariConsoleSwitches = {
        ...this.atariConsoleSwitches,
        leftDifficultyA: (ev.target as HTMLInputElement).checked,
      };
      emitAtariSwitches();
    });

    this.querySelector<HTMLInputElement>('[data-el="atari-switch-right-diff"]')?.addEventListener("change", (ev) => {
      this.atariConsoleSwitches = {
        ...this.atariConsoleSwitches,
        rightDifficultyA: (ev.target as HTMLInputElement).checked,
      };
      emitAtariSwitches();
    });

    this.querySelectorAll<HTMLButtonElement>("[data-atari-momentary]").forEach((btn) => {
      const sw = btn.dataset.atariMomentary as "reset" | "select" | "pause7800" | undefined;
      if (!sw) return;
      const press = (ev: Event): void => {
        ev.preventDefault();
        btn.classList.add("is-active");
        this.emit("wmul:atari-momentary-switch", { switchName: sw, pressed: true });
      };
      const release = (): void => {
        btn.classList.remove("is-active");
        this.emit("wmul:atari-momentary-switch", { switchName: sw, pressed: false });
      };
      btn.addEventListener("pointerdown", press);
      btn.addEventListener("pointerup", release);
      btn.addEventListener("pointercancel", release);
      btn.addEventListener("pointerleave", release);
      btn.addEventListener("keydown", (ev) => {
        if (ev.code === "Space" || ev.code === "Enter") press(ev);
      });
      btn.addEventListener("keyup", release);
    });

    this.querySelector<HTMLSelectElement>('[data-el="lynx-input-orientation"]')?.addEventListener("change", (ev) => {
      const orientation = (ev.target as HTMLSelectElement).value as LynxOrientation;
      this.lynxOrientation = orientation;
      this.emit("wmul:lynx-orientation-change", {
        orientation,
        autoRotateControls: this.lynxAutoRotateControls,
      });
    });

    this.querySelector<HTMLButtonElement>('[data-el="lynx-input-rotate-btn"]')?.addEventListener("click", () => {
      this.emit("wmul:lynx-rotate-cycle");
    });

    this.querySelector<HTMLInputElement>('[data-el="lynx-input-auto-rotate"]')?.addEventListener("change", (ev) => {
      const autoRotateControls = (ev.target as HTMLInputElement).checked;
      this.lynxAutoRotateControls = autoRotateControls;
      this.emit("wmul:lynx-orientation-change", {
        orientation: this.lynxOrientation,
        autoRotateControls,
      });
    });

    this.querySelector<HTMLSelectElement>('[data-el="cps-input-players"]')?.addEventListener("change", (ev) => {
      const players: CpsPlayers = Number((ev.target as HTMLSelectElement).value) === 4 ? 4 : 2;
      this.cpsPlayers = players;
      this.emit("wmul:cps-players-change", { players });
    });

    this.querySelector<HTMLInputElement>('[data-el="cps-input-tate-rotate-controls"]')?.addEventListener("change", (ev) => {
      const tateRotateControls = (ev.target as HTMLInputElement).checked;
      this.cpsTateRotateControls = tateRotateControls;
      this.emit("wmul:cps-rotation-change", {
        rotation: this.cpsRotation,
        tateRotateControls,
      });
    });

    this.querySelector<HTMLInputElement>('[data-el="ws-input-auto-rotate-controls"]')?.addEventListener("change", (ev) => {
      const autoRotateControls = (ev.target as HTMLInputElement).checked;
      this.wsAutoRotateControls = autoRotateControls;
      this.emit("wmul:ws-orientation-change", {
        orientation: this.wsOrientation,
        autoRotateControls,
      });
    });

    this.querySelector<HTMLButtonElement>('[data-el="reset-keys"]')?.addEventListener("click", () => {
      this.cancelCapture();
      this.emit("wmul:reset-bindings");
    });

    this.querySelector<HTMLInputElement>('[data-el="vpad-toggle"]')?.addEventListener("change", (ev) => {
      this.emit("wmul:vpad-set", { visible: (ev.target as HTMLInputElement).checked });
    });

    this.querySelector<HTMLInputElement>('[data-el="deadzone"]')?.addEventListener("input", (ev) => {
      const deadzone = Number((ev.target as HTMLInputElement).value);
      this.emit("wmul:deadzone-change", { deadzone });
    });

    this.querySelector<HTMLInputElement>('[data-el="circularity-clamp"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      this.emit("wmul:circularity-clamp-change", { enabled });
    });

    this.querySelectorAll<HTMLButtonElement>("[data-analog-dir]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const dir = btn.dataset.analogDir as keyof AnalogKeyBindings | undefined;
        if (dir) this.startAnalogCapture(dir);
      });
    });

    this.querySelectorAll<HTMLButtonElement>(".wmul-bind-btn[data-port]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const portId = Number(btn.dataset.port ?? 0);
        const button = btn.dataset.btn ?? "";
        this.startCapture(portId, button);
      });
    });
  }
}

if (typeof customElements !== "undefined" && !customElements.get("wmul-input-mapper")) {
  customElements.define("wmul-input-mapper", WmulInputMapperElement);
}
