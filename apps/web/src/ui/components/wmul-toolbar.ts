// SPDX-License-Identifier: MIT
// <wmul-toolbar> Web Component: system picker, ROM open, playback/FF/Rewind controls, quick states, panel drawer tabs.

import {
  DEFAULT_PC98_RUNTIME_CONFIG,
  SYSTEM_SLUGS,
  type Pc98MachineProfile,
  type Pc98RuntimeConfig,
  type Pc98SoundBoard,
  type SystemSlug,
} from "../../abi/types.js";
import type { FastForwardMode, RewindMode } from "../../pacing/frame-pacer.js";

export type PanelTabId = "none" | "display" | "input" | "storage" | "cheats" | "movie" | "server";

export interface ToolbarState {
  systemSlug: SystemSlug;
  running: boolean;
  fastForward: FastForwardMode;
  rewind: RewindMode;
  muted: boolean;
  hudVisible: boolean;
  vpadVisible: boolean;
  activePanel: PanelTabId;
  mediaName: string | null;
  isMockCore: boolean;
  hasKeyboardMatrix: boolean;
  keyboardCaptured: boolean;
  hasRelativePointer: boolean;
  pointerLocked: boolean;
  hasMicrophone: boolean;
  liveMicActive: boolean;
  syntheticBlowActive: boolean;
  lidClosed: boolean;
  pc98Config?: Pc98RuntimeConfig;
  serverConnected?: boolean;
  serverConnecting?: boolean;
}

export class WmulToolbarElement extends HTMLElement {
  private state: ToolbarState = {
    systemSlug: "nes",
    running: true,
    fastForward: "off",
    rewind: "off",
    muted: false,
    hudVisible: true,
    vpadVisible: false,
    activePanel: "display",
    mediaName: null,
    isMockCore: true,
    hasKeyboardMatrix: false,
    keyboardCaptured: false,
    hasRelativePointer: false,
    pointerLocked: false,
    hasMicrophone: false,
    liveMicActive: false,
    syntheticBlowActive: false,
    lidClosed: false,
    pc98Config: { ...DEFAULT_PC98_RUNTIME_CONFIG },
    serverConnected: false,
    serverConnecting: false,
  };

  private rendered = false;

  connectedCallback(): void {
    if (!this.rendered) {
      this.render();
      this.rendered = true;
    }
  }

  update(patch: Partial<ToolbarState>): void {
    this.state = { ...this.state, ...patch };
    if (!this.rendered) {
      this.render();
      this.rendered = true;
    } else {
      this.syncDom();
    }
  }

  private emit<T>(name: string, detail?: T): void {
    this.dispatchEvent(new CustomEvent(name, { detail, bubbles: true }));
  }

  private render(): void {
    const sysOptions = SYSTEM_SLUGS.map((slug) => {
      const label =
        slug === "gb"
          ? "GB / GBC"
          : slug === "pce"
            ? "PCE / TG-16"
            : slug === "pc88"
              ? "PC-8801"
              : slug === "md"
                ? "Mega Drive"
                : slug === "sms"
                  ? "SMS / Game Gear"
                  : slug === "x68k"
                    ? "X68000 / X68030"
                    : slug === "pc98"
                      ? "PC-9801 / 9821"
                      : slug === "dc"
                        ? "Dreamcast"
                        : slug === "saturn"
                          ? "Saturn"
                          : slug === "32x"
                            ? "Sega 32X"
                            : slug === "neogeo"
                              ? "Neo Geo"
                              : slug === "cps"
                                ? "CPS-1 / CPS-2"
                                : slug === "ws"
                                  ? "WonderSwan / Color"
                                  : slug === "ngp"
                                    ? "Neo Geo Pocket"
                                    : slug === "vb"
                                      ? "Virtual Boy"
                                      : slug === "dos"
                                        ? "MS-DOS / PC"
                                        : slug === "fmtowns"
                                          ? "FM Towns"
                                          : slug === "mcd"
                                            ? "Mega-CD / Sega CD"
                                            : slug === "c64"
                                              ? "Commodore 64"
                                              : slug === "amiga"
                                                ? "Amiga 500 / 1200"
                                                : slug === "coleco"
                                                  ? "ColecoVision"
                                                  : slug === "atari"
                                                    ? "Atari 2600 / 7800"
                                                    : slug === "lynx"
                                                      ? "Atari Lynx"
                                                      : slug.toUpperCase();
      return `<option value="${slug}">${label}</option>`;
    }).join("");

    this.innerHTML = `
      <header class="wmul-toolbar">
        <div class="wmul-toolbar-group wmul-brand-group">
          <svg class="wmul-logo" viewBox="0 0 28 28" width="24" height="24" aria-hidden="true">
            <rect x="2" y="2" width="24" height="24" rx="6" fill="#1f6feb" />
            <rect x="6" y="8" width="16" height="10" rx="2" fill="#0d1117" />
            <rect x="9" y="11" width="4" height="4" fill="#58a6ff" />
            <circle cx="18" cy="13" r="2" fill="#3fb950" />
            <rect x="10" y="20" width="8" height="2" rx="1" fill="#c9d1d9" />
          </svg>
          <span class="wmul-brand-name">wasmulator</span>
          <span class="wmul-badge" data-el="core-badge">Test Pattern</span>
          <button
            type="button"
            class="wmul-badge wmul-badge--btn"
            data-panel="server"
            data-el="server-mode-badge"
            title="Toggle Local Native Server pairing panel"
          >Pure WASM</button>
          <select class="wmul-select" data-el="system" aria-label="Target System">${sysOptions}</select>
          <div class="wmul-toolbar-group" data-el="pc98-toolbar-controls" hidden>
            <select class="wmul-select" data-el="pc98-tb-profile" aria-label="PC-98 Machine Profile" title="PC-98 Machine Profile">
              <option value="pc9801vm">VM (V30)</option>
              <option value="pc9801vx">VX (286)</option>
              <option value="pc9821">PC-9821 (386+PEGC)</option>
            </select>
            <select class="wmul-select" data-el="pc98-tb-sound" aria-label="PC-98 Sound Board" title="PC-98 Sound Board">
              <option value="auto">Sound: Auto</option>
              <option value="26k">Sound: 26K</option>
              <option value="86">Sound: 86</option>
              <option value="86-cs4231">Sound: 86+CS4231</option>
            </select>
            <button type="button" class="wmul-btn" data-el="pc98-tb-scanlines" title="Toggle 24 kHz CRT Scanlines">24kHz</button>
          </div>
          <button type="button" class="wmul-btn wmul-btn--accent" data-action="open-rom">Open ROM</button>
        </div>

        <div class="wmul-toolbar-group">
          <button type="button" class="wmul-btn" data-action="toggle-play" data-el="play-btn" title="Pause / Resume (Space)">Pause</button>
          <button type="button" class="wmul-btn" data-action="reset-soft" title="Soft Reset">Reset</button>
          <select class="wmul-select" data-el="ff" aria-label="Fast-Forward">
            <option value="off">1× Speed</option>
            <option value="2x">FF 2×</option>
            <option value="4x">FF 4×</option>
            <option value="uncapped">FF Max</option>
          </select>
          <button type="button" class="wmul-btn" data-action="toggle-rewind" data-el="rewind-btn" title="Hold Backspace or toggle Rewind">Rewind</button>
          <button type="button" class="wmul-btn" data-action="quick-save" title="Quick Save Slot 1 (F5)">Save</button>
          <button type="button" class="wmul-btn" data-action="quick-load" title="Quick Load Slot 1 (F7)">Load</button>
          <button type="button" class="wmul-btn" data-action="toggle-mute" data-el="mute-btn">Audio On</button>
        </div>

        <div class="wmul-toolbar-group wmul-tabs-group">
          <button type="button" class="wmul-tab" data-panel="display">Display</button>
          <button type="button" class="wmul-tab" data-panel="input">Input</button>
          <button type="button" class="wmul-tab" data-panel="storage">Storage</button>
          <button type="button" class="wmul-tab" data-panel="cheats">Cheats</button>
          <button type="button" class="wmul-tab" data-panel="movie">Movie</button>
          <button type="button" class="wmul-tab" data-panel="server">Server</button>
          <button type="button" class="wmul-btn" data-action="toggle-kbd-capture" data-el="kbd-btn" hidden title="Capture Keyboard Matrix (Ctrl+Shift+K / Esc to release)">KBD</button>
          <button type="button" class="wmul-btn" data-action="toggle-mouse-lock" data-el="mouse-btn" hidden title="Lock Mouse (Pointer Lock)">Mouse</button>
          <button type="button" class="wmul-btn" data-el="mic-blow-btn" hidden title="Hold for Synthetic Microphone Blow">Blow Mic</button>
          <button type="button" class="wmul-btn" data-action="toggle-live-mic" data-el="live-mic-btn" hidden title="Toggle Live Web Audio Microphone">Live Mic</button>
          <button type="button" class="wmul-btn" data-action="toggle-lid" data-el="lid-btn" hidden title="Toggle Handheld Lid Close">Lid Open</button>
          <button type="button" class="wmul-btn" data-action="toggle-vpad" data-el="vpad-btn" title="Virtual Touch Pad">Pad</button>
          <button type="button" class="wmul-btn" data-action="toggle-hud" data-el="hud-btn" title="Telemetry HUD">HUD</button>
          <button type="button" class="wmul-btn" data-action="fullscreen" title="Fullscreen (F11)">Full</button>
        </div>
      </header>
    `;

    this.querySelector<HTMLSelectElement>('[data-el="system"]')?.addEventListener("change", (ev) => {
      const slug = (ev.target as HTMLSelectElement).value as SystemSlug;
      this.emit("wmul:system-change", { systemSlug: slug });
    });

    const emitPc98ToolbarConfig = (patch: Partial<Pc98RuntimeConfig>): void => {
      const cur = this.state.pc98Config ?? DEFAULT_PC98_RUNTIME_CONFIG;
      const next: Pc98RuntimeConfig = {
        profile: patch.profile ?? cur.profile,
        soundBoard: patch.soundBoard ?? cur.soundBoard,
        scanlines24k: patch.scanlines24k ?? cur.scanlines24k,
      };
      this.state = { ...this.state, pc98Config: next };
      this.emit("wmul:pc98-profile-change", next);
      this.syncDom();
    };

    this.querySelector<HTMLSelectElement>('[data-el="pc98-tb-profile"]')?.addEventListener("change", (ev) => {
      const profile = (ev.target as HTMLSelectElement).value as Pc98MachineProfile;
      emitPc98ToolbarConfig({ profile });
    });

    this.querySelector<HTMLSelectElement>('[data-el="pc98-tb-sound"]')?.addEventListener("change", (ev) => {
      const soundBoard = (ev.target as HTMLSelectElement).value as Pc98SoundBoard;
      emitPc98ToolbarConfig({ soundBoard });
    });

    this.querySelector<HTMLButtonElement>('[data-el="pc98-tb-scanlines"]')?.addEventListener("click", () => {
      const cur = this.state.pc98Config ?? DEFAULT_PC98_RUNTIME_CONFIG;
      emitPc98ToolbarConfig({ scanlines24k: !cur.scanlines24k });
    });

    this.querySelector<HTMLSelectElement>('[data-el="ff"]')?.addEventListener("change", (ev) => {
      const mode = (ev.target as HTMLSelectElement).value as FastForwardMode;
      this.emit("wmul:ff-change", { mode });
    });

    this.addEventListener("click", (ev) => {
      const btn = (ev.target as Element | null)?.closest<HTMLElement>("[data-action],[data-panel]");
      if (!btn) return;
      const panel = btn.dataset.panel as PanelTabId | undefined;
      if (panel) {
        const next: PanelTabId = this.state.activePanel === panel ? "none" : panel;
        this.emit("wmul:panel-change", { panel: next });
        return;
      }
      const action = btn.dataset.action;
      if (action) {
        this.emit(`wmul:${action}`);
      }
    });

    const blowBtn = this.querySelector<HTMLButtonElement>('[data-el="mic-blow-btn"]');
    if (blowBtn) {
      const startBlow = (ev: Event): void => {
        ev.preventDefault();
        this.emit("wmul:mic-blow-set", { active: true });
      };
      const stopBlow = (): void => {
        this.emit("wmul:mic-blow-set", { active: false });
      };
      blowBtn.addEventListener("pointerdown", startBlow);
      blowBtn.addEventListener("pointerup", stopBlow);
      blowBtn.addEventListener("pointercancel", stopBlow);
      blowBtn.addEventListener("pointerleave", stopBlow);
      blowBtn.addEventListener("keydown", (ev) => {
        if (ev.code === "Space" || ev.code === "Enter") startBlow(ev);
      });
      blowBtn.addEventListener("keyup", stopBlow);
    }

    this.syncDom();
  }

  private syncDom(): void {
    const sys = this.querySelector<HTMLSelectElement>('[data-el="system"]');
    if (sys) sys.value = this.state.systemSlug;

    const badge = this.querySelector<HTMLElement>('[data-el="core-badge"]');
    if (badge) {
      badge.textContent = this.state.mediaName
        ? this.state.mediaName
        : this.state.serverConnected
          ? "Native Core"
          : this.state.isMockCore
            ? "Mock Core"
            : "WASM simd128";
      badge.className = `wmul-badge ${
        this.state.serverConnected
          ? "wmul-badge--server"
          : this.state.isMockCore
            ? "wmul-badge--mock"
            : "wmul-badge--wasm"
      }`;
    }

    const serverBadge = this.querySelector<HTMLButtonElement>('[data-el="server-mode-badge"]');
    if (serverBadge) {
      serverBadge.textContent = this.state.serverConnected
        ? "Local Server"
        : this.state.serverConnecting
          ? "Server..."
          : "Pure WASM";
      serverBadge.className = `wmul-badge wmul-badge--btn ${
        this.state.serverConnected ? "wmul-badge--server" : "wmul-badge--wasm"
      }`;
    }

    const playBtn = this.querySelector<HTMLButtonElement>('[data-el="play-btn"]');
    if (playBtn) {
      playBtn.textContent = this.state.running ? "Pause" : "Resume";
      playBtn.title = this.state.hasKeyboardMatrix
        ? "Pause / Resume (P)"
        : "Pause / Resume (Space)";
    }

    const ff = this.querySelector<HTMLSelectElement>('[data-el="ff"]');
    if (ff) ff.value = this.state.fastForward;

    const rw = this.querySelector<HTMLButtonElement>('[data-el="rewind-btn"]');
    if (rw) {
      rw.classList.toggle("is-active", this.state.rewind !== "off");
      rw.textContent = this.state.rewind === "off" ? "Rewind" : `Rewind ${this.state.rewind}`;
    }

    const mute = this.querySelector<HTMLButtonElement>('[data-el="mute-btn"]');
    if (mute) {
      mute.textContent = this.state.muted ? "Muted" : "Audio On";
      mute.classList.toggle("is-active", this.state.muted);
    }

    const quickSaveBtn = this.querySelector<HTMLButtonElement>('[data-action="quick-save"]');
    if (quickSaveBtn) {
      quickSaveBtn.title =
        this.state.systemSlug === "pc88"
          ? "Quick Save Slot 1 (F6; F5 passes through to PC-8801)"
          : this.state.systemSlug === "pc98"
            ? "Quick Save Slot 1 (F6; F5 passes through to PC-98)"
            : this.state.systemSlug === "dos"
              ? "Quick Save Slot 1 (F6; F5 passes through to MS-DOS)"
              : this.state.systemSlug === "fmtowns"
                ? "Quick Save Slot 1 (F6; F5 passes through to FM Towns)"
                : this.state.systemSlug === "c64"
                  ? "Quick Save Slot 1 (F6; F5 passes through to C64)"
                  : this.state.systemSlug === "amiga"
                    ? "Quick Save Slot 1 (F6; F5 passes through to Amiga)"
                    : "Quick Save Slot 1 (F5)";
    }

    const pc98Controls = this.querySelector<HTMLElement>('[data-el="pc98-toolbar-controls"]');
    if (pc98Controls) {
      const isPc98 = this.state.systemSlug === "pc98";
      pc98Controls.hidden = !isPc98;
      if (isPc98) {
        const cfg = this.state.pc98Config ?? DEFAULT_PC98_RUNTIME_CONFIG;
        const profEl = this.querySelector<HTMLSelectElement>('[data-el="pc98-tb-profile"]');
        if (profEl) profEl.value = cfg.profile;
        const sndEl = this.querySelector<HTMLSelectElement>('[data-el="pc98-tb-sound"]');
        if (sndEl) sndEl.value = cfg.soundBoard;
        const scanBtn = this.querySelector<HTMLButtonElement>('[data-el="pc98-tb-scanlines"]');
        if (scanBtn) {
          scanBtn.classList.toggle("is-active", cfg.scanlines24k);
          scanBtn.textContent = cfg.scanlines24k ? "24kHz ON" : "24kHz";
        }
      }
    }

    const kbdBtn = this.querySelector<HTMLButtonElement>('[data-el="kbd-btn"]');
    if (kbdBtn) {
      kbdBtn.hidden = !this.state.hasKeyboardMatrix;
      kbdBtn.classList.toggle("is-active", this.state.keyboardCaptured);
      kbdBtn.textContent = this.state.keyboardCaptured ? "KBD ON" : "KBD";
      kbdBtn.title =
        this.state.systemSlug === "pc88"
          ? "Capture Keyboard Matrix (Ctrl+Shift+K / Shift+Esc to release; Esc sends PC-88 ESC)"
          : this.state.systemSlug === "pc98"
            ? "Capture Keyboard Matrix (Ctrl+Shift+K / Shift+Esc to release; Esc sends PC-98 ESC)"
            : this.state.systemSlug === "dos"
              ? "Capture PC Keyboard Matrix (Ctrl+Shift+K / Shift+Esc to release; Esc sends PC ESC)"
              : this.state.systemSlug === "fmtowns"
                ? "Capture FM Towns Keyboard Matrix (Ctrl+Shift+K / Shift+Esc to release; Esc sends FM Towns ESC)"
                : this.state.systemSlug === "c64"
                  ? "Capture C64 Keyboard Matrix (Ctrl+Shift+K / Shift+Esc to release; Esc sends RUN/STOP)"
                  : this.state.systemSlug === "amiga"
                    ? "Capture Amiga Keyboard Matrix (Ctrl+Shift+K / Shift+Esc to release; Esc sends Amiga ESC)"
                    : "Capture Keyboard Matrix (Ctrl+Shift+K / Esc to release)";
    }

    const mouseBtn = this.querySelector<HTMLButtonElement>('[data-el="mouse-btn"]');
    if (mouseBtn) {
      mouseBtn.hidden = !this.state.hasRelativePointer;
      mouseBtn.classList.toggle("is-active", this.state.pointerLocked);
      mouseBtn.textContent = this.state.pointerLocked ? "Mouse ON" : "Mouse";
      mouseBtn.title =
        this.state.systemSlug === "snes"
          ? "Lock SNES Mouse (Pointer Lock)"
          : this.state.systemSlug === "msx"
            ? "Lock MSX Mouse (Pointer Lock)"
            : this.state.systemSlug === "pc88"
              ? "Lock PC-8801 Bus Mouse (Pointer Lock)"
              : this.state.systemSlug === "x68k"
                ? "Lock X68000 Bus Mouse (Pointer Lock)"
                : this.state.systemSlug === "pc98"
                  ? "Lock PC-98 Bus Mouse (Pointer Lock)"
                  : this.state.systemSlug === "dos"
                    ? "Lock PS/2 / Serial Mouse (Pointer Lock)"
                    : this.state.systemSlug === "fmtowns"
                      ? "Lock FM Towns Bus Mouse (Pointer Lock)"
                      : this.state.systemSlug === "c64"
                        ? "Lock Commodore 1351 Mouse (Pointer Lock)"
                        : this.state.systemSlug === "amiga"
                          ? "Lock Amiga Bus Mouse (Pointer Lock)"
                          : this.state.systemSlug === "coleco"
                            ? "Lock ColecoVision Roller / Spinner (Pointer Lock)"
                            : this.state.systemSlug === "atari"
                              ? "Lock Atari Analog Paddle Pointer (Pointer Lock)"
                              : "Lock Mouse (Pointer Lock)";
    }

    const isNds = this.state.systemSlug === "nds";
    const blowBtn = this.querySelector<HTMLButtonElement>('[data-el="mic-blow-btn"]');
    if (blowBtn) {
      blowBtn.hidden = !this.state.hasMicrophone;
      blowBtn.classList.toggle("is-active", this.state.syntheticBlowActive);
      blowBtn.textContent = this.state.syntheticBlowActive ? "Blowing..." : "Blow Mic";
    }

    const liveMicBtn = this.querySelector<HTMLButtonElement>('[data-el="live-mic-btn"]');
    if (liveMicBtn) {
      liveMicBtn.hidden = !this.state.hasMicrophone;
      liveMicBtn.classList.toggle("is-active", this.state.liveMicActive);
      liveMicBtn.textContent = this.state.liveMicActive ? "Mic ON" : "Live Mic";
    }

    const lidBtn = this.querySelector<HTMLButtonElement>('[data-el="lid-btn"]');
    if (lidBtn) {
      lidBtn.hidden = !isNds;
      lidBtn.classList.toggle("is-active", this.state.lidClosed);
      lidBtn.textContent = this.state.lidClosed ? "Lid Closed" : "Lid Open";
    }

    const vpad = this.querySelector<HTMLButtonElement>('[data-el="vpad-btn"]');
    if (vpad) vpad.classList.toggle("is-active", this.state.vpadVisible);

    const hud = this.querySelector<HTMLButtonElement>('[data-el="hud-btn"]');
    if (hud) hud.classList.toggle("is-active", this.state.hudVisible);

    this.querySelectorAll<HTMLButtonElement>("[data-panel]").forEach((tab) => {
      tab.classList.toggle("is-active", tab.dataset.panel === this.state.activePanel);
    });
  }
}

if (typeof customElements !== "undefined" && !customElements.get("wmul-toolbar")) {
  customElements.define("wmul-toolbar", WmulToolbarElement);
}
