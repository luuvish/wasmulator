// SPDX-License-Identifier: MIT
// <wmul-toolbar> Web Component: system picker, ROM open, playback/FF/Rewind controls, quick states, panel drawer tabs.

import { SYSTEM_SLUGS, type SystemSlug } from "../../abi/types.js";
import type { FastForwardMode, RewindMode } from "../../pacing/frame-pacer.js";

export type PanelTabId = "none" | "display" | "input" | "storage" | "cheats" | "movie";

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
    const sysOptions = SYSTEM_SLUGS.map(
      (slug) => `<option value="${slug}">${slug.toUpperCase()}</option>`,
    ).join("");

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
          <select class="wmul-select" data-el="system" aria-label="Target System">${sysOptions}</select>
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
          <button type="button" class="wmul-btn" data-action="toggle-kbd-capture" data-el="kbd-btn" hidden title="Capture Keyboard Matrix (Ctrl+Shift+K / Esc to release)">KBD</button>
          <button type="button" class="wmul-btn" data-action="toggle-mouse-lock" data-el="mouse-btn" hidden title="Lock Mouse (Pointer Lock)">Mouse</button>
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

    this.syncDom();
  }

  private syncDom(): void {
    const sys = this.querySelector<HTMLSelectElement>('[data-el="system"]');
    if (sys) sys.value = this.state.systemSlug;

    const badge = this.querySelector<HTMLElement>('[data-el="core-badge"]');
    if (badge) {
      badge.textContent = this.state.mediaName
        ? this.state.mediaName
        : this.state.isMockCore
          ? "Mock Core"
          : "WASM simd128";
      badge.className = `wmul-badge ${this.state.isMockCore ? "wmul-badge--mock" : "wmul-badge--wasm"}`;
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

    const kbdBtn = this.querySelector<HTMLButtonElement>('[data-el="kbd-btn"]');
    if (kbdBtn) {
      kbdBtn.hidden = !this.state.hasKeyboardMatrix;
      kbdBtn.classList.toggle("is-active", this.state.keyboardCaptured);
      kbdBtn.textContent = this.state.keyboardCaptured ? "KBD ON" : "KBD";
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
            : "Lock Mouse (Pointer Lock)";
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
