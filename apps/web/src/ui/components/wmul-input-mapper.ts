// SPDX-License-Identifier: MIT
// <wmul-input-mapper> Web Component: auto-built dynamically from SystemDescriptor.inputPorts,
// supporting local 2P split keyboard rebinding, 2 Web Gamepads, deadzone slider, and virtual pad toggle.

import type { InputBindingsSnapshot } from "../../input/input-manager.js";

export class WmulInputMapperElement extends HTMLElement {
  private bindings: InputBindingsSnapshot | null = null;
  private gamepads: string[] = [];
  private vpadVisible = false;
  private capturing: { portId: number; button: string } | null = null;
  private keyCaptureHandler: ((ev: KeyboardEvent) => void) | null = null;

  update(bindings: InputBindingsSnapshot, gamepads: string[], vpadVisible: boolean): void {
    this.bindings = bindings;
    this.gamepads = gamepads;
    this.vpadVisible = vpadVisible;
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
        : "No Web Gamepads detected (connect up to 2 pads or use split keyboard)";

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

        ${portsHtml}
      </section>
    `;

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

    this.querySelectorAll<HTMLButtonElement>(".wmul-bind-btn").forEach((btn) => {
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
