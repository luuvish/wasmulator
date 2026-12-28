// SPDX-License-Identifier: MIT
// <wmul-hud> Web Component: Docked zero-overlap top telemetry strip
// (FPS, Worker ms, GPU ms, Audio %, SAB/Transferable, WebGPU/WebGL2, Shader, Rewind MiB).

import type { RendererBackendKind, TransportMode } from "../../abi/types.js";

export interface HudTelemetry {
  fps: number;
  workerMs: number;
  gpuMs: number;
  audioFillPct: number;
  drcRatio: number;
  transportMode: TransportMode;
  rendererBackend: RendererBackendKind;
  activeShaderName: string;
  rewindUsedMiB: number;
  rewindMaxMiB: number;
  sampleRate: number;
  visible: boolean;
}

export class WmulHudElement extends HTMLElement {
  private telemetry: HudTelemetry = {
    fps: 0,
    workerMs: 0,
    gpuMs: 0,
    audioFillPct: 0,
    drcRatio: 1,
    transportMode: "transferable",
    rendererBackend: "webgl2",
    activeShaderName: "Nearest Integer",
    rewindUsedMiB: 0,
    rewindMaxMiB: 64,
    sampleRate: 48000,
    visible: true,
  };

  private rendered = false;

  connectedCallback(): void {
    if (!this.rendered) {
      this.render();
      this.rendered = true;
    }
  }

  update(patch: Partial<HudTelemetry>): void {
    this.telemetry = { ...this.telemetry, ...patch };
    if (!this.rendered) {
      this.render();
      this.rendered = true;
    }
    this.sync();
  }

  private render(): void {
    this.innerHTML = `
      <aside class="wmul-hud-strip" data-el="hud-box" aria-label="Live Performance Telemetry">
        <div class="wmul-hud-item"><span>FPS</span><strong data-f="fps">0.0</strong></div>
        <div class="wmul-hud-item"><span>Worker</span><strong data-f="worker">0.00 ms</strong></div>
        <div class="wmul-hud-item"><span>GPU</span><strong data-f="gpu">0.00 ms</strong></div>
        <div class="wmul-hud-item"><span>Audio</span><strong data-f="audio">0%</strong></div>
        <div class="wmul-hud-item"><span>Transport</span><strong data-f="transport">Transferable</strong></div>
        <div class="wmul-hud-item"><span>Renderer</span><strong data-f="backend">WebGL2</strong></div>
        <div class="wmul-hud-item"><span>Shader</span><strong data-f="shader">Nearest Integer</strong></div>
        <div class="wmul-hud-item"><span>Rewind</span><strong data-f="rewind">0.0 / 64 MiB</strong></div>
      </aside>
    `;
    this.sync();
  }

  private sync(): void {
    const box = this.querySelector<HTMLElement>('[data-el="hud-box"]');
    if (box) {
      box.hidden = !this.telemetry.visible;
    }
    const set = (key: string, val: string): void => {
      const el = this.querySelector<HTMLElement>(`[data-f="${key}"]`);
      if (el) el.textContent = val;
    };
    set("fps", this.telemetry.fps.toFixed(1));
    set("worker", `${this.telemetry.workerMs.toFixed(2)} ms`);
    set("gpu", `${this.telemetry.gpuMs.toFixed(2)} ms`);
    set(
      "audio",
      `${Math.round(this.telemetry.audioFillPct)}% (${(this.telemetry.sampleRate / 1000).toFixed(1)}k)`,
    );
    set("transport", this.telemetry.transportMode === "sab" ? "SAB (COOP/COEP)" : "Transferable");
    set("backend", this.telemetry.rendererBackend === "webgpu" ? "WebGPU" : "WebGL2");
    set("shader", this.telemetry.activeShaderName);
    set(
      "rewind",
      `${this.telemetry.rewindUsedMiB.toFixed(1)} / ${this.telemetry.rewindMaxMiB} MiB`,
    );
  }
}

if (typeof customElements !== "undefined" && !customElements.get("wmul-hud")) {
  customElements.define("wmul-hud", WmulHudElement);
}
