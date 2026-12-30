// SPDX-License-Identifier: MIT
// <wmul-hud> Web Component: Docked zero-overlap top telemetry strip
// (FPS, Worker ms, GPU ms, Audio %, SAB/Transferable, WebGPU/WebGL2, Shader, Rewind MiB).

import type { RendererBackendKind, TransportMode } from "../../abi/types.js";

export interface HudTelemetry {
  fps: number;
  workerMs: number;
  gpuMs: number;
  encodeMs?: number;
  audioFillPct: number;
  drcRatio: number;
  transportMode: TransportMode;
  rendererBackend: RendererBackendKind;
  activeShaderName: string;
  rewindUsedMiB: number;
  rewindMaxMiB: number;
  sampleRate: number;
  visible: boolean;
  runtimeModeLabel?: string | null;
  gpuLabel?: string | null;
  cpuJitLabel?: string | null;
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
    runtimeModeLabel: null,
    gpuLabel: null,
    cpuJitLabel: null,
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
        <div class="wmul-hud-item"><span data-f="worker-label">Worker</span><strong data-f="worker">0.00 ms</strong></div>
        <div class="wmul-hud-item"><span>GPU</span><strong data-f="gpu">0.00 ms</strong></div>
        <div class="wmul-hud-item" data-el="encode-item" hidden><span>Enc</span><strong data-f="encode">0.00 ms</strong></div>
        <div class="wmul-hud-item"><span>Audio</span><strong data-f="audio">0%</strong></div>
        <div class="wmul-hud-item"><span>Mode</span><strong data-f="transport">Transferable</strong></div>
        <div class="wmul-hud-item"><span>Renderer</span><strong data-f="backend">WebGL2</strong></div>
        <div class="wmul-hud-item" data-el="cpu-item" hidden><span>CPU</span><strong data-f="cpu">IR</strong></div>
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
    set("worker-label", this.telemetry.runtimeModeLabel ? "Core" : "Worker");
    set("worker", `${this.telemetry.workerMs.toFixed(2)} ms`);
    set("gpu", `${this.telemetry.gpuMs.toFixed(2)} ms`);

    const encItem = this.querySelector<HTMLElement>('[data-el="encode-item"]');
    if (encItem) {
      const showEnc = typeof this.telemetry.encodeMs === "number" && Boolean(this.telemetry.runtimeModeLabel);
      encItem.hidden = !showEnc;
      if (showEnc) {
        set("encode", `${(this.telemetry.encodeMs ?? 0).toFixed(2)} ms`);
      }
    }

    set(
      "audio",
      `${Math.round(this.telemetry.audioFillPct)}% (${(this.telemetry.sampleRate / 1000).toFixed(1)}k)`,
    );
    set(
      "transport",
      this.telemetry.runtimeModeLabel
        ? this.telemetry.runtimeModeLabel
        : this.telemetry.transportMode === "sab"
          ? "SAB (COOP/COEP)"
          : "Transferable",
    );
    set(
      "backend",
      this.telemetry.gpuLabel
        ? this.telemetry.gpuLabel
        : this.telemetry.rendererBackend === "webgpu"
          ? "WebGPU"
          : "WebGL2",
    );

    const cpuItem = this.querySelector<HTMLElement>('[data-el="cpu-item"]');
    if (cpuItem) {
      const hasCpu = Boolean(this.telemetry.cpuJitLabel);
      cpuItem.hidden = !hasCpu;
      if (hasCpu) {
        set("cpu", this.telemetry.cpuJitLabel!);
      }
    }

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
