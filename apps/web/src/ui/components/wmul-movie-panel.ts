// SPDX-License-Identifier: MIT
// <wmul-movie-panel> Web Component: Deterministic .wmov movie recording/playback & Rewind buffer controls.

import type { MovieStats, RewindStats } from "../../abi/types.js";
import type { RewindMode } from "../../pacing/frame-pacer.js";

export interface MoviePanelState {
  movie: MovieStats;
  rewind: RewindStats;
  rewindMode: RewindMode;
}

export class WmulMoviePanelElement extends HTMLElement {
  private state: MoviePanelState = {
    movie: { state: "idle", frameIndex: 0, totalFrames: 0 },
    rewind: { enabled: true, bufferedFrames: 0, usedBytes: 0, maxBytes: 64 * 1024 * 1024, stride: 1 },
    rewindMode: "off",
  };

  connectedCallback(): void {
    this.render();
  }

  update(patch: Partial<MoviePanelState>): void {
    this.state = { ...this.state, ...patch };
    this.render();
  }

  private emit<T>(name: string, detail?: T): void {
    this.dispatchEvent(new CustomEvent(name, { detail, bubbles: true }));
  }

  private render(): void {
    const rw = this.state.rewind;
    const mv = this.state.movie;
    const maxMiB = Math.round(rw.maxBytes / (1024 * 1024));
    const usedMiB = (rw.usedBytes / (1024 * 1024)).toFixed(2);

    this.innerHTML = `
      <section class="wmul-panel">
        <h3 class="wmul-panel-title">Real-Time Rewind &amp; .wmov Movies</h3>

        <div class="wmul-info-card">
          <div class="wmul-hud-row"><span>Rewind Buffer</span><strong>${usedMiB} / ${maxMiB} MiB (${rw.bufferedFrames} snaps)</strong></div>
          <div class="wmul-hud-row"><span>Snapshot Stride</span><strong>Every ${rw.stride} frame(s)</strong></div>
        </div>

        <label class="wmul-check wmul-mt">
          <input type="checkbox" data-el="rw-enable" ${rw.enabled ? "checked" : ""} />
          <span>Enable Dirty-Page XOR Rewind Buffer</span>
        </label>

        <label class="wmul-slider-row">
          <span>Buffer Memory Cap: <strong>${maxMiB} MiB</strong></span>
          <input type="range" min="8" max="256" step="8" value="${maxMiB}" data-el="rw-cap" />
        </label>

        <div class="wmul-field">
          <label for="wmul-rw-speed">Rewind Playback Speed (Audio Muted)</label>
          <select id="wmul-rw-speed" class="wmul-select" data-el="rw-speed">
            <option value="off" ${this.state.rewindMode === "off" ? "selected" : ""}>Off (Normal Play)</option>
            <option value="1x" ${this.state.rewindMode === "1x" ? "selected" : ""}>Rewind 1×</option>
            <option value="2x" ${this.state.rewindMode === "2x" ? "selected" : ""}>Rewind 2×</option>
          </select>
        </div>

        <hr class="wmul-sep" />
        <h4>Deterministic Input Movie (<code>.wmov</code>)</h4>
        <p class="wmul-hint">
          Status: <strong>${mv.state.toUpperCase()}</strong>
          ${mv.state !== "idle" ? ` — Frame ${mv.frameIndex}${mv.totalFrames ? ` / ${mv.totalFrames}` : ""}` : ""}
        </p>

        <div class="wmul-row wmul-mt">
          <button type="button" class="wmul-btn wmul-btn--accent" data-el="mv-rec" ${mv.state === "recording" ? "disabled" : ""}>Record .wmov</button>
          <button type="button" class="wmul-btn" data-el="mv-stop" ${mv.state === "recording" ? "" : "disabled"}>Stop &amp; Save</button>
          ${mv.state === "playing" ? `<button type="button" class="wmul-btn wmul-btn--danger" data-el="mv-play-stop">Stop Play</button>` : ""}
        </div>

        <div class="wmul-field wmul-mt">
          <label>Replay <code>.wmov</code> File</label>
          <input type="file" accept=".wmov" data-el="mv-file" class="wmul-file-input" />
        </div>
      </section>
    `;

    this.querySelector<HTMLInputElement>('[data-el="rw-enable"]')?.addEventListener("change", (ev) => {
      this.emit("wmul:rewind-config", {
        enabled: (ev.target as HTMLInputElement).checked,
        maxMiB,
      });
    });

    this.querySelector<HTMLInputElement>('[data-el="rw-cap"]')?.addEventListener("change", (ev) => {
      this.emit("wmul:rewind-config", {
        enabled: rw.enabled,
        maxMiB: Number((ev.target as HTMLInputElement).value),
      });
    });

    this.querySelector<HTMLSelectElement>('[data-el="rw-speed"]')?.addEventListener("change", (ev) => {
      this.emit("wmul:rewind-mode", {
        mode: (ev.target as HTMLSelectElement).value as RewindMode,
      });
    });

    this.querySelector('[data-el="mv-rec"]')?.addEventListener("click", () => {
      this.emit("wmul:movie-record-start");
    });

    this.querySelector('[data-el="mv-stop"]')?.addEventListener("click", () => {
      this.emit("wmul:movie-record-stop");
    });

    this.querySelector('[data-el="mv-play-stop"]')?.addEventListener("click", () => {
      this.emit("wmul:movie-play-stop");
    });

    this.querySelector<HTMLInputElement>('[data-el="mv-file"]')?.addEventListener("change", async (ev) => {
      const input = ev.target as HTMLInputElement;
      const file = input.files?.[0];
      if (!file) return;
      const bytes = new Uint8Array(await file.arrayBuffer());
      this.emit("wmul:movie-play-start", { bytes, filename: file.name });
      input.value = "";
    });
  }
}

if (typeof customElements !== "undefined" && !customElements.get("wmul-movie-panel")) {
  customElements.define("wmul-movie-panel", WmulMoviePanelElement);
}
