// SPDX-License-Identifier: MIT
// <wmul-storage-panel> Web Component: OPFS quota, SaveState slots, battery debounced auto-flush,
// Pin to OPFS Library / eviction, and BYO-BIOS local OPFS slots.

import type { FirmwareSlotDescriptor } from "../../abi/types.js";
import type { FlushStatus } from "../../storage/debounced-flush.js";
import type { OpfsQuotaInfo, StoredFileMeta } from "../../storage/opfs-store.js";

export interface StoragePanelState {
  quota: OpfsQuotaInfo;
  flushStatus: FlushStatus;
  readOnlyConflict: boolean;
  mediaName: string | null;
  mediaBacking?: string;
  canPinCurrentMedia: boolean;
  stateSlots: ReadonlyArray<{ slot: number; present: boolean; updatedAt?: number; sizeBytes?: number }>;
  pinnedFiles: readonly StoredFileMeta[];
  firmwareSlots: readonly FirmwareSlotDescriptor[];
  installedFirmwareKeys: ReadonlySet<string>;
}

function fmtBytes(n: number): string {
  if (n >= 1024 * 1024 * 1024) return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GiB`;
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MiB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${n} B`;
}

export class WmulStoragePanelElement extends HTMLElement {
  private state: StoragePanelState = {
    quota: { backend: "opfs", usageBytes: 0, quotaBytes: 0 },
    flushStatus: { dirty: false, flushing: false, flushCount: 0, lastFlushedAt: null, lastReason: null },
    readOnlyConflict: false,
    mediaName: null,
    canPinCurrentMedia: false,
    stateSlots: [1, 2, 3, 4].map((slot) => ({ slot, present: false })),
    pinnedFiles: [],
    firmwareSlots: [],
    installedFirmwareKeys: new Set(),
  };

  update(patch: Partial<StoragePanelState>): void {
    this.state = { ...this.state, ...patch };
    this.render();
  }

  private emit<T>(name: string, detail?: T): void {
    this.dispatchEvent(new CustomEvent(name, { detail, bubbles: true }));
  }

  private render(): void {
    const q = this.state.quota;
    const f = this.state.flushStatus;
    const flushLabel = this.state.readOnlyConflict
      ? "Read-Only Lock Conflict"
      : f.flushing
        ? "Flushing..."
        : f.dirty
          ? "Dirty (auto-flush in 2s)"
          : f.lastFlushedAt
            ? `Saved (${f.lastReason ?? "ok"})`
            : "Clean";

    const slotsHtml = this.state.stateSlots
      .map(
        (s) => `
        <div class="wmul-slot-row">
          <div>
            <strong>Slot ${s.slot}</strong>
            <span class="wmul-hint">${s.present ? fmtBytes(s.sizeBytes ?? 0) : "Empty"}</span>
          </div>
          <div class="wmul-row">
            <button type="button" class="wmul-btn" data-state-save="${s.slot}">Save</button>
            <button type="button" class="wmul-btn" data-state-load="${s.slot}" ${s.present ? "" : "disabled"}>Load</button>
            <button type="button" class="wmul-btn" data-state-export="${s.slot}" ${s.present ? "" : "disabled"}>.wstate</button>
          </div>
        </div>
      `,
      )
      .join("");

    const pinnedHtml =
      this.state.pinnedFiles.length === 0
        ? `<p class="wmul-hint">No pinned media in OPFS Library. Large files (&gt;64 MiB) stream directly via FileReaderSync with 0s copy.</p>`
        : this.state.pinnedFiles
            .map(
              (p) => `
              <div class="wmul-slot-row">
                <div><strong>${p.name}</strong> <span class="wmul-hint">${fmtBytes(p.sizeBytes)}</span></div>
                <div class="wmul-row">
                  <button type="button" class="wmul-btn" data-pin-mount="${p.key}" data-pin-name="${p.name}">Boot</button>
                  <button type="button" class="wmul-btn wmul-btn--danger" data-pin-evict="${p.key}">Evict</button>
                </div>
              </div>
            `,
            )
            .join("");

    const biosHtml =
      this.state.firmwareSlots.length === 0
        ? `<p class="wmul-hint">No BIOS / firmware required for this system.</p>`
        : this.state.firmwareSlots
            .map((fw) => {
              const installed = this.state.installedFirmwareKeys.has(fw.key);
              return `
                <div class="wmul-slot-row">
                  <div>
                    <strong>${fw.label}</strong>
                    <span class="wmul-hint">${installed ? "Stored in local OPFS" : fw.required ? "Required" : "Optional (HLE default)"}</span>
                  </div>
                  <div class="wmul-row">
                    <label class="wmul-btn">
                      Load
                      <input type="file" hidden data-bios-key="${fw.key}" />
                    </label>
                    ${installed ? `<button type="button" class="wmul-btn wmul-btn--danger" data-bios-del="${fw.key}">Clear</button>` : ""}
                  </div>
                </div>
              `;
            })
            .join("");

    this.innerHTML = `
      <section class="wmul-panel">
        <h3 class="wmul-panel-title">Storage, SaveStates &amp; OPFS</h3>

        <div class="wmul-info-card">
          <div class="wmul-hud-row"><span>Backend</span><strong>${q.backend.toUpperCase()}</strong></div>
          <div class="wmul-hud-row"><span>Usage</span><strong>${fmtBytes(q.usageBytes)}${q.quotaBytes ? ` / ${fmtBytes(q.quotaBytes)}` : ""}</strong></div>
          <div class="wmul-hud-row"><span>Save Sync</span><strong>${flushLabel}</strong></div>
          <div class="wmul-hud-row"><span>Media Mode</span><strong>${this.state.mediaBacking ?? "None"}</strong></div>
        </div>

        <div class="wmul-row wmul-mt">
          <button type="button" class="wmul-btn" data-el="flush-now" ${this.state.readOnlyConflict ? "disabled" : ""}>Flush Saves Now</button>
          <button type="button" class="wmul-btn" data-el="pin-current" ${this.state.canPinCurrentMedia ? "" : "disabled"}>Pin Media to OPFS</button>
          ${this.state.mediaName ? `<button type="button" class="wmul-btn wmul-btn--danger" data-el="eject-media">Eject</button>` : ""}
        </div>

        <hr class="wmul-sep" />
        <h4>SaveState Slots (WMLT)</h4>
        ${slotsHtml}
        <div class="wmul-field wmul-mt">
          <label>Import <code>.wstate</code> file</label>
          <input type="file" accept=".wstate" data-el="import-wstate" class="wmul-file-input" />
        </div>

        <hr class="wmul-sep" />
        <h4>Pinned OPFS Library</h4>
        ${pinnedHtml}

        <hr class="wmul-sep" />
        <h4>Local BYO-BIOS / Firmware (Never Uploaded)</h4>
        ${biosHtml}
      </section>
    `;

    this.querySelector('[data-el="flush-now"]')?.addEventListener("click", () => {
      this.emit("wmul:flush-saves");
    });
    this.querySelector('[data-el="pin-current"]')?.addEventListener("click", () => {
      this.emit("wmul:pin-media");
    });
    this.querySelector('[data-el="eject-media"]')?.addEventListener("click", () => {
      this.emit("wmul:eject-media");
    });

    this.querySelectorAll<HTMLButtonElement>("[data-state-save]").forEach((btn) => {
      btn.addEventListener("click", () =>
        this.emit("wmul:state-save", { slot: Number(btn.dataset.stateSave) }),
      );
    });
    this.querySelectorAll<HTMLButtonElement>("[data-state-load]").forEach((btn) => {
      btn.addEventListener("click", () =>
        this.emit("wmul:state-load", { slot: Number(btn.dataset.stateLoad) }),
      );
    });
    this.querySelectorAll<HTMLButtonElement>("[data-state-export]").forEach((btn) => {
      btn.addEventListener("click", () =>
        this.emit("wmul:state-export", { slot: Number(btn.dataset.stateExport) }),
      );
    });

    this.querySelector<HTMLInputElement>('[data-el="import-wstate"]')?.addEventListener("change", async (ev) => {
      const input = ev.target as HTMLInputElement;
      const file = input.files?.[0];
      if (!file) return;
      const bytes = new Uint8Array(await file.arrayBuffer());
      this.emit("wmul:state-import", { bytes, filename: file.name });
      input.value = "";
    });

    this.querySelectorAll<HTMLButtonElement>("[data-pin-mount]").forEach((btn) => {
      btn.addEventListener("click", () =>
        this.emit("wmul:pin-mount", {
          key: btn.dataset.pinMount,
          name: btn.dataset.pinName,
        }),
      );
    });
    this.querySelectorAll<HTMLButtonElement>("[data-pin-evict]").forEach((btn) => {
      btn.addEventListener("click", () =>
        this.emit("wmul:pin-evict", { key: btn.dataset.pinEvict }),
      );
    });

    this.querySelectorAll<HTMLInputElement>("[data-bios-key]").forEach((input) => {
      input.addEventListener("change", async () => {
        const file = input.files?.[0];
        const key = input.dataset.biosKey;
        if (!file || !key) return;
        const bytes = new Uint8Array(await file.arrayBuffer());
        this.emit("wmul:bios-upload", { key, filename: file.name, bytes });
        input.value = "";
      });
    });

    this.querySelectorAll<HTMLButtonElement>("[data-bios-del]").forEach((btn) => {
      btn.addEventListener("click", () =>
        this.emit("wmul:bios-delete", { key: btn.dataset.biosDel }),
      );
    });
  }
}

if (typeof customElements !== "undefined" && !customElements.get("wmul-storage-panel")) {
  customElements.define("wmul-storage-panel", WmulStoragePanelElement);
}
