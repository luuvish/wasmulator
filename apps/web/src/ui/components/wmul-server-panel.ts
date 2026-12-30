// SPDX-License-Identifier: MIT
// <wmul-server-panel> Web Component: Optional Local Native Server pairing UI,
// connection status, adaptive video transport override (Auto vs Force Lossless Raw),
// and 0-copy jailed --roms-dir library browser.

import type { ServerLibraryEntry, ServerVideoMode } from "../../server/core-instance.js";
import { DEFAULT_SERVER_HOST_PORT } from "../../server/local-server-core.js";
import {
  formatServerGpuBackend,
  formatServerJitBackend,
  type ServerAuthOkPayload,
} from "../../server/protocol.js";

export interface ServerPanelState {
  connected: boolean;
  connecting: boolean;
  hostPort: string;
  token: string;
  videoMode: ServerVideoMode;
  auth: ServerAuthOkPayload | null;
  library: readonly ServerLibraryEntry[];
  libraryLoading: boolean;
  libraryError: string | null;
  lastError: string | null;
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatByteSize(bytes: number): string {
  if (bytes >= 1024 * 1024 * 1024) {
    return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GiB`;
  }
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
  }
  if (bytes >= 1024) {
    return `${(bytes / 1024).toFixed(1)} KiB`;
  }
  return `${bytes} B`;
}

export class WmulServerPanel extends HTMLElement {
  private state: ServerPanelState = {
    connected: false,
    connecting: false,
    hostPort: DEFAULT_SERVER_HOST_PORT,
    token: "",
    videoMode: "auto",
    auth: null,
    library: [],
    libraryLoading: false,
    libraryError: null,
    lastError: null,
  };

  private rendered = false;

  connectedCallback(): void {
    if (!this.rendered) {
      this.render();
      this.rendered = true;
    }
  }

  update(patch: Partial<ServerPanelState>): void {
    this.state = {
      ...this.state,
      ...patch,
      library: patch.library ? [...patch.library] : this.state.library,
    };
    if (!this.rendered) {
      this.render();
      this.rendered = true;
    } else {
      this.sync();
    }
  }

  private emit<T>(name: string, detail?: T): void {
    this.dispatchEvent(new CustomEvent(name, { detail, bubbles: true }));
  }

  private render(): void {
    this.innerHTML = `
      <section class="wmul-panel">
        <div class="wmul-panel-head">
          <h3 class="wmul-panel-title">Local Native Server</h3>
          <span class="wmul-status-pill" data-el="server-status-pill">Pure WASM</span>
        </div>

        <p class="wmul-hint">
          Run standalone in pure in-browser WASM, or pair with <code>wasmulator serve</code> /
          <code>npx @wasmulator/server</code> for native 64-bit host <code>wgpu</code> &amp; Cranelift JIT.
        </p>

        <div class="wmul-notice-banner" data-el="server-error-banner" hidden></div>

        <div class="wmul-port-card" data-el="server-connect-card">
          <h4>Server Pairing (<code>LocalServerProtocol v1</code>)</h4>
          <div class="wmul-field">
            <label for="wmul-server-host">Host:Port (Loopback Default)</label>
            <input
              id="wmul-server-host"
              type="text"
              class="wmul-input"
              data-el="server-host"
              placeholder="127.0.0.1:17890"
              autocomplete="off"
              spellcheck="false"
            />
          </div>
          <div class="wmul-field">
            <label for="wmul-server-token">One-Time Pairing Token</label>
            <input
              id="wmul-server-token"
              type="password"
              class="wmul-input"
              data-el="server-token"
              placeholder="Paste token or open #server=127.0.0.1:17890&amp;token=..."
              autocomplete="off"
              spellcheck="false"
            />
          </div>
          <div class="wmul-row">
            <button type="button" class="wmul-btn wmul-btn--accent" data-el="server-connect-btn">Connect</button>
            <button type="button" class="wmul-btn wmul-btn--danger" data-el="server-disconnect-btn" hidden>Disconnect</button>
          </div>
          <p class="wmul-hint wmul-mt">
            URL pairing fragments (<code>#server=...&amp;token=...</code>) connect strictly to loopback and are stripped immediately from browser history.
          </p>
        </div>

        <div class="wmul-info-card wmul-mt" data-el="server-session-card" hidden>
          <div class="wmul-hud-row"><span>Host Runtime</span><strong data-el="server-host-kind">—</strong></div>
          <div class="wmul-hud-row"><span>Host GPU</span><strong data-el="server-gpu">—</strong></div>
          <div class="wmul-hud-row"><span>CPU JIT</span><strong data-el="server-jit">—</strong></div>
          <div class="wmul-hud-row"><span>Rewind Cap</span><strong data-el="server-rewind-cap">—</strong></div>
        </div>

        <hr class="wmul-sep" />

        <div class="wmul-field">
          <label for="wmul-server-video-mode">Video Transport Mode</label>
          <select id="wmul-server-video-mode" class="wmul-select" data-el="server-video-mode">
            <option value="auto">Auto (Raw/LZ4 ≤640×480, WebCodecs HD)</option>
            <option value="force-lossless">Force Lossless Raw (Pixel-Exact)</option>
          </select>
          <p class="wmul-hint">Audio always streams as uncompressed 48 kHz stereo PCM into AudioWorklet.</p>
        </div>

        <hr class="wmul-sep" />

        <div class="wmul-panel-head">
          <h4>Local Server Library (0-Copy)</h4>
          <button type="button" class="wmul-btn" data-el="server-refresh-lib">Refresh</button>
        </div>
        <p class="wmul-hint" data-el="server-lib-hint">
          Connect to a server launched with <code>--roms-dir</code> to browse and boot 0-copy local files, or drag-and-drop any file directly into the tab.
        </p>
        <div class="wmul-server-lib-list" data-el="server-lib-list"></div>
      </section>
    `;

    const hostInput = this.querySelector<HTMLInputElement>('[data-el="server-host"]');
    const tokenInput = this.querySelector<HTMLInputElement>('[data-el="server-token"]');
    const connectBtn = this.querySelector<HTMLButtonElement>('[data-el="server-connect-btn"]');
    const disconnectBtn = this.querySelector<HTMLButtonElement>('[data-el="server-disconnect-btn"]');
    const videoModeSel = this.querySelector<HTMLSelectElement>('[data-el="server-video-mode"]');
    const refreshBtn = this.querySelector<HTMLButtonElement>('[data-el="server-refresh-lib"]');
    const libList = this.querySelector<HTMLElement>('[data-el="server-lib-list"]');

    hostInput?.addEventListener("input", () => {
      this.state.hostPort = hostInput.value;
    });
    tokenInput?.addEventListener("input", () => {
      this.state.token = tokenInput.value;
    });

    const submitConnect = (): void => {
      const hostPort = (hostInput?.value ?? this.state.hostPort).trim() || DEFAULT_SERVER_HOST_PORT;
      const token = (tokenInput?.value ?? this.state.token).trim();
      this.state.hostPort = hostPort;
      this.state.token = token;
      this.emit("wmul:server-connect", { hostPort, token, manualEntry: true });
    };

    connectBtn?.addEventListener("click", submitConnect);
    tokenInput?.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        submitConnect();
      }
    });

    disconnectBtn?.addEventListener("click", () => {
      this.emit("wmul:server-disconnect");
    });

    videoModeSel?.addEventListener("change", () => {
      const mode = (videoModeSel.value === "force-lossless"
        ? "force-lossless"
        : "auto") as ServerVideoMode;
      this.state.videoMode = mode;
      this.emit("wmul:server-video-mode", { mode });
    });

    refreshBtn?.addEventListener("click", () => {
      this.emit("wmul:server-refresh-library");
    });

    libList?.addEventListener("click", (ev) => {
      const btn = (ev.target as Element | null)?.closest<HTMLButtonElement>("[data-boot-path]");
      if (!btn) return;
      const relPath = btn.dataset.bootPath;
      const systemSlug = btn.dataset.bootSystem || "";
      if (relPath) {
        this.emit("wmul:server-boot-library", { relPath, systemSlug });
      }
    });

    this.sync();
  }

  private sync(): void {
    const pill = this.querySelector<HTMLElement>('[data-el="server-status-pill"]');
    if (pill) {
      if (this.state.connected) {
        pill.textContent = "Local Server";
        pill.className = "wmul-status-pill wmul-status-pill--loaded";
      } else if (this.state.connecting) {
        pill.textContent = "Connecting...";
        pill.className = "wmul-status-pill wmul-status-pill--hle";
      } else {
        pill.textContent = "Pure WASM";
        pill.className = "wmul-status-pill wmul-status-pill--missing";
      }
    }

    const errBanner = this.querySelector<HTMLElement>('[data-el="server-error-banner"]');
    if (errBanner) {
      errBanner.hidden = !this.state.lastError;
      errBanner.textContent = this.state.lastError ?? "";
    }

    const hostInput = this.querySelector<HTMLInputElement>('[data-el="server-host"]');
    if (hostInput && document.activeElement !== hostInput) {
      hostInput.value = this.state.hostPort;
    }
    if (hostInput) hostInput.disabled = this.state.connected || this.state.connecting;

    const tokenInput = this.querySelector<HTMLInputElement>('[data-el="server-token"]');
    if (tokenInput && document.activeElement !== tokenInput) {
      tokenInput.value = this.state.token;
    }
    if (tokenInput) tokenInput.disabled = this.state.connected || this.state.connecting;

    const connectBtn = this.querySelector<HTMLButtonElement>('[data-el="server-connect-btn"]');
    if (connectBtn) {
      connectBtn.hidden = this.state.connected;
      connectBtn.disabled = this.state.connecting;
      connectBtn.textContent = this.state.connecting ? "Connecting..." : "Connect";
    }

    const disconnectBtn = this.querySelector<HTMLButtonElement>('[data-el="server-disconnect-btn"]');
    if (disconnectBtn) {
      disconnectBtn.hidden = !this.state.connected;
    }

    const sessionCard = this.querySelector<HTMLElement>('[data-el="server-session-card"]');
    if (sessionCard) {
      sessionCard.hidden = !this.state.connected || !this.state.auth;
      if (this.state.auth) {
        const setEl = (sel: string, text: string): void => {
          const el = this.querySelector<HTMLElement>(`[data-el="${sel}"]`);
          if (el) el.textContent = text;
        };
        setEl(
          "server-host-kind",
          this.state.auth.hostKind === "napi-node"
            ? "@wasmulator/server (napi-rs)"
            : "wasmulator serve (Rust)",
        );
        setEl("server-gpu", formatServerGpuBackend(this.state.auth.gpuBackend));
        setEl("server-jit", formatServerJitBackend(this.state.auth.jitBackend));
        setEl("server-rewind-cap", `${this.state.auth.rewindCapMb} MiB`);
      }
    }

    const videoModeSel = this.querySelector<HTMLSelectElement>('[data-el="server-video-mode"]');
    if (videoModeSel) {
      videoModeSel.value = this.state.videoMode;
      videoModeSel.disabled = !this.state.connected;
    }

    const refreshBtn = this.querySelector<HTMLButtonElement>('[data-el="server-refresh-lib"]');
    if (refreshBtn) {
      refreshBtn.disabled = !this.state.connected || this.state.libraryLoading;
      refreshBtn.textContent = this.state.libraryLoading ? "Loading..." : "Refresh";
    }

    const libHint = this.querySelector<HTMLElement>('[data-el="server-lib-hint"]');
    const libList = this.querySelector<HTMLElement>('[data-el="server-lib-list"]');
    if (libHint && libList) {
      if (!this.state.connected) {
        libHint.hidden = false;
        libHint.innerHTML =
          "Connect to a server launched with <code>--roms-dir</code> to browse and boot 0-copy local files, or drag-and-drop any file directly into the tab.";
        libList.innerHTML = "";
      } else if (this.state.libraryError) {
        libHint.hidden = false;
        libHint.textContent = this.state.libraryError;
        libList.innerHTML = "";
      } else if (this.state.auth && !this.state.auth.hasLocalLibrary) {
        libHint.hidden = false;
        libHint.innerHTML =
          "Server started without <code>--roms-dir</code>. Drag-and-drop ROMs/ISOs directly into the window (≤64 MiB inline, &gt;64 MiB streamed on demand).";
        libList.innerHTML = "";
      } else if (this.state.library.length === 0) {
        libHint.hidden = false;
        libHint.textContent = this.state.libraryLoading
          ? "Scanning local library..."
          : "No supported ROM/ISO files found in --roms-dir.";
        libList.innerHTML = "";
      } else {
        libHint.hidden = true;
        libList.innerHTML = this.state.library
          .filter((entry) => !entry.isDir)
          .map((entry) => {
            const sysTag = entry.systemSlug ? entry.systemSlug.toUpperCase() : "AUTO";
            return `
              <div class="wmul-slot-row">
                <div class="wmul-slot-meta">
                  <strong title="${escapeHtml(entry.relPath)}">${escapeHtml(entry.name)}</strong>
                  <span class="wmul-hint">${escapeHtml(sysTag)} · ${escapeHtml(formatByteSize(entry.sizeBytes))}</span>
                </div>
                <button
                  type="button"
                  class="wmul-btn wmul-btn--accent"
                  data-boot-path="${escapeHtml(entry.relPath)}"
                  data-boot-system="${escapeHtml(entry.systemSlug ?? "")}"
                >Boot</button>
              </div>
            `;
          })
          .join("");
      }
    }
  }
}

if (typeof customElements !== "undefined" && !customElements.get("wmul-server-panel")) {
  customElements.define("wmul-server-panel", WmulServerPanel);
}
