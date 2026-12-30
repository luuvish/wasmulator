// SPDX-License-Identifier: MIT
// LocalBridgeCore implementing CoreInstance over BridgeProtocol v1 (ws://127.0.0.1:<port>/ws):
// - Strict loopback URL fragment pairing (#bridge=127.0.0.1:<port>&token=<tok>) with immediate
//   history.replaceState stripping so pairing tokens never linger in browser history
// - Authenticated Hello -> AuthOk handshake + ControlReq/Resp RPC multiplexer
// - Hot per-frame InputPacket (128B InputFrame), VideoPacket -> BridgeVideoPresenter,
//   AudioPacket -> AudioWorklet PCM sink + periodic AudioWatermark, FrameMeta -> 4P Rumble + HUD
// - Dual Media Source: 0-copy jailed --roms-dir library browser + drag-and-drop inline (<=64 MiB)
//   and on-demand BlockReadReq/BlockReadResp chunk streaming (>64 MiB).

import { createSystemDescriptor } from "../abi/mock-core.js";
import {
  detectSystemFromFilename,
  SYSTEM_SLUGS,
  type CheatEntry,
  type ResetKind,
  type RumbleState,
  type SystemDescriptor,
  type SystemSlug,
} from "../abi/types.js";
import {
  type BridgeDragFileLike,
  type BridgeLibraryEntry,
  type BridgeVideoMode,
  type CoreInstance,
  type CoreRuntimeKind,
} from "./core-instance.js";
import {
  BridgeVideoPresenter,
  probeBridgeWebCodecsCapabilities,
  type BridgeCanvasLike,
  type BridgeWebCodecsCapabilities,
  type BridgeWebCodecsEnv,
} from "./lz4-tile-decoder.js";
import {
  BRIDGE_PROTOCOL_VERSION,
  BridgeBlockReadStatus,
  BridgeMsgType,
  BridgeVideoCodec,
  decodeAudioPacketToStereoFloat32,
  decodeBase64,
  decodeBridgeMessage,
  encodeAudioWatermark,
  encodeBase64,
  encodeBlockReadResp,
  encodeControlReq,
  encodeHello,
  encodeInputPacket,
  formatBridgeGpuBackend,
  formatBridgeJitBackend,
  formatBridgeVideoTier,
  type BridgeAuthOkPayload,
  type BridgeBlockReadReq,
  type BridgeControlOp,
  type BridgeControlRespPayload,
  type BridgeErrorPayload,
  type BridgeFrameMeta,
  type BridgeVideoPacket,
} from "./protocol.js";

/** Default local native bridge host:port matching docs/architecture/06-local-native-bridge.md. */
export const DEFAULT_BRIDGE_HOST_PORT = "127.0.0.1:17890";

/** Inline drag-and-drop upload threshold (64 MiB). Larger files stream via BlockReadReq/Resp. */
export const BRIDGE_INLINE_MEDIA_LIMIT_BYTES = 64 * 1024 * 1024;

export interface BridgePairingConfig {
  readonly host: string;
  readonly port: number;
  readonly hostPort: string;
  readonly token: string;
  readonly wsUrl: string;
}

export type BridgeFragmentParseResult =
  | { readonly kind: "none" }
  | { readonly kind: "ok"; readonly config: BridgePairingConfig }
  | { readonly kind: "rejected"; readonly reason: string };

export interface BridgeHistoryLocationLike {
  readonly history?: {
    readonly state?: unknown;
    replaceState(data: unknown, unused: string, url?: string | URL | null): void;
  };
  readonly location?: {
    readonly pathname: string;
    readonly search: string;
    readonly hash: string;
  };
}

/**
 * Returns true strictly for loopback hostnames (`127.0.0.1` or `localhost`).
 * Rejects `0.0.0.0`, LAN IPs, subdomains (`127.0.0.1.evil.com`), or userinfo/path tricks.
 */
export function isLoopbackHost(host: string): boolean {
  const lower = host.trim().toLowerCase();
  return lower === "127.0.0.1" || lower === "localhost";
}

/**
 * Validates `host:port` and constructs the WebSocket URL `ws://<host>:<port>/ws`.
 * Rejects non-loopback hosts unless `allowNonLoopback` is explicitly true (manual user entry).
 */
export function parseBridgeHostPort(
  rawHostPort: string,
  allowNonLoopback = false,
): { readonly host: string; readonly port: number; readonly hostPort: string; readonly wsUrl: string } {
  const trimmed = rawHostPort.trim();
  if (!trimmed) {
    throw new Error("Bridge host:port cannot be empty");
  }
  if (/[\s/@?#\\]/.test(trimmed)) {
    throw new Error(`Invalid bridge host:port '${trimmed}'`);
  }
  const colonIdx = trimmed.lastIndexOf(":");
  if (colonIdx <= 0 || colonIdx === trimmed.length - 1) {
    throw new Error(`Bridge address must be in host:port format (got '${trimmed}')`);
  }
  const host = trimmed.slice(0, colonIdx);
  const portStr = trimmed.slice(colonIdx + 1);
  if (!/^\d+$/.test(portStr)) {
    throw new Error(`Invalid bridge port '${portStr}'`);
  }
  const port = Number(portStr);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error(`Bridge port must be in 1..65535 (got ${port})`);
  }
  if (!allowNonLoopback && !isLoopbackHost(host)) {
    throw new Error(
      `Refusing non-loopback bridge host '${host}' (only 127.0.0.1 or localhost allowed)`,
    );
  }
  const normalizedHost = host.toLowerCase();
  const hostPort = `${normalizedHost}:${port}`;
  return {
    host: normalizedHost,
    port,
    hostPort,
    wsUrl: `ws://${hostPort}/ws`,
  };
}

/**
 * Immediately clears `#bridge=...&token=...` from browser history via `history.replaceState`
 * so one-time pairing tokens never linger in session history or logs.
 */
export function stripBridgeFragmentFromHistory(
  win: BridgeHistoryLocationLike | undefined = typeof window !== "undefined" ? window : undefined,
): boolean {
  if (!win?.history?.replaceState || !win.location) return false;
  const hash = win.location.hash ?? "";
  if (!hash || (!hash.includes("bridge=") && !hash.includes("token="))) {
    return false;
  }
  const cleanUrl = `${win.location.pathname}${win.location.search}`;
  win.history.replaceState(win.history.state ?? null, "", cleanUrl);
  return true;
}

/**
 * Parses a URL fragment `#bridge=127.0.0.1:<port>&token=<tok>`, enforcing strict loopback host
 * validation (`127.0.0.1` or `localhost` ONLY) and optionally stripping the fragment immediately
 * via `history.replaceState` even if validation rejects it.
 */
export function parseBridgeFragmentResult(
  hash: string,
  win?: BridgeHistoryLocationLike,
): BridgeFragmentParseResult {
  const raw = hash.startsWith("#") ? hash.slice(1) : hash;
  if (!raw || (!raw.includes("bridge=") && !raw.includes("token="))) {
    return { kind: "none" };
  }

  // Always strip sensitive pairing fragment from history immediately before returning.
  if (win) {
    stripBridgeFragmentFromHistory(win);
  }

  const params = new URLSearchParams(raw);
  const bridgeParam = params.get("bridge")?.trim() ?? "";
  const token = params.get("token")?.trim() ?? "";

  if (!bridgeParam) {
    return { kind: "rejected", reason: "Bridge URL fragment is missing 'bridge=host:port'." };
  }
  if (!token) {
    return { kind: "rejected", reason: "Bridge URL fragment is missing pairing 'token'." };
  }
  try {
    const parsed = parseBridgeHostPort(bridgeParam, false);
    return {
      kind: "ok",
      config: {
        ...parsed,
        token,
      },
    };
  } catch (err) {
    return {
      kind: "rejected",
      reason: err instanceof Error ? err.message : String(err),
    };
  }
}

/**
 * Convenience wrapper returning `BridgePairingConfig | null` for `#bridge=127.0.0.1:<port>&token=<tok>`.
 * Enforces strict loopback host (`127.0.0.1` / `localhost` only) and strips the fragment via
 * `history.replaceState` when `win` (or global `window`) has a matching hash.
 */
export function parseBridgeFragment(
  hash: string,
  win: BridgeHistoryLocationLike | undefined = typeof window !== "undefined" ? window : undefined,
): BridgePairingConfig | null {
  const res = parseBridgeFragmentResult(hash, win);
  return res.kind === "ok" ? res.config : null;
}

// ---------------------------------------------------------------------------
// Injectable WebSocket & Audio Sink Interfaces
// ---------------------------------------------------------------------------

export interface BridgeWebSocketLike {
  binaryType: string;
  readonly readyState: number;
  onopen: ((ev: unknown) => void) | null;
  onclose: ((ev: { code?: number; reason?: string }) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  onmessage: ((ev: { data: unknown }) => void) | null;
  send(data: Uint8Array | ArrayBuffer): void;
  close(code?: number, reason?: string): void;
}

export type BridgeWebSocketFactory = (url: string) => BridgeWebSocketLike;

export interface BridgeAudioSink {
  pushStereoFloat32(samples: Float32Array, sampleRate: number): void;
  getWatermark(): { readonly bufferedFrames: number; readonly capacityFrames: number };
  clear(): void;
}

export interface BridgeFrameTelemetry {
  readonly frameSeq: number;
  readonly rumble: RumbleState;
  readonly coreMs: number;
  readonly gpuMs: number;
  readonly encodeMs: number;
  readonly jitLabel: string;
  readonly videoModeLabel: string;
  readonly gpuLabel: string;
  readonly videoTier: BridgeVideoCodec;
  readonly persistentDirty: boolean;
  readonly rewindActive: boolean;
  readonly rewindUsedKiB: number;
  readonly rewindCapKiB: number;
  readonly rewindFrames: number;
  readonly cyclesExecuted: bigint;
  readonly audioFillPct: number;
}

export interface LocalBridgeCoreCallbacks {
  onConnected?(auth: BridgeAuthOkPayload, hostPort: string): void;
  onDisconnected?(reason: string): void;
  onFrameMeta?(meta: BridgeFrameTelemetry): void;
  onVideoFrame?(packet: BridgeVideoPacket): void;
  onBridgeError?(err: BridgeErrorPayload): void;
  onNotice?(message: string, severity: "info" | "warn" | "error"): void;
}

export interface LocalBridgeCoreOptions {
  readonly callbacks?: LocalBridgeCoreCallbacks;
  readonly audioSink?: BridgeAudioSink | null;
  readonly primaryCanvas?: BridgeCanvasLike | null;
  readonly secondaryCanvas?: BridgeCanvasLike | null;
  readonly webSocketFactory?: BridgeWebSocketFactory;
  readonly webCodecsEnv?: BridgeWebCodecsEnv;
  readonly webCodecsCapabilities?: BridgeWebCodecsCapabilities;
  readonly clientName?: string;
  readonly rpcTimeoutMs?: number;
  readonly handshakeTimeoutMs?: number;
  readonly maxInFlightFrames?: number;
  readonly watermarkIntervalPackets?: number;
}

const WS_OPEN = 1;

interface PendingRpc {
  readonly resolve: (resp: BridgeControlRespPayload) => void;
  readonly reject: (err: Error) => void;
  readonly timer: ReturnType<typeof setTimeout>;
}

function defaultWebSocketFactory(url: string): BridgeWebSocketLike {
  if (typeof WebSocket === "undefined") {
    throw new Error("WebSocket API is unavailable in this environment");
  }
  const ws = new WebSocket(url);
  ws.binaryType = "arraybuffer";
  return ws as unknown as BridgeWebSocketLike;
}

function isSystemSlug(value: string): value is SystemSlug {
  return (SYSTEM_SLUGS as readonly string[]).includes(value);
}

function extractBinaryBytes(data: unknown): Uint8Array | null {
  if (data instanceof Uint8Array) return data;
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  if (ArrayBuffer.isView(data)) {
    return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  }
  return null;
}

function extractControlErrorMessage(resp: BridgeControlRespPayload): string {
  if (typeof resp.error === "string" && resp.error.length > 0) {
    return resp.error;
  }
  if (resp.error && typeof resp.error === "object" && typeof resp.error.message === "string") {
    return resp.error.code ? `${resp.error.code}: ${resp.error.message}` : resp.error.message;
  }
  return "Bridge control request failed";
}

/**
 * Local Native Bridge implementation of `CoreInstance` speaking `BridgeProtocol v1`.
 */
export class LocalBridgeCore implements CoreInstance {
  readonly kind: CoreRuntimeKind = "local-bridge";
  readonly videoPresenter: BridgeVideoPresenter;

  private readonly callbacks: LocalBridgeCoreCallbacks;
  private readonly audioSink: BridgeAudioSink | null;
  private readonly wsFactory: BridgeWebSocketFactory;
  private readonly webCodecsEnv?: BridgeWebCodecsEnv;
  private readonly webCodecsCapOverride?: BridgeWebCodecsCapabilities;
  private readonly clientName: string;
  private readonly rpcTimeoutMs: number;
  private readonly handshakeTimeoutMs: number;
  private readonly maxInFlightFrames: number;
  private readonly watermarkIntervalPackets: number;

  private ws: BridgeWebSocketLike | null = null;
  private authInfo: BridgeAuthOkPayload | null = null;
  private activeHostPort: string | null = null;
  private activeVideoMode: BridgeVideoMode = "auto";
  private isConnected = false;
  private inputSeq = 0;
  private inFlightFrames = 0;
  private audioPacketsSinceWatermark = 0;
  private nextReqId = 1;

  private readonly pendingRpcs = new Map<number, PendingRpc>();
  private readonly remoteDragFiles = new Map<number, BridgeDragFileLike>();

  private handshakePending: {
    resolve: (auth: BridgeAuthOkPayload) => void;
    reject: (err: Error) => void;
    timer: ReturnType<typeof setTimeout>;
  } | null = null;

  constructor(options: LocalBridgeCoreOptions = {}) {
    this.callbacks = options.callbacks ?? {};
    this.audioSink = options.audioSink ?? null;
    this.wsFactory = options.webSocketFactory ?? defaultWebSocketFactory;
    this.webCodecsEnv = options.webCodecsEnv;
    this.webCodecsCapOverride = options.webCodecsCapabilities;
    this.clientName = options.clientName ?? "wasmulator-web";
    this.rpcTimeoutMs = options.rpcTimeoutMs ?? 15_000;
    this.handshakeTimeoutMs = options.handshakeTimeoutMs ?? 8_000;
    this.maxInFlightFrames = Math.max(1, options.maxInFlightFrames ?? 2);
    this.watermarkIntervalPackets = Math.max(1, options.watermarkIntervalPackets ?? 4);

    this.videoPresenter = new BridgeVideoPresenter({
      primaryCanvas: options.primaryCanvas ?? null,
      secondaryCanvas: options.secondaryCanvas ?? null,
      env: options.webCodecsEnv,
      onTierBFallback: (_codec, reason) => {
        this.callbacks.onNotice?.(reason, "warn");
        if (this.isConnected) {
          void this.setVideoMode("force-lossless").catch(() => {
            // Best-effort switch back to Tier A on server
          });
        }
      },
    });
  }

  get connected(): boolean {
    return this.isConnected && this.ws !== null && this.ws.readyState === WS_OPEN;
  }

  get isBusy(): boolean {
    return !this.connected || this.inFlightFrames >= this.maxInFlightFrames;
  }

  get sessionToken(): string | null {
    return this.authInfo?.sessionToken ?? null;
  }

  get auth(): BridgeAuthOkPayload | null {
    return this.authInfo;
  }

  get hostPort(): string | null {
    return this.activeHostPort;
  }

  get videoMode(): BridgeVideoMode {
    return this.activeVideoMode;
  }

  attachCanvases(
    primaryCanvas: BridgeCanvasLike | null,
    secondaryCanvas: BridgeCanvasLike | null = null,
  ): void {
    this.videoPresenter.attachCanvases(primaryCanvas, secondaryCanvas);
  }

  /**
   * Opens a `BridgeProtocol v1` WebSocket connection to the Local Native Bridge, performs the
   * `Hello` -> `AuthOk` one-time token handshake, and stores the ephemeral `sessionToken`.
   */
  async connect(params: {
    readonly hostPort: string;
    readonly token: string;
    readonly allowNonLoopback?: boolean;
  }): Promise<BridgeAuthOkPayload> {
    const token = params.token.trim();
    if (!token) {
      throw new Error("Pairing token is required to connect to the Local Native Bridge");
    }
    const parsed = parseBridgeHostPort(params.hostPort, Boolean(params.allowNonLoopback));

    if (this.ws) {
      this.disconnect("Reconnecting to Local Native Bridge");
    }

    const caps =
      this.webCodecsCapOverride ??
      (await probeBridgeWebCodecsCapabilities(this.webCodecsEnv));

    this.activeHostPort = parsed.hostPort;
    this.inFlightFrames = 0;
    this.audioPacketsSinceWatermark = 0;
    this.videoPresenter.reset();

    const ws = this.wsFactory(parsed.wsUrl);
    ws.binaryType = "arraybuffer";
    this.ws = ws;

    return new Promise<BridgeAuthOkPayload>((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.handshakePending) {
          this.handshakePending = null;
          this.cleanupConnection("Bridge handshake timed out");
          reject(new Error(`Bridge handshake timed out connecting to ${parsed.wsUrl}`));
        }
      }, this.handshakeTimeoutMs);

      this.handshakePending = { resolve, reject, timer };

      ws.onopen = () => {
        if (this.ws !== ws) return;
        const helloBytes = encodeHello({
          protocolVersion: BRIDGE_PROTOCOL_VERSION,
          token,
          clientName: this.clientName,
          supportsWebCodecsH264: caps.h264,
          supportsWebCodecsAv1: caps.av1,
        });
        try {
          ws.send(helloBytes);
        } catch (err) {
          this.failHandshake(
            err instanceof Error ? err : new Error(`Failed sending Hello: ${String(err)}`),
          );
        }
      };

      ws.onmessage = (ev) => {
        if (this.ws !== ws) return;
        void this.handleRawMessage(ev.data);
      };

      ws.onerror = () => {
        if (this.ws !== ws) return;
        if (this.handshakePending) {
          this.failHandshake(new Error(`WebSocket connection failed (${parsed.wsUrl})`));
        } else {
          this.callbacks.onNotice?.(`Bridge WebSocket error (${parsed.hostPort}).`, "error");
        }
      };

      ws.onclose = (ev) => {
        if (this.ws !== ws) return;
        const reason = ev?.reason || `Bridge disconnected (code ${ev?.code ?? 1000})`;
        if (this.handshakePending) {
          this.failHandshake(new Error(reason));
        } else {
          this.cleanupConnection(reason);
        }
      };
    });
  }

  disconnect(reason = "Disconnected by user"): void {
    const ws = this.ws;
    this.ws = null;
    if (this.handshakePending) {
      clearTimeout(this.handshakePending.timer);
      const pending = this.handshakePending;
      this.handshakePending = null;
      pending.reject(new Error(reason));
    }
    const wasConnected = this.isConnected;
    this.isConnected = false;
    this.authInfo = null;
    this.inFlightFrames = 0;
    this.remoteDragFiles.clear();
    this.rejectAllPendingRpcs(reason);
    this.audioSink?.clear();
    this.videoPresenter.reset();

    if (ws) {
      ws.onopen = null;
      ws.onmessage = null;
      ws.onerror = null;
      ws.onclose = null;
      try {
        ws.close(1000, reason);
      } catch {
        // Ignore close errors
      }
    }

    if (wasConnected) {
      this.callbacks.onDisconnected?.(reason);
    }
  }

  dispose(): void {
    this.disconnect("LocalBridgeCore disposed");
    this.videoPresenter.dispose();
  }

  // ---------------------------------------------------------------------------
  // Hot Per-Frame Data Plane (CoreInstance)
  // ---------------------------------------------------------------------------

  step(
    steps: number,
    _skipVideoSteps: number,
    _muteAudio: boolean,
    inputPacked: Uint8Array,
  ): boolean {
    if (!this.connected || !this.ws) return false;
    const count = Math.max(1, Math.min(4, steps | 0));
    const nowUs = BigInt(
      Math.max(0, Math.round(((typeof performance !== "undefined" ? performance.now() : Date.now()) * 1000))),
    );
    for (let i = 0; i < count; i++) {
      this.inputSeq = (this.inputSeq + 1) >>> 0;
      const packet = encodeInputPacket({
        inputSeq: this.inputSeq,
        clientTsUs: nowUs + BigInt(i),
        inputFrame: inputPacked,
      });
      this.ws.send(packet);
      this.inFlightFrames++;
    }
    return true;
  }

  rewindStep(steps: number): boolean {
    if (!this.connected) return false;
    const count = Math.max(1, steps | 0);
    this.inFlightFrames++;
    void this.rewindOp({ action: "step", steps: count, frames: count })
      .catch(() => {
        // Handled cleanly if bridge reports rewind empty/disabled
      })
      .finally(() => {
        this.inFlightFrames = Math.max(0, this.inFlightFrames - 1);
      });
    return true;
  }

  resize(_width: number, _height: number): void {
    // BridgeVideoPresenter sizes the bridge canvas to the native frame surface and scales via CSS.
  }

  // ---------------------------------------------------------------------------
  // Control RPC Plane (Channel 0)
  // ---------------------------------------------------------------------------

  async sendControl(
    op: BridgeControlOp,
    params: Record<string, unknown> = {},
  ): Promise<BridgeControlRespPayload> {
    if (!this.connected || !this.ws) {
      throw new Error(`Cannot send '${op}': not connected to Local Native Bridge`);
    }
    const reqId = this.nextReqId++;
    const encoded = encodeControlReq({ reqId, op, params });

    return new Promise<BridgeControlRespPayload>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pendingRpcs.delete(reqId);
        reject(new Error(`Bridge control RPC '${op}' (reqId=${reqId}) timed out`));
      }, this.rpcTimeoutMs);

      this.pendingRpcs.set(reqId, { resolve, reject, timer });
      try {
        this.ws!.send(encoded);
      } catch (err) {
        clearTimeout(timer);
        this.pendingRpcs.delete(reqId);
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  async ping(): Promise<unknown> {
    const resp = await this.sendControl("ping", {});
    return resp.result;
  }

  async listLibrary(subpath?: string): Promise<BridgeLibraryEntry[]> {
    const resp = await this.sendControl("list_library", subpath ? { path: subpath } : {});
    const rawResult = resp.result;
    const rawEntries = Array.isArray(rawResult)
      ? rawResult
      : rawResult && typeof rawResult === "object"
        ? Array.isArray((rawResult as { items?: unknown }).items)
          ? (rawResult as { items: unknown[] }).items
          : Array.isArray((rawResult as { entries?: unknown }).entries)
            ? (rawResult as { entries: unknown[] }).entries
            : Array.isArray((rawResult as { files?: unknown }).files)
              ? (rawResult as { files: unknown[] }).files
              : []
        : [];

    const out: BridgeLibraryEntry[] = [];
    for (const item of rawEntries) {
      if (!item || typeof item !== "object") continue;
      const obj = item as Record<string, unknown>;
      const relPath =
        typeof obj.relPath === "string"
          ? obj.relPath
          : typeof obj.rel_path === "string"
            ? obj.rel_path
            : typeof obj.path === "string"
              ? obj.path
              : "";
      if (!relPath) continue;
      const name =
        typeof obj.name === "string" && obj.name.length > 0
          ? obj.name
          : relPath.split("/").pop() || relPath;
      const sizeRaw = obj.sizeBytes ?? obj.size_bytes ?? obj.size ?? 0;
      const sizeBytes = typeof sizeRaw === "number" && Number.isFinite(sizeRaw) ? sizeRaw : 0;
      const sysRaw =
        obj.inferredSystem ??
        obj.inferred_system ??
        obj.systemSlug ??
        obj.system_slug ??
        obj.system;
      const systemSlug: SystemSlug | null =
        typeof sysRaw === "string" && isSystemSlug(sysRaw)
          ? sysRaw
          : detectSystemFromFilename(name);
      const isDir = Boolean(obj.isDir ?? obj.is_dir ?? false);
      out.push({ relPath, name, sizeBytes, systemSlug, isDir });
    }
    return out;
  }

  async loadSystem(systemSlug: SystemSlug): Promise<void> {
    this.videoPresenter.reset();
    this.audioSink?.clear();
    this.inFlightFrames = 0;
    await this.sendControl("load_system", { system: systemSlug });
  }

  /**
   * Launches a 0-copy local file from the bridge's jailed `--roms-dir` library.
   */
  async loadLocalBridgeFile(
    systemSlug: SystemSlug,
    relPath: string,
  ): Promise<SystemDescriptor> {
    this.videoPresenter.reset();
    this.audioSink?.clear();
    this.inFlightFrames = 0;
    const resp = await this.sendControl("load_system", {
      system: systemSlug,
      path: relPath,
      relPath,
    });
    const resObj =
      resp.result && typeof resp.result === "object"
        ? (resp.result as Record<string, unknown>)
        : null;
    if (resObj && resObj.descriptor && typeof resObj.descriptor === "object") {
      const desc = resObj.descriptor as Partial<SystemDescriptor>;
      if (desc.slug && isSystemSlug(desc.slug) && Array.isArray(desc.displays)) {
        return desc as SystemDescriptor;
      }
    }
    return createSystemDescriptor(systemSlug);
  }

  /**
   * Dual Media drag-and-drop mount:
   * - `file.size <= 64 MiB`: reads bytes and uploads via `mount_drag_media` (`mode: "inline"`).
   * - `file.size > 64 MiB`: registers `file` locally and sends `mount_drag_media`
   *   (`mode: "remote-chunks"`, `sizeBytes`, `fileName`), answering subsequent `BlockReadReq`
   *   packets on demand via `file.slice(offset, offset + length).arrayBuffer()`.
   */
  async mountDragFile(
    slotId: number,
    file: BridgeDragFileLike,
    systemSlug?: SystemSlug,
  ): Promise<"inline" | "remote-chunks"> {
    if (file.size <= BRIDGE_INLINE_MEDIA_LIMIT_BYTES) {
      this.remoteDragFiles.delete(slotId);
      const buf = await file.arrayBuffer();
      const bytes = new Uint8Array(buf);
      await this.sendControl("mount_drag_media", {
        mode: "inline",
        slotId,
        fileName: file.name,
        sizeBytes: bytes.byteLength,
        dataBase64: encodeBase64(bytes),
        ...(systemSlug ? { system: systemSlug } : {}),
      });
      return "inline";
    }

    this.remoteDragFiles.set(slotId, file);
    try {
      await this.sendControl("mount_drag_media", {
        mode: "remote-chunks",
        slotId,
        fileName: file.name,
        sizeBytes: file.size,
        ...(systemSlug ? { system: systemSlug } : {}),
      });
      return "remote-chunks";
    } catch (err) {
      this.remoteDragFiles.delete(slotId);
      throw err;
    }
  }

  async mountMediaFile(slotId: number, file: BridgeDragFileLike): Promise<void> {
    await this.mountDragFile(slotId, file);
  }

  async mountMediaBytes(slotId: number, name: string, bytes: Uint8Array): Promise<void> {
    this.remoteDragFiles.delete(slotId);
    await this.sendControl("mount_drag_media", {
      mode: "inline",
      slotId,
      fileName: name,
      sizeBytes: bytes.byteLength,
      dataBase64: encodeBase64(bytes),
    });
  }

  async ejectMedia(slotId: number): Promise<void> {
    this.remoteDragFiles.delete(slotId);
    await this.sendControl("eject_media", { slotId });
  }

  async reset(kind: ResetKind): Promise<void> {
    this.audioSink?.clear();
    this.inFlightFrames = 0;
    await this.sendControl("reset", { kind, hard: kind === "hard" });
  }

  async setConfig(config: Record<string, unknown>): Promise<unknown> {
    const resp = await this.sendControl("set_config", config);
    return resp.result;
  }

  async saveState(): Promise<Uint8Array> {
    const resp = await this.sendControl("save_state", { compress: true });
    const res = resp.result;
    if (typeof res === "string") {
      return decodeBase64(res);
    }
    if (res && typeof res === "object") {
      const obj = res as Record<string, unknown>;
      const b64 =
        typeof obj.wmltBase64 === "string"
          ? obj.wmltBase64
          : typeof obj.wmlt_base64 === "string"
            ? obj.wmlt_base64
            : typeof obj.dataBase64 === "string"
              ? obj.dataBase64
              : typeof obj.bytesBase64 === "string"
                ? obj.bytesBase64
                : typeof obj.stateBase64 === "string"
                  ? obj.stateBase64
                  : null;
      if (b64 !== null) {
        return decodeBase64(b64);
      }
      if (Array.isArray(obj.bytes)) {
        return Uint8Array.from(obj.bytes as number[]);
      }
    }
    throw new Error("Bridge save_state response missing binary payload");
  }

  async loadState(bytes: Uint8Array): Promise<void> {
    const b64 = encodeBase64(bytes);
    await this.sendControl("load_state", {
      dataBase64: b64,
      wmltBase64: b64,
      verifyFingerprint: false,
    });
  }

  async syncCheats(cheats: CheatEntry[]): Promise<void> {
    await this.sendControl("sync_cheats", { cheats });
  }

  async rewindOp(params: Record<string, unknown>): Promise<unknown> {
    const resp = await this.sendControl("rewind_op", params);
    return resp.result;
  }

  async setRewindConfig(enabled: boolean, maxMiB: number, stride?: number): Promise<void> {
    await this.rewindOp({
      action: "config",
      enabled,
      maxMb: maxMiB,
      capMb: maxMiB,
      ...(stride !== undefined ? { stride } : {}),
    });
  }

  async setVideoMode(mode: BridgeVideoMode): Promise<void> {
    this.activeVideoMode = mode;
    await this.sendControl("set_video_mode", { mode });
  }

  async mountFirmware(slotKey: string, bytes: Uint8Array): Promise<void> {
    await this.sendControl("mount_firmware", {
      slotId: slotKey,
      slotKey,
      dataBase64: encodeBase64(bytes),
    });
  }

  async debugRpc(method: string, params: Record<string, unknown> = {}): Promise<unknown> {
    const resp = await this.sendControl("debug_rpc", { method, ...params });
    return resp.result;
  }

  /** Sends an explicit AudioWatermark report to the bridge for loopback DRC pacing. */
  sendAudioWatermark(): boolean {
    if (!this.connected || !this.ws || !this.audioSink) return false;
    const wm = this.audioSink.getWatermark();
    const packet = encodeAudioWatermark({
      bufferedFrames: Math.max(0, Math.round(wm.bufferedFrames)),
      capacityFrames: Math.max(1, Math.round(wm.capacityFrames)),
    });
    this.ws.send(packet);
    return true;
  }

  // ---------------------------------------------------------------------------
  // Incoming WebSocket Message Dispatch
  // ---------------------------------------------------------------------------

  private async handleRawMessage(rawData: unknown): Promise<void> {
    let bytes = extractBinaryBytes(rawData);
    if (!bytes && typeof Blob !== "undefined" && rawData instanceof Blob) {
      bytes = new Uint8Array(await rawData.arrayBuffer());
    }
    if (!bytes) return;

    let msg;
    try {
      msg = decodeBridgeMessage(bytes);
    } catch (err) {
      this.callbacks.onNotice?.(
        `Bridge protocol decode error: ${err instanceof Error ? err.message : String(err)}`,
        "warn",
      );
      return;
    }

    switch (msg.type) {
      case BridgeMsgType.AuthOk: {
        if (this.handshakePending) {
          clearTimeout(this.handshakePending.timer);
          const pending = this.handshakePending;
          this.handshakePending = null;
          this.authInfo = msg.payload;
          this.isConnected = true;
          this.callbacks.onConnected?.(msg.payload, this.activeHostPort ?? DEFAULT_BRIDGE_HOST_PORT);
          pending.resolve(msg.payload);
        }
        break;
      }

      case BridgeMsgType.Error: {
        this.callbacks.onBridgeError?.(msg.payload);
        if (this.handshakePending) {
          this.failHandshake(new Error(`${msg.payload.code}: ${msg.payload.message}`));
        } else {
          this.inFlightFrames = Math.max(0, this.inFlightFrames - 1);
          this.callbacks.onNotice?.(
            `Bridge error (${msg.payload.code}): ${msg.payload.message}`,
            "error",
          );
        }
        break;
      }

      case BridgeMsgType.ControlResp: {
        const pending = this.pendingRpcs.get(msg.payload.reqId);
        if (pending) {
          this.pendingRpcs.delete(msg.payload.reqId);
          clearTimeout(pending.timer);
          if (msg.payload.ok) {
            pending.resolve(msg.payload);
          } else {
            pending.reject(new Error(extractControlErrorMessage(msg.payload)));
          }
        }
        break;
      }

      case BridgeMsgType.VideoPacket: {
        try {
          this.videoPresenter.presentPacket(msg.payload);
          this.callbacks.onVideoFrame?.(msg.payload);
        } catch (err) {
          this.callbacks.onNotice?.(
            `Bridge video frame error: ${err instanceof Error ? err.message : String(err)}`,
            "warn",
          );
        }
        break;
      }

      case BridgeMsgType.AudioPacket: {
        if (this.audioSink && msg.payload.sampleFrames > 0) {
          const stereo = decodeAudioPacketToStereoFloat32(msg.payload);
          this.audioSink.pushStereoFloat32(stereo, msg.payload.sampleRate);
          this.audioPacketsSinceWatermark++;
          if (this.audioPacketsSinceWatermark >= this.watermarkIntervalPackets) {
            this.audioPacketsSinceWatermark = 0;
            this.sendAudioWatermark();
          }
        }
        break;
      }

      case BridgeMsgType.BlockReadReq: {
        await this.handleBlockReadReq(msg.payload);
        break;
      }

      case BridgeMsgType.FrameMeta: {
        this.inFlightFrames = Math.max(0, this.inFlightFrames - 1);
        this.dispatchFrameMeta(msg.payload);
        break;
      }

      default:
        break;
    }
  }

  private async handleBlockReadReq(req: BridgeBlockReadReq): Promise<void> {
    if (!this.ws || this.ws.readyState !== WS_OPEN) return;

    const file = this.remoteDragFiles.get(req.slotId);
    if (!file) {
      this.ws.send(
        encodeBlockReadResp({
          reqId: req.reqId,
          status: BridgeBlockReadStatus.IoError,
          data: new Uint8Array(0),
        }),
      );
      return;
    }

    const fileSizeBig = BigInt(file.size);
    if (req.offset >= fileSizeBig) {
      this.ws.send(
        encodeBlockReadResp({
          reqId: req.reqId,
          status: BridgeBlockReadStatus.Eof,
          data: new Uint8Array(0),
        }),
      );
      return;
    }

    const start = Number(req.offset);
    const end = Math.min(file.size, start + req.length);
    try {
      const buf = await file.slice(start, end).arrayBuffer();
      if (!this.ws || this.ws.readyState !== WS_OPEN) return;
      this.ws.send(
        encodeBlockReadResp({
          reqId: req.reqId,
          status: BridgeBlockReadStatus.Ok,
          data: new Uint8Array(buf),
        }),
      );
    } catch {
      if (!this.ws || this.ws.readyState !== WS_OPEN) return;
      this.ws.send(
        encodeBlockReadResp({
          reqId: req.reqId,
          status: BridgeBlockReadStatus.IoError,
          data: new Uint8Array(0),
        }),
      );
    }
  }

  private dispatchFrameMeta(meta: BridgeFrameMeta): void {
    let audioFillPct = 0;
    if (this.audioSink) {
      const wm = this.audioSink.getWatermark();
      if (wm.capacityFrames > 0) {
        audioFillPct = Math.min(100, Math.max(0, (wm.bufferedFrames / wm.capacityFrames) * 100));
      }
    }

    this.callbacks.onFrameMeta?.({
      frameSeq: meta.frameSeq,
      rumble: meta.rumble,
      coreMs: meta.coreMs,
      gpuMs: meta.gpuMs,
      encodeMs: meta.encodeMs,
      jitLabel: formatBridgeJitBackend(meta.jitMode),
      videoModeLabel: formatBridgeVideoTier(meta.videoTier),
      gpuLabel: formatBridgeGpuBackend(meta.gpuBackend),
      videoTier: meta.videoTier,
      persistentDirty: meta.persistentDirty,
      rewindActive: meta.rewindActive,
      rewindUsedKiB: meta.rewindUsedKiB,
      rewindCapKiB: meta.rewindCapKiB,
      rewindFrames: meta.rewindFrames,
      cyclesExecuted: meta.cyclesExecuted,
      audioFillPct,
    });
  }

  private failHandshake(err: Error): void {
    if (!this.handshakePending) return;
    clearTimeout(this.handshakePending.timer);
    const pending = this.handshakePending;
    this.handshakePending = null;
    this.cleanupConnection(err.message);
    pending.reject(err);
  }

  private cleanupConnection(reason: string): void {
    const ws = this.ws;
    this.ws = null;
    const wasConnected = this.isConnected;
    this.isConnected = false;
    this.authInfo = null;
    this.inFlightFrames = 0;
    this.remoteDragFiles.clear();
    this.rejectAllPendingRpcs(reason);
    this.audioSink?.clear();
    if (ws) {
      ws.onopen = null;
      ws.onmessage = null;
      ws.onerror = null;
      ws.onclose = null;
      try {
        ws.close();
      } catch {
        // Ignore
      }
    }
    if (wasConnected) {
      this.callbacks.onDisconnected?.(reason);
    }
  }

  private rejectAllPendingRpcs(reason: string): void {
    for (const [reqId, entry] of this.pendingRpcs.entries()) {
      clearTimeout(entry.timer);
      entry.reject(new Error(`Bridge RPC ${reqId} aborted: ${reason}`));
    }
    this.pendingRpcs.clear();
  }
}
