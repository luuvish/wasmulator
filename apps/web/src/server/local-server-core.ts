// SPDX-License-Identifier: MIT
// LocalServerCore implementing CoreInstance over LocalServerProtocol v1 (ws://127.0.0.1:<port>/ws):
// - Strict loopback URL fragment pairing (#server=127.0.0.1:<port>&token=<tok>) with immediate
//   history.replaceState stripping so pairing tokens never linger in browser history
// - Authenticated Hello -> AuthOk handshake + ControlReq/Resp RPC multiplexer
// - Hot per-frame InputPacket (128B InputFrame), VideoPacket -> ServerVideoPresenter,
//   AudioPacket -> AudioWorklet PCM sink + periodic AudioWatermark, FrameMeta -> 4P Rumble + HUD
// - Dual Media Source: 0-copy jailed --roms-dir library browser + drag-and-drop inline (<=64 MiB)
//   and on-demand BlockReadReq/BlockReadResp chunk streaming (>64 MiB).

import { createSystemDescriptor } from "../abi/mock-core.js";
import {
  detectSystemFromFilename,
  SYSTEM_SLUGS,
  type AtariActiveModel,
  type CheatEntry,
  type LynxEffectiveOrientation,
  type ResetKind,
  type RumbleState,
  type SystemDescriptor,
  type SystemSlug,
} from "../abi/types.js";
import { parseLynxEffectiveOrientationFromObject } from "../worker/lynx-control.js";
import {
  type CoreInstance,
  type CoreRuntimeKind,
  type ServerDragFileLike,
  type ServerLibraryEntry,
  type ServerVideoMode,
} from "./core-instance.js";
import type { CalibrationConfig } from "../renderer/calibration.js";
import {
  probeServerWebCodecsCapabilities,
  ServerVideoPresenter,
  type ServerCanvasDisplayRect,
  type ServerCanvasLike,
  type ServerWebCodecsCapabilities,
  type ServerWebCodecsEnv,
} from "./lz4-tile-decoder.js";
import {
  DEFAULT_SERVER_PORT,
  SERVER_PROTOCOL_VERSION,
  ServerBlockReadStatus,
  ServerMsgType,
  ServerVideoCodec,
  decodeAudioPacketToStereoFloat32,
  decodeBase64,
  decodeServerMessage,
  encodeAudioWatermark,
  encodeBase64,
  encodeBlockReadResp,
  encodeControlReq,
  encodeHello,
  encodeInputPacket,
  formatServerGpuBackend,
  formatServerJitBackend,
  formatServerVideoTier,
  type ServerAuthOkPayload,
  type ServerBlockReadReq,
  type ServerControlOp,
  type ServerControlRespPayload,
  type ServerErrorPayload,
  type ServerFrameMeta,
  type ServerVideoPacket,
} from "./protocol.js";

/** Default local native server host:port matching docs/architecture/06-local-native-server.md. */
export const DEFAULT_SERVER_HOST_PORT = `127.0.0.1:${DEFAULT_SERVER_PORT}`;

/** Inline drag-and-drop upload threshold (64 MiB). Larger files stream via BlockReadReq/Resp. */
export const SERVER_INLINE_MEDIA_LIMIT_BYTES = 64 * 1024 * 1024;

export interface ServerLoadSystemOptions {
  readonly savePath?: string;
  readonly hscSavePath?: string;
  readonly auxSavePaths?: readonly string[];
}

export interface ServerLoadedSystemDescriptor extends SystemDescriptor {
  readonly mountedSlotId?: number;
  readonly atariActiveModel?: AtariActiveModel;
  readonly lynxEffectiveOrientation?: LynxEffectiveOrientation;
}

const SERVER_DEBUG_READ_CHUNK_BYTES = 64 * 1024;

function resolveServerRamSizeCap(systemSlug: SystemSlug, regionId: number): number {
  if (systemSlug === "amiga") {
    if (regionId === 1) return 8 * 1024 * 1024;
    if (regionId === 2) return 0x180000;
    return 2 * 1024 * 1024;
  }
  if (systemSlug === "psp") return 4 * 1024 * 1024;
  if (systemSlug === "dos") return 64 * 1024 * 1024;
  if (systemSlug === "fmtowns") return 32 * 1024 * 1024;
  if (systemSlug === "dc") return 16 * 1024 * 1024;
  if (systemSlug === "n64") return 8 * 1024 * 1024;
  if (systemSlug === "saturn") return 6 * 1024 * 1024;
  return 1024 * 1024;
}

export interface ServerCueTrackInput {
  readonly name: string;
  readonly bytes?: Uint8Array;
  readonly file?: ServerDragFileLike;
}

export interface ServerCueMountResult {
  readonly mode: "cue-track+cue-manifest" | "cue-bundle";
  readonly tracksMounted: number;
  readonly totalBytes: number;
}

export interface ServerPairingConfig {
  readonly host: string;
  readonly port: number;
  readonly hostPort: string;
  readonly token: string;
  readonly wsUrl: string;
}

export type ServerFragmentParseResult =
  | { readonly kind: "none" }
  | { readonly kind: "ok"; readonly config: ServerPairingConfig }
  | { readonly kind: "rejected"; readonly reason: string };

export interface ServerHistoryLocationLike {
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
export function parseServerHostPort(
  rawHostPort: string,
  allowNonLoopback = false,
): { readonly host: string; readonly port: number; readonly hostPort: string; readonly wsUrl: string } {
  const trimmed = rawHostPort.trim();
  if (!trimmed) {
    throw new Error("Server host:port cannot be empty");
  }
  if (/[\s/@?#\\]/.test(trimmed)) {
    throw new Error(`Invalid server host:port '${trimmed}'`);
  }
  const colonIdx = trimmed.lastIndexOf(":");
  if (colonIdx <= 0 || colonIdx === trimmed.length - 1) {
    throw new Error(`Server address must be in host:port format (got '${trimmed}')`);
  }
  const host = trimmed.slice(0, colonIdx);
  const portStr = trimmed.slice(colonIdx + 1);
  if (!/^\d+$/.test(portStr)) {
    throw new Error(`Invalid server port '${portStr}'`);
  }
  const port = Number(portStr);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error(`Server port must be in 1..65535 (got ${port})`);
  }
  if (!allowNonLoopback && !isLoopbackHost(host)) {
    throw new Error(
      `Refusing non-loopback server host '${host}' (only 127.0.0.1 or localhost allowed)`,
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
 * Immediately clears `#server=...&token=...` from browser history via `history.replaceState`
 * so one-time pairing tokens never linger in session history or logs.
 */
export function stripServerFragmentFromHistory(
  win: ServerHistoryLocationLike | undefined = typeof window !== "undefined" ? window : undefined,
): boolean {
  if (!win?.history?.replaceState || !win.location) return false;
  const hash = win.location.hash ?? "";
  if (!hash || (!hash.includes("server=") && !hash.includes("token="))) {
    return false;
  }
  const cleanUrl = `${win.location.pathname}${win.location.search}`;
  win.history.replaceState(win.history.state ?? null, "", cleanUrl);
  return true;
}

/**
 * Parses a URL fragment `#server=127.0.0.1:<port>&token=<tok>`, enforcing strict loopback host
 * validation (`127.0.0.1` or `localhost` ONLY) and optionally stripping the fragment immediately
 * via `history.replaceState` even if validation rejects it.
 */
export function parseServerFragmentResult(
  hash: string,
  win?: ServerHistoryLocationLike,
): ServerFragmentParseResult {
  const raw = hash.startsWith("#") ? hash.slice(1) : hash;
  if (!raw || (!raw.includes("server=") && !raw.includes("token="))) {
    return { kind: "none" };
  }

  // Always strip sensitive pairing fragment from history immediately before returning.
  if (win) {
    stripServerFragmentFromHistory(win);
  }

  const params = new URLSearchParams(raw);
  const serverParam = params.get("server")?.trim() ?? "";
  const token = params.get("token")?.trim() ?? "";

  if (!serverParam) {
    return { kind: "rejected", reason: "Server URL fragment is missing 'server=host:port'." };
  }
  if (!token) {
    return { kind: "rejected", reason: "Server URL fragment is missing pairing 'token'." };
  }
  try {
    const parsed = parseServerHostPort(serverParam, false);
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
 * Convenience wrapper returning `ServerPairingConfig | null` for `#server=127.0.0.1:<port>&token=<tok>`.
 * Enforces strict loopback host (`127.0.0.1` / `localhost` only) and strips the fragment via
 * `history.replaceState` when `win` (or global `window`) has a matching hash.
 */
export function parseServerFragment(
  hash: string,
  win: ServerHistoryLocationLike | undefined = typeof window !== "undefined" ? window : undefined,
): ServerPairingConfig | null {
  const res = parseServerFragmentResult(hash, win);
  return res.kind === "ok" ? res.config : null;
}

// ---------------------------------------------------------------------------
// Injectable WebSocket & Audio Sink Interfaces
// ---------------------------------------------------------------------------

export interface ServerWebSocketLike {
  binaryType: string;
  readonly readyState: number;
  onopen: ((ev: unknown) => void) | null;
  onclose: ((ev: { code?: number; reason?: string }) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  onmessage: ((ev: { data: unknown }) => void) | null;
  send(data: Uint8Array | ArrayBuffer): void;
  close(code?: number, reason?: string): void;
}

export type ServerWebSocketFactory = (url: string) => ServerWebSocketLike;

export interface ServerAudioSink {
  pushStereoFloat32(samples: Float32Array, sampleRate: number): void;
  getWatermark(): { readonly bufferedFrames: number; readonly capacityFrames: number };
  clear(): void;
}

export interface ServerFrameTelemetry {
  readonly frameSeq: number;
  readonly rumble: RumbleState;
  readonly coreMs: number;
  readonly gpuMs: number;
  readonly encodeMs: number;
  readonly jitLabel: string;
  readonly videoModeLabel: string;
  readonly gpuLabel: string;
  readonly videoTier: ServerVideoCodec;
  readonly persistentDirty: boolean;
  readonly rewindActive: boolean;
  readonly rewindUsedKiB: number;
  readonly rewindCapKiB: number;
  readonly rewindFrames: number;
  readonly cyclesExecuted: bigint;
  readonly audioFillPct: number;
}

export interface LocalServerCoreCallbacks {
  onConnected?(auth: ServerAuthOkPayload, hostPort: string): void;
  onDisconnected?(reason: string): void;
  onFrameMeta?(meta: ServerFrameTelemetry): void;
  onVideoFrame?(packet: ServerVideoPacket): void;
  onServerError?(err: ServerErrorPayload): void;
  onNotice?(message: string, severity: "info" | "warn" | "error"): void;
}

export interface LocalServerCoreOptions {
  readonly callbacks?: LocalServerCoreCallbacks;
  readonly audioSink?: ServerAudioSink | null;
  readonly primaryCanvas?: ServerCanvasLike | null;
  readonly secondaryCanvas?: ServerCanvasLike | null;
  readonly webSocketFactory?: ServerWebSocketFactory;
  readonly webCodecsEnv?: ServerWebCodecsEnv;
  readonly webCodecsCapabilities?: ServerWebCodecsCapabilities;
  readonly clientName?: string;
  readonly rpcTimeoutMs?: number;
  readonly handshakeTimeoutMs?: number;
  readonly maxInFlightFrames?: number;
  readonly watermarkIntervalPackets?: number;
}

const WS_OPEN = 1;

interface PendingRpc {
  readonly resolve: (resp: ServerControlRespPayload) => void;
  readonly reject: (err: Error) => void;
  readonly timer: ReturnType<typeof setTimeout>;
}

function defaultWebSocketFactory(url: string): ServerWebSocketLike {
  if (typeof WebSocket === "undefined") {
    throw new Error("WebSocket API is unavailable in this environment");
  }
  const ws = new WebSocket(url);
  ws.binaryType = "arraybuffer";
  return ws as unknown as ServerWebSocketLike;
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

function extractControlErrorMessage(resp: ServerControlRespPayload): string {
  if (typeof resp.error === "string" && resp.error.length > 0) {
    return resp.error;
  }
  if (resp.error && typeof resp.error === "object" && typeof resp.error.message === "string") {
    return resp.error.code ? `${resp.error.code}: ${resp.error.message}` : resp.error.message;
  }
  return "Server control request failed";
}

/**
 * Local Native Server implementation of `CoreInstance` speaking `LocalServerProtocol v1`.
 */
export class LocalServerCore implements CoreInstance {
  readonly kind: CoreRuntimeKind = "local-server";
  readonly videoPresenter: ServerVideoPresenter;

  private readonly callbacks: LocalServerCoreCallbacks;
  private readonly audioSink: ServerAudioSink | null;
  private readonly wsFactory: ServerWebSocketFactory;
  private readonly webCodecsEnv?: ServerWebCodecsEnv;
  private readonly webCodecsCapOverride?: ServerWebCodecsCapabilities;
  private readonly clientName: string;
  private readonly rpcTimeoutMs: number;
  private readonly handshakeTimeoutMs: number;
  private readonly maxInFlightFrames: number;
  private readonly watermarkIntervalPackets: number;

  private ws: ServerWebSocketLike | null = null;
  private authInfo: ServerAuthOkPayload | null = null;
  private activeHostPort: string | null = null;
  private activeVideoMode: ServerVideoMode = "auto";
  private isConnected = false;
  private inputSeq = 0;
  private inFlightFrames = 0;
  private audioPacketsSinceWatermark = 0;
  private nextReqId = 1;

  private readonly pendingRpcs = new Map<number, PendingRpc>();
  private readonly remoteDragFiles = new Map<number, ServerDragFileLike>();

  private handshakePending: {
    resolve: (auth: ServerAuthOkPayload) => void;
    reject: (err: Error) => void;
    timer: ReturnType<typeof setTimeout>;
  } | null = null;

  constructor(options: LocalServerCoreOptions = {}) {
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

    this.videoPresenter = new ServerVideoPresenter({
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

  get auth(): ServerAuthOkPayload | null {
    return this.authInfo;
  }

  get hostPort(): string | null {
    return this.activeHostPort;
  }

  get videoMode(): ServerVideoMode {
    return this.activeVideoMode;
  }

  attachCanvases(
    primaryCanvas: ServerCanvasLike | null,
    secondaryCanvas: ServerCanvasLike | null = null,
  ): void {
    this.videoPresenter.attachCanvases(primaryCanvas, secondaryCanvas);
  }

  setDisplayCalibration(
    calibration: CalibrationConfig,
    viewportCssWidth: number,
    viewportCssHeight: number,
    dpr = 1,
  ): ServerCanvasDisplayRect | null {
    return this.videoPresenter.setDisplayCalibration(
      calibration,
      viewportCssWidth,
      viewportCssHeight,
      dpr,
    );
  }

  /**
   * Opens a `LocalServerProtocol v1` WebSocket connection to the Local Native Server, performs the
   * `Hello` -> `AuthOk` one-time token handshake, and stores the ephemeral `sessionToken`.
   */
  async connect(params: {
    readonly hostPort: string;
    readonly token: string;
    readonly allowNonLoopback?: boolean;
  }): Promise<ServerAuthOkPayload> {
    const token = params.token.trim();
    if (!token) {
      throw new Error("Pairing token is required to connect to the Local Native Server");
    }
    const parsed = parseServerHostPort(params.hostPort, Boolean(params.allowNonLoopback));

    if (this.ws) {
      this.disconnect("Reconnecting to Local Native Server");
    }

    const caps =
      this.webCodecsCapOverride ??
      (await probeServerWebCodecsCapabilities(this.webCodecsEnv));

    this.activeHostPort = parsed.hostPort;
    this.inFlightFrames = 0;
    this.audioPacketsSinceWatermark = 0;
    this.videoPresenter.reset();

    const ws = this.wsFactory(parsed.wsUrl);
    ws.binaryType = "arraybuffer";
    this.ws = ws;

    return new Promise<ServerAuthOkPayload>((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.handshakePending) {
          this.handshakePending = null;
          this.cleanupConnection("Server handshake timed out");
          reject(new Error(`Server handshake timed out connecting to ${parsed.wsUrl}`));
        }
      }, this.handshakeTimeoutMs);

      this.handshakePending = { resolve, reject, timer };

      ws.onopen = () => {
        if (this.ws !== ws) return;
        const helloBytes = encodeHello({
          protocolVersion: SERVER_PROTOCOL_VERSION,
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
          this.callbacks.onNotice?.(`Server WebSocket error (${parsed.hostPort}).`, "error");
        }
      };

      ws.onclose = (ev) => {
        if (this.ws !== ws) return;
        const reason = ev?.reason || `Server disconnected (code ${ev?.code ?? 1000})`;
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
    this.disconnect("LocalServerCore disposed");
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
        // Handled cleanly if server reports rewind empty/disabled
      })
      .finally(() => {
        this.inFlightFrames = Math.max(0, this.inFlightFrames - 1);
      });
    return true;
  }

  resize(_width: number, _height: number): void {
    // ServerVideoPresenter sizes the server canvas to the native frame surface and scales via CSS.
  }

  // ---------------------------------------------------------------------------
  // Control RPC Plane (Channel 0)
  // ---------------------------------------------------------------------------

  async sendControl(
    op: ServerControlOp,
    params: Record<string, unknown> = {},
  ): Promise<ServerControlRespPayload> {
    if (!this.connected || !this.ws) {
      throw new Error(`Cannot send '${op}': not connected to Local Native Server`);
    }
    const reqId = this.nextReqId++;
    const encoded = encodeControlReq({ reqId, op, params });

    return new Promise<ServerControlRespPayload>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pendingRpcs.delete(reqId);
        reject(new Error(`Server control RPC '${op}' (reqId=${reqId}) timed out`));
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

  async listLibrary(subpath?: string): Promise<ServerLibraryEntry[]> {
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

    const out: ServerLibraryEntry[] = [];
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

  async loadSystem(systemSlug: SystemSlug, options?: ServerLoadSystemOptions): Promise<void> {
    this.videoPresenter.reset();
    this.audioSink?.clear();
    this.inFlightFrames = 0;
    const params: Record<string, unknown> = { system: systemSlug };
    if (options?.savePath) {
      params.savePath = options.savePath;
    }
    if (options?.hscSavePath) {
      params.hscSavePath = options.hscSavePath;
    }
    if (options?.auxSavePaths && options.auxSavePaths.length > 0) {
      params.auxSavePaths = [...options.auxSavePaths];
    }
    await this.sendControl("load_system", params);
  }

  /**
   * Launches a 0-copy local file from the server's jailed `--roms-dir` library.
   */
  async loadLocalServerFile(
    systemSlug: SystemSlug,
    relPath: string,
    options?: ServerLoadSystemOptions,
  ): Promise<ServerLoadedSystemDescriptor> {
    this.videoPresenter.reset();
    this.audioSink?.clear();
    this.inFlightFrames = 0;
    const params: Record<string, unknown> = {
      system: systemSlug,
      path: relPath,
      relPath,
    };
    if (options?.savePath) {
      params.savePath = options.savePath;
    }
    if (options?.hscSavePath) {
      params.hscSavePath = options.hscSavePath;
    }
    if (options?.auxSavePaths && options.auxSavePaths.length > 0) {
      params.auxSavePaths = [...options.auxSavePaths];
    }
    const resp = await this.sendControl("load_system", params);
    const resObj =
      resp.result && typeof resp.result === "object"
        ? (resp.result as Record<string, unknown>)
        : null;
    const rawSlot = resObj?.mountedSlotId ?? resObj?.mounted_slot_id;
    const mountedSlotId =
      typeof rawSlot === "number" && Number.isInteger(rawSlot) && rawSlot >= 0
        ? rawSlot
        : undefined;
    const rawAtariModel =
      resObj?.atariActiveModel ?? resObj?.atari_active_model ?? resObj?.activeModel;
    const atariActiveModel: AtariActiveModel | undefined =
      rawAtariModel === "atari7800" || rawAtariModel === "atari2600"
        ? rawAtariModel
        : undefined;
    const lynxEffectiveOrientation =
      parseLynxEffectiveOrientationFromObject(resObj) ?? undefined;
    if (resObj && resObj.descriptor && typeof resObj.descriptor === "object") {
      const desc = resObj.descriptor as Partial<SystemDescriptor>;
      if (desc.slug && isSystemSlug(desc.slug) && Array.isArray(desc.displays)) {
        return {
          ...(desc as SystemDescriptor),
          ...(mountedSlotId !== undefined ? { mountedSlotId } : {}),
          ...(atariActiveModel !== undefined ? { atariActiveModel } : {}),
          ...(lynxEffectiveOrientation !== undefined ? { lynxEffectiveOrientation } : {}),
        };
      }
    }
    const effectiveSlug =
      typeof resObj?.system === "string" && isSystemSlug(resObj.system)
        ? resObj.system
        : systemSlug;
    return {
      ...createSystemDescriptor(effectiveSlug),
      ...(mountedSlotId !== undefined ? { mountedSlotId } : {}),
      ...(atariActiveModel !== undefined ? { atariActiveModel } : {}),
      ...(lynxEffectiveOrientation !== undefined ? { lynxEffectiveOrientation } : {}),
    };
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
    file: ServerDragFileLike,
    systemSlug?: SystemSlug,
  ): Promise<"inline" | "remote-chunks"> {
    if (file.size <= SERVER_INLINE_MEDIA_LIMIT_BYTES) {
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

  async mountMediaFile(slotId: number, file: ServerDragFileLike): Promise<void> {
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

  /**
   * Mounts a multi-file `.cue` + companion track bundle on the Local Native Server via the
   * `mount_drag_media` protocol:
   * - Default (`useSingleBundleRpc !== true`): stages each track via `mode: "cue-track"` and
   *   finalizes via `mode: "cue-manifest"` (avoiding a single oversized JSON frame).
   * - Optional (`useSingleBundleRpc === true`): sends all tracks + cue text in a single
   *   `mode: "cue-bundle"` RPC.
   */
  async mountCueBundle(
    cueText: string,
    tracks: readonly ServerCueTrackInput[],
    options?: {
      readonly systemSlug?: SystemSlug;
      readonly slotId?: number;
      readonly swap?: boolean;
      readonly useSingleBundleRpc?: boolean;
    },
  ): Promise<ServerCueMountResult> {
    if (tracks.length === 0) {
      throw new Error("Cannot mount .cue bundle on Local Native Server without companion tracks");
    }
    const slotId = options?.slotId;
    if (slotId !== undefined) {
      this.remoteDragFiles.delete(slotId);
    }

    let totalBytes = new TextEncoder().encode(cueText).byteLength;
    const prepared: Array<{ readonly name: string; readonly bytes: Uint8Array }> = [];
    for (const track of tracks) {
      const bytes = track.bytes
        ? track.bytes
        : track.file
          ? new Uint8Array(await track.file.arrayBuffer())
          : new Uint8Array(0);
      if (bytes.byteLength > SERVER_INLINE_MEDIA_LIMIT_BYTES) {
        throw new Error(
          `Track '${track.name}' (${(bytes.byteLength / (1024 * 1024)).toFixed(1)} MiB) exceeds the 64 MiB per-track Local Native Server staging limit; boot from --roms-dir or use a single-file .chd/.iso.`,
        );
      }
      totalBytes += bytes.byteLength;
      prepared.push({ name: track.name, bytes });
    }

    if (options?.useSingleBundleRpc) {
      await this.sendControl("mount_drag_media", {
        mode: "cue-bundle",
        cueText,
        tracks: prepared.map((t) => ({
          name: t.name,
          fileName: t.name,
          dataBase64: encodeBase64(t.bytes),
        })),
        ...(options.systemSlug ? { system: options.systemSlug } : {}),
        ...(slotId !== undefined ? { slotId } : {}),
        ...(options.swap !== undefined ? { swap: options.swap } : {}),
      });
      return {
        mode: "cue-bundle",
        tracksMounted: prepared.length,
        totalBytes,
      };
    }

    for (let i = 0; i < prepared.length; i++) {
      const track = prepared[i]!;
      await this.sendControl("mount_drag_media", {
        mode: "cue-track",
        fileName: track.name,
        name: track.name,
        sizeBytes: track.bytes.byteLength,
        dataBase64: encodeBase64(track.bytes),
        ...(i === 0 && options?.systemSlug ? { system: options.systemSlug } : {}),
        ...(slotId !== undefined ? { slotId } : {}),
      });
    }

    await this.sendControl("mount_drag_media", {
      mode: "cue-manifest",
      cueText,
      ...(options?.systemSlug ? { system: options.systemSlug } : {}),
      ...(slotId !== undefined ? { slotId } : {}),
      ...(options?.swap !== undefined ? { swap: options.swap } : {}),
    });

    return {
      mode: "cue-track+cue-manifest",
      tracksMounted: prepared.length,
      totalBytes,
    };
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
    throw new Error("Server save_state response missing binary payload");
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

  async setVideoMode(mode: ServerVideoMode): Promise<void> {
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

  async clearFirmware(slotKey: string): Promise<void> {
    await this.sendControl("mount_firmware", {
      slotId: slotKey,
      slotKey,
      clear: true,
    });
  }

  async debugRpc(method: string, params: Record<string, unknown> = {}): Promise<unknown> {
    const resp = await this.sendControl("debug_rpc", { method, ...params });
    return resp.result;
  }

  /**
   * Reads an entire inspectable RAM region from the Local Native Server using
   * `debug_rpc("memory_regions")` + chunked 64 KiB `debug_rpc("read_memory")` requests
   * (stopping immediately on short/empty reads when actual configured RAM is smaller than
   * the static descriptor maximum, e.g. Amiga A500 512 KiB vs 2 MiB Chip RAM).
   */
  async readRamRegion(systemSlug: SystemSlug, regionId?: number): Promise<Uint8Array> {
    const regionsRes = await this.debugRpc("memory_regions");
    const rawRegions =
      regionsRes && typeof regionsRes === "object" && Array.isArray((regionsRes as { regions?: unknown }).regions)
        ? ((regionsRes as { regions: Array<{ id?: number; name?: string; size?: number }> }).regions)
        : [];

    let targetRegionId = regionId !== undefined ? regionId | 0 : 0;
    let regionSize = SERVER_DEBUG_READ_CHUNK_BYTES;

    if (rawRegions.length > 0) {
      let chosen =
        regionId !== undefined
          ? rawRegions.find((r) => (r.id ?? 0) === targetRegionId)
          : systemSlug === "psp"
            ? rawRegions.find(
                (r) => typeof r.name === "string" && r.name.toUpperCase() === "USER_RAM" && (r.size ?? 0) > 0,
              ) ?? rawRegions.find((r) => r.id === 1 && (r.size ?? 0) > 0)
            : rawRegions[0];
      if (!chosen && regionId === undefined) {
        chosen = rawRegions[0];
      }
      if (chosen) {
        targetRegionId = chosen.id ?? targetRegionId;
        const reportedSize = Math.max(0, Number(chosen.size ?? 0) || 0);
        regionSize = Math.min(reportedSize, resolveServerRamSizeCap(systemSlug, targetRegionId));
      } else {
        regionSize = 0;
      }
    }

    if (regionSize <= 0) {
      return new Uint8Array(0);
    }

    const chunks: Uint8Array[] = [];
    let totalBytes = 0;
    for (let offset = 0; offset < regionSize; offset += SERVER_DEBUG_READ_CHUNK_BYTES) {
      const reqLen = Math.min(SERVER_DEBUG_READ_CHUNK_BYTES, regionSize - offset);
      const readRes = await this.debugRpc("read_memory", {
        regionId: targetRegionId,
        offset,
        length: reqLen,
      });
      const rec = readRes && typeof readRes === "object" ? (readRes as Record<string, unknown>) : null;
      const b64 = typeof rec?.bytesBase64 === "string" ? rec.bytesBase64 : "";
      const chunk = b64.length > 0 ? decodeBase64(b64) : new Uint8Array(0);
      if (chunk.byteLength > 0) {
        chunks.push(chunk);
        totalBytes += chunk.byteLength;
      }
      if (chunk.byteLength < reqLen) {
        break;
      }
    }

    const out = new Uint8Array(totalBytes);
    let cursor = 0;
    for (const chunk of chunks) {
      out.set(chunk, cursor);
      cursor += chunk.byteLength;
    }
    return out;
  }

  /** Sends an explicit AudioWatermark report to the server for loopback DRC pacing. */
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
      msg = decodeServerMessage(bytes);
    } catch (err) {
      this.callbacks.onNotice?.(
        `Server protocol decode error: ${err instanceof Error ? err.message : String(err)}`,
        "warn",
      );
      return;
    }

    switch (msg.type) {
      case ServerMsgType.AuthOk: {
        if (this.handshakePending) {
          clearTimeout(this.handshakePending.timer);
          const pending = this.handshakePending;
          this.handshakePending = null;
          this.authInfo = msg.payload;
          this.isConnected = true;
          this.callbacks.onConnected?.(msg.payload, this.activeHostPort ?? DEFAULT_SERVER_HOST_PORT);
          pending.resolve(msg.payload);
        }
        break;
      }

      case ServerMsgType.Error: {
        this.callbacks.onServerError?.(msg.payload);
        if (this.handshakePending) {
          this.failHandshake(new Error(`${msg.payload.code}: ${msg.payload.message}`));
        } else {
          this.inFlightFrames = Math.max(0, this.inFlightFrames - 1);
          this.callbacks.onNotice?.(
            `Server error (${msg.payload.code}): ${msg.payload.message}`,
            "error",
          );
        }
        break;
      }

      case ServerMsgType.ControlResp: {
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

      case ServerMsgType.VideoPacket: {
        try {
          this.videoPresenter.presentPacket(msg.payload);
          this.callbacks.onVideoFrame?.(msg.payload);
        } catch (err) {
          this.callbacks.onNotice?.(
            `Server video frame error: ${err instanceof Error ? err.message : String(err)}`,
            "warn",
          );
        }
        break;
      }

      case ServerMsgType.AudioPacket: {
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

      case ServerMsgType.BlockReadReq: {
        await this.handleBlockReadReq(msg.payload);
        break;
      }

      case ServerMsgType.FrameMeta: {
        this.inFlightFrames = Math.max(0, this.inFlightFrames - 1);
        this.dispatchFrameMeta(msg.payload);
        break;
      }

      default:
        break;
    }
  }

  private async handleBlockReadReq(req: ServerBlockReadReq): Promise<void> {
    if (!this.ws || this.ws.readyState !== WS_OPEN) return;

    const file = this.remoteDragFiles.get(req.slotId);
    if (!file) {
      this.ws.send(
        encodeBlockReadResp({
          reqId: req.reqId,
          status: ServerBlockReadStatus.IoError,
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
          status: ServerBlockReadStatus.Eof,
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
          status: ServerBlockReadStatus.Ok,
          data: new Uint8Array(buf),
        }),
      );
    } catch {
      if (!this.ws || this.ws.readyState !== WS_OPEN) return;
      this.ws.send(
        encodeBlockReadResp({
          reqId: req.reqId,
          status: ServerBlockReadStatus.IoError,
          data: new Uint8Array(0),
        }),
      );
    }
  }

  private dispatchFrameMeta(meta: ServerFrameMeta): void {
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
      jitLabel: formatServerJitBackend(meta.jitMode),
      videoModeLabel: formatServerVideoTier(meta.videoTier),
      gpuLabel: formatServerGpuBackend(meta.gpuBackend),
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
      entry.reject(new Error(`Server RPC ${reqId} aborted: ${reason}`));
    }
    this.pendingRpcs.clear();
  }
}
