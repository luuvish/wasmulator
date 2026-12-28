// SPDX-License-Identifier: MIT
// Main-thread client bridging the Dedicated Emulator Web Worker, OffscreenCanvas (or main-thread
// WebGPU/WebGL2 fallback), and SAB/Transferable dual-mode transport.

import type {
  CheatEntry,
  FrameStats,
  MovieStats,
  RamSearchHit,
  RamSearchOp,
  RendererBackendKind,
  ResetKind,
  RewindStats,
  SystemDescriptor,
  SystemSlug,
  TransportMode,
} from "../abi/types.js";
import type { CalibrationConfig } from "../renderer/calibration.js";
import { createHostRenderer } from "../renderer/create-renderer.js";
import type {
  BuiltInShaderId,
  CustomShaderPreset,
  RenderBackend,
  ShaderApplyResult,
} from "../renderer/types.js";
import { SabInputSlot } from "../transport/sab-ring-buffer.js";
import type { TransportBundle } from "../transport/transport.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export interface TelemetryFrameEvent {
  readonly stats: FrameStats;
  readonly gpuMs: number;
  readonly rendererBackend: RendererBackendKind;
  readonly audioFillPct: number;
  readonly drcRatio: number;
  readonly rewindStats: RewindStats;
  readonly movieStats: MovieStats;
  readonly batteryDirty: boolean;
  readonly mediaBacking?: "memory" | "file-reader-sync" | "opfs-sync-handle";
}

export interface WorkerReadyEvent {
  readonly descriptor: SystemDescriptor;
  readonly isMock: boolean;
  readonly notice?: string;
  readonly transportMode: TransportMode;
  readonly rendererBackend: RendererBackendKind;
  readonly activeShaderName: string;
  readonly rewindStats: RewindStats;
  readonly movieStats: MovieStats;
}

export interface WorkerClientCallbacks {
  onReady(ev: WorkerReadyEvent): void;
  onFrame(ev: TelemetryFrameEvent): void;
  onShaderResult(res: ShaderApplyResult): void;
  onOpfsLockError(resourceKey: string, reason: string): void;
  onNotice(message: string, severity: "info" | "warn" | "error"): void;
}

export class EmulatorWorkerClient {
  private readonly worker: Worker;
  private readonly callbacks: WorkerClientCallbacks;
  private transportMode: TransportMode = "transferable";
  private sabInput: SabInputSlot | null = null;
  private mainRenderer: RenderBackend | null = null;
  private usingOffscreen = false;
  private busy = false;
  private nextReqId = 1;

  private readonly pendingSave = new Map<
    number,
    { resolve: (bytes: Uint8Array) => void; reject: (err: Error) => void }
  >();
  private readonly pendingLoad = new Map<
    number,
    { resolve: () => void; reject: (err: Error) => void }
  >();
  private readonly pendingSearch = new Map<
    number,
    (res: { hits: RamSearchHit[]; candidateCount: number }) => void
  >();
  private readonly pendingMovieStop = new Map<
    number,
    { resolve: (res: { bytes: Uint8Array; frameCount: number }) => void; reject: (err: Error) => void }
  >();
  private readonly pendingBattery = new Map<number, (bytes: Uint8Array | null) => void>();

  constructor(callbacks: WorkerClientCallbacks) {
    this.callbacks = callbacks;
    this.worker = new Worker(new URL("./emulator-worker.ts", import.meta.url), {
      type: "module",
    });
    this.worker.onmessage = (ev: MessageEvent) => {
      this.handleWorkerMessage(ev.data as WorkerToMainMessage);
    };
    this.worker.onerror = (ev) => {
      this.busy = false;
      this.callbacks.onNotice(`Worker error: ${ev.message}`, "error");
    };
  }

  async init(params: {
    systemSlug: SystemSlug;
    canvas: HTMLCanvasElement;
    transport: TransportBundle;
    sampleRate: number;
  }): Promise<void> {
    this.transportMode = params.transport.mode;
    const width = Math.max(1, params.canvas.width || 640);
    const height = Math.max(1, params.canvas.height || 480);

    let offscreen: OffscreenCanvas | undefined;
    const transfer: Transferable[] = [];

    if (typeof params.canvas.transferControlToOffscreen === "function") {
      try {
        offscreen = params.canvas.transferControlToOffscreen();
        transfer.push(offscreen);
        this.usingOffscreen = true;
      } catch {
        this.usingOffscreen = false;
      }
    }

    if (!this.usingOffscreen) {
      this.mainRenderer = await createHostRenderer(params.canvas, "auto");
    }

    const msg: MainToWorkerMessage = {
      type: "init",
      systemSlug: params.systemSlug,
      transportMode: params.transport.mode,
      offscreenCanvas: offscreen,
      canvasWidth: width,
      canvasHeight: height,
      sampleRate: params.sampleRate,
    };

    if (params.transport.mode === "sab") {
      this.sabInput = new SabInputSlot(params.transport.inputSab);
      msg.inputSab = params.transport.inputSab;
      msg.audioSab = params.transport.audioSab;
    } else {
      this.sabInput = null;
      msg.audioPort = params.transport.workerAudioPort;
      transfer.push(params.transport.workerAudioPort);
    }

    this.worker.postMessage(msg, transfer);
  }

  get isBusy(): boolean {
    return this.busy;
  }

  loadSystem(systemSlug: SystemSlug): void {
    this.busy = false;
    this.post({ type: "load-system", systemSlug });
  }

  mountMediaFile(slotId: number, file: File): void {
    this.post({ type: "mount-media", slotId, name: file.name, file });
  }

  mountPinnedMedia(slotId: number, name: string, pinnedKey: string): void {
    this.post({ type: "mount-media", slotId, name, pinnedKey });
  }

  ejectMedia(slotId: number): void {
    this.post({ type: "eject-media", slotId });
  }

  reset(kind: ResetKind): void {
    this.post({ type: "reset", kind });
  }

  step(
    steps: number,
    skipVideoSteps: number,
    muteAudio: boolean,
    inputPacked: Uint8Array,
  ): boolean {
    if (this.busy) return false;
    this.busy = true;

    if (this.transportMode === "sab" && this.sabInput) {
      this.sabInput.write(inputPacked);
      this.post({
        type: "step",
        steps,
        skipVideoSteps,
        muteAudio,
      });
    } else {
      const copy = new Uint8Array(inputPacked);
      this.worker.postMessage(
        {
          type: "step",
          steps,
          skipVideoSteps,
          muteAudio,
          inputBytes: copy,
        } satisfies MainToWorkerMessage,
        [copy.buffer],
      );
    }
    return true;
  }

  rewindStep(steps: number): boolean {
    if (this.busy) return false;
    this.busy = true;
    this.post({ type: "rewind-step", steps });
    return true;
  }

  resize(width: number, height: number): void {
    if (this.usingOffscreen) {
      this.post({ type: "resize", width, height });
    } else {
      this.mainRenderer?.resize(width, height);
    }
  }

  setCalibration(calibration: CalibrationConfig): void {
    this.mainRenderer?.setCalibration(calibration);
    this.post({ type: "set-calibration", calibration });
  }

  async setBuiltInShader(
    shaderId: BuiltInShaderId,
    params?: [number, number, number, number],
  ): Promise<void> {
    if (this.mainRenderer) {
      const res = await this.mainRenderer.setBuiltInShader(shaderId, params);
      this.callbacks.onShaderResult(res);
      return;
    }
    this.post({ type: "set-builtin-shader", shaderId, params });
  }

  async setCustomShader(preset: CustomShaderPreset): Promise<void> {
    if (this.mainRenderer) {
      const res = await this.mainRenderer.setCustomShader(preset);
      this.callbacks.onShaderResult(res);
      return;
    }
    this.post({ type: "set-custom-shader", preset });
  }

  setPalette(rgb192: Uint8Array | null): void {
    if (rgb192) {
      const copy = new Uint8Array(rgb192);
      this.worker.postMessage(
        { type: "set-palette", rgb192: copy } satisfies MainToWorkerMessage,
        [copy.buffer],
      );
    } else {
      this.post({ type: "set-palette", rgb192: null });
    }
  }

  setSampleRate(sampleRate: number): void {
    this.post({ type: "set-sample-rate", sampleRate });
  }

  setRewindConfig(enabled: boolean, maxMiB: number, stride?: number): void {
    this.post({ type: "set-rewind-config", enabled, maxMiB, stride });
  }

  syncCheats(cheats: CheatEntry[]): void {
    this.post({ type: "sync-cheats", cheats });
  }

  saveState(): Promise<Uint8Array> {
    const reqId = this.nextReqId++;
    return new Promise((resolve, reject) => {
      this.pendingSave.set(reqId, { resolve, reject });
      this.post({ type: "save-state", reqId });
    });
  }

  loadState(bytes: Uint8Array): Promise<void> {
    const reqId = this.nextReqId++;
    const copy = new Uint8Array(bytes);
    return new Promise((resolve, reject) => {
      this.pendingLoad.set(reqId, { resolve, reject });
      this.worker.postMessage(
        { type: "load-state", reqId, bytes: copy } satisfies MainToWorkerMessage,
        [copy.buffer],
      );
    });
  }

  ramSearch(
    op: RamSearchOp,
    targetValue: number,
    reset = false,
  ): Promise<{ hits: RamSearchHit[]; candidateCount: number }> {
    const reqId = this.nextReqId++;
    return new Promise((resolve) => {
      this.pendingSearch.set(reqId, resolve);
      this.post({ type: "ram-search", reqId, op, targetValue, reset });
    });
  }

  ramWrite(addr: number, value: number): void {
    this.post({ type: "ram-write", addr, value });
  }

  startMovieRecord(includeInitialState = true): void {
    this.post({ type: "movie-record-start", includeInitialState });
  }

  stopMovieRecord(): Promise<{ bytes: Uint8Array; frameCount: number }> {
    const reqId = this.nextReqId++;
    return new Promise((resolve, reject) => {
      this.pendingMovieStop.set(reqId, { resolve, reject });
      this.post({ type: "movie-record-stop", reqId });
    });
  }

  startMoviePlay(bytes: Uint8Array): void {
    const copy = new Uint8Array(bytes);
    this.worker.postMessage(
      { type: "movie-play-start", bytes: copy } satisfies MainToWorkerMessage,
      [copy.buffer],
    );
  }

  stopMoviePlay(): void {
    this.post({ type: "movie-play-stop" });
  }

  loadBattery(bytes: Uint8Array): void {
    const copy = new Uint8Array(bytes);
    this.worker.postMessage(
      { type: "load-battery", bytes: copy } satisfies MainToWorkerMessage,
      [copy.buffer],
    );
  }

  flushBattery(reason: string): Promise<Uint8Array | null> {
    const reqId = this.nextReqId++;
    return new Promise((resolve) => {
      this.pendingBattery.set(reqId, resolve);
      this.post({ type: "flush-battery", reqId, reason });
    });
  }

  dispose(): void {
    this.worker.terminate();
    this.mainRenderer?.dispose();
    this.mainRenderer = null;
  }

  private post(msg: MainToWorkerMessage): void {
    this.worker.postMessage(msg);
  }

  private handleWorkerMessage(msg: WorkerToMainMessage): void {
    switch (msg.type) {
      case "ready": {
        this.busy = false;
        const backend: RendererBackendKind =
          msg.rendererBackend === "main-thread"
            ? (this.mainRenderer?.kind ?? "webgl2")
            : msg.rendererBackend;
        this.callbacks.onReady({
          descriptor: msg.descriptor,
          isMock: msg.isMock,
          notice: msg.notice,
          transportMode: msg.transportMode,
          rendererBackend: backend,
          activeShaderName: this.mainRenderer?.activeShaderName ?? msg.activeShaderName,
          rewindStats: msg.rewindStats,
          movieStats: msg.movieStats,
        });
        break;
      }

      case "frame-done": {
        this.busy = false;
        let gpuMs = msg.gpuMs;
        let backend: RendererBackendKind =
          msg.rendererBackend === "main-thread"
            ? (this.mainRenderer?.kind ?? "webgl2")
            : msg.rendererBackend;

        if (this.mainRenderer && msg.framePixels && msg.frameWidth && msg.frameHeight) {
          const metrics = this.mainRenderer.present2D(
            {
              displayId: 0,
              width: msg.frameWidth,
              height: msg.frameHeight,
              strideBytes: msg.frameWidth * 4,
              format: "rgba8888",
              pixels: msg.framePixels,
              interlacedField: "progressive",
            },
            msg.stats.frameIndex,
          );
          gpuMs = metrics.gpuMs;
          backend = metrics.backend;
        }

        this.callbacks.onFrame({
          stats: msg.stats,
          gpuMs,
          rendererBackend: backend,
          audioFillPct: msg.audioFillPct,
          drcRatio: msg.drcRatio,
          rewindStats: msg.rewindStats,
          movieStats: msg.movieStats,
          batteryDirty: msg.batteryDirty,
          mediaBacking: msg.mediaBacking,
        });
        break;
      }

      case "step-skipped": {
        this.busy = false;
        break;
      }

      case "shader-result": {
        this.callbacks.onShaderResult(msg.result);
        break;
      }

      case "save-state-result": {
        const entry = this.pendingSave.get(msg.reqId);
        if (entry) {
          this.pendingSave.delete(msg.reqId);
          if (msg.bytes) entry.resolve(msg.bytes);
          else entry.reject(new Error(msg.error ?? "SaveState failed"));
        }
        break;
      }

      case "load-state-result": {
        const entry = this.pendingLoad.get(msg.reqId);
        if (entry) {
          this.pendingLoad.delete(msg.reqId);
          if (msg.ok) entry.resolve();
          else entry.reject(new Error(msg.error ?? "LoadState failed"));
        }
        break;
      }

      case "ram-search-result": {
        const resolve = this.pendingSearch.get(msg.reqId);
        if (resolve) {
          this.pendingSearch.delete(msg.reqId);
          resolve({ hits: msg.hits, candidateCount: msg.candidateCount });
        }
        break;
      }

      case "movie-stop-result": {
        const entry = this.pendingMovieStop.get(msg.reqId);
        if (entry) {
          this.pendingMovieStop.delete(msg.reqId);
          if (msg.bytes) entry.resolve({ bytes: msg.bytes, frameCount: msg.frameCount });
          else entry.reject(new Error(msg.error ?? "Movie stop failed"));
        }
        break;
      }

      case "battery-data": {
        const resolve = this.pendingBattery.get(msg.reqId);
        if (resolve) {
          this.pendingBattery.delete(msg.reqId);
          resolve(msg.bytes);
        }
        break;
      }

      case "opfs-lock-error": {
        this.callbacks.onOpfsLockError(msg.resourceKey, msg.reason);
        break;
      }

      case "notice": {
        this.callbacks.onNotice(msg.message, msg.severity);
        break;
      }

      case "error": {
        this.busy = false;
        this.callbacks.onNotice(msg.message, "error");
        break;
      }
    }
  }
}
