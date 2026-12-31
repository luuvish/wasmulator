// SPDX-License-Identifier: MIT
// Unified main-thread CoreInstance abstraction shared cleanly by:
// - WasmHybridCore (thin adapter over EmulatorWorkerClient preserving 100% pure-WASM behavior)
// - LocalServerCore (localhost WebSocket client speaking LocalServerProtocol v1).

import type {
  CheatEntry,
  ResetKind,
  SystemSlug,
} from "../abi/types.js";

export type CoreRuntimeKind = "wasm" | "local-server";

export type ServerVideoMode = "auto" | "force-lossless";

export interface ServerLibraryEntry {
  readonly relPath: string;
  readonly name: string;
  readonly sizeBytes: number;
  readonly systemSlug?: SystemSlug | null;
  readonly isDir?: boolean;
}

/**
 * Minimal virtual File/Blob contract accepted by Dual Media drag-and-drop mounting so both
 * browser `File` objects and virtual >64 MiB Node test blobs work identically.
 */
export interface ServerDragFileLike {
  readonly name: string;
  readonly size: number;
  arrayBuffer(): Promise<ArrayBuffer>;
  slice(start?: number, end?: number): { arrayBuffer(): Promise<ArrayBuffer> };
}

/**
 * Unified main-thread CoreInstance contract shared by `WasmHybridCore` (in-browser Web Worker)
 * and `LocalServerCore` (localhost `LocalServerProtocol v1` WebSocket session).
 */
export interface CoreInstance {
  readonly kind: CoreRuntimeKind;
  readonly isBusy: boolean;
  readonly connected: boolean;

  loadSystem(systemSlug: SystemSlug): void | Promise<void>;
  reset(kind: ResetKind): void | Promise<void>;
  step(
    steps: number,
    skipVideoSteps: number,
    muteAudio: boolean,
    inputPacked: Uint8Array,
  ): boolean;
  rewindStep(steps: number): boolean;
  mountMediaFile(slotId: number, file: ServerDragFileLike, writable?: boolean): void | Promise<void>;
  mountMediaBytes(
    slotId: number,
    name: string,
    bytes: Uint8Array,
    writable?: boolean,
  ): void | Promise<void>;
  ejectMedia(slotId: number): void | Promise<void>;
  mountFirmware(slotKey: string, bytes: Uint8Array): void | Promise<void>;
  clearFirmware?(slotKey: string): void | Promise<void>;
  saveState(): Promise<Uint8Array>;
  loadState(bytes: Uint8Array): Promise<void>;
  syncCheats(cheats: CheatEntry[]): void | Promise<void>;
  setRewindConfig(enabled: boolean, maxMiB: number, stride?: number): void | Promise<void>;
  resize(width: number, height: number): void;
  dispose(): void;
}

/**
 * Structural subset of `EmulatorWorkerClient` adapted by `WasmHybridCore`.
 * Keeps `core-instance.ts` free of Worker bundling side effects so unit tests run directly in Node.
 */
export interface EmulatorWorkerClientLike {
  readonly isBusy: boolean;
  loadSystem(systemSlug: SystemSlug): void;
  reset(kind: ResetKind): void;
  step(
    steps: number,
    skipVideoSteps: number,
    muteAudio: boolean,
    inputPacked: Uint8Array,
  ): boolean;
  rewindStep(steps: number): boolean;
  mountMediaFile(slotId: number, file: File, writable?: boolean): void;
  mountMediaBytes(slotId: number, name: string, bytes: Uint8Array, writable?: boolean): void;
  ejectMedia(slotId: number): void;
  mountFirmware(slotKey: string, bytes: Uint8Array): void;
  clearFirmware?(slotKey: string): void;
  saveState(): Promise<Uint8Array>;
  loadState(bytes: Uint8Array): Promise<void>;
  syncCheats(cheats: CheatEntry[]): void;
  setRewindConfig(enabled: boolean, maxMiB: number, stride?: number): void;
  resize(width: number, height: number): void;
  dispose(): void;
}

/**
 * Thin zero-regression `CoreInstance` adapter wrapping the existing pure-WASM
 * `EmulatorWorkerClient`. Preserves 100% of existing in-browser WASM behavior.
 */
export class WasmHybridCore implements CoreInstance {
  readonly kind: CoreRuntimeKind = "wasm";
  readonly workerClient: EmulatorWorkerClientLike;
  private disposed = false;

  constructor(workerClient: EmulatorWorkerClientLike) {
    this.workerClient = workerClient;
  }

  get isBusy(): boolean {
    return this.workerClient.isBusy;
  }

  get connected(): boolean {
    return !this.disposed;
  }

  loadSystem(systemSlug: SystemSlug): void {
    this.workerClient.loadSystem(systemSlug);
  }

  reset(kind: ResetKind): void {
    this.workerClient.reset(kind);
  }

  step(
    steps: number,
    skipVideoSteps: number,
    muteAudio: boolean,
    inputPacked: Uint8Array,
  ): boolean {
    return this.workerClient.step(steps, skipVideoSteps, muteAudio, inputPacked);
  }

  rewindStep(steps: number): boolean {
    return this.workerClient.rewindStep(steps);
  }

  mountMediaFile(slotId: number, file: ServerDragFileLike, writable?: boolean): void {
    this.workerClient.mountMediaFile(slotId, file as File, writable);
  }

  mountMediaBytes(
    slotId: number,
    name: string,
    bytes: Uint8Array,
    writable?: boolean,
  ): void {
    this.workerClient.mountMediaBytes(slotId, name, bytes, writable);
  }

  ejectMedia(slotId: number): void {
    this.workerClient.ejectMedia(slotId);
  }

  mountFirmware(slotKey: string, bytes: Uint8Array): void {
    this.workerClient.mountFirmware(slotKey, bytes);
  }

  clearFirmware(slotKey: string): void {
    this.workerClient.clearFirmware?.(slotKey);
  }

  saveState(): Promise<Uint8Array> {
    return this.workerClient.saveState();
  }

  loadState(bytes: Uint8Array): Promise<void> {
    return this.workerClient.loadState(bytes);
  }

  syncCheats(cheats: CheatEntry[]): void {
    this.workerClient.syncCheats(cheats);
  }

  setRewindConfig(enabled: boolean, maxMiB: number, stride?: number): void {
    this.workerClient.setRewindConfig(enabled, maxMiB, stride);
  }

  resize(width: number, height: number): void {
    this.workerClient.resize(width, height);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.workerClient.dispose();
  }
}
