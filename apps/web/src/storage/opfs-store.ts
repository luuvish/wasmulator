// SPDX-License-Identifier: MIT
// Automatic OPFS persistence for battery saves, writable floppies (.dsk), SaveStates (.wstate),
// settings, local BYO firmware (`firmware/<system>/<slot_id>`), and optional "Pin to OPFS Library"
// with quota inspection and one-click eviction.

import type {
  FirmwareSlotDescriptor,
  FirmwareStatusKind,
  SystemSlug,
} from "../abi/types.js";
import {
  DebouncedFlushController,
  type FlushReason,
  type FlushStatus,
} from "./debounced-flush.js";
import { isOpfsLockError, OpfsLockManager, type OpfsLockState } from "./opfs-lock.js";

export function classifyFirmwareSlotStatus(
  slot: FirmwareSlotDescriptor,
  installed: boolean,
): { kind: FirmwareStatusKind; label: string } {
  if (installed) {
    return { kind: "loaded", label: "Loaded" };
  }
  if (slot.category === "cbios" || slot.key.startsWith("cbios_")) {
    return { kind: "open-cbios", label: "Open C-BIOS" };
  }
  if (slot.hleAvailable) {
    return { kind: "hle", label: "HLE" };
  }
  return { kind: "missing", label: "Missing" };
}

export interface OpfsQuotaInfo {
  readonly backend: "opfs" | "memory-fallback";
  readonly usageBytes: number;
  readonly quotaBytes: number;
}

export interface StoredFileMeta {
  readonly key: string;
  readonly name: string;
  readonly sizeBytes: number;
  readonly updatedAt: number;
}

export type OpfsNamespace =
  | "saves"
  | "floppies"
  | "states"
  | "bios"
  | "firmware"
  | "pinned"
  | "ms0"
  | "settings";

function sanitizeSegment(raw: string): string {
  return raw.replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 120) || "default";
}

export class OpfsStore {
  private rootDir: FileSystemDirectoryHandle | null = null;
  private readonly memoryFallback = new Map<string, { bytes: Uint8Array; updatedAt: number }>();
  private initialized = false;
  private usingOpfs = false;

  async init(): Promise<"opfs" | "memory-fallback"> {
    if (this.initialized) {
      return this.usingOpfs ? "opfs" : "memory-fallback";
    }
    this.initialized = true;
    try {
      const storage = globalThis.navigator?.storage;
      if (storage && typeof storage.getDirectory === "function") {
        const root = await storage.getDirectory();
        this.rootDir = await root.getDirectoryHandle("wasmulator", { create: true });
        this.usingOpfs = true;
        return "opfs";
      }
    } catch {
      // Fallback safely to in-memory storage
    }
    this.usingOpfs = false;
    return "memory-fallback";
  }

  get backend(): "opfs" | "memory-fallback" {
    return this.usingOpfs ? "opfs" : "memory-fallback";
  }

  async writeBytes(
    namespace: OpfsNamespace,
    key: string,
    bytes: Uint8Array,
  ): Promise<void> {
    await this.init();
    const safeKey = sanitizeSegment(key);
    if (!this.usingOpfs || !this.rootDir) {
      this.memoryFallback.set(`${namespace}/${safeKey}`, {
        bytes: new Uint8Array(bytes),
        updatedAt: Date.now(),
      });
      return;
    }

    try {
      const dir = await this.rootDir.getDirectoryHandle(namespace, { create: true });
      const fileHandle = await dir.getFileHandle(safeKey, { create: true });
      const writable = await fileHandle.createWritable();
      await writable.write(bytes as unknown as FileSystemWriteChunkType);
      await writable.close();
    } catch (err) {
      if (isOpfsLockError(err)) {
        throw err;
      }
      this.memoryFallback.set(`${namespace}/${safeKey}`, {
        bytes: new Uint8Array(bytes),
        updatedAt: Date.now(),
      });
    }
  }

  async readBytes(namespace: OpfsNamespace, key: string): Promise<Uint8Array | null> {
    await this.init();
    const safeKey = sanitizeSegment(key);
    if (!this.usingOpfs || !this.rootDir) {
      const entry = this.memoryFallback.get(`${namespace}/${safeKey}`);
      return entry ? new Uint8Array(entry.bytes) : null;
    }

    try {
      const dir = await this.rootDir.getDirectoryHandle(namespace, { create: false });
      const fileHandle = await dir.getFileHandle(safeKey, { create: false });
      const file = await fileHandle.getFile();
      return new Uint8Array(await file.arrayBuffer());
    } catch {
      const mem = this.memoryFallback.get(`${namespace}/${safeKey}`);
      return mem ? new Uint8Array(mem.bytes) : null;
    }
  }

  async deleteEntry(namespace: OpfsNamespace, key: string): Promise<void> {
    await this.init();
    const safeKey = sanitizeSegment(key);
    this.memoryFallback.delete(`${namespace}/${safeKey}`);
    if (!this.usingOpfs || !this.rootDir) return;

    try {
      const dir = await this.rootDir.getDirectoryHandle(namespace, { create: false });
      await dir.removeEntry(safeKey);
    } catch {
      // Already removed
    }
  }

  async listEntries(namespace: OpfsNamespace): Promise<StoredFileMeta[]> {
    await this.init();
    const results: StoredFileMeta[] = [];

    if (!this.usingOpfs || !this.rootDir) {
      const prefix = `${namespace}/`;
      for (const [fullKey, entry] of this.memoryFallback.entries()) {
        if (fullKey.startsWith(prefix)) {
          const name = fullKey.slice(prefix.length);
          results.push({
            key: name,
            name,
            sizeBytes: entry.bytes.byteLength,
            updatedAt: entry.updatedAt,
          });
        }
      }
      return results.sort((a, b) => b.updatedAt - a.updatedAt);
    }

    try {
      const dir = await this.rootDir.getDirectoryHandle(namespace, { create: false });
      const iter = (dir as unknown as {
        values?: () => AsyncIterable<FileSystemHandle>;
      }).values;
      if (typeof iter === "function") {
        for await (const handle of iter.call(dir)) {
          if (handle.kind === "file") {
            const file = await (handle as FileSystemFileHandle).getFile();
            results.push({
              key: handle.name,
              name: handle.name,
              sizeBytes: file.size,
              updatedAt: file.lastModified,
            });
          }
        }
      }
    } catch {
      // Directory not created yet
    }

    return results.sort((a, b) => b.updatedAt - a.updatedAt);
  }

  async pinMediaFile(
    key: string,
    file: File,
    onProgress?: (written: number, total: number) => void,
  ): Promise<StoredFileMeta> {
    await this.init();
    const safeKey = sanitizeSegment(key);
    if (!this.usingOpfs || !this.rootDir) {
      const bytes = new Uint8Array(await file.arrayBuffer());
      this.memoryFallback.set(`pinned/${safeKey}`, { bytes, updatedAt: Date.now() });
      onProgress?.(bytes.byteLength, file.size);
      return { key: safeKey, name: file.name, sizeBytes: file.size, updatedAt: Date.now() };
    }

    const dir = await this.rootDir.getDirectoryHandle("pinned", { create: true });
    const handle = await dir.getFileHandle(safeKey, { create: true });
    const writable = await handle.createWritable();

    // Stream in 1 MiB chunks to avoid peak RAM spikes on large ISOs
    const chunkSize = 1024 * 1024;
    let offset = 0;
    try {
      while (offset < file.size) {
        const slice = file.slice(offset, Math.min(file.size, offset + chunkSize));
        const buf = await slice.arrayBuffer();
        await writable.write(buf);
        offset += buf.byteLength;
        onProgress?.(offset, file.size);
      }
      await writable.close();
    } catch (err) {
      await writable.abort().catch(() => {});
      throw err;
    }

    return {
      key: safeKey,
      name: file.name,
      sizeBytes: file.size,
      updatedAt: Date.now(),
    };
  }

  async openPinnedSyncHandle(key: string): Promise<FileSystemSyncAccessHandle | null> {
    await this.init();
    if (!this.usingOpfs || !this.rootDir) return null;
    const safeKey = sanitizeSegment(key);
    const dir = await this.rootDir.getDirectoryHandle("pinned", { create: false });
    const fileHandle = await dir.getFileHandle(safeKey, { create: false });
    if (typeof fileHandle.createSyncAccessHandle !== "function") {
      return null;
    }
    return fileHandle.createSyncAccessHandle();
  }

  async writeFirmware(
    systemSlug: SystemSlug,
    slotKey: string,
    bytes: Uint8Array,
  ): Promise<void> {
    await this.init();
    const safeSystem = sanitizeSegment(systemSlug);
    const safeSlot = sanitizeSegment(slotKey);
    const memKey = `firmware/${safeSystem}/${safeSlot}`;

    if (!this.usingOpfs || !this.rootDir) {
      this.memoryFallback.set(memKey, {
        bytes: new Uint8Array(bytes),
        updatedAt: Date.now(),
      });
      return;
    }

    try {
      const fwDir = await this.rootDir.getDirectoryHandle("firmware", { create: true });
      const sysDir = await fwDir.getDirectoryHandle(safeSystem, { create: true });
      const fileHandle = await sysDir.getFileHandle(safeSlot, { create: true });
      const writable = await fileHandle.createWritable();
      await writable.write(bytes as unknown as FileSystemWriteChunkType);
      await writable.close();
    } catch (err) {
      if (isOpfsLockError(err)) {
        throw err;
      }
      this.memoryFallback.set(memKey, {
        bytes: new Uint8Array(bytes),
        updatedAt: Date.now(),
      });
    }
  }

  async readFirmware(systemSlug: SystemSlug, slotKey: string): Promise<Uint8Array | null> {
    await this.init();
    const safeSystem = sanitizeSegment(systemSlug);
    const safeSlot = sanitizeSegment(slotKey);
    const memKey = `firmware/${safeSystem}/${safeSlot}`;

    if (!this.usingOpfs || !this.rootDir) {
      const entry = this.memoryFallback.get(memKey);
      return entry ? new Uint8Array(entry.bytes) : null;
    }

    try {
      const fwDir = await this.rootDir.getDirectoryHandle("firmware", { create: false });
      const sysDir = await fwDir.getDirectoryHandle(safeSystem, { create: false });
      const fileHandle = await sysDir.getFileHandle(safeSlot, { create: false });
      const file = await fileHandle.getFile();
      return new Uint8Array(await file.arrayBuffer());
    } catch {
      const mem = this.memoryFallback.get(memKey);
      return mem ? new Uint8Array(mem.bytes) : null;
    }
  }

  async deleteFirmware(systemSlug: SystemSlug, slotKey: string): Promise<void> {
    await this.init();
    const safeSystem = sanitizeSegment(systemSlug);
    const safeSlot = sanitizeSegment(slotKey);
    this.memoryFallback.delete(`firmware/${safeSystem}/${safeSlot}`);
    if (!this.usingOpfs || !this.rootDir) return;

    try {
      const fwDir = await this.rootDir.getDirectoryHandle("firmware", { create: false });
      const sysDir = await fwDir.getDirectoryHandle(safeSystem, { create: false });
      await sysDir.removeEntry(safeSlot);
    } catch {
      // Already removed
    }
  }

  async listFirmware(systemSlug: SystemSlug): Promise<StoredFileMeta[]> {
    await this.init();
    const safeSystem = sanitizeSegment(systemSlug);
    const results: StoredFileMeta[] = [];

    if (!this.usingOpfs || !this.rootDir) {
      const prefix = `firmware/${safeSystem}/`;
      for (const [fullKey, entry] of this.memoryFallback.entries()) {
        if (fullKey.startsWith(prefix)) {
          const name = fullKey.slice(prefix.length);
          results.push({
            key: name,
            name,
            sizeBytes: entry.bytes.byteLength,
            updatedAt: entry.updatedAt,
          });
        }
      }
      return results.sort((a, b) => a.key.localeCompare(b.key));
    }

    try {
      const fwDir = await this.rootDir.getDirectoryHandle("firmware", { create: false });
      const sysDir = await fwDir.getDirectoryHandle(safeSystem, { create: false });
      const iter = (sysDir as unknown as {
        values?: () => AsyncIterable<FileSystemHandle>;
      }).values;
      if (typeof iter === "function") {
        for await (const handle of iter.call(sysDir)) {
          if (handle.kind === "file") {
            const file = await (handle as FileSystemFileHandle).getFile();
            results.push({
              key: handle.name,
              name: handle.name,
              sizeBytes: file.size,
              updatedAt: file.lastModified,
            });
          }
        }
      }
    } catch {
      // Directory not created yet
    }

    return results.sort((a, b) => a.key.localeCompare(b.key));
  }

  async writeFloppyImage(key: string, bytes: Uint8Array): Promise<void> {
    await this.writeBytes("floppies", key, bytes);
  }

  async readFloppyImage(key: string): Promise<Uint8Array | null> {
    return this.readBytes("floppies", key);
  }

  async deleteFloppyImage(key: string): Promise<void> {
    await this.deleteEntry("floppies", key);
  }

  async listFloppyImages(): Promise<StoredFileMeta[]> {
    return this.listEntries("floppies");
  }

  async saveJson<T>(key: string, value: T): Promise<void> {
    const encoded = new TextEncoder().encode(JSON.stringify(value));
    await this.writeBytes("settings", key, encoded);
  }

  async loadJson<T>(key: string): Promise<T | null> {
    const bytes = await this.readBytes("settings", key);
    if (!bytes) return null;
    try {
      return JSON.parse(new TextDecoder().decode(bytes)) as T;
    } catch {
      return null;
    }
  }

  async getQuotaInfo(): Promise<OpfsQuotaInfo> {
    await this.init();
    if (typeof navigator !== "undefined" && navigator.storage?.estimate) {
      try {
        const est = await navigator.storage.estimate();
        return {
          backend: this.backend,
          usageBytes: est.usage ?? 0,
          quotaBytes: est.quota ?? 0,
        };
      } catch {
        // Ignore estimate error
      }
    }
    let memBytes = 0;
    for (const v of this.memoryFallback.values()) {
      memBytes += v.bytes.byteLength;
    }
    return {
      backend: this.backend,
      usageBytes: memBytes,
      quotaBytes: 0,
    };
  }

  /** Writes a file into the recursive OPFS `wasmulator/ms0/<segments...>` virtual Memory Stick tree. */
  async writeMs0File(ms0Path: string, bytes: Uint8Array): Promise<string> {
    await this.init();
    const norm = normalizeMs0Path(ms0Path);
    if (!norm) {
      throw new Error(`Invalid ms0:/ file path '${ms0Path}'`);
    }
    const memKey = `ms0/${norm}`;
    if (!this.usingOpfs || !this.rootDir) {
      this.memoryFallback.set(memKey, {
        bytes: new Uint8Array(bytes),
        updatedAt: Date.now(),
      });
      return norm;
    }

    try {
      const segments = norm.split("/");
      const fileName = segments.pop()!;
      let dir = await this.rootDir.getDirectoryHandle("ms0", { create: true });
      for (const seg of segments) {
        dir = await dir.getDirectoryHandle(seg, { create: true });
      }
      const fileHandle = await dir.getFileHandle(fileName, { create: true });
      const writable = await fileHandle.createWritable();
      await writable.write(bytes as unknown as FileSystemWriteChunkType);
      await writable.close();
      return norm;
    } catch (err) {
      if (isOpfsLockError(err)) {
        throw err;
      }
      this.memoryFallback.set(memKey, {
        bytes: new Uint8Array(bytes),
        updatedAt: Date.now(),
      });
      return norm;
    }
  }

  /** Reads a file from the recursive OPFS `wasmulator/ms0/<segments...>` virtual Memory Stick tree. */
  async readMs0File(ms0Path: string): Promise<Uint8Array | null> {
    await this.init();
    const norm = normalizeMs0Path(ms0Path);
    if (!norm) return null;
    const memKey = `ms0/${norm}`;
    if (!this.usingOpfs || !this.rootDir) {
      const entry = this.memoryFallback.get(memKey);
      return entry ? new Uint8Array(entry.bytes) : null;
    }

    try {
      const segments = norm.split("/");
      const fileName = segments.pop()!;
      let dir = await this.rootDir.getDirectoryHandle("ms0", { create: false });
      for (const seg of segments) {
        dir = await dir.getDirectoryHandle(seg, { create: false });
      }
      const fileHandle = await dir.getFileHandle(fileName, { create: false });
      const file = await fileHandle.getFile();
      return new Uint8Array(await file.arrayBuffer());
    } catch {
      const mem = this.memoryFallback.get(memKey);
      return mem ? new Uint8Array(mem.bytes) : null;
    }
  }

  /** Deletes a file from the OPFS `wasmulator/ms0/...` virtual Memory Stick tree. */
  async deleteMs0File(ms0Path: string): Promise<void> {
    await this.init();
    const norm = normalizeMs0Path(ms0Path);
    if (!norm) return;
    this.memoryFallback.delete(`ms0/${norm}`);
    if (!this.usingOpfs || !this.rootDir) return;

    try {
      const segments = norm.split("/");
      const fileName = segments.pop()!;
      let dir = await this.rootDir.getDirectoryHandle("ms0", { create: false });
      for (const seg of segments) {
        dir = await dir.getDirectoryHandle(seg, { create: false });
      }
      await dir.removeEntry(fileName);
    } catch {
      // Already removed
    }
  }

  /** Lists all files recursively under `wasmulator/ms0/` (or optional `ms0DirPrefix`). */
  async listMs0Files(ms0DirPrefix = ""): Promise<StoredFileMeta[]> {
    await this.init();
    const normPrefix = normalizeMs0Path(ms0DirPrefix);
    const results: StoredFileMeta[] = [];

    if (!this.usingOpfs || !this.rootDir) {
      const base = normPrefix ? `ms0/${normPrefix}/` : "ms0/";
      for (const [fullKey, entry] of this.memoryFallback.entries()) {
        if (fullKey.startsWith(base) || (normPrefix && fullKey === `ms0/${normPrefix}`)) {
          const relPath = fullKey.slice("ms0/".length);
          results.push({
            key: relPath,
            name: relPath,
            sizeBytes: entry.bytes.byteLength,
            updatedAt: entry.updatedAt,
          });
        }
      }
      return results.sort((a, b) => a.key.localeCompare(b.key));
    }

    const walk = async (dir: FileSystemDirectoryHandle, relDir: string): Promise<void> => {
      const iter = (dir as unknown as {
        values?: () => AsyncIterable<FileSystemHandle>;
      }).values;
      if (typeof iter !== "function") return;
      for await (const handle of iter.call(dir)) {
        const nextRel = relDir ? `${relDir}/${handle.name}` : handle.name;
        if (handle.kind === "file") {
          const file = await (handle as FileSystemFileHandle).getFile();
          results.push({
            key: nextRel,
            name: nextRel,
            sizeBytes: file.size,
            updatedAt: file.lastModified,
          });
        } else if (handle.kind === "directory") {
          await walk(handle as FileSystemDirectoryHandle, nextRel);
        }
      }
    };

    try {
      let dir = await this.rootDir.getDirectoryHandle("ms0", { create: false });
      if (normPrefix) {
        for (const seg of normPrefix.split("/")) {
          dir = await dir.getDirectoryHandle(seg, { create: false });
        }
      }
      await walk(dir, normPrefix);
    } catch {
      // Directory not created yet
    }

    return results.sort((a, b) => a.key.localeCompare(b.key));
  }
}

export const PSP_MS0_LOCK_KEY = "psp-ms0";

/**
 * Normalizes a PSP Memory Stick path (`ms0:/PSP/SAVEDATA/FOO/DATA.BIN`, `ms0:PSP/...`, or
 * relative `PSP/SAVEDATA/...`) into a safe forward-slash relative path without traversal (`..`).
 */
export function normalizeMs0Path(rawPath: string): string {
  const stripped = rawPath
    .trim()
    .replace(/^ms0:\/*/i, "")
    .replace(/\\/g, "/");
  const out: string[] = [];
  for (const part of stripped.split("/")) {
    const seg = part.trim();
    if (!seg || seg === ".") continue;
    if (seg === "..") {
      throw new Error(`Path traversal rejected in ms0:/ path '${rawPath}'`);
    }
    out.push(sanitizeSegment(seg));
  }
  return out.join("/");
}

export interface PspMediaHeaderInspection {
  readonly format: "iso" | "cso" | "pbp" | "elf" | "prx" | "encrypted-psp" | "unknown";
  readonly encrypted: boolean;
  readonly notice?: string;
}

/**
 * Clean-room magic header inspector for PSP media images (`.iso`, `.cso`, `.pbp`, `.elf`, `.prx`).
 * Detects encrypted `~PSP` binaries cleanly and produces a neutral informational notice without
 * attempting any proprietary decryption (zero Kirk keys).
 */
export function inspectPspMediaHeader(
  filename: string,
  headerBytes: Uint8Array,
): PspMediaHeaderInspection {
  const lower = filename.toLowerCase();
  if (headerBytes.byteLength >= 4) {
    const b0 = headerBytes[0]!;
    const b1 = headerBytes[1]!;
    const b2 = headerBytes[2]!;
    const b3 = headerBytes[3]!;
    // "~PSP" (0x7E 0x50 0x53 0x50) encrypted PRX/EBOOT binary
    if (b0 === 0x7e && b1 === 0x50 && b2 === 0x53 && b3 === 0x50) {
      return {
        format: "encrypted-psp",
        encrypted: true,
        notice:
          "Encrypted PSP executable detected (~PSP). wasmulator is clean-room and contains zero proprietary decryption keys — please supply an unencrypted homebrew ELF/PBP or user-decrypted image.",
      };
    }
    // "CISO" compressed ISO
    if (b0 === 0x43 && b1 === 0x49 && b2 === 0x53 && b3 === 0x4f) {
      return { format: "cso", encrypted: false };
    }
    // "\x00PBP" EBOOT.PBP container
    if (b0 === 0x00 && b1 === 0x50 && b2 === 0x42 && b3 === 0x50) {
      // Check DATA.PSP offset (u32 LE at offset 0x20) for embedded encrypted ~PSP
      if (headerBytes.byteLength >= 0x24) {
        const view = new DataView(headerBytes.buffer, headerBytes.byteOffset, headerBytes.byteLength);
        const dataPspOff = view.getUint32(0x20, true);
        if (
          dataPspOff + 4 <= headerBytes.byteLength &&
          headerBytes[dataPspOff] === 0x7e &&
          headerBytes[dataPspOff + 1] === 0x50 &&
          headerBytes[dataPspOff + 2] === 0x53 &&
          headerBytes[dataPspOff + 3] === 0x50
        ) {
          return {
            format: "encrypted-psp",
            encrypted: true,
            notice:
              "Encrypted EBOOT.PBP detected (~PSP payload). wasmulator contains zero proprietary decryption keys — only unencrypted homebrew or user-decrypted images are supported.",
          };
        }
      }
      return { format: "pbp", encrypted: false };
    }
    // "\x7fELF"
    if (b0 === 0x7f && b1 === 0x45 && b2 === 0x4c && b3 === 0x46) {
      return { format: lower.endsWith(".prx") ? "prx" : "elf", encrypted: false };
    }
  }
  if (lower.endsWith(".cso")) return { format: "cso", encrypted: false };
  if (lower.endsWith(".iso")) return { format: "iso", encrypted: false };
  if (lower.endsWith(".pbp")) return { format: "pbp", encrypted: false };
  if (lower.endsWith(".prx")) return { format: "prx", encrypted: false };
  if (lower.endsWith(".elf")) return { format: "elf", encrypted: false };
  return { format: "unknown", encrypted: false };
}

export interface VirtualMs0Snapshot {
  readonly files: readonly StoredFileMeta[];
  readonly totalBytes: number;
  readonly dirtyCount: number;
  readonly readOnly: boolean;
  readonly lockState: OpfsLockState;
  readonly flushStatus: FlushStatus;
}

/**
 * OPFS-backed PSP Virtual Memory Stick (`ms0:/`) directory store with:
 * - In-memory dirty write buffer coalesced via 2-second debounced auto-flush (+ immediate flush on
 *   pause / manual save / eject / pagehide / visibilitychange)
 * - `BroadcastChannel("wasmulator-opfs-locks")` exclusive multi-tab lock guard +
 *   `NoModificationAllowedError` non-destructive Read-Only fallback.
 */
export class VirtualMemoryStickStore {
  private readonly opfs: OpfsStore;
  private readonly locks: OpfsLockManager;
  private readonly flushCtrl: DebouncedFlushController;
  private readonly pendingWrites = new Map<string, Uint8Array>();
  private readonly pendingDeletes = new Set<string>();
  private readonly cache = new Map<string, Uint8Array>();
  private readonly listeners = new Set<() => void>();
  private lockState: OpfsLockState = { resourceKey: PSP_MS0_LOCK_KEY, status: "released" };
  private unsubLock: (() => void) | null = null;
  private unsubFlush: (() => void) | null = null;

  constructor(opfs: OpfsStore, locks: OpfsLockManager, debounceMs = 2000) {
    this.opfs = opfs;
    this.locks = locks;
    this.flushCtrl = new DebouncedFlushController((reason) => this.flushPendingToOpfs(reason), debounceMs);
    this.unsubLock = this.locks.onChange((state) => {
      if (state.resourceKey === PSP_MS0_LOCK_KEY) {
        this.lockState = state;
        this.emit();
      }
    });
    this.unsubFlush = this.flushCtrl.onStatus(() => this.emit());
  }

  onChange(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  async acquireLock(probeTimeoutMs = 60): Promise<OpfsLockState> {
    this.lockState = await this.locks.acquire(PSP_MS0_LOCK_KEY, probeTimeoutMs);
    this.emit();
    return this.lockState;
  }

  releaseLock(): void {
    this.locks.release(PSP_MS0_LOCK_KEY);
    this.lockState = this.locks.getState(PSP_MS0_LOCK_KEY);
    this.emit();
  }

  isReadOnly(): boolean {
    return this.lockState.status === "read-only-conflict" || this.locks.isReadOnly(PSP_MS0_LOCK_KEY);
  }

  getLockState(): OpfsLockState {
    return this.lockState;
  }

  getFlushStatus(): FlushStatus {
    return this.flushCtrl.getStatus();
  }

  /**
   * Queues a write into `ms0:/<path>` and starts the 2-second debounced OPFS flush timer.
   * Rejects non-destructively when in Read-Only multi-tab lock conflict mode.
   */
  writeFile(ms0Path: string, bytes: Uint8Array): { readonly ok: boolean; readonly path: string; readonly readOnlyBlocked?: boolean } {
    const norm = normalizeMs0Path(ms0Path);
    if (!norm) {
      throw new Error(`Invalid ms0:/ path '${ms0Path}'`);
    }
    if (this.isReadOnly()) {
      return { ok: false, path: norm, readOnlyBlocked: true };
    }
    const copy = new Uint8Array(bytes);
    this.cache.set(norm, copy);
    this.pendingDeletes.delete(norm);
    this.pendingWrites.set(norm, copy);
    this.flushCtrl.markDirty();
    this.emit();
    return { ok: true, path: norm };
  }

  async readFile(ms0Path: string): Promise<Uint8Array | null> {
    const norm = normalizeMs0Path(ms0Path);
    if (!norm || this.pendingDeletes.has(norm)) return null;
    const cached = this.cache.get(norm);
    if (cached) return new Uint8Array(cached);
    const loaded = await this.opfs.readMs0File(norm);
    if (loaded) {
      this.cache.set(norm, new Uint8Array(loaded));
    }
    return loaded;
  }

  deleteFile(ms0Path: string): { readonly ok: boolean; readonly path: string; readonly readOnlyBlocked?: boolean } {
    const norm = normalizeMs0Path(ms0Path);
    if (!norm) return { ok: false, path: "" };
    if (this.isReadOnly()) {
      return { ok: false, path: norm, readOnlyBlocked: true };
    }
    this.cache.delete(norm);
    this.pendingWrites.delete(norm);
    this.pendingDeletes.add(norm);
    this.flushCtrl.markDirty();
    this.emit();
    return { ok: true, path: norm };
  }

  async flushNow(reason: FlushReason): Promise<boolean> {
    if (this.isReadOnly()) return false;
    return this.flushCtrl.flushNow(reason);
  }

  async listFiles(dirPrefix = ""): Promise<StoredFileMeta[]> {
    const normPrefix = dirPrefix ? normalizeMs0Path(dirPrefix) : "";
    const persisted = await this.opfs.listMs0Files(normPrefix);
    const byKey = new Map<string, StoredFileMeta>();
    for (const item of persisted) {
      if (!this.pendingDeletes.has(item.key)) {
        byKey.set(item.key, item);
      }
    }
    const now = Date.now();
    for (const [key, bytes] of this.pendingWrites.entries()) {
      if (!normPrefix || key.startsWith(`${normPrefix}/`) || key === normPrefix) {
        byKey.set(key, {
          key,
          name: key,
          sizeBytes: bytes.byteLength,
          updatedAt: now,
        });
      }
    }
    return Array.from(byKey.values()).sort((a, b) => a.key.localeCompare(b.key));
  }

  async getSnapshot(): Promise<VirtualMs0Snapshot> {
    const files = await this.listFiles();
    let totalBytes = 0;
    for (const f of files) totalBytes += f.sizeBytes;
    return {
      files,
      totalBytes,
      dirtyCount: this.pendingWrites.size + this.pendingDeletes.size,
      readOnly: this.isReadOnly(),
      lockState: this.lockState,
      flushStatus: this.flushCtrl.getStatus(),
    };
  }

  dispose(): void {
    this.unsubLock?.();
    this.unsubFlush?.();
    this.flushCtrl.dispose();
    this.listeners.clear();
  }

  private async flushPendingToOpfs(_reason: FlushReason): Promise<void> {
    if (this.isReadOnly()) return;
    const writes = Array.from(this.pendingWrites.entries());
    const deletes = Array.from(this.pendingDeletes.values());
    this.pendingWrites.clear();
    this.pendingDeletes.clear();

    try {
      for (const [path, bytes] of writes) {
        await this.opfs.writeMs0File(path, bytes);
      }
      for (const path of deletes) {
        await this.opfs.deleteMs0File(path);
      }
    } catch (err) {
      // Restore un-flushed entries safely
      for (const [path, bytes] of writes) {
        if (!this.pendingWrites.has(path)) this.pendingWrites.set(path, bytes);
      }
      for (const path of deletes) {
        this.pendingDeletes.add(path);
      }
      if (isOpfsLockError(err)) {
        this.lockState = this.locks.markSyncHandleConflict(
          PSP_MS0_LOCK_KEY,
          "ms0:/ Memory Stick OPFS lock held by another tab (NoModificationAllowedError).",
        );
        this.emit();
        return;
      }
      throw err;
    }
    this.emit();
  }

  private emit(): void {
    for (const fn of this.listeners) {
      fn();
    }
  }
}
