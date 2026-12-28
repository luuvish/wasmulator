// SPDX-License-Identifier: MIT
// Automatic OPFS persistence for battery saves, SaveStates (.wstate), settings, BYO-BIOS,
// and optional "Pin to OPFS Library" with quota inspection and one-click eviction.

import { isOpfsLockError } from "./opfs-lock.js";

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

export type OpfsNamespace = "saves" | "states" | "bios" | "pinned" | "settings";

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
}
