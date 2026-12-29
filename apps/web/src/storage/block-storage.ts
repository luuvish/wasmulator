// SPDX-License-Identifier: MIT
// Sync Worker BlockStorage bridge:
// - <= 64 MiB: in-memory Uint8Array
// - > 64 MiB: instant zero-copy Worker FileReaderSync chunk reads (0s copy, saves OPFS quota)
// - Optional "Pin to OPFS Library": sync FileSystemSyncAccessHandle

import type { SyncBlockStorageHost } from "../abi/wasm-loader.js";

export const SMALL_MEDIA_MEMORY_LIMIT_BYTES = 64 * 1024 * 1024; // 64 MiB
export const BLOCK_CACHE_CHUNK_BYTES = 64 * 1024; // 64 KiB

export type BlockBackingKind = "memory" | "file-reader-sync" | "opfs-sync-handle";

export interface SyncBlockDevice {
  readonly kind: BlockBackingKind;
  readonly name: string;
  readonly byteLength: number;
  readonly writable: boolean;
  readSync(offset: number, out: Uint8Array): number;
  writeSync(offset: number, data: Uint8Array): number;
  flushSync(): void;
  close(): void;
}

export class MemoryBlockDevice implements SyncBlockDevice {
  readonly kind = "memory" as const;
  readonly name: string;
  readonly writable: boolean;
  private readonly buffer: Uint8Array;

  constructor(name: string, bytes: Uint8Array, writable = false) {
    this.name = name;
    this.buffer = bytes;
    this.writable = writable;
  }

  get byteLength(): number {
    return this.buffer.byteLength;
  }

  readSync(offset: number, out: Uint8Array): number {
    if (offset < 0 || offset >= this.buffer.byteLength) return 0;
    const count = Math.min(out.byteLength, this.buffer.byteLength - offset);
    out.set(this.buffer.subarray(offset, offset + count), 0);
    return count;
  }

  writeSync(offset: number, data: Uint8Array): number {
    if (!this.writable || offset < 0 || offset >= this.buffer.byteLength) return 0;
    const count = Math.min(data.byteLength, this.buffer.byteLength - offset);
    this.buffer.set(data.subarray(0, count), offset);
    return count;
  }

  flushSync(): void {
    // RAM-backed device
  }

  close(): void {
    // Nothing to close
  }
}

export interface BlobSliceLike {
  readonly size: number;
  slice(start?: number, end?: number): Blob;
}

export interface FileReaderSyncLike {
  readAsArrayBuffer(blob: Blob): ArrayBuffer;
}

/**
 * Synchronous >64 MiB media reader inside a Dedicated Web Worker using FileReaderSync
 * plus an internal 64 KiB LRU chunk cache (0s startup copy, zero OPFS quota consumed).
 */
export class FileReaderSyncBlockDevice implements SyncBlockDevice {
  readonly kind = "file-reader-sync" as const;
  readonly name: string;
  readonly byteLength: number;
  readonly writable = false;

  private readonly file: BlobSliceLike;
  private readonly reader: FileReaderSyncLike;
  private readonly cache = new Map<number, Uint8Array>();
  private readonly maxCachedBlocks: number;

  constructor(
    name: string,
    file: BlobSliceLike,
    reader?: FileReaderSyncLike,
    maxCachedBlocks = 64, // 4 MiB host-side block cache (pairs with Rust 16 MiB LRU)
  ) {
    this.name = name;
    this.file = file;
    this.byteLength = file.size;
    this.maxCachedBlocks = Math.max(4, maxCachedBlocks);
    if (reader) {
      this.reader = reader;
    } else if (typeof FileReaderSync !== "undefined") {
      this.reader = new FileReaderSync();
    } else {
      throw new Error("FileReaderSync is only available inside a Dedicated Web Worker");
    }
  }

  readSync(offset: number, out: Uint8Array): number {
    if (offset < 0 || offset >= this.byteLength || out.byteLength === 0) {
      return 0;
    }
    const totalToRead = Math.min(out.byteLength, this.byteLength - offset);
    let copied = 0;

    while (copied < totalToRead) {
      const pos = offset + copied;
      const blockIdx = Math.floor(pos / BLOCK_CACHE_CHUNK_BYTES);
      const blockOffset = pos % BLOCK_CACHE_CHUNK_BYTES;
      const chunk = this.readBlockCached(blockIdx);
      const availInBlock = Math.max(0, chunk.byteLength - blockOffset);
      if (availInBlock === 0) break;
      const take = Math.min(totalToRead - copied, availInBlock);
      out.set(chunk.subarray(blockOffset, blockOffset + take), copied);
      copied += take;
    }

    return copied;
  }

  writeSync(): number {
    return 0; // Read-only media
  }

  flushSync(): void {
    // Read-only
  }

  close(): void {
    this.cache.clear();
  }

  private readBlockCached(blockIdx: number): Uint8Array {
    const cached = this.cache.get(blockIdx);
    if (cached) {
      // Refresh LRU position
      this.cache.delete(blockIdx);
      this.cache.set(blockIdx, cached);
      return cached;
    }

    const start = blockIdx * BLOCK_CACHE_CHUNK_BYTES;
    const end = Math.min(this.byteLength, start + BLOCK_CACHE_CHUNK_BYTES);
    const ab = this.reader.readAsArrayBuffer(this.file.slice(start, end));
    const block = new Uint8Array(ab);

    if (this.cache.size >= this.maxCachedBlocks) {
      const oldestKey = this.cache.keys().next().value;
      if (oldestKey !== undefined) {
        this.cache.delete(oldestKey);
      }
    }
    this.cache.set(blockIdx, block);
    return block;
  }
}

/**
 * Synchronous Worker OPFS FileSystemSyncAccessHandle block device used for
 * optional "Pin to OPFS Library" large media and writable floppy/save volumes.
 */
export class OpfsSyncHandleBlockDevice implements SyncBlockDevice {
  readonly kind = "opfs-sync-handle" as const;
  readonly name: string;
  readonly writable: boolean;
  private readonly handle: FileSystemSyncAccessHandle;

  constructor(name: string, handle: FileSystemSyncAccessHandle, writable = false) {
    this.name = name;
    this.handle = handle;
    this.writable = writable;
  }

  get byteLength(): number {
    return this.handle.getSize();
  }

  readSync(offset: number, out: Uint8Array): number {
    if (offset < 0 || out.byteLength === 0) return 0;
    return this.handle.read(out, { at: offset });
  }

  writeSync(offset: number, data: Uint8Array): number {
    if (!this.writable || offset < 0 || data.byteLength === 0) return 0;
    return this.handle.write(data, { at: offset });
  }

  flushSync(): void {
    this.handle.flush();
  }

  close(): void {
    this.handle.close();
  }
}

/**
 * Decides storage backing strategy automatically per docs/architecture/03-storage-and-savestate.md:
 * - <= 64 MiB -> MemoryBlockDevice
 * - > 64 MiB  -> FileReaderSyncBlockDevice (0s instant play without OPFS copy)
 */
export function selectMediaBackingStrategy(sizeBytes: number): "memory" | "file-reader-sync" {
  return sizeBytes <= SMALL_MEDIA_MEMORY_LIMIT_BYTES ? "memory" : "file-reader-sync";
}

export class WorkerBlockStorageBridge implements SyncBlockStorageHost {
  private readonly slots = new Map<number, SyncBlockDevice>();

  mount(slotId: number, device: SyncBlockDevice): void {
    this.slots.get(slotId)?.close();
    this.slots.set(slotId, device);
  }

  eject(slotId: number): void {
    this.slots.get(slotId)?.close();
    this.slots.delete(slotId);
  }

  get(slotId: number): SyncBlockDevice | undefined {
    return this.slots.get(slotId);
  }

  read(slotId: number, offset: number, out: Uint8Array): number {
    const dev = this.slots.get(slotId);
    if (!dev) return -1;
    return dev.readSync(offset, out);
  }

  write(slotId: number, offset: number, data: Uint8Array): number {
    const dev = this.slots.get(slotId);
    if (!dev) return -1;
    return dev.writeSync(offset, data);
  }

  size(slotId: number): number {
    return this.slots.get(slotId)?.byteLength ?? 0;
  }

  flush(slotId: number): number {
    const dev = this.slots.get(slotId);
    if (!dev) return -1;
    dev.flushSync();
    return 0;
  }

  flushAll(): void {
    for (const dev of this.slots.values()) {
      dev.flushSync();
    }
  }

  dispose(): void {
    for (const dev of this.slots.values()) {
      dev.close();
    }
    this.slots.clear();
  }
}
