// SPDX-License-Identifier: MIT
// Sparse Copy-on-Write (CoW) Block Overlay (`WCOV`) codec, zero-copy `CowBlockDevice`
// wrapper for >64 MiB SASI/SCSI HDD images, and debounced OPFS + BroadcastChannel lock
// persistence controller (`CowOverlayPersistenceStore`).

import { crc32c } from "../abi/rewind-and-containers.js";
import type { X68kCowOverlayStats } from "../abi/types.js";
import type { BlockBackingKind, SyncBlockDevice } from "./block-storage.js";
import {
  DebouncedFlushController,
  type FlushReason,
  type FlushStatus,
} from "./debounced-flush.js";
import { isOpfsLockError, OpfsLockManager, type OpfsLockState } from "./opfs-lock.js";
import type { OpfsStore } from "./opfs-store.js";

export const WCOV_MAGIC = [0x57, 0x43, 0x4f, 0x56] as const; // "WCOV"
export const WCOV_FORMAT_VERSION = 1;
export const WCOV_HEADER_BYTES = 32;
export const WCOV_ENTRY_HEADER_BYTES = 12;
export const WCOV_FLAG_LZ4_COMPRESSED = 1 << 0;
export const WCOV_MAX_UNCOMPRESSED_BYTES = 256 * 1024 * 1024;
export const MIN_COW_BLOCK_SIZE = 512;
export const MAX_COW_BLOCK_SIZE = 1024 * 1024;
export const DEFAULT_COW_BLOCK_SIZE = 4096;

function isValidCowBlockSize(n: number): boolean {
  return (
    Number.isInteger(n) &&
    n >= MIN_COW_BLOCK_SIZE &&
    n <= MAX_COW_BLOCK_SIZE &&
    (n & (n - 1)) === 0
  );
}

function expectedCowBlockLength(
  baseByteLength: number,
  blockSize: number,
  blockIdx: number,
): number | null {
  if (!Number.isInteger(blockIdx) || blockIdx < 0) return null;
  const start = blockIdx * blockSize;
  if (start >= baseByteLength) return null;
  return Math.min(blockSize, baseByteLength - start);
}

export interface WcovDecodedOverlay {
  readonly formatVersion: number;
  readonly flags: number;
  readonly blockSizeBytes: number;
  readonly baseByteLength: number;
  readonly uncompressedPayloadLength: number;
  readonly payloadCrc32c: number;
  readonly blocks: ReadonlyMap<number, Uint8Array>;
}

/**
 * Performs a lightweight header check for the canonical 32-byte `WCOV` v1 overlay format
 * matching `crates/runtime-common/src/cow_storage.rs`.
 */
export function isValidWcovOverlay(bytes: Uint8Array): boolean {
  if (bytes.byteLength < WCOV_HEADER_BYTES) {
    return false;
  }
  if (
    bytes[0] !== WCOV_MAGIC[0] ||
    bytes[1] !== WCOV_MAGIC[1] ||
    bytes[2] !== WCOV_MAGIC[2] ||
    bytes[3] !== WCOV_MAGIC[3]
  ) {
    return false;
  }
  const hdr = new DataView(bytes.buffer, bytes.byteOffset, WCOV_HEADER_BYTES);
  const version = hdr.getUint16(4, true);
  const flags = hdr.getUint16(6, true);
  const blockSize = hdr.getUint32(8, true);
  return (
    version === WCOV_FORMAT_VERSION &&
    (flags & ~WCOV_FLAG_LZ4_COMPRESSED) === 0 &&
    isValidCowBlockSize(blockSize)
  );
}

/**
 * Encodes sparse dirty CoW blocks into the canonical 32-byte-header `WCOV` v1 container
 * matching `crates/runtime-common/src/cow_storage.rs` bit-for-bit:
 * - `0..4`:   Magic `"WCOV"`
 * - `4..6`:   Format version (`u16 LE`, `1`)
 * - `6..8`:   Flags (`u16 LE`, `0` = raw uncompressed, bit 0 = LZ4)
 * - `8..12`:  `block_size` (`u32 LE`, power-of-two in `512..=1_048_576`)
 * - `12..20`: `base_len` (`u64 LE`)
 * - `20..24`: `block_count` (`u32 LE`)
 * - `24..28`: `uncompressed_payload_len` (`u32 LE`)
 * - `28..32`: `payload_crc32c` (`u32 LE`, CRC32C of uncompressed payload)
 * - `32..`:   Sorted entries `[block_index: u64 LE][data_len: u32 LE][block_bytes: data_len]`
 */
export function encodeWcovOverlay(params: {
  readonly blockSizeBytes: number;
  readonly baseByteLength: number;
  readonly blocks: ReadonlyMap<number, Uint8Array>;
  readonly flags?: number;
}): Uint8Array {
  if (!isValidCowBlockSize(params.blockSizeBytes)) {
    throw new RangeError(
      `Invalid WCOV block size ${params.blockSizeBytes} (must be power of two in ${MIN_COW_BLOCK_SIZE}..=${MAX_COW_BLOCK_SIZE})`,
    );
  }
  const flags = (params.flags ?? 0) & 0xffff;
  if (flags !== 0) {
    throw new RangeError(
      `Unsupported WCOV encode flags 0x${flags.toString(16).padStart(4, "0")} (TS encoder emits uncompressed flags=0)`,
    );
  }
  const blockSize = params.blockSizeBytes >>> 0;
  const baseLen = Math.max(0, Math.floor(params.baseByteLength));
  const sortedKeys = Array.from(params.blocks.keys()).sort((a, b) => a - b);

  let payloadLen = 0;
  for (const blockIdx of sortedKeys) {
    const blockData = params.blocks.get(blockIdx)!;
    const expectedLen = expectedCowBlockLength(baseLen, blockSize, blockIdx);
    if (expectedLen === null) {
      throw new RangeError(
        `WCOV block index ${blockIdx} out of bounds for base_len=${baseLen}`,
      );
    }
    if (blockData.byteLength !== expectedLen) {
      throw new RangeError(
        `WCOV block ${blockIdx} has length ${blockData.byteLength}, expected ${expectedLen}`,
      );
    }
    payloadLen += WCOV_ENTRY_HEADER_BYTES + blockData.byteLength;
  }

  const payloadBytes = new Uint8Array(payloadLen);
  const payloadView = new DataView(payloadBytes.buffer);
  let cursor = 0;

  for (const blockIdx of sortedKeys) {
    const blockData = params.blocks.get(blockIdx)!;
    payloadView.setBigUint64(cursor, BigInt(blockIdx), true);
    payloadView.setUint32(cursor + 8, blockData.byteLength >>> 0, true);
    cursor += WCOV_ENTRY_HEADER_BYTES;
    payloadBytes.set(blockData, cursor);
    cursor += blockData.byteLength;
  }

  const payloadCrc = crc32c(payloadBytes);
  const out = new Uint8Array(WCOV_HEADER_BYTES + payloadBytes.byteLength);
  out.set(WCOV_MAGIC, 0);
  const hdr = new DataView(out.buffer);
  hdr.setUint16(4, WCOV_FORMAT_VERSION, true);
  hdr.setUint16(6, 0, true);
  hdr.setUint32(8, blockSize, true);
  hdr.setBigUint64(12, BigInt(baseLen), true);
  hdr.setUint32(20, sortedKeys.length >>> 0, true);
  hdr.setUint32(24, payloadBytes.byteLength >>> 0, true);
  hdr.setUint32(28, payloadCrc >>> 0, true);
  out.set(payloadBytes, WCOV_HEADER_BYTES);
  return out;
}

/**
 * Decodes and CRC32C-verifies a sparse 32-byte-header `WCOV` v1 overlay container
 * matching `crates/runtime-common/src/cow_storage.rs`.
 */
export function decodeWcovOverlay(bytes: Uint8Array): WcovDecodedOverlay {
  if (bytes.byteLength < WCOV_HEADER_BYTES) {
    throw new Error(`WCOV header truncated (${bytes.byteLength} B < ${WCOV_HEADER_BYTES} B)`);
  }
  if (
    bytes[0] !== WCOV_MAGIC[0] ||
    bytes[1] !== WCOV_MAGIC[1] ||
    bytes[2] !== WCOV_MAGIC[2] ||
    bytes[3] !== WCOV_MAGIC[3]
  ) {
    throw new Error("Invalid WCOV magic (expected 'WCOV')");
  }
  const hdr = new DataView(bytes.buffer, bytes.byteOffset, WCOV_HEADER_BYTES);
  const formatVersion = hdr.getUint16(4, true);
  if (formatVersion !== WCOV_FORMAT_VERSION) {
    throw new Error(`Unsupported WCOV format version ${formatVersion}`);
  }
  const flags = hdr.getUint16(6, true);
  if ((flags & ~WCOV_FLAG_LZ4_COMPRESSED) !== 0) {
    throw new Error(`Unsupported WCOV flags 0x${flags.toString(16).toUpperCase().padStart(4, "0")}`);
  }
  if ((flags & WCOV_FLAG_LZ4_COMPRESSED) !== 0) {
    throw new Error("LZ4-compressed WCOV payload must be decoded by native Rust CowBlockStorage");
  }
  const blockSizeBytes = hdr.getUint32(8, true);
  if (!isValidCowBlockSize(blockSizeBytes)) {
    throw new Error(`Invalid WCOV block size ${blockSizeBytes}`);
  }
  const baseByteLength = Number(hdr.getBigUint64(12, true));
  const blockCount = hdr.getUint32(20, true);
  const uncompressedPayloadLength = hdr.getUint32(24, true);
  const expectedCrc = hdr.getUint32(28, true);

  if (uncompressedPayloadLength > WCOV_MAX_UNCOMPRESSED_BYTES) {
    throw new Error(
      `WCOV payload length ${uncompressedPayloadLength} exceeds safety cap ${WCOV_MAX_UNCOMPRESSED_BYTES}`,
    );
  }

  const payload = bytes.subarray(WCOV_HEADER_BYTES);
  if (payload.byteLength !== uncompressedPayloadLength) {
    throw new Error(
      `WCOV uncompressed payload length mismatch (expected ${uncompressedPayloadLength} B, got ${payload.byteLength} B)`,
    );
  }
  const actualCrc = crc32c(payload);
  if (actualCrc !== expectedCrc) {
    throw new Error(
      `WCOV CRC32C checksum mismatch (expected 0x${expectedCrc.toString(16)}, got 0x${actualCrc.toString(16)})`,
    );
  }

  const blocks = new Map<number, Uint8Array>();
  const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  let cursor = 0;
  let prevBlockIndex: number | null = null;

  for (let i = 0; i < blockCount; i++) {
    if (cursor + WCOV_ENTRY_HEADER_BYTES > payload.byteLength) {
      throw new Error(`WCOV entry ${i} header truncated`);
    }
    const blockIdx = Number(view.getBigUint64(cursor, true));
    const dataLen = view.getUint32(cursor + 8, true);
    cursor += WCOV_ENTRY_HEADER_BYTES;

    if (prevBlockIndex !== null && blockIdx <= prevBlockIndex) {
      throw new Error(
        `WCOV block indices not strictly ascending: ${blockIdx} after ${prevBlockIndex}`,
      );
    }
    prevBlockIndex = blockIdx;

    const expectedLen = expectedCowBlockLength(baseByteLength, blockSizeBytes, blockIdx);
    if (expectedLen === null) {
      throw new Error(`WCOV block index ${blockIdx} out of bounds for base_len=${baseByteLength}`);
    }
    if (dataLen !== expectedLen) {
      throw new Error(
        `WCOV block ${blockIdx} length mismatch: got ${dataLen}, expected ${expectedLen}`,
      );
    }
    if (cursor + dataLen > payload.byteLength) {
      throw new Error(`WCOV block ${blockIdx} payload truncated`);
    }

    const blockCopy = new Uint8Array(dataLen);
    blockCopy.set(payload.subarray(cursor, cursor + dataLen));
    blocks.set(blockIdx, blockCopy);
    cursor += dataLen;
  }

  if (cursor !== payload.byteLength) {
    throw new Error(
      `WCOV trailing bytes after entries: consumed ${cursor} of ${payload.byteLength}`,
    );
  }

  return {
    formatVersion,
    flags,
    blockSizeBytes,
    baseByteLength,
    uncompressedPayloadLength,
    payloadCrc32c: actualCrc,
    blocks,
  };
}

/**
 * Sparse Copy-on-Write block device wrapping an immutable base `SyncBlockDevice`
 * (e.g. a `>64 MiB` `FileReaderSyncBlockDevice` or pinned OPFS `OpfsSyncHandleBlockDevice`)
 * without ever duplicating the base HDD image in memory.
 */
export class CowBlockDevice implements SyncBlockDevice {
  readonly kind: BlockBackingKind;
  readonly name: string;
  readonly byteLength: number;
  readonly writable = true;
  readonly blockSizeBytes: number;

  private readonly base: SyncBlockDevice | null;
  private readonly overlay = new Map<number, Uint8Array>();
  private dirty = false;

  constructor(
    name: string,
    base: SyncBlockDevice | null,
    byteLength?: number,
    blockSizeBytes = DEFAULT_COW_BLOCK_SIZE,
  ) {
    if (!isValidCowBlockSize(blockSizeBytes)) {
      throw new RangeError(`Invalid CoW block size ${blockSizeBytes}`);
    }
    this.name = name;
    this.base = base;
    this.kind = base?.kind ?? "memory";
    this.byteLength = byteLength ?? base?.byteLength ?? 0;
    this.blockSizeBytes = blockSizeBytes;
  }

  readSync(offset: number, out: Uint8Array): number {
    if (offset < 0 || offset >= this.byteLength || out.byteLength === 0) {
      return 0;
    }
    const total = Math.min(out.byteLength, this.byteLength - offset);
    let copied = 0;
    const bs = this.blockSizeBytes;

    while (copied < total) {
      const pos = offset + copied;
      const blockIdx = Math.floor(pos / bs);
      const blockOff = pos - blockIdx * bs;
      const take = Math.min(total - copied, bs - blockOff);
      const dirtyBlock = this.overlay.get(blockIdx);
      if (dirtyBlock) {
        out.set(dirtyBlock.subarray(blockOff, blockOff + take), copied);
      } else if (this.base) {
        const dstSlice = out.subarray(copied, copied + take);
        dstSlice.fill(0);
        this.base.readSync(pos, dstSlice);
      } else {
        out.subarray(copied, copied + take).fill(0);
      }
      copied += take;
    }
    return copied;
  }

  writeSync(offset: number, data: Uint8Array): number {
    if (offset < 0 || offset >= this.byteLength || data.byteLength === 0) {
      return 0;
    }
    const total = Math.min(data.byteLength, this.byteLength - offset);
    let written = 0;
    const bs = this.blockSizeBytes;

    while (written < total) {
      const pos = offset + written;
      const blockIdx = Math.floor(pos / bs);
      const blockOff = pos - blockIdx * bs;
      const blockLen = expectedCowBlockLength(this.byteLength, bs, blockIdx);
      if (blockLen === null) break;
      const take = Math.min(total - written, blockLen - blockOff);

      let block = this.overlay.get(blockIdx);
      if (!block) {
        block = new Uint8Array(blockLen);
        // Hydrate from base image on partial-block first write
        if (take < blockLen && this.base) {
          this.base.readSync(blockIdx * bs, block);
        }
        this.overlay.set(blockIdx, block);
      }
      block.set(data.subarray(written, written + take), blockOff);
      written += take;
    }

    if (written > 0) {
      this.dirty = true;
    }
    return written;
  }

  flushSync(): void {
    this.base?.flushSync();
  }

  close(): void {
    this.base?.close();
  }

  get dirtyBlockCount(): number {
    return this.overlay.size;
  }

  get overlayBytes(): number {
    let total = 0;
    for (const block of this.overlay.values()) {
      total += block.byteLength;
    }
    return total;
  }

  get isDirty(): boolean {
    return this.dirty;
  }

  markPersisted(): void {
    this.dirty = false;
  }

  getStats(readOnlyLockConflict = false): X68kCowOverlayStats {
    return {
      mounted: this.byteLength > 0,
      hddName: this.name || null,
      blockSizeBytes: this.blockSizeBytes,
      baseByteLength: this.byteLength,
      dirtyBlockCount: this.overlay.size,
      overlayBytes: this.overlayBytes,
      dirty: this.dirty,
      readOnlyLockConflict,
    };
  }

  exportOverlay(): Uint8Array {
    return encodeWcovOverlay({
      blockSizeBytes: this.blockSizeBytes,
      baseByteLength: this.byteLength,
      blocks: this.overlay,
    });
  }

  importOverlay(bytes: Uint8Array): void {
    const decoded = decodeWcovOverlay(bytes);
    if (decoded.blockSizeBytes !== this.blockSizeBytes) {
      throw new Error(
        `WCOV block size mismatch (overlay=${decoded.blockSizeBytes} B, device=${this.blockSizeBytes} B)`,
      );
    }
    if (this.byteLength > 0 && decoded.baseByteLength !== this.byteLength) {
      throw new Error(
        `WCOV base HDD size mismatch (overlay=${decoded.baseByteLength} B, mounted=${this.byteLength} B)`,
      );
    }
    this.overlay.clear();
    for (const [idx, block] of decoded.blocks.entries()) {
      this.overlay.set(idx, new Uint8Array(block));
    }
    this.dirty = false;
  }

  resetOverlay(): void {
    this.overlay.clear();
    this.dirty = false;
  }
}

export interface CowPersistenceHooks {
  readonly exportOverlayBytes: (reason: FlushReason) => Promise<Uint8Array | null>;
  readonly onOverlayFlushed?: (overlayKey: string, byteLength: number, reason: FlushReason) => void;
}

/**
 * OPFS CoW Overlay persistence coordinator for X68000 / X68030 writable SASI/SCSI HDDs:
 * - Saves sparse `WCOV` overlays under OPFS namespace `"cow"` (`<overlayKey>.wcov`)
 * - 2-second debounced auto-flush + immediate flush on pause / manual-save / eject / pagehide
 * - `BroadcastChannel("wasmulator-opfs-locks")` exclusive multi-tab lock guard +
 *   `NoModificationAllowedError` non-destructive Read-Only fallback.
 */
export class CowOverlayPersistenceStore {
  private readonly opfs: OpfsStore;
  private readonly locks: OpfsLockManager;
  private readonly flushCtrl: DebouncedFlushController;
  private readonly hooks: CowPersistenceHooks;
  private readonly listeners = new Set<() => void>();
  private activeKey: string | null = null;
  private lockState: OpfsLockState = { resourceKey: "", status: "released" };
  private unsubLock: (() => void) | null = null;
  private unsubFlush: (() => void) | null = null;

  constructor(
    opfs: OpfsStore,
    locks: OpfsLockManager,
    hooks: CowPersistenceHooks,
    debounceMs = 2000,
  ) {
    this.opfs = opfs;
    this.locks = locks;
    this.hooks = hooks;
    this.flushCtrl = new DebouncedFlushController((reason) => this.flushToOpfs(reason), debounceMs);
    this.unsubLock = this.locks.onChange((state) => {
      if (this.activeKey && state.resourceKey === this.lockResourceKey(this.activeKey)) {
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

  getActiveOverlayKey(): string | null {
    return this.activeKey;
  }

  getLockState(): OpfsLockState {
    return this.lockState;
  }

  getFlushStatus(): FlushStatus {
    return this.flushCtrl.getStatus();
  }

  isReadOnly(): boolean {
    if (!this.activeKey) return false;
    const resKey = this.lockResourceKey(this.activeKey);
    return this.lockState.status === "read-only-conflict" || this.locks.isReadOnly(resKey);
  }

  async attach(
    overlayKey: string,
    probeTimeoutMs = 60,
  ): Promise<{ readonly lockState: OpfsLockState; readonly savedOverlay: Uint8Array | null }> {
    await this.detach("eject");
    this.activeKey = overlayKey;
    const resKey = this.lockResourceKey(overlayKey);
    this.lockState = await this.locks.acquire(resKey, probeTimeoutMs);
    const savedOverlay = await this.opfs.readCowOverlay(overlayKey);
    this.emit();
    return { lockState: this.lockState, savedOverlay };
  }

  async claimLock(probeTimeoutMs = 60): Promise<OpfsLockState> {
    if (!this.activeKey) {
      return { resourceKey: "", status: "released" };
    }
    const resKey = this.lockResourceKey(this.activeKey);
    this.lockState = await this.locks.acquire(resKey, probeTimeoutMs);
    this.emit();
    return this.lockState;
  }

  async detach(reason: FlushReason = "eject"): Promise<void> {
    if (!this.activeKey) return;
    if (!this.isReadOnly()) {
      await this.flushCtrl.flushNow(reason);
    }
    const resKey = this.lockResourceKey(this.activeKey);
    this.locks.release(resKey);
    this.activeKey = null;
    this.lockState = { resourceKey: "", status: "released" };
    this.emit();
  }

  markDirty(): void {
    if (!this.activeKey || this.isReadOnly()) return;
    this.flushCtrl.markDirty();
  }

  async flushNow(reason: FlushReason): Promise<boolean> {
    if (!this.activeKey || this.isReadOnly()) return false;
    return this.flushCtrl.flushNow(reason);
  }

  async resetPersistedOverlay(): Promise<boolean> {
    if (!this.activeKey || this.isReadOnly()) return false;
    await this.opfs.deleteCowOverlay(this.activeKey);
    this.emit();
    return true;
  }

  dispose(): void {
    this.unsubLock?.();
    this.unsubFlush?.();
    if (this.activeKey) {
      this.locks.release(this.lockResourceKey(this.activeKey));
      this.activeKey = null;
    }
    this.flushCtrl.dispose();
    this.listeners.clear();
  }

  private lockResourceKey(overlayKey: string): string {
    return `cow/${overlayKey}`;
  }

  private async flushToOpfs(reason: FlushReason): Promise<void> {
    const key = this.activeKey;
    if (!key || this.isReadOnly()) return;
    const bytes = await this.hooks.exportOverlayBytes(reason);
    if (!bytes || bytes.byteLength === 0) return;

    try {
      await this.opfs.writeCowOverlay(key, bytes);
      this.hooks.onOverlayFlushed?.(key, bytes.byteLength, reason);
    } catch (err) {
      if (isOpfsLockError(err)) {
        this.lockState = this.locks.markSyncHandleConflict(
          this.lockResourceKey(key),
          "CoW HDD OPFS overlay locked by another tab (NoModificationAllowedError).",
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
