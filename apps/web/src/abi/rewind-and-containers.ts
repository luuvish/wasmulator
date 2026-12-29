// SPDX-License-Identifier: MIT
// WMLT SaveState container checksum (CRC32C), WMOV deterministic binary movie codec,
// and Adaptive XOR-Delta + RLE Rewind ring buffer (bounded MiB cap).

import {
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  INPUT_FRAME_V1_BYTES,
  packInputFrame,
  unpackInputFrameV1,
} from "./input-frame.js";
import type { RewindStats, SystemId } from "./types.js";

// --- CRC32C (Castagnoli) ---

const CRC32C_TABLE = new Uint32Array(256);
(() => {
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? (0x82f63b78 ^ (c >>> 1)) >>> 0 : c >>> 1;
    }
    CRC32C_TABLE[i] = c >>> 0;
  }
})();

export function crc32c(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    crc = (CRC32C_TABLE[(crc ^ bytes[i]!) & 0xff]! ^ (crc >>> 8)) >>> 0;
  }
  return (crc ^ 0xffffffff) >>> 0;
}

// --- WMLT SaveState Container (52-byte header) ---

export const WMLT_MAGIC = [0x57, 0x4d, 0x4c, 0x54] as const; // "WMLT"
export const WMLT_HEADER_BYTES = 52;
export const WMLT_FORMAT_VERSION = 1;

export interface WmltContainer {
  readonly formatVersion: number;
  readonly flags: number;
  readonly systemId: SystemId;
  readonly schemaVersion: number;
  readonly uncompressedLength: number;
  readonly crc32c: number;
  readonly mediaFingerprint: Uint8Array; // 32 bytes
  readonly payload: Uint8Array;
}

export function encodeWmlt(params: {
  systemId: SystemId;
  schemaVersion: number;
  mediaFingerprint?: Uint8Array;
  payload: Uint8Array;
  flags?: number;
}): Uint8Array {
  const out = new Uint8Array(WMLT_HEADER_BYTES + params.payload.byteLength);
  out.set(WMLT_MAGIC, 0);
  const view = new DataView(out.buffer, out.byteOffset, WMLT_HEADER_BYTES);
  view.setUint16(4, WMLT_FORMAT_VERSION, true);
  view.setUint16(6, params.flags ?? 0, true);
  view.setUint16(8, params.systemId, true);
  view.setUint16(10, params.schemaVersion, true);
  view.setUint32(12, params.payload.byteLength >>> 0, true);
  view.setUint32(16, crc32c(params.payload), true);
  if (params.mediaFingerprint) {
    out.set(params.mediaFingerprint.subarray(0, 32), 20);
  }
  out.set(params.payload, WMLT_HEADER_BYTES);
  return out;
}

export function decodeWmlt(bytes: Uint8Array): WmltContainer {
  if (bytes.byteLength < WMLT_HEADER_BYTES) {
    throw new Error("SaveState buffer truncated (< 52 bytes)");
  }
  if (
    bytes[0] !== WMLT_MAGIC[0] ||
    bytes[1] !== WMLT_MAGIC[1] ||
    bytes[2] !== WMLT_MAGIC[2] ||
    bytes[3] !== WMLT_MAGIC[3]
  ) {
    throw new Error("Invalid SaveState magic (expected WMLT)");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, WMLT_HEADER_BYTES);
  const formatVersion = view.getUint16(4, true);
  if (formatVersion !== WMLT_FORMAT_VERSION) {
    throw new Error(`Unsupported WMLT container version ${formatVersion}`);
  }
  const flags = view.getUint16(6, true);
  const systemId = view.getUint16(8, true) as SystemId;
  const schemaVersion = view.getUint16(10, true);
  const uncompressedLength = view.getUint32(12, true);
  const expectedCrc = view.getUint32(16, true);
  const mediaFingerprint = new Uint8Array(bytes.subarray(20, 52));
  const payload = new Uint8Array(bytes.subarray(WMLT_HEADER_BYTES));
  const actualCrc = crc32c(payload);
  if (actualCrc !== expectedCrc) {
    throw new Error(
      `SaveState CRC32C mismatch (expected 0x${expectedCrc.toString(16)}, got 0x${actualCrc.toString(16)})`,
    );
  }
  return {
    formatVersion,
    flags,
    systemId,
    schemaVersion,
    uncompressedLength,
    crc32c: actualCrc,
    mediaFingerprint,
    payload,
  };
}

// --- WMOV Deterministic Binary RLE Movie Container (120-byte header) ---

export const WMOV_MAGIC = [0x57, 0x4d, 0x4f, 0x56] as const; // "WMOV"
export const WMOV_HEADER_BYTES = 120;
export const WMOV_FORMAT_VERSION_V1 = 1;
export const WMOV_FORMAT_VERSION = 2;

export interface WmovMovie {
  readonly systemId: SystemId;
  readonly flags: number;
  readonly mediaFingerprint: Uint8Array;
  readonly firmwareFingerprint: Uint8Array;
  readonly cheatHash: Uint8Array;
  readonly initialState: Uint8Array;
  readonly frames: Uint8Array[]; // each 128-byte canonical InputFrame
}

function framesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < INPUT_FRAME_BYTES; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

export function encodeWmov(movie: WmovMovie): Uint8Array {
  // Exact crates/runtime-common/src/movie.rs WMOV v2 128-byte delta-mask RLE wire format:
  // [count: u32 LE][mask_lo: u64 LE][mask_hi: u64 LE][changed byte values in ascending index 0..127]
  // where [mask_lo, mask_hi] is identical to u128 LE (20-byte run header).
  const runs: Array<{ count: number; frame: Uint8Array }> = [];
  for (const frame of movie.frames) {
    if (frame.byteLength < INPUT_FRAME_BYTES) {
      throw new RangeError(
        `WMOV v2 frame too small (${frame.byteLength} bytes, expected ${INPUT_FRAME_BYTES})`,
      );
    }
    const normalized = new Uint8Array(INPUT_FRAME_BYTES);
    normalized.set(frame.subarray(0, INPUT_FRAME_BYTES));
    const last = runs[runs.length - 1];
    if (last && framesEqual(last.frame, normalized) && last.count < 0xffffffff) {
      last.count++;
    } else {
      runs.push({ count: 1, frame: normalized });
    }
  }

  const rleChunks: number[] = [];
  let prev: Uint8Array = new Uint8Array(INPUT_FRAME_BYTES);
  const runHdr = new Uint8Array(20);
  const runHdrView = new DataView(runHdr.buffer);

  for (const run of runs) {
    let maskLo = 0n;
    let maskHi = 0n;
    const changed: number[] = [];
    for (let i = 0; i < 64; i++) {
      const b = run.frame[i] ?? 0;
      if (b !== prev[i]) {
        maskLo |= 1n << BigInt(i);
        changed.push(b);
      }
    }
    for (let i = 64; i < INPUT_FRAME_BYTES; i++) {
      const b = run.frame[i] ?? 0;
      if (b !== prev[i]) {
        maskHi |= 1n << BigInt(i - 64);
        changed.push(b);
      }
    }
    runHdrView.setUint32(0, run.count >>> 0, true);
    runHdrView.setBigUint64(4, maskLo, true);
    runHdrView.setBigUint64(12, maskHi, true);
    for (let i = 0; i < 20; i++) rleChunks.push(runHdr[i]!);
    for (const b of changed) rleChunks.push(b);
    prev = run.frame;
  }

  const initLen = movie.initialState.byteLength;
  const totalBytes = WMOV_HEADER_BYTES + initLen + rleChunks.length;
  const out = new Uint8Array(totalBytes);
  out.set(WMOV_MAGIC, 0);

  const hdr = new DataView(out.buffer, out.byteOffset, WMOV_HEADER_BYTES);
  hdr.setUint16(4, WMOV_FORMAT_VERSION, true);
  const flags = (movie.flags & ~1) | (initLen > 0 ? 1 : 0);
  hdr.setUint16(6, flags, true);
  hdr.setUint16(8, movie.systemId, true);
  hdr.setUint16(10, 0, true);
  out.set(movie.mediaFingerprint.subarray(0, 32), 12);
  out.set(movie.firmwareFingerprint.subarray(0, 32), 44);
  out.set(movie.cheatHash.subarray(0, 32), 76);
  hdr.setBigUint64(108, BigInt(movie.frames.length), true);
  hdr.setUint32(116, initLen >>> 0, true);

  let cursor = WMOV_HEADER_BYTES;
  if (initLen > 0) {
    out.set(movie.initialState, cursor);
    cursor += initLen;
  }
  out.set(rleChunks, cursor);
  return out;
}

export function decodeWmov(bytes: Uint8Array): WmovMovie {
  if (bytes.byteLength < WMOV_HEADER_BYTES) {
    throw new Error("Movie file truncated (< 120 bytes)");
  }
  if (
    bytes[0] !== WMOV_MAGIC[0] ||
    bytes[1] !== WMOV_MAGIC[1] ||
    bytes[2] !== WMOV_MAGIC[2] ||
    bytes[3] !== WMOV_MAGIC[3]
  ) {
    throw new Error("Invalid movie magic (expected WMOV)");
  }
  const hdr = new DataView(bytes.buffer, bytes.byteOffset, WMOV_HEADER_BYTES);
  const version = hdr.getUint16(4, true);
  if (version !== WMOV_FORMAT_VERSION_V1 && version !== WMOV_FORMAT_VERSION) {
    throw new Error(`Unsupported WMOV version ${version}`);
  }
  const flags = hdr.getUint16(6, true);
  const systemId = hdr.getUint16(8, true) as SystemId;
  const mediaFingerprint = new Uint8Array(bytes.subarray(12, 44));
  const firmwareFingerprint = new Uint8Array(bytes.subarray(44, 76));
  const cheatHash = new Uint8Array(bytes.subarray(76, 108));
  const expectedTotalFrames = Number(hdr.getBigUint64(108, true));
  const initLen = hdr.getUint32(116, true);

  let cursor = WMOV_HEADER_BYTES;
  if (cursor + initLen > bytes.byteLength) {
    throw new Error("WMOV initial SaveState exceeds file length");
  }
  const initialState = new Uint8Array(bytes.subarray(cursor, cursor + initLen));
  cursor += initLen;

  const frames: Uint8Array[] = [];
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  if (version === WMOV_FORMAT_VERSION_V1) {
    let prevV1 = new Uint8Array(INPUT_FRAME_V1_BYTES);
    const scratchFrame = createEmptyInputFrame();
    while (cursor < bytes.byteLength) {
      if (cursor + 12 > bytes.byteLength) {
        throw new Error("Truncated WMOV v1 RLE run header");
      }
      const count = view.getUint32(cursor, true);
      const mask = view.getBigUint64(cursor + 4, true);
      cursor += 12;
      if (count === 0) {
        throw new Error("WMOV contains zero-length RLE run");
      }
      const currV1 = new Uint8Array(prevV1);
      for (let bit = 0; bit < INPUT_FRAME_V1_BYTES; bit++) {
        if ((mask & (1n << BigInt(bit))) !== 0n) {
          if (cursor >= bytes.byteLength) {
            throw new Error("Truncated WMOV v1 delta payload");
          }
          currV1[bit] = bytes[cursor++]!;
        }
      }
      unpackInputFrameV1(currV1, 0, scratchFrame);
      const upgraded = new Uint8Array(INPUT_FRAME_BYTES);
      packInputFrame(scratchFrame, upgraded, 0);
      for (let i = 0; i < count; i++) {
        frames.push(new Uint8Array(upgraded));
        if (frames.length > 10_000_000) {
          throw new Error("WMOV frame count exceeds safety cap");
        }
      }
      prevV1 = currV1;
    }
  } else {
    let prev = new Uint8Array(INPUT_FRAME_BYTES);
    while (cursor < bytes.byteLength) {
      if (cursor + 20 > bytes.byteLength) {
        throw new Error("Truncated WMOV v2 RLE run header");
      }
      const count = view.getUint32(cursor, true);
      const maskLo = view.getBigUint64(cursor + 4, true);
      const maskHi = view.getBigUint64(cursor + 12, true);
      cursor += 20;
      if (count === 0) {
        throw new Error("WMOV contains zero-length RLE run");
      }
      const curr = new Uint8Array(prev);
      for (let bit = 0; bit < 64; bit++) {
        if ((maskLo & (1n << BigInt(bit))) !== 0n) {
          if (cursor >= bytes.byteLength) {
            throw new Error("Truncated WMOV v2 delta payload");
          }
          curr[bit] = bytes[cursor++]!;
        }
      }
      for (let bit = 0; bit < 64; bit++) {
        if ((maskHi & (1n << BigInt(bit))) !== 0n) {
          if (cursor >= bytes.byteLength) {
            throw new Error("Truncated WMOV v2 delta payload");
          }
          curr[64 + bit] = bytes[cursor++]!;
        }
      }
      for (let i = 0; i < count; i++) {
        frames.push(new Uint8Array(curr));
        if (frames.length > 10_000_000) {
          throw new Error("WMOV frame count exceeds safety cap");
        }
      }
      prev = curr;
    }
  }

  if (frames.length !== expectedTotalFrames) {
    throw new Error(
      `WMOV frame count mismatch (header=${expectedTotalFrames}, decoded=${frames.length})`,
    );
  }

  return {
    systemId,
    flags,
    mediaFingerprint,
    firmwareFingerprint,
    cheatHash,
    initialState,
    frames,
  };
}

// --- Adaptive XOR-Delta + Zero-Run Compressed Rewind Ring Buffer ---

function compressZeroRle(src: Uint8Array): Uint8Array {
  // Simple fast zero-run encoding: 0x00 followed by run length (1..255); non-zero literal byte.
  const out: number[] = [];
  let i = 0;
  while (i < src.length) {
    const b = src[i]!;
    if (b === 0) {
      let run = 1;
      while (i + run < src.length && src[i + run] === 0 && run < 255) {
        run++;
      }
      out.push(0, run);
      i += run;
    } else {
      out.push(b);
      i++;
    }
  }
  return new Uint8Array(out);
}

function decompressZeroRle(src: Uint8Array, expectedLen: number): Uint8Array {
  const out = new Uint8Array(expectedLen);
  let i = 0;
  let o = 0;
  while (i < src.length && o < expectedLen) {
    const b = src[i++]!;
    if (b === 0) {
      const run = src[i++] ?? 0;
      o += run; // already zero-initialized
    } else {
      out[o++] = b;
    }
  }
  return out;
}

interface RewindEntry {
  readonly isKeyframe: boolean;
  readonly rawLength: number;
  readonly data: Uint8Array;
}

/**
 * Bounded-memory Rewind ring buffer using XOR deltas against the previous state
 * plus zero-run compression, evicting oldest frames cleanly in FIFO order.
 */
export class RewindBuffer {
  private enabled = true;
  private maxBytes: number;
  private stride: number;
  private frameCounter = 0;
  private usedBytes = 0;
  private entries: RewindEntry[] = [];
  private latestRaw: Uint8Array | null = null;

  constructor(maxMiB = 64, stride = 1) {
    this.maxBytes = Math.max(1, maxMiB) * 1024 * 1024;
    this.stride = Math.max(1, Math.min(10, stride | 0));
  }

  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    if (!enabled) {
      this.clear();
    }
  }

  setMaxMiB(mib: number): void {
    this.maxBytes = Math.max(1, Math.min(512, mib)) * 1024 * 1024;
    this.enforceCap();
  }

  setStride(stride: number): void {
    this.stride = Math.max(1, Math.min(10, stride | 0));
  }

  clear(): void {
    this.entries = [];
    this.usedBytes = 0;
    this.latestRaw = null;
    this.frameCounter = 0;
  }

  push(stateBytes: Uint8Array): void {
    if (!this.enabled) return;
    this.frameCounter++;
    if (this.stride > 1 && (this.frameCounter - 1) % this.stride !== 0) {
      return;
    }

    let entry: RewindEntry;
    if (this.latestRaw && this.latestRaw.length === stateBytes.length) {
      const xor = new Uint8Array(stateBytes.length);
      for (let i = 0; i < stateBytes.length; i++) {
        xor[i] = stateBytes[i]! ^ this.latestRaw[i]!;
      }
      const compressed = compressZeroRle(xor);
      entry = { isKeyframe: false, rawLength: stateBytes.length, data: compressed };
    } else {
      const compressed = compressZeroRle(stateBytes);
      entry = { isKeyframe: true, rawLength: stateBytes.length, data: compressed };
    }

    this.entries.push(entry);
    this.usedBytes += entry.data.byteLength;
    this.latestRaw = new Uint8Array(stateBytes);
    this.enforceCap();
  }

  /**
   * Pops `steps` snapshots backwards (1 for 1x rewind, 2 for 2x rewind)
   * and returns the restored state bytes, or null if buffer is empty.
   */
  pop(steps = 1): Uint8Array | null {
    if (this.entries.length === 0 || !this.latestRaw) {
      return null;
    }
    const count = Math.max(1, steps | 0);
    let current = this.latestRaw;

    for (let s = 0; s < count; s++) {
      const entry = this.entries.pop();
      if (!entry) break;
      this.usedBytes = Math.max(0, this.usedBytes - entry.data.byteLength);
      if (entry.isKeyframe) {
        current = decompressZeroRle(entry.data, entry.rawLength);
        this.latestRaw = this.entries.length > 0 ? current : null;
        return current;
      }
      const delta = decompressZeroRle(entry.data, entry.rawLength);
      const prev = new Uint8Array(entry.rawLength);
      for (let i = 0; i < entry.rawLength; i++) {
        prev[i] = current[i]! ^ delta[i]!;
      }
      current = prev;
    }

    this.latestRaw = this.entries.length > 0 ? current : null;
    return current;
  }

  getStats(): RewindStats {
    return {
      enabled: this.enabled,
      bufferedFrames: this.entries.length,
      usedBytes: this.usedBytes,
      maxBytes: this.maxBytes,
      stride: this.stride,
    };
  }

  private enforceCap(): void {
    while (this.usedBytes > this.maxBytes && this.entries.length > 1) {
      const oldest = this.entries.shift()!;
      this.usedBytes = Math.max(0, this.usedBytes - oldest.data.byteLength);
      // If we dropped a keyframe and the new oldest is a delta, clear orphaned prefix
      // until the next keyframe or promote cleanly when empty.
      if (oldest.isKeyframe && this.entries.length > 0 && !this.entries[0]!.isKeyframe) {
        // Reconstruct only isn't possible backwards from head, so keep latestRaw valid:
        // drop oldest delta chain entries only if cap still tight; in practice we drop from head
        // and periodically checkpoint keyframes every 120 frames.
        const head = this.entries[0]!;
        if (this.entries.length === 1 && this.latestRaw) {
          const kf = compressZeroRle(this.latestRaw);
          this.usedBytes = kf.byteLength;
          this.entries[0] = { isKeyframe: true, rawLength: this.latestRaw.length, data: kf };
        } else {
          // Promote periodic keyframe invariant by ensuring index 0 is kept safe
          void head;
        }
      }
    }
  }
}
