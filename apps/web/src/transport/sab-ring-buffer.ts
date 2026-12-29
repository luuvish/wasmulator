// SPDX-License-Identifier: MIT
// Lock-free SPSC Float32Array audio ring buffer & atomic InputFrame slot over SharedArrayBuffer.

import { INPUT_FRAME_BYTES } from "../abi/input-frame.js";

export const AUDIO_RING_CAPACITY_FRAMES = 8192;
export const AUDIO_TARGET_WATERMARK_FRAMES = 2048;
export const AUDIO_CHANNELS = 2;

// Int32 header indices inside the audio SAB
export const AUDIO_HDR_WRITE_FRAME = 0;
export const AUDIO_HDR_READ_FRAME = 1;
export const AUDIO_HDR_CAPACITY = 2;
export const AUDIO_HDR_WATERMARK = 3;
export const AUDIO_HDR_UNDERRUNS = 4;
export const AUDIO_HDR_OVERRUNS = 5;
export const AUDIO_HDR_MUTED = 6;
export const AUDIO_HDR_SAMPLE_RATE = 7;
export const AUDIO_HEADER_BYTES = 8 * Int32Array.BYTES_PER_ELEMENT; // 32 bytes

export function createAudioRingSab(
  capacityFrames = AUDIO_RING_CAPACITY_FRAMES,
  watermarkFrames = AUDIO_TARGET_WATERMARK_FRAMES,
  sampleRate = 48000,
): SharedArrayBuffer {
  const sampleBytes = capacityFrames * AUDIO_CHANNELS * Float32Array.BYTES_PER_ELEMENT;
  const sab = new SharedArrayBuffer(AUDIO_HEADER_BYTES + sampleBytes);
  const hdr = new Int32Array(sab, 0, 8);
  Atomics.store(hdr, AUDIO_HDR_WRITE_FRAME, 0);
  Atomics.store(hdr, AUDIO_HDR_READ_FRAME, 0);
  Atomics.store(hdr, AUDIO_HDR_CAPACITY, capacityFrames);
  Atomics.store(hdr, AUDIO_HDR_WATERMARK, watermarkFrames);
  Atomics.store(hdr, AUDIO_HDR_UNDERRUNS, 0);
  Atomics.store(hdr, AUDIO_HDR_OVERRUNS, 0);
  Atomics.store(hdr, AUDIO_HDR_MUTED, 0);
  Atomics.store(hdr, AUDIO_HDR_SAMPLE_RATE, sampleRate | 0);
  return sab;
}

/**
 * Lock-free Single-Producer Single-Consumer stereo f32 audio ring buffer.
 * Safe for Worker (producer) -> AudioWorklet (consumer) over SharedArrayBuffer.
 */
export class SabAudioRingBuffer {
  readonly buffer: SharedArrayBuffer;
  private readonly hdr: Int32Array;
  private readonly samples: Float32Array;
  readonly capacityFrames: number;

  constructor(buffer: SharedArrayBuffer) {
    this.buffer = buffer;
    this.hdr = new Int32Array(buffer, 0, 8);
    this.capacityFrames = Atomics.load(this.hdr, AUDIO_HDR_CAPACITY);
    if (this.capacityFrames <= 0) {
      throw new RangeError("Invalid SAB audio ring buffer capacity");
    }
    this.samples = new Float32Array(
      buffer,
      AUDIO_HEADER_BYTES,
      this.capacityFrames * AUDIO_CHANNELS,
    );
  }

  get targetWatermarkFrames(): number {
    return Atomics.load(this.hdr, AUDIO_HDR_WATERMARK);
  }

  get sampleRate(): number {
    return Atomics.load(this.hdr, AUDIO_HDR_SAMPLE_RATE);
  }

  setSampleRate(sampleRate: number): void {
    Atomics.store(this.hdr, AUDIO_HDR_SAMPLE_RATE, sampleRate | 0);
  }

  setMuted(muted: boolean): void {
    Atomics.store(this.hdr, AUDIO_HDR_MUTED, muted ? 1 : 0);
  }

  isMuted(): boolean {
    return Atomics.load(this.hdr, AUDIO_HDR_MUTED) !== 0;
  }

  get underruns(): number {
    return Atomics.load(this.hdr, AUDIO_HDR_UNDERRUNS);
  }

  get overruns(): number {
    return Atomics.load(this.hdr, AUDIO_HDR_OVERRUNS);
  }

  availableReadFrames(): number {
    const w = Atomics.load(this.hdr, AUDIO_HDR_WRITE_FRAME);
    const r = Atomics.load(this.hdr, AUDIO_HDR_READ_FRAME);
    return Math.max(0, Math.min(this.capacityFrames, (w - r) | 0));
  }

  availableWriteFrames(): number {
    return Math.max(0, this.capacityFrames - this.availableReadFrames());
  }

  fillPercent(): number {
    return (this.availableReadFrames() / this.capacityFrames) * 100;
  }

  /**
   * Computes smooth DRC resampling skew within +/- maxSkew (default +/- 0.5%)
   * relative to the target watermark (default 2048 frames, ~42.7 ms at 48 kHz,
   * within an 8192-frame / ~170.7 ms ring capacity).
   */
  computeDrcRatio(maxSkew = 0.005): number {
    const fill = this.availableReadFrames();
    const target = this.targetWatermarkFrames;
    const error = (target - fill) / Math.max(1, target);
    const clamped = Math.max(-1, Math.min(1, error));
    return 1 + clamped * maxSkew;
  }

  /**
   * Producer side (Emulator Worker): writes interleaved stereo float32 frames.
   * Returns number of frames actually written.
   */
  writeStereoInterleaved(interleaved: Float32Array, frameCount: number): number {
    const cap = this.capacityFrames;
    const writeIdx = Atomics.load(this.hdr, AUDIO_HDR_WRITE_FRAME);
    const readIdx = Atomics.load(this.hdr, AUDIO_HDR_READ_FRAME);
    const used = (writeIdx - readIdx) | 0;
    const free = Math.max(0, cap - used);
    const toWrite = Math.min(frameCount, free);

    if (toWrite < frameCount) {
      Atomics.add(this.hdr, AUDIO_HDR_OVERRUNS, 1);
    }
    if (toWrite <= 0) {
      return 0;
    }

    const startFrame = ((writeIdx % cap) + cap) % cap;
    const firstChunk = Math.min(toWrite, cap - startFrame);
    const secondChunk = toWrite - firstChunk;

    this.samples.set(
      interleaved.subarray(0, firstChunk * AUDIO_CHANNELS),
      startFrame * AUDIO_CHANNELS,
    );
    if (secondChunk > 0) {
      this.samples.set(
        interleaved.subarray(
          firstChunk * AUDIO_CHANNELS,
          (firstChunk + secondChunk) * AUDIO_CHANNELS,
        ),
        0,
      );
    }

    Atomics.store(this.hdr, AUDIO_HDR_WRITE_FRAME, (writeIdx + toWrite) | 0);
    return toWrite;
  }

  /**
   * Consumer side (AudioWorklet): reads deinterleaved left/right channels.
   * Zero-fills any shortfall on underrun.
   */
  readDeinterleaved(outLeft: Float32Array, outRight: Float32Array): number {
    const wanted = Math.min(outLeft.length, outRight.length);
    const cap = this.capacityFrames;
    const writeIdx = Atomics.load(this.hdr, AUDIO_HDR_WRITE_FRAME);
    const readIdx = Atomics.load(this.hdr, AUDIO_HDR_READ_FRAME);
    const avail = Math.max(0, (writeIdx - readIdx) | 0);
    const toRead = Math.min(wanted, avail);
    const muted = this.isMuted();

    for (let i = 0; i < toRead; i++) {
      const slot = (((readIdx + i) % cap) + cap) % cap;
      const base = slot * AUDIO_CHANNELS;
      outLeft[i] = muted ? 0 : (this.samples[base] ?? 0);
      outRight[i] = muted ? 0 : (this.samples[base + 1] ?? 0);
    }

    if (toRead < wanted) {
      outLeft.fill(0, toRead, wanted);
      outRight.fill(0, toRead, wanted);
      if (!muted) {
        Atomics.add(this.hdr, AUDIO_HDR_UNDERRUNS, 1);
      }
    }

    if (toRead > 0) {
      Atomics.store(this.hdr, AUDIO_HDR_READ_FRAME, (readIdx + toRead) | 0);
    }
    return toRead;
  }

  clear(): void {
    const w = Atomics.load(this.hdr, AUDIO_HDR_WRITE_FRAME);
    Atomics.store(this.hdr, AUDIO_HDR_READ_FRAME, w);
  }
}

// Lock-free seqlock InputFrame slot over SharedArrayBuffer:
// [0..4): Int32 sequence counter (odd = writer active, even = stable)
// [4..132): 128-byte binary InputFrame (Phase 4.5+ canonical layout)
export const INPUT_SLOT_HEADER_BYTES = Int32Array.BYTES_PER_ELEMENT; // 4 bytes
export const INPUT_SLOT_SAB_BYTES = INPUT_SLOT_HEADER_BYTES + INPUT_FRAME_BYTES; // 132 bytes

export function createInputSlotSab(): SharedArrayBuffer {
  return new SharedArrayBuffer(INPUT_SLOT_SAB_BYTES);
}

export class SabInputSlot {
  readonly buffer: SharedArrayBuffer;
  private readonly seq: Int32Array;
  private readonly payload: Uint8Array;

  constructor(buffer: SharedArrayBuffer) {
    if (buffer.byteLength < INPUT_SLOT_SAB_BYTES) {
      throw new RangeError(
        `Input slot SharedArrayBuffer too small (need ${INPUT_SLOT_SAB_BYTES} bytes)`,
      );
    }
    this.buffer = buffer;
    this.seq = new Int32Array(buffer, 0, 1);
    this.payload = new Uint8Array(buffer, INPUT_SLOT_HEADER_BYTES, INPUT_FRAME_BYTES);
  }

  /** Main thread writes latest 128-byte InputFrame without locking. */
  write(frameBytes: Uint8Array): void {
    if (frameBytes.byteLength < INPUT_FRAME_BYTES) {
      throw new RangeError(
        `InputFrame write buffer too small (need ${INPUT_FRAME_BYTES} bytes)`,
      );
    }
    Atomics.add(this.seq, 0, 1); // becomes odd (write in progress)
    this.payload.set(frameBytes.subarray(0, INPUT_FRAME_BYTES));
    Atomics.add(this.seq, 0, 1); // becomes even (commit)
  }

  /** Worker reads tear-free snapshot into `out` (128 bytes). */
  read(out: Uint8Array): void {
    if (out.byteLength < INPUT_FRAME_BYTES) {
      throw new RangeError(
        `InputFrame read target too small (need ${INPUT_FRAME_BYTES} bytes)`,
      );
    }
    const dst = out.byteLength === INPUT_FRAME_BYTES ? out : out.subarray(0, INPUT_FRAME_BYTES);
    for (let attempt = 0; attempt < 16; attempt++) {
      const s1 = Atomics.load(this.seq, 0);
      if ((s1 & 1) !== 0) {
        continue;
      }
      dst.set(this.payload);
      const s2 = Atomics.load(this.seq, 0);
      if (s1 === s2) {
        return;
      }
    }
    // Fallback copy if writer was continuously saturating
    dst.set(this.payload);
  }
}
