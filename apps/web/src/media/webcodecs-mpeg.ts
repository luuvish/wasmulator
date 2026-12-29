// SPDX-License-Identifier: MIT
// Non-blocking Worker WebCodecs H.264 prefetch ring buffer for PSP `sceMpeg`:
// - Feeds compressed H.264 access units asynchronously into `VideoDecoder` (1-2 frame lead time)
// - Synchronous `pullDecodedFrame()` for `Machine::run_frame()` with last-frame hold on initial latency
// - Automatic graceful silent fallback when H.264 WebCodecs is unsupported or in headless Node tests.

import type { PspMpegPrefetchStats } from "../abi/types.js";

export const PSP_MPEG_DEFAULT_WIDTH = 480;
export const PSP_MPEG_DEFAULT_HEIGHT = 272;
export const PSP_MPEG_DEFAULT_CODEC = "avc1.42E01E"; // H.264 Baseline Profile Level 3.0

export interface DecodedMpegFrame {
  readonly width: number;
  readonly height: number;
  readonly timestampUs: number;
  readonly rgba: Uint8Array;
}

export interface WebCodecsEnvOverride {
  readonly VideoDecoder?: WebCodecsVideoDecoderCtor;
  readonly EncodedVideoChunk?: WebCodecsEncodedVideoChunkCtor;
}

export interface WebCodecsMpegOptions {
  readonly codec?: string;
  readonly codedWidth?: number;
  readonly codedHeight?: number;
  readonly ringCapacity?: number; // default 4 frames
  readonly targetLeadFrames?: number; // default 2 frames (1-2 frame prefetch lead time)
  readonly env?: WebCodecsEnvOverride;
}

function resolveWebCodecsEnv(override?: WebCodecsEnvOverride): WebCodecsEnvOverride {
  if (override) return override;
  const g = globalThis as unknown as {
    VideoDecoder?: WebCodecsVideoDecoderCtor;
    EncodedVideoChunk?: WebCodecsEncodedVideoChunkCtor;
  };
  return {
    VideoDecoder: g.VideoDecoder,
    EncodedVideoChunk: g.EncodedVideoChunk,
  };
}

/**
 * Probes whether WebCodecs H.264 (`VideoDecoder` + `EncodedVideoChunk`) is supported
 * in the current browser/Worker context. Never throws in headless Node or unsupported browsers.
 */
export async function isWebCodecsH264Supported(
  codec = PSP_MPEG_DEFAULT_CODEC,
  envOverride?: WebCodecsEnvOverride,
): Promise<boolean> {
  const env = resolveWebCodecsEnv(envOverride);
  if (typeof env.VideoDecoder !== "function" || typeof env.EncodedVideoChunk !== "function") {
    return false;
  }
  if (typeof env.VideoDecoder.isConfigSupported !== "function") {
    return true;
  }
  try {
    const res = await env.VideoDecoder.isConfigSupported({
      codec,
      codedWidth: PSP_MPEG_DEFAULT_WIDTH,
      codedHeight: PSP_MPEG_DEFAULT_HEIGHT,
      optimizeForLatency: true,
    });
    return Boolean(res?.supported);
  } catch {
    return false;
  }
}

/**
 * Non-blocking Worker H.264 `VideoDecoder` prefetch ring buffer (`sceMpeg`).
 *
 * Contract:
 * 1. `submitAccessUnit(...)` pushes H.264 NAL units asynchronously without blocking `run_frame()`.
 * 2. Decoded frames land in a bounded FIFO ring buffer (`ringCapacity`, default 4) with
 *    `targetLeadFrames` (1-2 frames) lead time so steady-state consumption never stalls.
 * 3. `pullDecodedFrame()` is 100% synchronous: pops the oldest ready frame, holds the last
 *    good frame during initial decode latency / momentary underrun, or returns `null` cleanly
 *    in silent fallback mode when H.264 WebCodecs is unavailable.
 */
export class WebCodecsMpegPrefetcher {
  private readonly codec: string;
  private readonly codedWidth: number;
  private readonly codedHeight: number;
  private readonly ringCapacity: number;
  private readonly targetLeadFrames: number;
  private readonly env: WebCodecsEnvOverride;

  private decoder: WebCodecsVideoDecoderLike | null = null;
  private supported = false;
  private configured = false;
  private primed = false;
  private fallbackSilent = true;

  private readonly ring: Array<DecodedMpegFrame | null>;
  private head = 0;
  private tail = 0;
  private queuedCount = 0;
  private lastHeldFrame: DecodedMpegFrame | null = null;

  private submittedUnits = 0;
  private decodedFrames = 0;
  private heldFrames = 0;
  private droppedFrames = 0;
  private disposed = false;

  constructor(options: WebCodecsMpegOptions = {}) {
    this.codec = options.codec ?? PSP_MPEG_DEFAULT_CODEC;
    this.codedWidth = Math.max(16, options.codedWidth ?? PSP_MPEG_DEFAULT_WIDTH);
    this.codedHeight = Math.max(16, options.codedHeight ?? PSP_MPEG_DEFAULT_HEIGHT);
    this.ringCapacity = Math.max(2, Math.min(16, options.ringCapacity ?? 4));
    this.targetLeadFrames = Math.max(1, Math.min(this.ringCapacity - 1, options.targetLeadFrames ?? 2));
    this.env = resolveWebCodecsEnv(options.env);
    this.ring = new Array<DecodedMpegFrame | null>(this.ringCapacity).fill(null);

    if (
      typeof this.env.VideoDecoder === "function" &&
      typeof this.env.EncodedVideoChunk === "function"
    ) {
      this.supported = true;
      this.fallbackSilent = false;
    }
  }

  /**
   * Probes codec support asynchronously and lazily configures the WebCodecs `VideoDecoder`.
   * Safe to skip (submitAccessUnit also configures lazily) and safe to call in Node tests.
   */
  async init(): Promise<boolean> {
    if (this.disposed) return false;
    const ok = await isWebCodecsH264Supported(this.codec, this.env);
    if (!ok) {
      this.enterSilentFallback();
      return false;
    }
    this.supported = true;
    this.fallbackSilent = false;
    return this.ensureDecoderConfigured();
  }

  /**
   * Non-blocking submission of a compressed H.264 access unit.
   * Returns `true` if queued to WebCodecs `VideoDecoder`, or `false` if running in silent fallback.
   */
  submitAccessUnit(
    nalBytes: Uint8Array,
    timestampUs: number,
    isKeyFrame: boolean,
  ): boolean {
    if (this.disposed || nalBytes.byteLength === 0) return false;
    this.submittedUnits++;

    if (this.fallbackSilent || !this.ensureDecoderConfigured()) {
      this.droppedFrames++;
      return false;
    }

    try {
      const ChunkCtor = this.env.EncodedVideoChunk!;
      const chunk = new ChunkCtor({
        type: isKeyFrame ? "key" : "delta",
        timestamp: Math.max(0, Math.round(timestampUs)),
        data: nalBytes,
      });
      this.decoder!.decode(chunk);
      return true;
    } catch {
      this.enterSilentFallback();
      this.droppedFrames++;
      return false;
    }
  }

  /**
   * 100% synchronous frame pull for `Machine::run_frame()`.
   * - Waits until `targetLeadFrames` are queued before first release (initial prefetch lead time),
   *   returning `lastHeldFrame` (or `null` before first frame) without blocking.
   * - Pops the oldest ready frame when available and updates `lastHeldFrame`.
   * - Holds `lastHeldFrame` seamlessly on momentary decoder underrun.
   */
  pullDecodedFrame(): DecodedMpegFrame | null {
    if (this.disposed || this.fallbackSilent) {
      return null;
    }

    if (!this.primed) {
      if (this.queuedCount < this.targetLeadFrames) {
        if (this.lastHeldFrame) {
          this.heldFrames++;
        }
        return this.lastHeldFrame;
      }
      this.primed = true;
    }

    if (this.queuedCount > 0) {
      const frame = this.ring[this.head]!;
      this.ring[this.head] = null;
      this.head = (this.head + 1) % this.ringCapacity;
      this.queuedCount--;
      this.lastHeldFrame = frame;
      return frame;
    }

    if (this.lastHeldFrame) {
      this.heldFrames++;
    }
    return this.lastHeldFrame;
  }

  /** Resets stream state (e.g. on new movie / seek / console reset) without tearing down support flags. */
  reset(): void {
    this.clearRing();
    this.primed = false;
    this.lastHeldFrame = null;
    if (this.decoder && this.decoder.state !== "closed") {
      try {
        this.decoder.reset();
        this.configured = false;
      } catch {
        this.enterSilentFallback();
      }
    }
  }

  /** Permanently closes the `VideoDecoder` and releases ring buffer frames. */
  dispose(): void {
    this.disposed = true;
    this.clearRing();
    this.lastHeldFrame = null;
    if (this.decoder) {
      try {
        if (this.decoder.state !== "closed") {
          this.decoder.close();
        }
      } catch {
        // Ignore close error
      }
      this.decoder = null;
    }
    this.configured = false;
  }

  getStats(): PspMpegPrefetchStats {
    return {
      mode: this.fallbackSilent ? "fallback-silent" : "webcodecs",
      supported: this.supported && !this.fallbackSilent,
      configured: this.configured,
      queuedFrames: this.queuedCount,
      submittedUnits: this.submittedUnits,
      decodedFrames: this.decodedFrames,
      heldFrames: this.heldFrames,
      droppedFrames: this.droppedFrames,
      targetLeadFrames: this.targetLeadFrames,
    };
  }

  private ensureDecoderConfigured(): boolean {
    if (this.configured && this.decoder && this.decoder.state === "configured") {
      return true;
    }
    const DecoderCtor = this.env.VideoDecoder;
    if (typeof DecoderCtor !== "function") {
      this.enterSilentFallback();
      return false;
    }

    try {
      if (!this.decoder || this.decoder.state === "closed") {
        this.decoder = new DecoderCtor({
          output: (vf) => this.handleDecodedVideoFrame(vf),
          error: () => this.enterSilentFallback(),
        });
      }
      this.decoder.configure({
        codec: this.codec,
        codedWidth: this.codedWidth,
        codedHeight: this.codedHeight,
        optimizeForLatency: true,
        hardwareAcceleration: "no-preference",
      });
      this.configured = true;
      this.fallbackSilent = false;
      return true;
    } catch {
      this.enterSilentFallback();
      return false;
    }
  }

  private handleDecodedVideoFrame(vf: WebCodecsVideoFrameLike): void {
    const width = Math.max(1, vf.displayWidth ?? vf.codedWidth ?? this.codedWidth);
    const height = Math.max(1, vf.displayHeight ?? vf.codedHeight ?? this.codedHeight);
    const timestampUs = vf.timestamp ?? 0;

    if (this.disposed || this.fallbackSilent) {
      try {
        vf.close();
      } catch {
        // Ignore
      }
      return;
    }

    const expectedRgbaBytes = width * height * 4;
    const rgba = new Uint8Array(expectedRgbaBytes);

    const enqueue = (): void => {
      try {
        vf.close();
      } catch {
        // Ignore
      }
      if (this.disposed || this.fallbackSilent) return;
      this.decodedFrames++;
      this.pushFrame({ width, height, timestampUs, rgba });
    };

    if (typeof vf.copyTo === "function") {
      void vf
        .copyTo(rgba, { format: "RGBA" })
        .then(enqueue)
        .catch(() => {
          // Fallback if browser copyTo doesn't accept RGBA conversion directly: close cleanly
          try {
            vf.close();
          } catch {
            // Ignore
          }
          this.droppedFrames++;
        });
    } else {
      enqueue();
    }
  }

  private pushFrame(frame: DecodedMpegFrame): void {
    if (this.queuedCount >= this.ringCapacity) {
      // Evict oldest frame to keep latency strictly bounded
      this.head = (this.head + 1) % this.ringCapacity;
      this.queuedCount--;
      this.droppedFrames++;
    }
    this.ring[this.tail] = frame;
    this.tail = (this.tail + 1) % this.ringCapacity;
    this.queuedCount++;
  }

  private clearRing(): void {
    this.ring.fill(null);
    this.head = 0;
    this.tail = 0;
    this.queuedCount = 0;
  }

  private enterSilentFallback(): void {
    this.fallbackSilent = true;
    this.configured = false;
    this.clearRing();
    if (this.decoder) {
      try {
        if (this.decoder.state !== "closed") {
          this.decoder.close();
        }
      } catch {
        // Ignore
      }
      this.decoder = null;
    }
  }
}
