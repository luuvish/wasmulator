// SPDX-License-Identifier: MIT
// NDS Microphone Capture Controller:
// - Live Web Audio microphone amplitude capture (`MIC_FLAG.LIVE_MIC`) via AnalyserNode
// - Push-to-talk Synthetic Blow noise generator (`MIC_FLAG.SYNTHETIC_BLOW`) when no mic
//   permission is granted or unavailable.

import { MIC_FLAG } from "../abi/input-frame.js";

export interface MicSampleState {
  readonly level: number; // 0..255
  readonly flags: number; // MIC_FLAG bitmask
  readonly mode: "off" | "synthetic" | "live";
}

export interface MicAnalyserLike {
  readonly fftSize: number;
  getByteTimeDomainData(array: Uint8Array): void;
}

export interface MicStreamLike {
  getTracks(): Array<{ stop(): void }>;
}

/**
 * Computes normalized 0..255 RMS amplitude from 8-bit unsigned time-domain PCM (`128 = silence`).
 */
export function computeMicAmplitudeFromTimeDomain(samples: Uint8Array, gain = 2.6): number {
  if (samples.byteLength === 0) return 0;
  let sumSq = 0;
  for (let i = 0; i < samples.byteLength; i++) {
    const centered = ((samples[i] ?? 128) - 128) / 128;
    sumSq += centered * centered;
  }
  const rms = Math.sqrt(sumSq / samples.byteLength);
  return Math.max(0, Math.min(255, Math.round(rms * gain * 255)));
}

/**
 * Deterministic xorshift synthetic blow-noise amplitude envelope (168..248) so push-to-talk
 * NDS microphone puzzles work reliably without microphone permissions.
 */
export function nextSyntheticBlowLevel(seed: number): { readonly level: number; readonly nextSeed: number } {
  let x = (seed | 0) || 0x13579bdf;
  x ^= x << 13;
  x ^= x >>> 17;
  x ^= x << 5;
  const u = (x >>> 0) & 0x3f; // 0..63
  return {
    level: 176 + u + ((u & 1) !== 0 ? 16 : 0),
    nextSeed: x >>> 0,
  };
}

export class MicCaptureController {
  private liveEnabled = false;
  private syntheticBlowActive = false;
  private blowSeed = 0x2468ace1;
  private audioCtx: AudioContext | null = null;
  private stream: MicStreamLike | null = null;
  private analyser: MicAnalyserLike | null = null;
  private timeDomainBuf = new Uint8Array(256);

  get isLiveMicEnabled(): boolean {
    return this.liveEnabled;
  }

  get isSyntheticBlowActive(): boolean {
    return this.syntheticBlowActive;
  }

  setSyntheticBlow(active: boolean): void {
    this.syntheticBlowActive = Boolean(active);
  }

  /**
   * Injects a custom analyser/stream for headless unit tests or custom Web Audio pipelines.
   */
  attachLiveAnalyser(analyser: MicAnalyserLike, stream?: MicStreamLike | null): void {
    this.analyser = analyser;
    this.stream = stream ?? null;
    this.timeDomainBuf = new Uint8Array(Math.max(32, analyser.fftSize | 0));
    this.liveEnabled = true;
  }

  async enableLiveMic(): Promise<{ ok: boolean; error?: string }> {
    if (this.liveEnabled && this.analyser) {
      return { ok: true };
    }
    const nav = globalThis.navigator as
      | { mediaDevices?: { getUserMedia?: (constraints: MediaStreamConstraints) => Promise<MediaStream> } }
      | undefined;
    if (!nav?.mediaDevices?.getUserMedia) {
      return {
        ok: false,
        error: "Browser MediaDevices/getUserMedia unavailable; use Synthetic Blow instead.",
      };
    }
    const AudioCtxCtor =
      globalThis.AudioContext ??
      (globalThis as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtxCtor) {
      return {
        ok: false,
        error: "Web Audio API unavailable; use Synthetic Blow instead.",
      };
    }

    try {
      const stream = await nav.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
        video: false,
      });
      const ctx = new AudioCtxCtor();
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);

      this.audioCtx = ctx;
      this.stream = stream;
      this.analyser = analyser;
      this.timeDomainBuf = new Uint8Array(analyser.fftSize);
      this.liveEnabled = true;
      return { ok: true };
    } catch (err) {
      this.disableLiveMic();
      return {
        ok: false,
        error: `Microphone permission denied or unavailable (${err instanceof Error ? err.message : String(err)}). Use Synthetic Blow button instead.`,
      };
    }
  }

  disableLiveMic(): void {
    this.liveEnabled = false;
    this.analyser = null;
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }
    if (this.audioCtx) {
      void this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
  }

  /**
   * Samples current microphone level & `MIC_FLAG` bitmask with zero heap allocations.
   */
  sample(): MicSampleState {
    let liveLevel = 0;
    let flags = 0;

    if (this.liveEnabled && this.analyser) {
      this.analyser.getByteTimeDomainData(this.timeDomainBuf);
      liveLevel = computeMicAmplitudeFromTimeDomain(this.timeDomainBuf);
      flags |= MIC_FLAG.LIVE_MIC;
    }

    let synthLevel = 0;
    if (this.syntheticBlowActive) {
      const next = nextSyntheticBlowLevel(this.blowSeed);
      this.blowSeed = next.nextSeed;
      synthLevel = next.level;
      flags |= MIC_FLAG.SYNTHETIC_BLOW;
    }

    if (flags === 0) {
      return { level: 0, flags: 0, mode: "off" };
    }
    return {
      level: Math.max(liveLevel, synthLevel),
      flags,
      mode: this.syntheticBlowActive && !this.liveEnabled ? "synthetic" : "live",
    };
  }

  dispose(): void {
    this.syntheticBlowActive = false;
    this.disableLiveMic();
  }
}
