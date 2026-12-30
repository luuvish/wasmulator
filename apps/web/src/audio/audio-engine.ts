// SPDX-License-Identifier: MIT
// Host Web Audio pipeline managing AudioContext (48 kHz target, auto-adapts to actual sampleRate),
// AudioWorkletNode, user-gesture resume, pause/tab-hide suspend, and clean mute ramping.

import workletUrl from "./worklet-processor.js?url";
import {
  AUDIO_RING_CAPACITY_FRAMES,
  AUDIO_TARGET_WATERMARK_FRAMES,
  SabAudioRingBuffer,
} from "../transport/sab-ring-buffer.js";
import type { TransportBundle } from "../transport/transport.js";

export interface AudioEngineStatus {
  readonly state: AudioContextState | "unavailable";
  readonly sampleRate: number;
  readonly muted: boolean;
  readonly volume: number;
}

export class AudioEngine {
  private ctx: AudioContext | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private gainNode: GainNode | null = null;
  private sabRing: SabAudioRingBuffer | null = null;
  private muted = false;
  private volume = 0.85;
  private userMuted = false;
  private running = false;
  private gestureHookAttached = false;
  private serverPortBufferedFrames = 0;
  private serverPortCapacityFrames = AUDIO_RING_CAPACITY_FRAMES;

  get sampleRate(): number {
    return this.ctx ? this.ctx.sampleRate : 48000;
  }

  async init(transport: TransportBundle): Promise<number> {
    if (typeof AudioContext === "undefined") {
      return 48000;
    }

    if (!this.ctx) {
      try {
        this.ctx = new AudioContext({
          sampleRate: 48000,
          latencyHint: "interactive",
        });
      } catch {
        // Fallback if browser forces native hardware sampleRate (e.g. 44100 Hz)
        this.ctx = new AudioContext({ latencyHint: "interactive" });
      }
    }

    if (this.workletNode) {
      this.workletNode.disconnect();
      this.workletNode = null;
    }

    if (!this.ctx.audioWorklet) {
      return this.ctx.sampleRate;
    }

    try {
      await Promise.race([
        this.ctx.audioWorklet.addModule(workletUrl),
        new Promise<never>((_, reject) =>
          setTimeout(() => reject(new Error("AudioWorklet module load timed out")), 1500),
        ),
      ]);
      this.workletNode = new AudioWorkletNode(this.ctx, "wasmulator-audio-worklet", {
        numberOfInputs: 0,
        numberOfOutputs: 1,
        outputChannelCount: [2],
      });
    } catch {
      // Gracefully continue without AudioWorklet (e.g. headless browser or blocked audio output)
      this.workletNode = null;
      return this.ctx.sampleRate;
    }

    if (!this.gainNode) {
      this.gainNode = this.ctx.createGain();
      this.gainNode.gain.value = this.volume;
      this.gainNode.connect(this.ctx.destination);
    }

    this.workletNode.connect(this.gainNode);
    this.workletNode.port.onmessage = (ev: MessageEvent) => {
      const data = ev.data as { type?: string; fillFrames?: number; capacityFrames?: number } | null;
      if (data && data.type === "server-fill") {
        this.serverPortBufferedFrames = Math.max(0, Number(data.fillFrames) || 0);
        this.serverPortCapacityFrames = Math.max(
          1,
          Number(data.capacityFrames) || AUDIO_RING_CAPACITY_FRAMES,
        );
      }
    };

    if (transport.mode === "sab") {
      this.sabRing = new SabAudioRingBuffer(transport.audioSab);
      this.sabRing.setSampleRate(this.ctx.sampleRate);
      this.workletNode.port.postMessage({
        type: "init-sab",
        audioSab: transport.audioSab,
      });
    } else {
      this.sabRing = null;
      this.workletNode.port.postMessage(
        {
          type: "init-port",
          port: transport.workletAudioPort,
          capacityFrames: AUDIO_RING_CAPACITY_FRAMES,
          watermarkFrames: AUDIO_TARGET_WATERMARK_FRAMES,
        },
        [transport.workletAudioPort],
      );
    }

    this.attachGestureResume();
    return this.ctx.sampleRate;
  }

  async resume(): Promise<void> {
    this.running = true;
    if (this.ctx && this.ctx.state === "suspended") {
      try {
        await this.ctx.resume();
      } catch {
        // Autoplay policy will succeed on next user gesture
      }
    }
  }

  async suspend(): Promise<void> {
    this.running = false;
    this.clearBuffer();
    if (this.ctx && this.ctx.state === "running") {
      try {
        await this.ctx.suspend();
      } catch {
        // Ignore suspend errors during page teardown
      }
    }
  }

  setModeMuted(muted: boolean): void {
    this.muted = muted;
    this.applyMuteState();
  }

  setUserMuted(muted: boolean): void {
    this.userMuted = muted;
    this.applyMuteState();
  }

  setVolume(vol: number): void {
    this.volume = Math.max(0, Math.min(1, vol));
    if (this.gainNode && this.ctx) {
      this.gainNode.gain.setTargetAtTime(
        this.userMuted ? 0 : this.volume,
        this.ctx.currentTime,
        0.015,
      );
    }
  }

  clearBuffer(): void {
    this.serverPortBufferedFrames = 0;
    this.sabRing?.clear();
    this.workletNode?.port.postMessage({ type: "clear" });
  }

  /**
   * Pushes uncompressed interleaved stereo Float32 PCM frames from the Local Native Server
   * directly into the active AudioWorklet ring buffer (SAB primary or port fallback).
   */
  pushServerPcm(interleavedStereo: Float32Array): void {
    const frames = interleavedStereo.length >> 1;
    if (frames <= 0) return;
    if (this.sabRing) {
      this.sabRing.writeStereoInterleaved(interleavedStereo, frames);
      return;
    }
    if (this.workletNode) {
      const copy = new Float32Array(interleavedStereo);
      this.workletNode.port.postMessage(
        { type: "server-pcm", samples: copy },
        [copy.buffer],
      );
      this.serverPortBufferedFrames = Math.min(
        this.serverPortCapacityFrames,
        this.serverPortBufferedFrames + frames,
      );
    }
  }

  /** Reports current AudioWorklet ring buffer fill level for LocalServerProtocol AudioWatermark. */
  getServerWatermark(): { readonly bufferedFrames: number; readonly capacityFrames: number } {
    if (this.sabRing) {
      return {
        bufferedFrames: this.sabRing.availableReadFrames(),
        capacityFrames: this.sabRing.capacityFrames,
      };
    }
    return {
      bufferedFrames: this.serverPortBufferedFrames,
      capacityFrames: this.serverPortCapacityFrames,
    };
  }

  getStatus(): AudioEngineStatus {
    return {
      state: this.ctx ? this.ctx.state : "unavailable",
      sampleRate: this.sampleRate,
      muted: this.muted || this.userMuted,
      volume: this.volume,
    };
  }

  dispose(): void {
    this.workletNode?.disconnect();
    this.gainNode?.disconnect();
    if (this.ctx && this.ctx.state !== "closed") {
      void this.ctx.close();
    }
    this.ctx = null;
    this.workletNode = null;
    this.gainNode = null;
  }

  private applyMuteState(): void {
    const effMuted = this.muted || this.userMuted;
    this.sabRing?.setMuted(effMuted);
    this.workletNode?.port.postMessage({ type: "mute", muted: effMuted });
    if (this.gainNode && this.ctx) {
      this.gainNode.gain.setTargetAtTime(
        effMuted ? 0 : this.volume,
        this.ctx.currentTime,
        0.015,
      );
    }
  }

  private attachGestureResume(): void {
    if (this.gestureHookAttached || typeof window === "undefined") return;
    this.gestureHookAttached = true;
    const onGesture = (): void => {
      if (this.running && this.ctx && this.ctx.state === "suspended") {
        void this.ctx.resume();
      }
    };
    window.addEventListener("pointerdown", onGesture, { passive: true });
    window.addEventListener("keydown", onGesture, { passive: true });
  }
}
