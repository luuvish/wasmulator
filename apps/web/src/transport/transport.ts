// SPDX-License-Identifier: MIT
// Dual-mode transport detection & setup: Mode A (COOP/COEP SharedArrayBuffer) vs Mode B (Transferable + MessagePort).

import type { TransportMode } from "../abi/types.js";
import {
  AUDIO_RING_CAPACITY_FRAMES,
  AUDIO_TARGET_WATERMARK_FRAMES,
  createAudioRingSab,
  createInputSlotSab,
} from "./sab-ring-buffer.js";

export interface TransportCapabilities {
  readonly mode: TransportMode;
  readonly crossOriginIsolated: boolean;
  readonly hasSharedArrayBuffer: boolean;
  readonly hasOffscreenCanvas: boolean;
}

export interface SabTransportBundle {
  readonly mode: "sab";
  readonly inputSab: SharedArrayBuffer;
  readonly audioSab: SharedArrayBuffer;
}

export interface TransferableTransportBundle {
  readonly mode: "transferable";
  readonly workerAudioPort: MessagePort;
  readonly workletAudioPort: MessagePort;
}

export type TransportBundle = SabTransportBundle | TransferableTransportBundle;

export function detectTransportCapabilities(
  env: {
    crossOriginIsolated?: boolean;
    SharedArrayBuffer?: unknown;
    OffscreenCanvas?: unknown;
  } = globalThis,
): TransportCapabilities {
  const crossOriginIsolated = Boolean(env.crossOriginIsolated);
  const hasSharedArrayBuffer = typeof env.SharedArrayBuffer !== "undefined";
  const hasOffscreenCanvas = typeof env.OffscreenCanvas !== "undefined";
  const mode: TransportMode =
    crossOriginIsolated && hasSharedArrayBuffer ? "sab" : "transferable";
  return {
    mode,
    crossOriginIsolated,
    hasSharedArrayBuffer,
    hasOffscreenCanvas,
  };
}

export function createTransportBundle(
  sampleRate = 48000,
  forceMode?: TransportMode,
): TransportBundle {
  const caps = detectTransportCapabilities();
  const mode = forceMode ?? caps.mode;
  if (mode === "sab" && typeof SharedArrayBuffer !== "undefined") {
    return {
      mode: "sab",
      inputSab: createInputSlotSab(),
      audioSab: createAudioRingSab(
        AUDIO_RING_CAPACITY_FRAMES,
        AUDIO_TARGET_WATERMARK_FRAMES,
        sampleRate,
      ),
    };
  }
  const channel = new MessageChannel();
  return {
    mode: "transferable",
    workerAudioPort: channel.port1,
    workletAudioPort: channel.port2,
  };
}

/**
 * Computes smooth DRC skew in Mode B (Transferable MessagePort) from periodic
 * AudioWorklet fill-level telemetry messages.
 */
export function computeDrcRatioFromFill(
  fillFrames: number,
  targetWatermarkFrames = AUDIO_TARGET_WATERMARK_FRAMES,
  maxSkew = 0.005,
): number {
  const error = (targetWatermarkFrames - fillFrames) / Math.max(1, targetWatermarkFrames);
  const clamped = Math.max(-1, Math.min(1, error));
  return 1 + clamped * maxSkew;
}
