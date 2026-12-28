// SPDX-License-Identifier: MIT
// Typed Main <-> Emulator Worker RPC message protocol.

import type {
  CheatEntry,
  FrameStats,
  MovieStats,
  RamSearchHit,
  RamSearchOp,
  RendererBackendKind,
  ResetKind,
  RewindStats,
  SystemDescriptor,
  SystemSlug,
  TransportMode,
} from "../abi/types.js";
import type { CalibrationConfig } from "../renderer/calibration.js";
import type {
  BuiltInShaderId,
  CustomShaderPreset,
  ShaderApplyResult,
} from "../renderer/types.js";

export type MainToWorkerMessage =
  | {
      type: "init";
      systemSlug: SystemSlug;
      transportMode: TransportMode;
      inputSab?: SharedArrayBuffer;
      audioSab?: SharedArrayBuffer;
      audioPort?: MessagePort;
      offscreenCanvas?: OffscreenCanvas;
      canvasWidth: number;
      canvasHeight: number;
      sampleRate: number;
    }
  | { type: "load-system"; systemSlug: SystemSlug }
  | {
      type: "mount-media";
      slotId: number;
      name: string;
      file?: File;
      bytes?: Uint8Array;
      pinnedKey?: string;
    }
  | { type: "eject-media"; slotId: number }
  | { type: "reset"; kind: ResetKind }
  | {
      type: "step";
      steps: number;
      skipVideoSteps: number;
      muteAudio: boolean;
      inputBytes?: Uint8Array;
    }
  | { type: "rewind-step"; steps: number }
  | { type: "set-calibration"; calibration: CalibrationConfig }
  | {
      type: "set-builtin-shader";
      shaderId: BuiltInShaderId;
      params?: [number, number, number, number];
    }
  | { type: "set-custom-shader"; preset: CustomShaderPreset }
  | { type: "set-palette"; rgb192: Uint8Array | null }
  | { type: "resize"; width: number; height: number }
  | { type: "save-state"; reqId: number }
  | { type: "load-state"; reqId: number; bytes: Uint8Array }
  | { type: "set-rewind-config"; enabled: boolean; maxMiB: number; stride?: number }
  | { type: "sync-cheats"; cheats: CheatEntry[] }
  | { type: "ram-search"; reqId: number; op: RamSearchOp; targetValue: number; reset?: boolean }
  | { type: "ram-write"; addr: number; value: number }
  | { type: "movie-record-start"; includeInitialState: boolean }
  | { type: "movie-record-stop"; reqId: number }
  | { type: "movie-play-start"; bytes: Uint8Array }
  | { type: "movie-play-stop" }
  | { type: "load-battery"; bytes: Uint8Array }
  | { type: "flush-battery"; reqId: number; reason: string }
  | { type: "set-sample-rate"; sampleRate: number };

export type WorkerToMainMessage =
  | {
      type: "ready";
      descriptor: SystemDescriptor;
      isMock: boolean;
      notice?: string;
      transportMode: TransportMode;
      rendererBackend: RendererBackendKind | "main-thread";
      activeShaderName: string;
      rewindStats: RewindStats;
      movieStats: MovieStats;
    }
  | {
      type: "frame-done";
      stats: FrameStats;
      gpuMs: number;
      rendererBackend: RendererBackendKind | "main-thread";
      audioFillPct: number;
      drcRatio: number;
      rewindStats: RewindStats;
      movieStats: MovieStats;
      batteryDirty: boolean;
      mediaBacking?: "memory" | "file-reader-sync" | "opfs-sync-handle";
      framePixels?: Uint8Array;
      frameWidth?: number;
      frameHeight?: number;
    }
  | { type: "step-skipped"; rewindStats?: RewindStats }
  | { type: "shader-result"; result: ShaderApplyResult }
  | { type: "save-state-result"; reqId: number; bytes?: Uint8Array; error?: string }
  | { type: "load-state-result"; reqId: number; ok: boolean; error?: string }
  | { type: "ram-search-result"; reqId: number; hits: RamSearchHit[]; candidateCount: number }
  | { type: "movie-stop-result"; reqId: number; bytes?: Uint8Array; frameCount: number; error?: string }
  | { type: "battery-data"; reqId: number; reason: string; bytes: Uint8Array | null }
  | { type: "opfs-lock-error"; resourceKey: string; reason: string }
  | { type: "notice"; message: string; severity: "info" | "warn" | "error" }
  | { type: "error"; message: string };
