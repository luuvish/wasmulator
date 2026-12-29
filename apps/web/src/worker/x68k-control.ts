// SPDX-License-Identifier: MIT
// Pure Sharp X68000 / X68030 worker protocol control dispatcher shared by
// emulator-worker.ts and Node unit tests.

import {
  DEFAULT_X68K_RUNTIME_CONFIG,
  DEFAULT_X68K_VIDEO_OPTIONS,
  X68K_RAM_MAX_MB,
  X68K_RAM_MIN_MB,
  type CoreInstance,
  type X68kCowOverlayStats,
  type X68kJoypadMode,
  type X68kMachineProfile,
  type X68kRuntimeConfig,
  type X68kVideoOptions,
} from "../abi/types.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type X68kControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-x68k-profile" }
  | { type: "set-x68k-ram-mb" }
  | { type: "set-x68k-video-options" }
  | { type: "x68k-import-cow-overlay" }
  | { type: "x68k-export-cow-overlay" }
  | { type: "x68k-reset-cow-overlay" }
>;

export interface X68kControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly transfer?: Transferable[];
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
}

export function normalizeX68kProfile(profile: unknown): X68kMachineProfile {
  if (profile === "x68000-ace" || profile === "x68030") {
    return profile;
  }
  return "x68000-xvi";
}

export function clampX68kRamMb(ramMb: unknown): number {
  const n = typeof ramMb === "number" ? ramMb : Number(ramMb);
  if (!Number.isFinite(n)) {
    return DEFAULT_X68K_RUNTIME_CONFIG.ramMb;
  }
  return Math.max(X68K_RAM_MIN_MB, Math.min(X68K_RAM_MAX_MB, Math.round(n)));
}

export function normalizeX68kVideoOptions(
  options: Partial<X68kVideoOptions> | null | undefined,
): X68kVideoOptions {
  if (!options || typeof options !== "object") {
    return { ...DEFAULT_X68K_VIDEO_OPTIONS };
  }
  return {
    textEnabled:
      typeof options.textEnabled === "boolean"
        ? options.textEnabled
        : DEFAULT_X68K_VIDEO_OPTIONS.textEnabled,
    gvramEnabled:
      typeof options.gvramEnabled === "boolean"
        ? options.gvramEnabled
        : DEFAULT_X68K_VIDEO_OPTIONS.gvramEnabled,
    spritesEnabled:
      typeof options.spritesEnabled === "boolean"
        ? options.spritesEnabled
        : DEFAULT_X68K_VIDEO_OPTIONS.spritesEnabled,
    bgEnabled:
      typeof options.bgEnabled === "boolean"
        ? options.bgEnabled
        : DEFAULT_X68K_VIDEO_OPTIONS.bgEnabled,
    extendedSpriteLimit:
      typeof options.extendedSpriteLimit === "boolean"
        ? options.extendedSpriteLimit
        : DEFAULT_X68K_VIDEO_OPTIONS.extendedSpriteLimit,
  };
}

export function normalizeX68kJoypadMode(mode: unknown): X68kJoypadMode {
  if (mode === "atari-2btn" || mode === "cyberstick") {
    return mode;
  }
  return "6-button";
}

export function normalizeX68kRuntimeConfig(
  config: Partial<X68kRuntimeConfig> | null | undefined,
): X68kRuntimeConfig {
  if (!config || typeof config !== "object") {
    return {
      ...DEFAULT_X68K_RUNTIME_CONFIG,
      videoOptions: { ...DEFAULT_X68K_VIDEO_OPTIONS },
    };
  }
  return {
    profile: normalizeX68kProfile(config.profile),
    ramMb: clampX68kRamMb(config.ramMb),
    scanlines:
      typeof config.scanlines === "boolean"
        ? config.scanlines
        : DEFAULT_X68K_RUNTIME_CONFIG.scanlines,
    videoOptions: normalizeX68kVideoOptions(config.videoOptions),
    joypadMode: normalizeX68kJoypadMode(config.joypadMode),
  };
}

/**
 * Recommends adaptive Rewind snapshot stride strictly within `4..=6` per `docs/systems/x68k.md`
 * (2–12 MiB Main RAM within the 64 MiB wasm32 rewind cap):
 * - `4`: 2–4 MiB X68000 Ace / XVI
 * - `5`: 5–8 MiB X68000 XVI or 2–8 MiB X68030
 * - `6`: 9–12 MiB Main RAM (Ace / XVI / X68030)
 */
export function recommendedX68kRewindStride(
  profile: X68kMachineProfile,
  ramMb: number,
): number {
  const clampedRam = clampX68kRamMb(ramMb);
  if (clampedRam >= 9) return 6;
  if (profile === "x68030" || clampedRam >= 5) return 5;
  return 4;
}

export function createEmptyX68kCowStats(): X68kCowOverlayStats {
  return {
    mounted: false,
    hddName: null,
    blockSizeBytes: 4096,
    baseByteLength: 0,
    dirtyBlockCount: 0,
    overlayBytes: 0,
    dirty: false,
  };
}

export function getX68kRuntimeConfig(core: CoreInstance): X68kRuntimeConfig | undefined {
  if (core.descriptor.slug !== "x68k") {
    return undefined;
  }
  return normalizeX68kRuntimeConfig(core.getX68kConfig?.());
}

export function getX68kCowStats(core: CoreInstance): X68kCowOverlayStats | undefined {
  if (core.descriptor.slug !== "x68k") {
    return undefined;
  }
  return core.getX68kCowStats?.() ?? createEmptyX68kCowStats();
}

/**
 * Executes a Sharp X68000 / X68030 worker control message against a live `CoreInstance`
 * (`WasmHybridCore` or `MockCore`) and returns the typed `WorkerToMainMessage` reply.
 */
export function dispatchX68kControlMessage(
  core: CoreInstance,
  msg: X68kControlMessage,
): X68kControlDispatchResult {
  switch (msg.type) {
    case "set-x68k-profile": {
      const prev = normalizeX68kRuntimeConfig(core.getX68kConfig?.());
      const nextProfile = normalizeX68kProfile(msg.profile);
      const nextRam = msg.ramMb !== undefined ? clampX68kRamMb(msg.ramMb) : prev.ramMb;
      core.setX68kProfile?.(nextProfile, msg.ramMb !== undefined ? nextRam : undefined);
      const updated = normalizeX68kRuntimeConfig(core.getX68kConfig?.() ?? {
        ...prev,
        profile: nextProfile,
        ramMb: nextRam,
      });
      const stride = recommendedX68kRewindStride(updated.profile, updated.ramMb);
      const changed = prev.profile !== updated.profile || prev.ramMb !== updated.ramMb;
      return {
        clearRewind: changed,
        recommendedRewindStride: stride,
        response: {
          type: "x68k-profile-updated",
          profile: updated.profile,
          ramMb: updated.ramMb,
          displayName: core.descriptor.displayName,
          recommendedRewindStride: stride,
        },
      };
    }

    case "set-x68k-ram-mb": {
      const prev = normalizeX68kRuntimeConfig(core.getX68kConfig?.());
      const nextRam = clampX68kRamMb(msg.ramMb);
      core.setX68kRamMb?.(nextRam);
      const updated = normalizeX68kRuntimeConfig(core.getX68kConfig?.() ?? {
        ...prev,
        ramMb: nextRam,
      });
      const stride = recommendedX68kRewindStride(updated.profile, updated.ramMb);
      return {
        clearRewind: prev.ramMb !== updated.ramMb,
        recommendedRewindStride: stride,
        response: {
          type: "x68k-profile-updated",
          profile: updated.profile,
          ramMb: updated.ramMb,
          displayName: core.descriptor.displayName,
          recommendedRewindStride: stride,
        },
      };
    }

    case "set-x68k-video-options": {
      const nextOpts = normalizeX68kVideoOptions(msg.options);
      core.setX68kVideoOptions?.(nextOpts);
      const activeOpts = normalizeX68kVideoOptions(core.getX68kVideoOptions?.() ?? nextOpts);
      return {
        clearRewind: false,
        response: {
          type: "x68k-video-options-updated",
          options: activeOpts,
        },
      };
    }

    case "x68k-import-cow-overlay": {
      try {
        core.importX68kCowOverlay?.(msg.bytes);
        return {
          response: {
            type: "x68k-cow-overlay-imported",
            reqId: msg.reqId,
            ok: true,
            stats: core.getX68kCowStats?.() ?? createEmptyX68kCowStats(),
          },
        };
      } catch (err) {
        return {
          response: {
            type: "x68k-cow-overlay-imported",
            reqId: msg.reqId,
            ok: false,
            stats: core.getX68kCowStats?.() ?? createEmptyX68kCowStats(),
            error: err instanceof Error ? err.message : String(err),
          },
        };
      }
    }

    case "x68k-export-cow-overlay": {
      const bytes = core.exportX68kCowOverlay?.() ?? null;
      const stats = core.getX68kCowStats?.() ?? createEmptyX68kCowStats();
      if (bytes) {
        const copy = new Uint8Array(bytes);
        return {
          response: {
            type: "x68k-cow-overlay-data",
            reqId: msg.reqId,
            reason: msg.reason,
            bytes: copy,
            stats,
          },
          transfer: [copy.buffer],
        };
      }
      return {
        response: {
          type: "x68k-cow-overlay-data",
          reqId: msg.reqId,
          reason: msg.reason,
          bytes: null,
          stats,
        },
      };
    }

    case "x68k-reset-cow-overlay": {
      core.resetX68kCowOverlay?.();
      return {
        response: {
          type: "x68k-cow-overlay-reset",
          reqId: msg.reqId,
          stats: core.getX68kCowStats?.() ?? createEmptyX68kCowStats(),
        },
      };
    }
  }
}
