// SPDX-License-Identifier: MIT
// Pure Sega 32X worker protocol control dispatcher shared by emulator-worker.ts and Node unit tests.
// Manages Region (Auto / NTSC-U / NTSC-J / PAL), 3/6-button pad mode, Composite/Dither blend toggle,
// and dual-SH-2 WASM JIT toggle.

import {
  DEFAULT_SEGA32X_RUNTIME_CONFIG,
  DEFAULT_SEGA32X_VIDEO_OPTIONS,
  type CoreInstance,
  type Sega32xPadMode,
  type Sega32xRegion,
  type Sega32xRuntimeConfig,
  type Sega32xVideoOptions,
} from "../abi/types.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type Sega32xControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-32x-config" }
  | { type: "set-32x-region" }
  | { type: "set-32x-pad-mode" }
  | { type: "set-32x-video-options" }
  | { type: "set-32x-wasm-jit" }
>;

export interface Sega32xControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
}

/** Recommended rewind stride for Sega 32X (256 KiB SH-2 SDRAM + 256 KiB VDP FB + MD RAM). */
export const SEGA32X_REWIND_STRIDE_DEFAULT = 2;

export function recommendedSega32xRewindStride(): number {
  return SEGA32X_REWIND_STRIDE_DEFAULT;
}

export function normalizeSega32xRegion(region: unknown): Sega32xRegion {
  return region === "ntsc-u" || region === "ntsc-j" || region === "pal" ? region : "auto";
}

export function normalizeSega32xPadMode(mode: unknown): Sega32xPadMode {
  return mode === "3button" ? "3button" : "6button";
}

export function normalizeSega32xVideoOptions(
  options: Partial<Sega32xVideoOptions> | null | undefined,
): Sega32xVideoOptions {
  if (!options || typeof options !== "object") {
    return { ...DEFAULT_SEGA32X_VIDEO_OPTIONS };
  }
  return {
    compositeBlend:
      typeof options.compositeBlend === "boolean"
        ? options.compositeBlend
        : DEFAULT_SEGA32X_VIDEO_OPTIONS.compositeBlend,
  };
}

export function normalizeSega32xRuntimeConfig(
  config: Partial<Sega32xRuntimeConfig> | null | undefined,
): Sega32xRuntimeConfig {
  if (!config || typeof config !== "object") {
    return {
      ...DEFAULT_SEGA32X_RUNTIME_CONFIG,
      videoOptions: { ...DEFAULT_SEGA32X_VIDEO_OPTIONS },
    };
  }
  return {
    region: normalizeSega32xRegion(config.region),
    padMode: normalizeSega32xPadMode(config.padMode),
    useWasmJit:
      typeof config.useWasmJit === "boolean"
        ? config.useWasmJit
        : DEFAULT_SEGA32X_RUNTIME_CONFIG.useWasmJit,
    videoOptions: normalizeSega32xVideoOptions(config.videoOptions),
  };
}

export function getSega32xRuntimeConfig(core: CoreInstance): Sega32xRuntimeConfig | undefined {
  if (core.descriptor.slug !== "32x") {
    return undefined;
  }
  if (core.getSega32xConfig) {
    return normalizeSega32xRuntimeConfig(core.getSega32xConfig());
  }
  return {
    region: normalizeSega32xRegion(core.getSega32xRegion?.() ?? DEFAULT_SEGA32X_RUNTIME_CONFIG.region),
    padMode: normalizeSega32xPadMode(core.getSega32xPadMode?.() ?? DEFAULT_SEGA32X_RUNTIME_CONFIG.padMode),
    useWasmJit: DEFAULT_SEGA32X_RUNTIME_CONFIG.useWasmJit,
    videoOptions: normalizeSega32xVideoOptions(core.getSega32xVideoOptions?.()),
  };
}

/**
 * Executes a Sega 32X worker protocol control message against a live `CoreInstance`
 * (`WasmHybridCore` or `MockCore`) and returns the typed `WorkerToMainMessage` reply.
 */
export function dispatchSega32xControlMessage(
  core: CoreInstance,
  msg: Sega32xControlMessage,
): Sega32xControlDispatchResult {
  switch (msg.type) {
    case "set-32x-config": {
      const prev = getSega32xRuntimeConfig(core);
      const normalized = normalizeSega32xRuntimeConfig(msg.config);
      if (core.setSega32xConfig) {
        core.setSega32xConfig(normalized);
      } else {
        core.setSega32xRegion?.(normalized.region);
        core.setSega32xPadMode?.(normalized.padMode);
        core.setSega32xUseWasmJit?.(normalized.useWasmJit);
        core.setSega32xVideoOptions?.(normalized.videoOptions);
      }
      const effective = getSega32xRuntimeConfig(core) ?? normalized;
      const clearRewind = !prev || prev.region !== effective.region;
      const recommendedRewindStride = recommendedSega32xRewindStride();
      return {
        clearRewind,
        recommendedRewindStride,
        response: {
          type: "32x-config-updated",
          config: effective,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride,
        },
      };
    }

    case "set-32x-region": {
      const norm = normalizeSega32xRegion(msg.region);
      core.setSega32xRegion?.(norm);
      return {
        clearRewind: true,
        response: {
          type: "32x-region-updated",
          region: normalizeSega32xRegion(core.getSega32xRegion?.() ?? norm),
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
        },
      };
    }

    case "set-32x-pad-mode": {
      const norm = normalizeSega32xPadMode(msg.mode);
      core.setSega32xPadMode?.(norm);
      return {
        response: {
          type: "32x-pad-mode-updated",
          mode: normalizeSega32xPadMode(core.getSega32xPadMode?.() ?? norm),
        },
      };
    }

    case "set-32x-video-options": {
      const normalized = normalizeSega32xVideoOptions(msg.options);
      core.setSega32xVideoOptions?.(normalized);
      return {
        response: {
          type: "32x-video-options-updated",
          options: normalizeSega32xVideoOptions(core.getSega32xVideoOptions?.() ?? normalized),
        },
      };
    }

    case "set-32x-wasm-jit": {
      const enabled = Boolean(msg.enabled);
      core.setSega32xUseWasmJit?.(enabled);
      const effective = getSega32xRuntimeConfig(core)?.useWasmJit ?? enabled;
      return {
        response: {
          type: "32x-wasm-jit-updated",
          enabled: effective,
        },
      };
    }
  }
}
