// SPDX-License-Identifier: MIT
// Pure Commodore 64 worker protocol control dispatcher, runtime config normalizer,
// and LocalServer camelCase payload builder shared by emulator-worker.ts, app-shell.ts,
// and Node unit tests.

import {
  DEFAULT_C64_RUNTIME_CONFIG,
  type C64Region,
  type C64RuntimeConfig,
  type C64SidModel,
  type CoreInstance,
} from "../abi/types.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type C64ControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-c64-config" }
  | { type: "set-c64-region" }
  | { type: "set-c64-sid" }
  | { type: "set-c64-video-options" }
  | { type: "set-c64-joy-swap" }
  | { type: "set-c64-mouse-1351" }
  | { type: "set-c64-true-drive-1541" }
>;

export interface C64ControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
}

/** Commodore 64 uses 1-frame stride Dirty-Page XOR+lz4 Rewind (< 0.15 ms/frame). */
export const C64_REWIND_STRIDE_DEFAULT = 1;

export function recommendedC64RewindStride(): number {
  return C64_REWIND_STRIDE_DEFAULT;
}

export function normalizeC64Region(region: unknown): C64Region {
  return region === "ntsc" ? "ntsc" : "pal";
}

export function normalizeC64SidModel(sidModel: unknown): C64SidModel {
  return sidModel === "8580" ? "8580" : "6581";
}

export function normalizeC64RuntimeConfig(
  config: Partial<C64RuntimeConfig> | null | undefined,
): C64RuntimeConfig {
  if (!config || typeof config !== "object") {
    return { ...DEFAULT_C64_RUNTIME_CONFIG };
  }
  return {
    region: normalizeC64Region(config.region),
    sidModel: normalizeC64SidModel(config.sidModel),
    digiBoost:
      typeof config.digiBoost === "boolean"
        ? config.digiBoost
        : DEFAULT_C64_RUNTIME_CONFIG.digiBoost,
    showBorders:
      typeof config.showBorders === "boolean"
        ? config.showBorders
        : DEFAULT_C64_RUNTIME_CONFIG.showBorders,
    joySwap:
      typeof config.joySwap === "boolean"
        ? config.joySwap
        : DEFAULT_C64_RUNTIME_CONFIG.joySwap,
    mouse1351:
      typeof config.mouse1351 === "boolean"
        ? config.mouse1351
        : DEFAULT_C64_RUNTIME_CONFIG.mouse1351,
    trueDrive1541:
      typeof config.trueDrive1541 === "boolean"
        ? config.trueDrive1541
        : DEFAULT_C64_RUNTIME_CONFIG.trueDrive1541,
  };
}

export interface C64ServerConfigPatch {
  c64Region?: C64Region;
  c64SidModel?: C64SidModel;
  c64DigiBoost?: boolean;
  c64ShowBorders?: boolean;
  c64JoySwap?: boolean;
  c64Mouse1351?: boolean;
  c64TrueDrive1541?: boolean;
}

/**
 * Builds the locked camelCase Local Native Server `set_config` JSON payload for Commodore 64:
 * `{ c64Region, c64SidModel, c64DigiBoost, c64ShowBorders, c64JoySwap, c64Mouse1351, c64TrueDrive1541 }`.
 */
export function buildC64ServerConfigPayload(
  config: C64RuntimeConfig,
): C64ServerConfigPatch & Record<string, unknown> {
  const norm = normalizeC64RuntimeConfig(config);
  return {
    c64Region: norm.region,
    c64SidModel: norm.sidModel,
    c64DigiBoost: norm.digiBoost,
    c64ShowBorders: norm.showBorders,
    c64JoySwap: norm.joySwap,
    c64Mouse1351: norm.mouse1351,
    c64TrueDrive1541: norm.trueDrive1541,
  };
}

export function getC64RuntimeConfig(core: CoreInstance): C64RuntimeConfig | undefined {
  if (core.descriptor.slug !== "c64") {
    return undefined;
  }
  return normalizeC64RuntimeConfig(core.getC64Config?.());
}

export function dispatchC64ControlMessage(
  core: CoreInstance,
  msg: C64ControlMessage,
): C64ControlDispatchResult {
  const stride = recommendedC64RewindStride();
  switch (msg.type) {
    case "set-c64-config": {
      const prev = getC64RuntimeConfig(core);
      const normalized = normalizeC64RuntimeConfig(msg.config);
      if (core.setC64Config) {
        core.setC64Config(normalized);
      } else {
        core.setC64Region?.(normalized.region);
        core.setC64Sid?.(normalized.sidModel, normalized.digiBoost);
        core.setC64VideoOptions?.(normalized.showBorders);
        core.setC64JoySwap?.(normalized.joySwap);
        core.setC64Mouse1351?.(normalized.mouse1351);
        core.setC64TrueDrive1541?.(normalized.trueDrive1541);
      }
      const effective = getC64RuntimeConfig(core) ?? normalized;
      const clearRewind =
        !prev ||
        prev.region !== effective.region ||
        prev.trueDrive1541 !== effective.trueDrive1541;
      return {
        clearRewind,
        recommendedRewindStride: stride,
        response: {
          type: "c64-config-updated",
          config: effective,
          displayName: core.descriptor.displayName,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride: stride,
        },
      };
    }

    case "set-c64-region": {
      const region = normalizeC64Region(msg.region);
      core.setC64Region?.(region);
      const effective = getC64RuntimeConfig(core)?.region ?? region;
      return {
        clearRewind: true,
        recommendedRewindStride: stride,
        response: {
          type: "c64-region-updated",
          region: effective,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
        },
      };
    }

    case "set-c64-sid": {
      const sidModel = normalizeC64SidModel(msg.sidModel);
      const digiBoost = Boolean(msg.digiBoost);
      core.setC64Sid?.(sidModel, digiBoost);
      const effective = getC64RuntimeConfig(core);
      return {
        response: {
          type: "c64-sid-updated",
          sidModel: effective?.sidModel ?? sidModel,
          digiBoost: effective?.digiBoost ?? digiBoost,
        },
      };
    }

    case "set-c64-video-options": {
      const showBorders = Boolean(msg.showBorders);
      core.setC64VideoOptions?.(showBorders);
      const effective = getC64RuntimeConfig(core)?.showBorders ?? showBorders;
      return {
        response: {
          type: "c64-video-options-updated",
          showBorders: effective,
        },
      };
    }

    case "set-c64-joy-swap": {
      const joySwap = Boolean(msg.joySwap);
      core.setC64JoySwap?.(joySwap);
      const effective = getC64RuntimeConfig(core)?.joySwap ?? joySwap;
      return {
        response: {
          type: "c64-joy-swap-updated",
          joySwap: effective,
        },
      };
    }

    case "set-c64-mouse-1351": {
      const enabled = Boolean(msg.enabled);
      core.setC64Mouse1351?.(enabled);
      const effective = getC64RuntimeConfig(core)?.mouse1351 ?? enabled;
      return {
        response: {
          type: "c64-mouse-1351-updated",
          enabled: effective,
        },
      };
    }

    case "set-c64-true-drive-1541": {
      const enabled = Boolean(msg.enabled);
      core.setC64TrueDrive1541?.(enabled);
      const effective = getC64RuntimeConfig(core)?.trueDrive1541 ?? enabled;
      return {
        clearRewind: true,
        recommendedRewindStride: stride,
        response: {
          type: "c64-true-drive-1541-updated",
          enabled: effective,
        },
      };
    }
  }
}
