// SPDX-License-Identifier: MIT
// Pure ColecoVision worker protocol control dispatcher, runtime config normalizer,
// and LocalServer camelCase payload builder shared by emulator-worker.ts, app-shell.ts,
// and Node unit tests.

import {
  DEFAULT_COLECO_RUNTIME_CONFIG,
  type ColecoBiosMode,
  type ColecoControllerMode,
  type ColecoRegion,
  type ColecoRuntimeConfig,
  type CoreInstance,
} from "../abi/types.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type ColecoControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-coleco-config" }
  | { type: "set-coleco-region" }
  | { type: "set-coleco-sgm" }
  | { type: "set-coleco-video-options" }
  | { type: "set-coleco-bios-mode" }
  | { type: "set-coleco-controller" }
>;

export interface ColecoControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
}

/** ColecoVision uses 1-frame stride Dirty-Page XOR+lz4 Rewind (< 0.10 ms/frame). */
export const COLECO_REWIND_STRIDE_DEFAULT = 1;

export function recommendedColecoRewindStride(): number {
  return COLECO_REWIND_STRIDE_DEFAULT;
}

export function normalizeColecoRegion(region: unknown): ColecoRegion {
  return region === "pal" ? "pal" : "ntsc";
}

export function normalizeColecoBiosMode(mode: unknown): ColecoBiosMode {
  return mode === "hle" || mode === "bios" ? mode : "auto";
}

export function normalizeColecoControllerMode(mode: unknown): ColecoControllerMode {
  return mode === "super-action" || mode === "roller" ? mode : "standard";
}

export function normalizeColecoRuntimeConfig(
  config: Partial<ColecoRuntimeConfig> | null | undefined,
): ColecoRuntimeConfig {
  if (!config || typeof config !== "object") {
    return { ...DEFAULT_COLECO_RUNTIME_CONFIG };
  }
  return {
    region: normalizeColecoRegion(config.region),
    sgm: typeof config.sgm === "boolean" ? config.sgm : DEFAULT_COLECO_RUNTIME_CONFIG.sgm,
    spriteLimit:
      typeof config.spriteLimit === "boolean"
        ? config.spriteLimit
        : DEFAULT_COLECO_RUNTIME_CONFIG.spriteLimit,
    overscanBorder:
      typeof config.overscanBorder === "boolean"
        ? config.overscanBorder
        : DEFAULT_COLECO_RUNTIME_CONFIG.overscanBorder,
    biosMode: normalizeColecoBiosMode(config.biosMode),
    controller: normalizeColecoControllerMode(config.controller),
  };
}

export interface ColecoServerConfigPatch {
  colecoRegion?: ColecoRegion;
  colecoSgm?: boolean;
  colecoSpriteLimit?: boolean;
  colecoOverscanBorder?: boolean;
  colecoBiosMode?: ColecoBiosMode;
  colecoController?: ColecoControllerMode;
}

/**
 * Builds the locked camelCase Local Native Server `set_config` JSON payload for ColecoVision:
 * `{ colecoRegion, colecoSgm, colecoSpriteLimit, colecoOverscanBorder, colecoBiosMode, colecoController }`.
 */
export function buildColecoServerConfigPayload(
  config: ColecoRuntimeConfig,
): ColecoServerConfigPatch & Record<string, unknown> {
  const norm = normalizeColecoRuntimeConfig(config);
  return {
    colecoRegion: norm.region,
    colecoSgm: norm.sgm,
    colecoSpriteLimit: norm.spriteLimit,
    colecoOverscanBorder: norm.overscanBorder,
    colecoBiosMode: norm.biosMode,
    colecoController: norm.controller,
  };
}

export function getColecoRuntimeConfig(core: CoreInstance): ColecoRuntimeConfig | undefined {
  if (core.descriptor.slug !== "coleco") {
    return undefined;
  }
  return normalizeColecoRuntimeConfig(core.getColecoConfig?.());
}

export function dispatchColecoControlMessage(
  core: CoreInstance,
  msg: ColecoControlMessage,
): ColecoControlDispatchResult {
  const stride = recommendedColecoRewindStride();
  switch (msg.type) {
    case "set-coleco-config": {
      const prev = getColecoRuntimeConfig(core);
      const normalized = normalizeColecoRuntimeConfig(msg.config);
      if (core.setColecoConfig) {
        core.setColecoConfig(normalized);
      } else {
        core.setColecoRegion?.(normalized.region);
        core.setColecoSgm?.(normalized.sgm);
        core.setColecoVideoOptions?.(normalized.spriteLimit, normalized.overscanBorder);
        core.setColecoBiosMode?.(normalized.biosMode);
        core.setColecoController?.(normalized.controller);
      }
      const effective = getColecoRuntimeConfig(core) ?? normalized;
      const clearRewind =
        !prev ||
        prev.region !== effective.region ||
        prev.sgm !== effective.sgm ||
        prev.biosMode !== effective.biosMode;
      return {
        clearRewind,
        recommendedRewindStride: stride,
        response: {
          type: "coleco-config-updated",
          config: effective,
          displayName: core.descriptor.displayName,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride: stride,
        },
      };
    }

    case "set-coleco-region": {
      const region = normalizeColecoRegion(msg.region);
      core.setColecoRegion?.(region);
      const effective = getColecoRuntimeConfig(core)?.region ?? region;
      return {
        clearRewind: true,
        recommendedRewindStride: stride,
        response: {
          type: "coleco-region-updated",
          region: effective,
          displayName: core.descriptor.displayName,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
        },
      };
    }

    case "set-coleco-sgm": {
      const enabled = Boolean(msg.enabled);
      core.setColecoSgm?.(enabled);
      const effective = getColecoRuntimeConfig(core)?.sgm ?? enabled;
      return {
        clearRewind: true,
        recommendedRewindStride: stride,
        response: {
          type: "coleco-sgm-updated",
          enabled: effective,
          displayName: core.descriptor.displayName,
        },
      };
    }

    case "set-coleco-video-options": {
      const spriteLimit = Boolean(msg.spriteLimit);
      const overscanBorder = Boolean(msg.overscanBorder);
      core.setColecoVideoOptions?.(spriteLimit, overscanBorder);
      const effective = getColecoRuntimeConfig(core);
      return {
        response: {
          type: "coleco-video-options-updated",
          spriteLimit: effective?.spriteLimit ?? spriteLimit,
          overscanBorder: effective?.overscanBorder ?? overscanBorder,
        },
      };
    }

    case "set-coleco-bios-mode": {
      const biosMode = normalizeColecoBiosMode(msg.biosMode);
      core.setColecoBiosMode?.(biosMode);
      const effective = getColecoRuntimeConfig(core)?.biosMode ?? biosMode;
      return {
        clearRewind: true,
        recommendedRewindStride: stride,
        response: {
          type: "coleco-bios-mode-updated",
          biosMode: effective,
        },
      };
    }

    case "set-coleco-controller": {
      const controller = normalizeColecoControllerMode(msg.controller);
      core.setColecoController?.(controller);
      const effective = getColecoRuntimeConfig(core)?.controller ?? controller;
      return {
        response: {
          type: "coleco-controller-updated",
          controller: effective,
        },
      };
    }
  }
}
