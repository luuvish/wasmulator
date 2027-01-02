// SPDX-License-Identifier: MIT
// Pure Atari 2600/7800 worker protocol control dispatcher, runtime config normalizer,
// and LocalServer camelCase payload builder shared by emulator-worker.ts, app-shell.ts,
// and Node unit tests.

import {
  ATARI_MEDIA_SLOT,
  DEFAULT_ATARI_RUNTIME_CONFIG,
  type AtariActiveModel,
  type AtariControllerMode,
  type AtariModel,
  type AtariPokeyMode,
  type AtariRegion,
  type AtariRuntimeConfig,
  type CoreInstance,
  type RewindStats,
} from "../abi/types.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type AtariControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-atari-config" }
  | { type: "set-atari-model" }
  | { type: "set-atari-region" }
  | { type: "set-atari-video-options" }
  | { type: "set-atari-controller" }
  | { type: "set-atari-pokey" }
  | { type: "set-atari-hsc-enabled" }
>;

export interface AtariControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
}

/** Atari 2600/7800 uses 1-frame stride Dirty-Page XOR+lz4 Rewind (< 0.10 ms/frame). */
export const ATARI_REWIND_STRIDE_DEFAULT = 1;

export function recommendedAtariRewindStride(): number {
  return ATARI_REWIND_STRIDE_DEFAULT;
}

export function normalizeAtariModel(model: unknown): AtariModel {
  if (model === "atari2600" || model === "2600" || model === "vcs") return "atari2600";
  if (model === "atari7800" || model === "7800" || model === "prosystem") return "atari7800";
  return "auto";
}

export function normalizeAtariRegion(region: unknown): AtariRegion {
  return region === "pal" ? "pal" : "ntsc";
}

export function normalizeAtariControllerMode(mode: unknown): AtariControllerMode {
  return mode === "paddle" || mode === "proline" ? mode : "joystick";
}

export function normalizeAtariPokeyMode(mode: unknown): AtariPokeyMode {
  return mode === "off" || mode === "4000" || mode === "0450" ? mode : "auto";
}

export function normalizeAtariRuntimeConfig(
  config: Partial<AtariRuntimeConfig> | null | undefined,
): AtariRuntimeConfig {
  if (!config || typeof config !== "object") {
    return { ...DEFAULT_ATARI_RUNTIME_CONFIG };
  }
  return {
    model: normalizeAtariModel(config.model),
    region: normalizeAtariRegion(config.region),
    phosphorBlend:
      typeof config.phosphorBlend === "boolean"
        ? config.phosphorBlend
        : DEFAULT_ATARI_RUNTIME_CONFIG.phosphorBlend,
    artifactColors:
      typeof config.artifactColors === "boolean"
        ? config.artifactColors
        : DEFAULT_ATARI_RUNTIME_CONFIG.artifactColors,
    controller: normalizeAtariControllerMode(config.controller),
    pokey: normalizeAtariPokeyMode(config.pokey),
    hscEnabled:
      typeof config.hscEnabled === "boolean"
        ? config.hscEnabled
        : DEFAULT_ATARI_RUNTIME_CONFIG.hscEnabled,
  };
}

export interface AtariServerConfigPatch {
  atariModel?: AtariModel;
  atariRegion?: AtariRegion;
  atariPhosphorBlend?: boolean;
  atariArtifactColors?: boolean;
  atariController?: AtariControllerMode;
  atariPokey?: AtariPokeyMode;
  atariHsc?: boolean;
}

/**
 * Builds the locked camelCase Local Native Server `set_config` JSON payload for Atari 2600/7800:
 * `{ atariModel, atariRegion, atariPhosphorBlend, atariArtifactColors, atariController, atariPokey, atariHsc }`.
 */
export function buildAtariServerConfigPayload(
  config: AtariRuntimeConfig,
): AtariServerConfigPatch & Record<string, unknown> {
  const norm = normalizeAtariRuntimeConfig(config);
  return {
    atariModel: norm.model,
    atariRegion: norm.region,
    atariPhosphorBlend: norm.phosphorBlend,
    atariArtifactColors: norm.artifactColors,
    atariController: norm.controller,
    atariPokey: norm.pokey,
    atariHsc: norm.hscEnabled,
  };
}

export function getAtariRuntimeConfig(core: CoreInstance): AtariRuntimeConfig | undefined {
  if (core.descriptor.slug !== "atari") {
    return undefined;
  }
  return normalizeAtariRuntimeConfig(core.getAtariConfig?.());
}

export function getAtariActiveModel(core: CoreInstance): AtariActiveModel {
  return core.getAtariActiveModel?.() === "atari7800" ? "atari7800" : "atari2600";
}

/**
 * Builds an `"atari-model-updated"` worker message after mounting or ejecting
 * `ATARI_MEDIA_SLOT.CARTRIDGE`, ensuring `app-shell.ts` refreshes `atariActiveModel`
 * (e.g. `.a78` -> `"atari7800"` -> 2-button ProLine virtual pad) in `"auto"` mode.
 */
export function buildAtariModelUpdateMessageAfterMediaChange(
  core: CoreInstance,
  slotId: number,
  rewindStats?: RewindStats,
): WorkerToMainMessage | null {
  if (core.descriptor.slug !== "atari" || slotId !== ATARI_MEDIA_SLOT.CARTRIDGE) {
    return null;
  }
  const cfg = getAtariRuntimeConfig(core) ?? DEFAULT_ATARI_RUNTIME_CONFIG;
  return {
    type: "atari-model-updated",
    model: cfg.model,
    activeModel: getAtariActiveModel(core),
    displayName: core.descriptor.displayName,
    ...(rewindStats ? { rewindStats } : {}),
  };
}

export function dispatchAtariControlMessage(
  core: CoreInstance,
  msg: AtariControlMessage,
): AtariControlDispatchResult {
  const stride = recommendedAtariRewindStride();
  switch (msg.type) {
    case "set-atari-config": {
      const prev = getAtariRuntimeConfig(core);
      const normalized = normalizeAtariRuntimeConfig(msg.config);
      if (core.setAtariConfig) {
        core.setAtariConfig(normalized);
      } else {
        core.setAtariModel?.(normalized.model);
        core.setAtariRegion?.(normalized.region);
        core.setAtariVideoOptions?.(normalized.phosphorBlend, normalized.artifactColors);
        core.setAtariController?.(normalized.controller);
        core.setAtariPokey?.(normalized.pokey);
        core.setAtariHscEnabled?.(normalized.hscEnabled);
      }
      const effective = getAtariRuntimeConfig(core) ?? normalized;
      const clearRewind =
        !prev ||
        prev.model !== effective.model ||
        prev.region !== effective.region ||
        prev.pokey !== effective.pokey ||
        prev.hscEnabled !== effective.hscEnabled;
      return {
        clearRewind,
        recommendedRewindStride: stride,
        response: {
          type: "atari-config-updated",
          config: effective,
          activeModel: getAtariActiveModel(core),
          displayName: core.descriptor.displayName,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride: stride,
        },
      };
    }

    case "set-atari-model": {
      const model = normalizeAtariModel(msg.model);
      core.setAtariModel?.(model);
      const effective = getAtariRuntimeConfig(core)?.model ?? model;
      return {
        clearRewind: true,
        recommendedRewindStride: stride,
        response: {
          type: "atari-model-updated",
          model: effective,
          activeModel: getAtariActiveModel(core),
          displayName: core.descriptor.displayName,
        },
      };
    }

    case "set-atari-region": {
      const region = normalizeAtariRegion(msg.region);
      core.setAtariRegion?.(region);
      const effective = getAtariRuntimeConfig(core)?.region ?? region;
      return {
        clearRewind: true,
        recommendedRewindStride: stride,
        response: {
          type: "atari-region-updated",
          region: effective,
          displayName: core.descriptor.displayName,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
        },
      };
    }

    case "set-atari-video-options": {
      const phosphorBlend = Boolean(msg.phosphorBlend);
      const artifactColors = Boolean(msg.artifactColors);
      core.setAtariVideoOptions?.(phosphorBlend, artifactColors);
      const effective = getAtariRuntimeConfig(core);
      return {
        response: {
          type: "atari-video-options-updated",
          phosphorBlend: effective?.phosphorBlend ?? phosphorBlend,
          artifactColors: effective?.artifactColors ?? artifactColors,
        },
      };
    }

    case "set-atari-controller": {
      const controller = normalizeAtariControllerMode(msg.controller);
      core.setAtariController?.(controller);
      const effective = getAtariRuntimeConfig(core)?.controller ?? controller;
      return {
        response: {
          type: "atari-controller-updated",
          controller: effective,
        },
      };
    }

    case "set-atari-pokey": {
      const pokey = normalizeAtariPokeyMode(msg.pokey);
      core.setAtariPokey?.(pokey);
      const effective = getAtariRuntimeConfig(core)?.pokey ?? pokey;
      return {
        clearRewind: true,
        recommendedRewindStride: stride,
        response: {
          type: "atari-pokey-updated",
          pokey: effective,
        },
      };
    }

    case "set-atari-hsc-enabled": {
      const enabled = Boolean(msg.enabled);
      core.setAtariHscEnabled?.(enabled);
      const effective = getAtariRuntimeConfig(core)?.hscEnabled ?? enabled;
      return {
        clearRewind: true,
        recommendedRewindStride: stride,
        response: {
          type: "atari-hsc-enabled-updated",
          enabled: effective,
        },
      };
    }
  }
}
