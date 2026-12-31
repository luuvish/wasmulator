// SPDX-License-Identifier: MIT
// Pure Nintendo Virtual Boy worker protocol control dispatcher and LocalServer camelCase
// payload builder shared by emulator-worker.ts, app-shell.ts, and Node unit tests.

import {
  DEFAULT_VB_RUNTIME_CONFIG,
  type CoreInstance,
  type VbEyeSelect,
  type VbRuntimeConfig,
  type VbStereoMode,
} from "../abi/types.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type VbControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-vb-config" }
  | { type: "set-vb-stereo-mode" }
  | { type: "set-vb-eye-select" }
  | { type: "set-vb-anaglyph-ghosting" }
  | { type: "set-vb-parallax-scale" }
>;

export interface VbControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
}

/** Recommended 1-frame Dirty-Page XOR+lz4 rewind stride for Nintendo Virtual Boy. */
export const VB_REWIND_STRIDE_DEFAULT = 1;

export function recommendedVbRewindStride(): number {
  return VB_REWIND_STRIDE_DEFAULT;
}

export function normalizeVbStereoMode(mode: unknown): VbStereoMode {
  return mode === "2d-red" ||
    mode === "2d-grayscale" ||
    mode === "sbs-3d" ||
    mode === "anaglyph-red-blue"
    ? mode
    : "anaglyph-red-cyan";
}

export function normalizeVbEyeSelect(eye: unknown): VbEyeSelect {
  return eye === "right" ? "right" : "left";
}

export function normalizeVbAnaglyphGhosting(value: unknown): number {
  const n = Number(value);
  if (!Number.isFinite(n)) return DEFAULT_VB_RUNTIME_CONFIG.anaglyphGhosting;
  return Math.max(0, Math.min(100, Math.round(n)));
}

export function normalizeVbParallaxScale(value: unknown): number {
  const n = Number(value);
  if (!Number.isFinite(n)) return DEFAULT_VB_RUNTIME_CONFIG.parallaxScale;
  return Math.max(0, Math.min(200, Math.round(n)));
}

export function normalizeVbRuntimeConfig(
  config: Partial<VbRuntimeConfig> | null | undefined,
): VbRuntimeConfig {
  if (!config || typeof config !== "object") {
    return { ...DEFAULT_VB_RUNTIME_CONFIG };
  }
  return {
    stereoMode: normalizeVbStereoMode(config.stereoMode),
    eyeSelect: normalizeVbEyeSelect(config.eyeSelect),
    anaglyphGhosting: normalizeVbAnaglyphGhosting(config.anaglyphGhosting),
    parallaxScale: normalizeVbParallaxScale(config.parallaxScale),
  };
}

export interface VbServerConfigPatch {
  vbStereoMode?: VbStereoMode;
  vbEyeSelect?: VbEyeSelect;
  vbAnaglyphGhosting?: number;
  vbParallaxScale?: number;
}

/**
 * Builds the locked camelCase Local Native Server `set_config` JSON payload for Nintendo Virtual Boy.
 */
export function buildVbServerConfigPayload(
  config: VbRuntimeConfig,
): VbServerConfigPatch & Record<string, unknown> {
  const norm = normalizeVbRuntimeConfig(config);
  return {
    vbStereoMode: norm.stereoMode,
    vbEyeSelect: norm.eyeSelect,
    vbAnaglyphGhosting: norm.anaglyphGhosting,
    vbParallaxScale: norm.parallaxScale,
  };
}

export function getVbRuntimeConfig(core: CoreInstance): VbRuntimeConfig | undefined {
  if (core.descriptor.slug !== "vb") {
    return undefined;
  }
  return normalizeVbRuntimeConfig(core.getVbConfig?.());
}

/**
 * Executes a Virtual Boy worker protocol control message against a live `CoreInstance`
 * (`WasmHybridCore` or `MockCore`) and returns the typed `WorkerToMainMessage` reply.
 */
export function dispatchVbControlMessage(
  core: CoreInstance,
  msg: VbControlMessage,
): VbControlDispatchResult {
  switch (msg.type) {
    case "set-vb-config": {
      const normalized = normalizeVbRuntimeConfig(msg.config);
      if (core.setVbConfig) {
        core.setVbConfig(normalized);
      } else {
        core.setVbStereoMode?.(normalized.stereoMode);
        core.setVbEyeSelect?.(normalized.eyeSelect);
        core.setVbAnaglyphGhosting?.(normalized.anaglyphGhosting);
        core.setVbParallaxScale?.(normalized.parallaxScale);
      }
      const effective = getVbRuntimeConfig(core) ?? normalized;
      const recommendedRewindStride = recommendedVbRewindStride();
      return {
        recommendedRewindStride,
        response: {
          type: "vb-config-updated",
          config: effective,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride,
        },
      };
    }

    case "set-vb-stereo-mode": {
      const stereoMode = normalizeVbStereoMode(msg.stereoMode);
      core.setVbStereoMode?.(stereoMode);
      const effective = getVbRuntimeConfig(core);
      return {
        response: {
          type: "vb-stereo-mode-updated",
          stereoMode: effective?.stereoMode ?? stereoMode,
        },
      };
    }

    case "set-vb-eye-select": {
      const eyeSelect = normalizeVbEyeSelect(msg.eyeSelect);
      core.setVbEyeSelect?.(eyeSelect);
      const effective = getVbRuntimeConfig(core);
      return {
        response: {
          type: "vb-eye-select-updated",
          eyeSelect: effective?.eyeSelect ?? eyeSelect,
        },
      };
    }

    case "set-vb-anaglyph-ghosting": {
      const anaglyphGhosting = normalizeVbAnaglyphGhosting(msg.anaglyphGhosting);
      core.setVbAnaglyphGhosting?.(anaglyphGhosting);
      const effective = getVbRuntimeConfig(core);
      return {
        response: {
          type: "vb-anaglyph-ghosting-updated",
          anaglyphGhosting: effective?.anaglyphGhosting ?? anaglyphGhosting,
        },
      };
    }

    case "set-vb-parallax-scale": {
      const parallaxScale = normalizeVbParallaxScale(msg.parallaxScale);
      core.setVbParallaxScale?.(parallaxScale);
      const effective = getVbRuntimeConfig(core);
      return {
        response: {
          type: "vb-parallax-scale-updated",
          parallaxScale: effective?.parallaxScale ?? parallaxScale,
        },
      };
    }
  }
}
