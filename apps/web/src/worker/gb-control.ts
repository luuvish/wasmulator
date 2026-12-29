// SPDX-License-Identifier: MIT
// Pure GB / GBC worker protocol control dispatcher shared by emulator-worker.ts and Node unit tests.

import {
  DEFAULT_GB_RUNTIME_CONFIG,
  type CoreInstance,
  type GbRuntimeConfig,
  type SystemSlug,
} from "../abi/types.js";
import {
  cloneGbDmgPalette,
  resolveGbDmgPalette,
  type CalibrationConfig,
} from "../renderer/calibration.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

/**
 * Resolves the effective host GPU renderer calibration, masking `lcdColorCorrection` to `false`
 * when a GB / GBC core already applies the CGB LCD color-correction matrix natively (preventing
 * double color correction on both OffscreenCanvas worker and main-thread fallback renderers).
 */
export function resolveRendererCalibration(
  systemSlug: SystemSlug,
  calibration: CalibrationConfig,
  handlesNativeGbColorCorrection: boolean,
  handlesNativeSmsColorCorrection = false,
): CalibrationConfig {
  if (
    ((systemSlug === "gb" && handlesNativeGbColorCorrection) ||
      (systemSlug === "sms" && handlesNativeSmsColorCorrection)) &&
    calibration.lcdColorCorrection
  ) {
    return { ...calibration, lcdColorCorrection: false };
  }
  return calibration;
}

export type GbControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-gb-profile" }
  | { type: "set-gb-dmg-palette" }
  | { type: "set-gb-color-correction" }
>;

export interface GbControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
}

export function getGbRuntimeConfig(core: CoreInstance): GbRuntimeConfig | undefined {
  if (core.descriptor.slug !== "gb") {
    return undefined;
  }
  const pal = core.getGbDmgPalette?.();
  return {
    hardwareProfile: core.getGbProfile?.() ?? DEFAULT_GB_RUNTIME_CONFIG.hardwareProfile,
    dmgPalettePreset: pal?.preset ?? DEFAULT_GB_RUNTIME_CONFIG.dmgPalettePreset,
    customDmgPalette: pal
      ? cloneGbDmgPalette(pal.colors)
      : cloneGbDmgPalette(DEFAULT_GB_RUNTIME_CONFIG.customDmgPalette),
    cgbLcdColorCorrection:
      core.getGbColorCorrection?.() ?? DEFAULT_GB_RUNTIME_CONFIG.cgbLcdColorCorrection,
    lcdDotGridShader: DEFAULT_GB_RUNTIME_CONFIG.lcdDotGridShader,
  };
}

/**
 * Executes a GB / GBC worker protocol control message against a live `CoreInstance`
 * (`WasmHybridCore` or `MockCore`) and returns the typed `WorkerToMainMessage` reply.
 */
export function dispatchGbControlMessage(
  core: CoreInstance,
  msg: GbControlMessage,
): GbControlDispatchResult {
  switch (msg.type) {
    case "set-gb-profile": {
      core.setGbProfile?.(msg.profile);
      return {
        clearRewind: true,
        response: {
          type: "gb-profile-updated",
          profile: core.getGbProfile?.() ?? msg.profile,
        },
      };
    }

    case "set-gb-dmg-palette": {
      core.setGbDmgPalette?.(msg.preset, msg.customColors);
      const active = core.getGbDmgPalette?.() ?? {
        preset: msg.preset,
        colors: resolveGbDmgPalette(msg.preset, msg.customColors),
      };
      return {
        response: {
          type: "gb-dmg-palette-updated",
          preset: active.preset,
          colors: cloneGbDmgPalette(active.colors),
        },
      };
    }

    case "set-gb-color-correction": {
      core.setGbColorCorrection?.(msg.enabled);
      return {
        response: {
          type: "gb-color-correction-updated",
          enabled: core.getGbColorCorrection?.() ?? Boolean(msg.enabled),
        },
      };
    }
  }
}
