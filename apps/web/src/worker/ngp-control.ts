// SPDX-License-Identifier: MIT
// Pure SNK Neo Geo Pocket / Color worker protocol control dispatcher and LocalServer
// camelCase payload builder shared by emulator-worker.ts, app-shell.ts, and Node unit tests.

import {
  DEFAULT_NGP_RUNTIME_CONFIG,
  type CoreInstance,
  type NgpBiosMode,
  type NgpLanguage,
  type NgpModel,
  type NgpMonoPalette,
  type NgpRuntimeConfig,
} from "../abi/types.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type NgpControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-ngp-config" }
  | { type: "set-ngp-model" }
  | { type: "set-ngp-language" }
  | { type: "set-ngp-video-options" }
  | { type: "set-ngp-bios-mode" }
>;

export interface NgpControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
}

/** Recommended 1-frame Dirty-Page XOR+lz4 rewind stride for SNK Neo Geo Pocket / Color. */
export const NGP_REWIND_STRIDE_DEFAULT = 1;

export function recommendedNgpRewindStride(): number {
  return NGP_REWIND_STRIDE_DEFAULT;
}

export function normalizeNgpModel(model: unknown): NgpModel {
  return model === "mono" || model === "color" ? model : "auto";
}

export function normalizeNgpLanguage(language: unknown): NgpLanguage {
  return language === "jp" ? "jp" : "en";
}

export function normalizeNgpMonoPalette(palette: unknown): NgpMonoPalette {
  return palette === "k1ge-green" || palette === "k1ge-amber" || palette === "k1ge-red"
    ? palette
    : "grayscale";
}

export function normalizeNgpBiosMode(mode: unknown): NgpBiosMode {
  return mode === "hle" || mode === "bios" ? mode : "auto";
}

export function normalizeNgpRuntimeConfig(
  config: Partial<NgpRuntimeConfig> | null | undefined,
): NgpRuntimeConfig {
  if (!config || typeof config !== "object") {
    return { ...DEFAULT_NGP_RUNTIME_CONFIG };
  }
  return {
    model: normalizeNgpModel(config.model),
    language: normalizeNgpLanguage(config.language),
    lcdColorCorrection:
      typeof config.lcdColorCorrection === "boolean"
        ? config.lcdColorCorrection
        : DEFAULT_NGP_RUNTIME_CONFIG.lcdColorCorrection,
    monoPalette: normalizeNgpMonoPalette(config.monoPalette),
    biosMode: normalizeNgpBiosMode(config.biosMode),
  };
}

export interface NgpServerConfigPatch {
  ngpModel?: NgpModel;
  ngpLanguage?: NgpLanguage;
  ngpLcdColorCorrection?: boolean;
  ngpMonoPalette?: NgpMonoPalette;
  ngpBiosMode?: NgpBiosMode;
}

/**
 * Builds the locked camelCase Local Native Server `set_config` JSON payload for Neo Geo Pocket / Color.
 */
export function buildNgpServerConfigPayload(
  config: NgpRuntimeConfig,
): NgpServerConfigPatch & Record<string, unknown> {
  const norm = normalizeNgpRuntimeConfig(config);
  return {
    ngpModel: norm.model,
    ngpLanguage: norm.language,
    ngpLcdColorCorrection: norm.lcdColorCorrection,
    ngpMonoPalette: norm.monoPalette,
    ngpBiosMode: norm.biosMode,
  };
}

export function getNgpRuntimeConfig(core: CoreInstance): NgpRuntimeConfig | undefined {
  if (core.descriptor.slug !== "ngp") {
    return undefined;
  }
  return normalizeNgpRuntimeConfig(core.getNgpConfig?.());
}

/**
 * Executes a Neo Geo Pocket / Color worker protocol control message against a live `CoreInstance`
 * (`WasmHybridCore` or `MockCore`) and returns the typed `WorkerToMainMessage` reply.
 */
export function dispatchNgpControlMessage(
  core: CoreInstance,
  msg: NgpControlMessage,
): NgpControlDispatchResult {
  switch (msg.type) {
    case "set-ngp-config": {
      const prev = getNgpRuntimeConfig(core);
      const normalized = normalizeNgpRuntimeConfig(msg.config);
      if (core.setNgpConfig) {
        core.setNgpConfig(normalized);
      } else {
        core.setNgpModel?.(normalized.model);
        core.setNgpLanguage?.(normalized.language);
        core.setNgpVideoOptions?.(normalized.lcdColorCorrection, normalized.monoPalette);
        core.setNgpBiosMode?.(normalized.biosMode);
      }
      const effective = getNgpRuntimeConfig(core) ?? normalized;
      const clearRewind =
        !prev ||
        prev.model !== effective.model ||
        prev.language !== effective.language ||
        prev.biosMode !== effective.biosMode;
      const recommendedRewindStride = recommendedNgpRewindStride();
      return {
        clearRewind,
        recommendedRewindStride,
        response: {
          type: "ngp-config-updated",
          config: effective,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride,
        },
      };
    }

    case "set-ngp-model": {
      const model = normalizeNgpModel(msg.model);
      core.setNgpModel?.(model);
      const effective = getNgpRuntimeConfig(core);
      return {
        clearRewind: true,
        response: {
          type: "ngp-model-updated",
          model: effective?.model ?? model,
        },
      };
    }

    case "set-ngp-language": {
      const language = normalizeNgpLanguage(msg.language);
      core.setNgpLanguage?.(language);
      const effective = getNgpRuntimeConfig(core);
      return {
        clearRewind: true,
        response: {
          type: "ngp-language-updated",
          language: effective?.language ?? language,
        },
      };
    }

    case "set-ngp-video-options": {
      const lcdColorCorrection = Boolean(msg.lcdColorCorrection);
      const monoPalette = normalizeNgpMonoPalette(msg.monoPalette);
      core.setNgpVideoOptions?.(lcdColorCorrection, monoPalette);
      const effective = getNgpRuntimeConfig(core);
      return {
        response: {
          type: "ngp-video-options-updated",
          lcdColorCorrection: effective?.lcdColorCorrection ?? lcdColorCorrection,
          monoPalette: effective?.monoPalette ?? monoPalette,
        },
      };
    }

    case "set-ngp-bios-mode": {
      const biosMode = normalizeNgpBiosMode(msg.biosMode);
      core.setNgpBiosMode?.(biosMode);
      const effective = getNgpRuntimeConfig(core);
      return {
        clearRewind: true,
        response: {
          type: "ngp-bios-mode-updated",
          biosMode: effective?.biosMode ?? biosMode,
        },
      };
    }
  }
}
