// SPDX-License-Identifier: MIT
// Pure Sega Master System / Game Gear worker protocol control dispatcher shared by
// emulator-worker.ts and Node unit tests.

import {
  DEFAULT_SMS_RUNTIME_CONFIG,
  DEFAULT_SMS_VIDEO_OPTIONS,
  type CoreInstance,
  type SmsFmMode,
  type SmsProfile,
  type SmsRuntimeConfig,
  type SmsVideoOptions,
} from "../abi/types.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type SmsControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-sms-profile" }
  | { type: "set-sms-video-options" }
>;

export interface SmsControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
}

export function normalizeSmsProfile(profile: unknown): SmsProfile {
  return profile === "sms-ntsc" ||
    profile === "sms-pal" ||
    profile === "sms-japan-fm" ||
    profile === "game-gear" ||
    profile === "sg1000"
    ? profile
    : "auto";
}

export function normalizeSmsFmMode(mode: unknown): SmsFmMode {
  return mode === "on" || mode === "off" ? mode : "auto";
}

export function normalizeSmsVideoOptions(
  options: Partial<SmsVideoOptions> | null | undefined,
): SmsVideoOptions {
  if (!options || typeof options !== "object") {
    return { ...DEFAULT_SMS_VIDEO_OPTIONS };
  }
  return {
    fmSoundUnit: normalizeSmsFmMode(
      options.fmSoundUnit ?? DEFAULT_SMS_VIDEO_OPTIONS.fmSoundUnit,
    ),
    spriteLimit:
      typeof options.spriteLimit === "boolean"
        ? options.spriteLimit
        : DEFAULT_SMS_VIDEO_OPTIONS.spriteLimit,
    ggLcdColorCorrection:
      typeof options.ggLcdColorCorrection === "boolean"
        ? options.ggLcdColorCorrection
        : DEFAULT_SMS_VIDEO_OPTIONS.ggLcdColorCorrection,
  };
}

export function getSmsRuntimeConfig(core: CoreInstance): SmsRuntimeConfig | undefined {
  if (core.descriptor.slug !== "sms") {
    return undefined;
  }
  return {
    profile: normalizeSmsProfile(core.getSmsProfile?.() ?? DEFAULT_SMS_RUNTIME_CONFIG.profile),
    videoOptions: normalizeSmsVideoOptions(core.getSmsVideoOptions?.()),
  };
}

/**
 * Executes an SMS / Game Gear worker protocol control message against a live `CoreInstance`
 * (`WasmHybridCore` or `MockCore`) and returns the typed `WorkerToMainMessage` reply.
 */
export function dispatchSmsControlMessage(
  core: CoreInstance,
  msg: SmsControlMessage,
): SmsControlDispatchResult {
  switch (msg.type) {
    case "set-sms-profile": {
      const norm = normalizeSmsProfile(msg.profile);
      core.setSmsProfile?.(norm);
      return {
        clearRewind: true,
        response: {
          type: "sms-profile-updated",
          profile: normalizeSmsProfile(core.getSmsProfile?.() ?? norm),
          displayName: core.descriptor.displayName,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
        },
      };
    }

    case "set-sms-video-options": {
      const normalized = normalizeSmsVideoOptions(msg.options);
      core.setSmsVideoOptions?.(normalized);
      return {
        response: {
          type: "sms-video-options-updated",
          options: normalizeSmsVideoOptions(core.getSmsVideoOptions?.() ?? normalized),
        },
      };
    }
  }
}
