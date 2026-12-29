// SPDX-License-Identifier: MIT
// Pure PC Engine / TurboGrafx-16, SuperGrafx & CD-ROM² worker protocol control dispatcher
// shared by emulator-worker.ts and Node unit tests.

import {
  DEFAULT_PCE_PAD_CONFIG,
  DEFAULT_PCE_RUNTIME_CONFIG,
  DEFAULT_PCE_VIDEO_OPTIONS,
  type CoreInstance,
  type PceHardwareProfile,
  type PceRuntimeConfig,
} from "../abi/types.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type PceControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-pce-profile" }
  | { type: "set-pce-video-options" }
  | { type: "set-pce-pad-mode" }
>;

export interface PceControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
}

/**
 * Recommends adaptive Rewind snapshot stride per docs/systems/pce.md:
 * - `1` frame stride for HuCard / SuperGrafx / standard CD-ROM²
 * - `4` frame stride for Arcade Card (2 MiB DRAM) to stay well within the 64 MiB wasm32 rewind cap.
 */
export function recommendedPceRewindStride(profile: PceHardwareProfile): number {
  return profile === "arcade-card" ? 4 : 1;
}

export function getPceRuntimeConfig(core: CoreInstance): PceRuntimeConfig | undefined {
  if (core.descriptor.slug !== "pce") {
    return undefined;
  }
  const video = core.getPceVideoOptions?.();
  const pad = core.getPcePadConfig?.();
  return {
    hardwareProfile: core.getPceProfile?.() ?? DEFAULT_PCE_RUNTIME_CONFIG.hardwareProfile,
    videoOptions: video
      ? {
          colorSpace: video.colorSpace === "composite" ? "composite" : "rgb",
          spriteLimit: Boolean(video.spriteLimit),
        }
      : { ...DEFAULT_PCE_VIDEO_OPTIONS },
    padConfig: pad
      ? {
          mode: pad.mode === "6-button" ? "6-button" : "2-button",
          turboI: Boolean(pad.turboI),
          turboII: Boolean(pad.turboII),
        }
      : { ...DEFAULT_PCE_PAD_CONFIG },
  };
}

/**
 * Executes a PCE / SuperGrafx / CD-ROM² worker protocol control message against a live
 * `CoreInstance` (`WasmHybridCore` or `MockCore`) and returns the typed `WorkerToMainMessage` reply.
 */
export function dispatchPceControlMessage(
  core: CoreInstance,
  msg: PceControlMessage,
): PceControlDispatchResult {
  switch (msg.type) {
    case "set-pce-profile": {
      core.setPceProfile?.(msg.profile);
      const activeProfile = core.getPceProfile?.() ?? msg.profile;
      const stride = recommendedPceRewindStride(activeProfile);
      return {
        clearRewind: true,
        recommendedRewindStride: stride,
        response: {
          type: "pce-profile-updated",
          profile: activeProfile,
          recommendedRewindStride: stride,
        },
      };
    }

    case "set-pce-video-options": {
      const normalized = {
        colorSpace: msg.options.colorSpace === "composite" ? ("composite" as const) : ("rgb" as const),
        spriteLimit: Boolean(msg.options.spriteLimit),
      };
      core.setPceVideoOptions?.(normalized);
      return {
        response: {
          type: "pce-video-options-updated",
          options: core.getPceVideoOptions?.() ?? normalized,
        },
      };
    }

    case "set-pce-pad-mode": {
      const normalized = {
        mode: msg.config.mode === "6-button" ? ("6-button" as const) : ("2-button" as const),
        turboI: Boolean(msg.config.turboI),
        turboII: Boolean(msg.config.turboII),
      };
      core.setPcePadConfig?.(normalized);
      return {
        response: {
          type: "pce-pad-mode-updated",
          config: core.getPcePadConfig?.() ?? normalized,
        },
      };
    }
  }
}
