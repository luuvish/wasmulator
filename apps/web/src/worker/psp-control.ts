// SPDX-License-Identifier: MIT
// Pure PSP worker control dispatcher bridging 1x-4x SHADER_PSP_GU scaling, `sceUtility` modal
// requests/responses, and non-blocking WebCodecs H.264 prefetch ring buffer management.

import {
  DEFAULT_PSP_RUNTIME_CONFIG,
  type CoreInstance,
  type Psp3dScale,
  type PspMpegPrefetchStats,
  type PspRuntimeConfig,
  type PspUtilityDialogRequest,
  type PspUtilityDialogResponse,
} from "../abi/types.js";
import type { WebCodecsMpegPrefetcher } from "../media/webcodecs-mpeg.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type PspControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-psp-3d-scale" }
  | { type: "psp-utility-response" }
  | { type: "psp-mpeg-submit" }
  | { type: "psp-mpeg-reset" }
>;

export interface PspControlDispatchResult {
  readonly response?: WorkerToMainMessage;
}

export function getPspRuntimeConfig(core: CoreInstance): PspRuntimeConfig | undefined {
  if (core.descriptor.slug !== "psp") {
    return undefined;
  }
  return {
    ...DEFAULT_PSP_RUNTIME_CONFIG,
    internal3dScale: core.getPsp3dScale?.() ?? DEFAULT_PSP_RUNTIME_CONFIG.internal3dScale,
  };
}

export function pollCorePspUtilityDialog(
  core: CoreInstance,
): PspUtilityDialogRequest | null {
  if (core.descriptor.slug !== "psp") return null;
  return core.pollPspUtilityDialog?.() ?? null;
}

export function dispatchPspControlMessage(
  core: CoreInstance,
  msg: PspControlMessage,
  mpegPrefetcher?: WebCodecsMpegPrefetcher | null,
): PspControlDispatchResult {
  switch (msg.type) {
    case "set-psp-3d-scale": {
      const clamped = (Math.max(1, Math.min(4, msg.scale | 0)) as Psp3dScale);
      core.setPsp3dScale?.(clamped);
      return {
        response: {
          type: "psp-3d-scale-updated",
          scale: core.getPsp3dScale?.() ?? clamped,
        },
      };
    }
    case "psp-utility-response": {
      core.respondPspUtilityDialog?.(msg.response);
      return {
        response: {
          type: "psp-utility-ack",
          requestId: msg.response.requestId,
          status: msg.response.status,
        },
      };
    }
    case "psp-mpeg-submit": {
      const queued =
        mpegPrefetcher?.submitAccessUnit(msg.nalBytes, msg.timestampUs, msg.isKeyFrame) ?? false;
      const stats: PspMpegPrefetchStats = mpegPrefetcher?.getStats() ?? {
        mode: "fallback-silent",
        supported: false,
        configured: false,
        queuedFrames: 0,
        submittedUnits: 0,
        decodedFrames: 0,
        heldFrames: 0,
        droppedFrames: 0,
        targetLeadFrames: 2,
      };
      return {
        response: {
          type: "psp-mpeg-status",
          queued,
          stats,
        },
      };
    }
    case "psp-mpeg-reset": {
      mpegPrefetcher?.reset();
      const stats: PspMpegPrefetchStats = mpegPrefetcher?.getStats() ?? {
        mode: "fallback-silent",
        supported: false,
        configured: false,
        queuedFrames: 0,
        submittedUnits: 0,
        decodedFrames: 0,
        heldFrames: 0,
        droppedFrames: 0,
        targetLeadFrames: 2,
      };
      return {
        response: {
          type: "psp-mpeg-status",
          queued: false,
          stats,
        },
      };
    }
  }
}

export function forwardPspUtilityDialogResponse(
  core: CoreInstance,
  response: PspUtilityDialogResponse,
): void {
  core.respondPspUtilityDialog?.(response);
}
