// SPDX-License-Identifier: MIT
// Pure GBA worker control dispatcher shared by emulator-worker.ts and Node unit tests.

import {
  DEFAULT_GBA_VIDEO_OPTIONS,
  type CoreInstance,
  type GbaRuntimeConfig,
} from "../abi/types.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type GbaControlMessage = Extract<
  MainToWorkerMessage,
  { type: "set-gba-video-options" }
>;

export interface GbaControlDispatchResult {
  readonly response?: WorkerToMainMessage;
}

export function getGbaRuntimeConfig(core: CoreInstance): GbaRuntimeConfig | undefined {
  if (core.descriptor.slug !== "gba") {
    return undefined;
  }
  return {
    videoOptions: core.getGbaVideoOptions?.() ?? { ...DEFAULT_GBA_VIDEO_OPTIONS },
  };
}

/**
 * Executes a GBA worker protocol control message against a live `CoreInstance`
 * (`WasmHybridCore` or `MockCore`) and returns the typed `WorkerToMainMessage` reply.
 */
export function dispatchGbaControlMessage(
  core: CoreInstance,
  msg: GbaControlMessage,
): GbaControlDispatchResult {
  switch (msg.type) {
    case "set-gba-video-options": {
      const normalized = {
        lcdColorCorrection: Boolean(msg.options.lcdColorCorrection),
      };
      core.setGbaVideoOptions?.(normalized);
      return {
        response: {
          type: "gba-video-options-updated",
          options: core.getGbaVideoOptions?.() ?? normalized,
        },
      };
    }
  }
}
