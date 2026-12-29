// SPDX-License-Identifier: MIT
// Pure Sega Mega Drive worker protocol control dispatcher shared by emulator-worker.ts and Node unit tests.

import {
  DEFAULT_MD_RUNTIME_CONFIG,
  DEFAULT_MD_VIDEO_OPTIONS,
  type CoreInstance,
  type MdPadMode,
  type MdRegion,
  type MdRuntimeConfig,
  type MdVideoOptions,
} from "../abi/types.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type MdControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-md-region" }
  | { type: "set-md-pad-mode" }
  | { type: "set-md-video-options" }
>;

export interface MdControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
}

export function normalizeMdRegion(region: unknown): MdRegion {
  return region === "ntsc-u" || region === "ntsc-j" || region === "pal" ? region : "auto";
}

export function normalizeMdPadMode(mode: unknown): MdPadMode {
  return mode === "3button" ? "3button" : "6button";
}

export function normalizeMdVideoOptions(
  options: Partial<MdVideoOptions> | null | undefined,
): MdVideoOptions {
  if (!options || typeof options !== "object") {
    return { ...DEFAULT_MD_VIDEO_OPTIONS };
  }
  return {
    deinterlace: options.deinterlace === "bob" ? "bob" : "weave",
    compositeBlend:
      typeof options.compositeBlend === "boolean"
        ? options.compositeBlend
        : DEFAULT_MD_VIDEO_OPTIONS.compositeBlend,
    spriteLimit:
      typeof options.spriteLimit === "boolean"
        ? options.spriteLimit
        : DEFAULT_MD_VIDEO_OPTIONS.spriteLimit,
    ym2612Ladder:
      typeof options.ym2612Ladder === "boolean"
        ? options.ym2612Ladder
        : DEFAULT_MD_VIDEO_OPTIONS.ym2612Ladder,
  };
}

export function getMdRuntimeConfig(core: CoreInstance): MdRuntimeConfig | undefined {
  if (core.descriptor.slug !== "md") {
    return undefined;
  }
  return {
    region: normalizeMdRegion(core.getMdRegion?.() ?? DEFAULT_MD_RUNTIME_CONFIG.region),
    padMode: normalizeMdPadMode(core.getMdPadMode?.() ?? DEFAULT_MD_RUNTIME_CONFIG.padMode),
    videoOptions: normalizeMdVideoOptions(core.getMdVideoOptions?.()),
  };
}

/**
 * Executes a Mega Drive worker protocol control message against a live `CoreInstance`
 * (`WasmHybridCore` or `MockCore`) and returns the typed `WorkerToMainMessage` reply.
 */
export function dispatchMdControlMessage(
  core: CoreInstance,
  msg: MdControlMessage,
): MdControlDispatchResult {
  switch (msg.type) {
    case "set-md-region": {
      const norm = normalizeMdRegion(msg.region);
      core.setMdRegion?.(norm);
      return {
        clearRewind: true,
        response: {
          type: "md-region-updated",
          region: normalizeMdRegion(core.getMdRegion?.() ?? norm),
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
        },
      };
    }

    case "set-md-pad-mode": {
      const norm = normalizeMdPadMode(msg.mode);
      core.setMdPadMode?.(norm);
      return {
        response: {
          type: "md-pad-mode-updated",
          mode: normalizeMdPadMode(core.getMdPadMode?.() ?? norm),
        },
      };
    }

    case "set-md-video-options": {
      const normalized = normalizeMdVideoOptions(msg.options);
      core.setMdVideoOptions?.(normalized);
      return {
        response: {
          type: "md-video-options-updated",
          options: normalizeMdVideoOptions(core.getMdVideoOptions?.() ?? normalized),
        },
      };
    }
  }
}
