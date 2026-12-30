// SPDX-License-Identifier: MIT
// Pure Nintendo 64 (N64) worker control dispatcher shared by emulator-worker.ts and Node unit tests.
// Manages RSP LLE/HLE mode, RDP WebGPU Compute LLE / HLE mode, 4/8 MiB Expansion Pak (with
// dynamic rewind stride tuning), NTSC/PAL region timing, VI AA/divot/gamma, 16:9 widescreen,
// 1x-4x internal resolution scaling, and 4P Controller Pak / Rumble Pak per-port configuration.

import {
  DEFAULT_N64_RUNTIME_CONFIG,
  DEFAULT_N64_VIDEO_OPTIONS,
  type CoreInstance,
  type N643dScale,
  type N64ControllerPaks,
  type N64PakKind,
  type N64RdpMode,
  type N64Region,
  type N64RspMode,
  type N64RuntimeConfig,
  type N64VideoOptions,
} from "../abi/types.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type N64ControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-n64-config" }
  | { type: "set-n64-region" }
  | { type: "set-n64-rsp-mode" }
  | { type: "set-n64-rdp-mode" }
  | { type: "set-n64-expansion-pak" }
  | { type: "set-n64-video-options" }
  | { type: "set-n64-controller-pak" }
>;

export interface N64ControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
  readonly scale3d?: N643dScale;
}

/** Recommended rewind stride for 4 MiB base RDRAM (~6 frames = 10 Hz keyframe snapshots). */
export const N64_REWIND_STRIDE_4MB = 6;
/** Recommended rewind stride for 8 MiB Expansion Pak RDRAM (~8 frames = 7.5 Hz snapshots). */
export const N64_REWIND_STRIDE_8MB = 8;

export function recommendedN64RewindStride(expansionPak: boolean): number {
  return expansionPak ? N64_REWIND_STRIDE_8MB : N64_REWIND_STRIDE_4MB;
}

export function normalizeN64PakKind(pak: unknown): N64PakKind {
  if (pak === "none" || pak === "rumble") return pak;
  return "mempak";
}

export function normalizeN64Region(region: unknown): N64Region {
  if (region === "ntsc" || region === "pal") return region;
  return "auto";
}

export function normalizeN64RspMode(mode: unknown): N64RspMode {
  return mode === "hle" ? "hle" : "lle";
}

export function normalizeN64RdpMode(mode: unknown): N64RdpMode {
  return mode === "hle" ? "hle" : "webgpu-lle";
}

export function normalizeN64Scale(scale: unknown): N643dScale {
  const n = Number(scale);
  if (n === 2 || n === 3 || n === 4) return n;
  return 1;
}

export function normalizeN64VideoOptions(
  options: Partial<N64VideoOptions> | null | undefined,
): N64VideoOptions {
  if (!options || typeof options !== "object") {
    return { ...DEFAULT_N64_VIDEO_OPTIONS };
  }
  return {
    internalScale: normalizeN64Scale(options.internalScale),
    rdpMode: normalizeN64RdpMode(options.rdpMode),
    viAaDivot:
      typeof options.viAaDivot === "boolean"
        ? options.viAaDivot
        : DEFAULT_N64_VIDEO_OPTIONS.viAaDivot,
    viGamma:
      typeof options.viGamma === "boolean"
        ? options.viGamma
        : DEFAULT_N64_VIDEO_OPTIONS.viGamma,
    widescreen16x9:
      typeof options.widescreen16x9 === "boolean"
        ? options.widescreen16x9
        : DEFAULT_N64_VIDEO_OPTIONS.widescreen16x9,
  };
}

export function normalizeN64ControllerPaks(
  paks: readonly unknown[] | null | undefined,
): N64ControllerPaks {
  if (!Array.isArray(paks)) {
    return [...DEFAULT_N64_RUNTIME_CONFIG.controllerPaks] as N64ControllerPaks;
  }
  return [
    normalizeN64PakKind(paks[0]),
    normalizeN64PakKind(paks[1]),
    normalizeN64PakKind(paks[2]),
    normalizeN64PakKind(paks[3]),
  ];
}

export function normalizeN64RuntimeConfig(
  config: Partial<N64RuntimeConfig> | null | undefined,
): N64RuntimeConfig {
  if (!config || typeof config !== "object") {
    return {
      ...DEFAULT_N64_RUNTIME_CONFIG,
      controllerPaks: [...DEFAULT_N64_RUNTIME_CONFIG.controllerPaks] as N64ControllerPaks,
      videoOptions: { ...DEFAULT_N64_VIDEO_OPTIONS },
    };
  }
  return {
    region: normalizeN64Region(config.region),
    rspMode: normalizeN64RspMode(config.rspMode),
    expansionPak:
      typeof config.expansionPak === "boolean"
        ? config.expansionPak
        : DEFAULT_N64_RUNTIME_CONFIG.expansionPak,
    controllerPaks: normalizeN64ControllerPaks(config.controllerPaks),
    videoOptions: normalizeN64VideoOptions(config.videoOptions),
  };
}

export function getN64RuntimeConfig(core: CoreInstance): N64RuntimeConfig | undefined {
  if (core.descriptor.slug !== "n64") {
    return undefined;
  }
  return normalizeN64RuntimeConfig(core.getN64Config?.());
}

export function dispatchN64ControlMessage(
  core: CoreInstance,
  msg: N64ControlMessage,
): N64ControlDispatchResult {
  switch (msg.type) {
    case "set-n64-config": {
      const prev = getN64RuntimeConfig(core);
      const normalized = normalizeN64RuntimeConfig(msg.config);
      if (core.setN64Config) {
        core.setN64Config(normalized);
      } else {
        core.setN64Region?.(normalized.region);
        core.setN64RspMode?.(normalized.rspMode);
        core.setN64RdpMode?.(normalized.videoOptions.rdpMode);
        core.setN64ExpansionPak?.(normalized.expansionPak);
        core.setN64VideoOptions?.(normalized.videoOptions);
        for (let p = 0; p < 4; p++) {
          core.setN64ControllerPak?.(p, normalized.controllerPaks[p]!);
        }
      }
      const effective = getN64RuntimeConfig(core) ?? normalized;
      const clearRewind =
        !prev ||
        prev.expansionPak !== effective.expansionPak ||
        prev.region !== effective.region;
      const recommendedRewindStride = recommendedN64RewindStride(effective.expansionPak);
      return {
        clearRewind,
        recommendedRewindStride,
        scale3d: effective.videoOptions.internalScale,
        response: {
          type: "n64-config-updated",
          config: effective,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride,
        },
      };
    }

    case "set-n64-region": {
      const region = normalizeN64Region(msg.region);
      core.setN64Region?.(region);
      return {
        clearRewind: true,
        response: {
          type: "n64-region-updated",
          region: core.getN64Region?.() ?? core.getN64Config?.().region ?? region,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
        },
      };
    }

    case "set-n64-rsp-mode": {
      const mode = normalizeN64RspMode(msg.mode);
      core.setN64RspMode?.(mode);
      const effective = getN64RuntimeConfig(core) ?? {
        ...normalizeN64RuntimeConfig(null),
        rspMode: mode,
      };
      const recommendedRewindStride = recommendedN64RewindStride(effective.expansionPak);
      return {
        response: {
          type: "n64-config-updated",
          config: effective,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride,
        },
      };
    }

    case "set-n64-rdp-mode": {
      const mode = normalizeN64RdpMode(msg.mode);
      core.setN64RdpMode?.(mode);
      const effective = getN64RuntimeConfig(core) ?? {
        ...normalizeN64RuntimeConfig(null),
        videoOptions: { ...DEFAULT_N64_VIDEO_OPTIONS, rdpMode: mode },
      };
      const recommendedRewindStride = recommendedN64RewindStride(effective.expansionPak);
      return {
        response: {
          type: "n64-config-updated",
          config: effective,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride,
        },
      };
    }

    case "set-n64-expansion-pak": {
      const enabled = Boolean(msg.enabled);
      core.setN64ExpansionPak?.(enabled);
      const effective = getN64RuntimeConfig(core) ?? {
        ...normalizeN64RuntimeConfig(null),
        expansionPak: enabled,
      };
      const recommendedRewindStride = recommendedN64RewindStride(effective.expansionPak);
      return {
        clearRewind: true,
        recommendedRewindStride,
        response: {
          type: "n64-config-updated",
          config: effective,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride,
        },
      };
    }

    case "set-n64-video-options": {
      const normalized = normalizeN64VideoOptions(msg.options);
      core.setN64VideoOptions?.(normalized);
      const effective = getN64RuntimeConfig(core)?.videoOptions ?? normalized;
      return {
        scale3d: effective.internalScale,
        response: {
          type: "n64-video-options-updated",
          options: effective,
        },
      };
    }

    case "set-n64-controller-pak": {
      const port = Math.max(0, Math.min(3, Math.trunc(msg.port)));
      const pak = normalizeN64PakKind(msg.pak);
      core.setN64ControllerPak?.(port, pak);
      const controllerPaks =
        getN64RuntimeConfig(core)?.controllerPaks ??
        (() => {
          const fallback = normalizeN64ControllerPaks(null);
          fallback[port] = pak;
          return fallback;
        })();
      return {
        response: {
          type: "n64-controller-pak-updated",
          port,
          pak: controllerPaks[port]!,
          controllerPaks,
        },
      };
    }
  }
}
