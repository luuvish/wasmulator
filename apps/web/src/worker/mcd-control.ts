// SPDX-License-Identifier: MIT
// Pure Sega Mega-CD / Sega CD worker protocol control dispatcher, >64 MiB CD-ROM disc hot-swap
// helper, multi-file `.cue`+`.bin` bundle mounter, and LocalServer camelCase payload builder
// shared by emulator-worker.ts, app-shell.ts, and Node unit tests.

import {
  DEFAULT_MCD_RUNTIME_CONFIG,
  DEFAULT_MCD_VIDEO_OPTIONS,
  MCD_MEDIA_SLOT,
  type CoreInstance,
  type McdDeinterlaceMode,
  type McdPadMode,
  type McdRegion,
  type McdRuntimeConfig,
  type McdVideoOptions,
} from "../abi/types.js";
import {
  MemoryBlockDevice,
  type BlockBackingKind,
  type SyncBlockDevice,
  type WorkerBlockStorageBridge,
} from "../storage/block-storage.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";
import type { SaturnCueMountResult, SaturnCueTrackSource } from "./saturn-control.js";

export type McdControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-mcd-config" }
  | { type: "set-mcd-region" }
  | { type: "set-mcd-pad-mode" }
  | { type: "set-mcd-video-options" }
  | { type: "set-mcd-bram-cart-enabled" }
>;

export interface McdControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
}

export interface McdDiscSwapResult {
  readonly name: string;
  readonly hostStreamed: boolean;
  readonly backing: BlockBackingKind;
  readonly byteLength: number;
}

/** Recommended Dirty-Page XOR+lz4 rewind stride for Mega-CD (`1..=4`, default `2`). */
export const MCD_REWIND_STRIDE_DEFAULT = 2;

export function recommendedMcdRewindStride(bramCartEnabled = true): number {
  return bramCartEnabled ? 2 : 1;
}

export function normalizeMcdRegion(region: unknown): McdRegion {
  if (region === "jp" || region === "ntsc-j") return "jp";
  if (region === "us" || region === "ntsc-u") return "us";
  if (region === "eu" || region === "pal") return "eu";
  return "auto";
}

export function normalizeMcdPadMode(mode: unknown): McdPadMode {
  return mode === "3button" ? "3button" : "6button";
}

export function normalizeMcdDeinterlace(mode: unknown): McdDeinterlaceMode {
  return mode === "bob" ? "bob" : "weave";
}

export function normalizeMcdVideoOptions(
  options: Partial<McdVideoOptions> | null | undefined,
): McdVideoOptions {
  if (!options || typeof options !== "object") {
    return { ...DEFAULT_MCD_VIDEO_OPTIONS };
  }
  return {
    deinterlace: normalizeMcdDeinterlace(options.deinterlace),
    compositeBlend:
      typeof options.compositeBlend === "boolean"
        ? options.compositeBlend
        : DEFAULT_MCD_VIDEO_OPTIONS.compositeBlend,
  };
}

export function normalizeMcdRuntimeConfig(
  config: Partial<McdRuntimeConfig> | null | undefined,
): McdRuntimeConfig {
  if (!config || typeof config !== "object") {
    return {
      ...DEFAULT_MCD_RUNTIME_CONFIG,
      videoOptions: { ...DEFAULT_MCD_VIDEO_OPTIONS },
    };
  }
  return {
    region: normalizeMcdRegion(config.region),
    padMode: normalizeMcdPadMode(config.padMode),
    bramCartEnabled:
      typeof config.bramCartEnabled === "boolean"
        ? config.bramCartEnabled
        : DEFAULT_MCD_RUNTIME_CONFIG.bramCartEnabled,
    videoOptions: normalizeMcdVideoOptions(config.videoOptions),
  };
}

export interface McdServerConfigPatch {
  mcdRegion?: McdRegion;
  mcdPadMode?: McdPadMode;
  mcdDeinterlace?: McdDeinterlaceMode;
  mcdCompositeBlend?: boolean;
  mcdBramCartEnabled?: boolean;
}

/**
 * Builds the locked camelCase Local Native Server `set_config` JSON payload for Sega Mega-CD.
 */
export function buildMcdServerConfigPayload(
  config: McdRuntimeConfig,
): McdServerConfigPatch & Record<string, unknown> {
  const norm = normalizeMcdRuntimeConfig(config);
  return {
    mcdRegion: norm.region,
    mcdPadMode: norm.padMode,
    mcdDeinterlace: norm.videoOptions.deinterlace,
    mcdCompositeBlend: norm.videoOptions.compositeBlend,
    mcdBramCartEnabled: norm.bramCartEnabled,
  };
}

export function getMcdRuntimeConfig(core: CoreInstance): McdRuntimeConfig | undefined {
  if (core.descriptor.slug !== "mcd") {
    return undefined;
  }
  return normalizeMcdRuntimeConfig(core.getMcdConfig?.());
}

export function dispatchMcdControlMessage(
  core: CoreInstance,
  msg: McdControlMessage,
): McdControlDispatchResult {
  switch (msg.type) {
    case "set-mcd-config": {
      const prev = getMcdRuntimeConfig(core);
      const normalized = normalizeMcdRuntimeConfig(msg.config);
      if (core.setMcdConfig) {
        core.setMcdConfig(normalized);
      } else {
        core.setMcdRegion?.(normalized.region);
        core.setMcdPadMode?.(normalized.padMode);
        core.setMcdVideoOptions?.(normalized.videoOptions);
        core.setMcdBramCartEnabled?.(normalized.bramCartEnabled);
      }
      const effective = getMcdRuntimeConfig(core) ?? normalized;
      const clearRewind =
        !prev ||
        prev.region !== effective.region ||
        prev.bramCartEnabled !== effective.bramCartEnabled;
      const stride = recommendedMcdRewindStride(effective.bramCartEnabled);
      return {
        clearRewind,
        recommendedRewindStride: stride,
        response: {
          type: "mcd-config-updated",
          config: effective,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride: stride,
        },
      };
    }

    case "set-mcd-region": {
      const region = normalizeMcdRegion(msg.region);
      core.setMcdRegion?.(region);
      const effective = getMcdRuntimeConfig(core);
      return {
        clearRewind: true,
        response: {
          type: "mcd-region-updated",
          region: core.getMcdRegion?.() ?? effective?.region ?? region,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
        },
      };
    }

    case "set-mcd-pad-mode": {
      const mode = normalizeMcdPadMode(msg.mode);
      core.setMcdPadMode?.(mode);
      const effective = getMcdRuntimeConfig(core)?.padMode ?? mode;
      return {
        response: {
          type: "mcd-pad-mode-updated",
          mode: effective,
        },
      };
    }

    case "set-mcd-video-options": {
      const options = normalizeMcdVideoOptions(msg.options);
      core.setMcdVideoOptions?.(options);
      const effective = getMcdRuntimeConfig(core)?.videoOptions ?? options;
      return {
        response: {
          type: "mcd-video-options-updated",
          options: effective,
        },
      };
    }

    case "set-mcd-bram-cart-enabled": {
      const enabled = Boolean(msg.enabled);
      core.setMcdBramCartEnabled?.(enabled);
      const effective = getMcdRuntimeConfig(core)?.bramCartEnabled ?? enabled;
      const stride = recommendedMcdRewindStride(effective);
      return {
        clearRewind: true,
        recommendedRewindStride: stride,
        response: {
          type: "mcd-bram-cart-updated",
          enabled: effective,
          recommendedRewindStride: stride,
        },
      };
    }
  }
}

/** Hot-swaps a large (>64 MiB) Sega Mega-CD disc into `MCD_MEDIA_SLOT.DISC` (slot 0). */
export function swapMcdDiscDevice(
  core: CoreInstance,
  blockStorage: WorkerBlockStorageBridge,
  name: string,
  device: SyncBlockDevice,
): McdDiscSwapResult {
  blockStorage.mount(MCD_MEDIA_SLOT.DISC, device);
  const hostStreamed = Boolean(
    core.swapMcdHostDisc
      ? core.swapMcdHostDisc(name, MCD_MEDIA_SLOT.DISC, device.byteLength)
      : core.mountHostMedia?.(
          MCD_MEDIA_SLOT.DISC,
          name,
          MCD_MEDIA_SLOT.DISC,
          device.byteLength,
          false,
        ),
  );
  if (!hostStreamed) {
    const headerSample = new Uint8Array(Math.min(65536, device.byteLength));
    if (headerSample.byteLength > 0) {
      device.readSync(0, headerSample);
    }
    if (core.swapMcdDisc) {
      core.swapMcdDisc(name, headerSample, device.byteLength);
    } else {
      core.mountMedia(MCD_MEDIA_SLOT.DISC, name, headerSample, device.byteLength, false);
    }
  }
  return {
    name,
    hostStreamed,
    backing: device.kind,
    byteLength: device.byteLength,
  };
}

export function swapMcdDiscBytes(
  core: CoreInstance,
  blockStorage: WorkerBlockStorageBridge,
  name: string,
  bytes: Uint8Array,
): McdDiscSwapResult {
  const dev = new MemoryBlockDevice(name, bytes, false);
  blockStorage.mount(MCD_MEDIA_SLOT.DISC, dev);
  if (core.swapMcdDisc) {
    core.swapMcdDisc(name, bytes, bytes.byteLength);
  } else {
    core.mountMedia(MCD_MEDIA_SLOT.DISC, name, bytes, bytes.byteLength, false);
  }
  return {
    name,
    hostStreamed: false,
    backing: dev.kind,
    byteLength: bytes.byteLength,
  };
}

export function mountMcdCueBundle(
  core: CoreInstance,
  cueName: string,
  cueText: string,
  tracks: ReadonlyArray<{ readonly name: string; readonly bytes: Uint8Array }>,
  swap = false,
): SaturnCueMountResult {
  const hasManifestFn = swap
    ? typeof core.swapMcdCueManifest === "function" ||
      typeof core.loadMcdCueManifest === "function"
    : typeof core.loadMcdCueManifest === "function";
  if (typeof core.mountMcdCueTrack !== "function" || !hasManifestFn) {
    return {
      ok: false,
      supported: false,
      cueName,
      tracksMounted: 0,
      totalBytes: 0,
      error:
        "Active Mega-CD core does not expose multi-track .cue methods (mount_cue_track / load_cue_manifest).",
    };
  }
  if (tracks.length === 0) {
    return {
      ok: false,
      supported: true,
      cueName,
      tracksMounted: 0,
      totalBytes: 0,
      error: `Cannot mount Mega-CD .cue '${cueName}' without companion track files.`,
    };
  }
  let totalBytes = new TextEncoder().encode(cueText).byteLength;
  let tracksMounted = 0;
  try {
    for (const track of tracks) {
      if (!core.mountMcdCueTrack(track.name, track.bytes)) {
        return {
          ok: false,
          supported: false,
          cueName,
          tracksMounted,
          totalBytes,
          error: "Loaded Mega-CD WASM binary does not export mount_cue_track (rebuild with npm run build:wasm:mcd).",
        };
      }
      totalBytes += track.bytes.byteLength;
      tracksMounted++;
    }
    const mounted =
      swap && typeof core.swapMcdCueManifest === "function"
        ? core.swapMcdCueManifest(cueText)
        : core.loadMcdCueManifest?.(cueText) ?? false;
    if (!mounted) {
      return {
        ok: false,
        supported: false,
        cueName,
        tracksMounted,
        totalBytes,
        error: "Loaded Mega-CD WASM binary does not export load_cue_manifest (rebuild with npm run build:wasm:mcd).",
      };
    }
    return { ok: true, supported: true, cueName, tracksMounted, totalBytes };
  } catch (err) {
    return {
      ok: false,
      supported: true,
      cueName,
      tracksMounted,
      totalBytes,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

export async function mountMcdCueBundleAsync(
  core: CoreInstance,
  cueName: string,
  cueText: string,
  tracks: readonly SaturnCueTrackSource[],
  swap = false,
): Promise<SaturnCueMountResult> {
  const hasManifestFn = swap
    ? typeof core.swapMcdCueManifest === "function" ||
      typeof core.loadMcdCueManifest === "function"
    : typeof core.loadMcdCueManifest === "function";
  if (typeof core.mountMcdCueTrack !== "function" || !hasManifestFn) {
    return {
      ok: false,
      supported: false,
      cueName,
      tracksMounted: 0,
      totalBytes: 0,
      error:
        "Active Mega-CD core does not expose multi-track .cue methods (mount_cue_track / load_cue_manifest).",
    };
  }
  if (tracks.length === 0) {
    return {
      ok: false,
      supported: true,
      cueName,
      tracksMounted: 0,
      totalBytes: 0,
      error: `Cannot mount Mega-CD .cue '${cueName}' without companion track files.`,
    };
  }
  let totalBytes = new TextEncoder().encode(cueText).byteLength;
  let tracksMounted = 0;
  try {
    for (const track of tracks) {
      const bytes = track.bytes
        ? track.bytes
        : track.file
          ? new Uint8Array(await track.file.arrayBuffer())
          : new Uint8Array(0);
      if (!core.mountMcdCueTrack(track.name, bytes)) {
        return {
          ok: false,
          supported: false,
          cueName,
          tracksMounted,
          totalBytes,
          error: "Loaded Mega-CD WASM binary does not export mount_cue_track (rebuild with npm run build:wasm:mcd).",
        };
      }
      totalBytes += bytes.byteLength;
      tracksMounted++;
    }
    const mounted =
      swap && typeof core.swapMcdCueManifest === "function"
        ? core.swapMcdCueManifest(cueText)
        : core.loadMcdCueManifest?.(cueText) ?? false;
    if (!mounted) {
      return {
        ok: false,
        supported: false,
        cueName,
        tracksMounted,
        totalBytes,
        error: "Loaded Mega-CD WASM binary does not export load_cue_manifest (rebuild with npm run build:wasm:mcd).",
      };
    }
    return { ok: true, supported: true, cueName, tracksMounted, totalBytes };
  } catch (err) {
    return {
      ok: false,
      supported: true,
      cueName,
      tracksMounted,
      totalBytes,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}
