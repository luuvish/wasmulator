// SPDX-License-Identifier: MIT
// Pure Sega Saturn worker control dispatcher & >64 MiB CD-ROM disc hot-swap helper
// shared by emulator-worker.ts and Node unit tests. Manages 1x-4x VDP1 internal resolution
// scaling, Mesh Smooth Alpha vs hardware checkerboard dither toggle, Bob/Weave deinterlace,
// Cartridge Slot (Auto / None / 1 MiB RAM / 4 MiB RAM / 512 KiB Backup / 4 MiB Backup),
// Region (Auto / NTSC-J / NTSC-U / PAL), Control Pad vs 3D Control Pad mode, and WASM JIT toggle.

import {
  DEFAULT_SATURN_RUNTIME_CONFIG,
  DEFAULT_SATURN_VIDEO_OPTIONS,
  SATURN_MEDIA_SLOT,
  type CoreInstance,
  type Saturn3dScale,
  type SaturnCartSlot,
  type SaturnDeinterlaceMode,
  type SaturnPadMode,
  type SaturnRegion,
  type SaturnRuntimeConfig,
  type SaturnVideoOptions,
} from "../abi/types.js";
import {
  MemoryBlockDevice,
  type BlockBackingKind,
  type SyncBlockDevice,
  type WorkerBlockStorageBridge,
} from "../storage/block-storage.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type SaturnControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-saturn-config" }
  | { type: "set-saturn-region" }
  | { type: "set-saturn-cart-slot" }
  | { type: "set-saturn-pad-mode" }
  | { type: "set-saturn-video-options" }
  | { type: "set-saturn-wasm-jit" }
>;

export interface SaturnControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
  readonly scale3d?: Saturn3dScale;
}

export interface SaturnDiscSwapResult {
  readonly name: string;
  readonly hostStreamed: boolean;
  readonly backing: BlockBackingKind;
  readonly byteLength: number;
}

/** Recommended rewind stride for Sega Saturn (2 MiB Work RAM + 1.5 MiB VDP + 512 KiB SCSP + optional 1–4 MiB RAM cart). */
export const SATURN_REWIND_STRIDE_DEFAULT = 8;

export function recommendedSaturnRewindStride(cartSlot?: SaturnCartSlot): number {
  if (cartSlot === "ram-4m") return 10;
  if (cartSlot === "none" || cartSlot === "bup-512k" || cartSlot === "bup-4m") return 6;
  return SATURN_REWIND_STRIDE_DEFAULT;
}

export function normalizeSaturnRegion(region: unknown): SaturnRegion {
  if (region === "ntsc-j" || region === "ntsc-u" || region === "pal") return region;
  return "auto";
}

export function normalizeSaturnCartSlot(cartSlot: unknown): SaturnCartSlot {
  if (
    cartSlot === "none" ||
    cartSlot === "ram-1m" ||
    cartSlot === "ram-4m" ||
    cartSlot === "bup-512k" ||
    cartSlot === "bup-4m"
  ) {
    return cartSlot;
  }
  return "auto";
}

export function normalizeSaturnPadMode(padMode: unknown): SaturnPadMode {
  return padMode === "3d-pad" ? "3d-pad" : "standard-6btn";
}

export function normalizeSaturnScale(scale: unknown): Saturn3dScale {
  const n = Number(scale);
  if (n === 2 || n === 3 || n === 4) return n;
  return 1;
}

export function normalizeSaturnDeinterlace(mode: unknown): SaturnDeinterlaceMode {
  return mode === "bob" ? "bob" : "weave";
}

export function normalizeSaturnVideoOptions(
  options: Partial<SaturnVideoOptions> | null | undefined,
): SaturnVideoOptions {
  if (!options || typeof options !== "object") {
    return { ...DEFAULT_SATURN_VIDEO_OPTIONS };
  }
  return {
    internalScale: normalizeSaturnScale(options.internalScale),
    meshSmoothAlpha:
      typeof options.meshSmoothAlpha === "boolean"
        ? options.meshSmoothAlpha
        : DEFAULT_SATURN_VIDEO_OPTIONS.meshSmoothAlpha,
    deinterlace: normalizeSaturnDeinterlace(options.deinterlace),
  };
}

export function normalizeSaturnRuntimeConfig(
  config: Partial<SaturnRuntimeConfig> | null | undefined,
): SaturnRuntimeConfig {
  if (!config || typeof config !== "object") {
    return {
      ...DEFAULT_SATURN_RUNTIME_CONFIG,
      videoOptions: { ...DEFAULT_SATURN_VIDEO_OPTIONS },
    };
  }
  return {
    region: normalizeSaturnRegion(config.region),
    cartSlot: normalizeSaturnCartSlot(config.cartSlot),
    padMode: normalizeSaturnPadMode(config.padMode),
    useWasmJit:
      typeof config.useWasmJit === "boolean"
        ? config.useWasmJit
        : DEFAULT_SATURN_RUNTIME_CONFIG.useWasmJit,
    videoOptions: normalizeSaturnVideoOptions(config.videoOptions),
  };
}

export function getSaturnRuntimeConfig(core: CoreInstance): SaturnRuntimeConfig | undefined {
  if (core.descriptor.slug !== "saturn") {
    return undefined;
  }
  return normalizeSaturnRuntimeConfig(core.getSaturnConfig?.());
}

export function dispatchSaturnControlMessage(
  core: CoreInstance,
  msg: SaturnControlMessage,
): SaturnControlDispatchResult {
  switch (msg.type) {
    case "set-saturn-config": {
      const prev = getSaturnRuntimeConfig(core);
      const normalized = normalizeSaturnRuntimeConfig(msg.config);
      if (core.setSaturnConfig) {
        core.setSaturnConfig(normalized);
      } else {
        core.setSaturnRegion?.(normalized.region);
        core.setSaturnCartSlot?.(normalized.cartSlot);
        core.setSaturnPadMode?.(normalized.padMode);
        core.setSaturnUseWasmJit?.(normalized.useWasmJit);
        core.setSaturnVideoOptions?.(normalized.videoOptions);
      }
      const effective = getSaturnRuntimeConfig(core) ?? normalized;
      const clearRewind =
        !prev ||
        prev.region !== effective.region ||
        prev.cartSlot !== effective.cartSlot;
      const recommendedRewindStride = recommendedSaturnRewindStride(effective.cartSlot);
      return {
        clearRewind,
        recommendedRewindStride,
        scale3d: effective.videoOptions.internalScale,
        response: {
          type: "saturn-config-updated",
          config: effective,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride,
        },
      };
    }

    case "set-saturn-region": {
      const region = normalizeSaturnRegion(msg.region);
      core.setSaturnRegion?.(region);
      const effective = getSaturnRuntimeConfig(core);
      return {
        clearRewind: true,
        response: {
          type: "saturn-region-updated",
          region: core.getSaturnRegion?.() ?? effective?.region ?? region,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
        },
      };
    }

    case "set-saturn-cart-slot": {
      const cartSlot = normalizeSaturnCartSlot(msg.cartSlot);
      core.setSaturnCartSlot?.(cartSlot);
      const effectiveCart = getSaturnRuntimeConfig(core)?.cartSlot ?? cartSlot;
      const recommendedRewindStride = recommendedSaturnRewindStride(effectiveCart);
      return {
        clearRewind: true,
        recommendedRewindStride,
        response: {
          type: "saturn-cart-slot-updated",
          cartSlot: effectiveCart,
          recommendedRewindStride,
        },
      };
    }

    case "set-saturn-pad-mode": {
      const padMode = normalizeSaturnPadMode(msg.padMode);
      core.setSaturnPadMode?.(padMode);
      const effectiveMode = getSaturnRuntimeConfig(core)?.padMode ?? padMode;
      return {
        response: {
          type: "saturn-pad-mode-updated",
          padMode: effectiveMode,
        },
      };
    }

    case "set-saturn-video-options": {
      const normalized = normalizeSaturnVideoOptions(msg.options);
      core.setSaturnVideoOptions?.(normalized);
      const effective = getSaturnRuntimeConfig(core)?.videoOptions ?? normalized;
      return {
        scale3d: effective.internalScale,
        response: {
          type: "saturn-video-options-updated",
          options: effective,
        },
      };
    }

    case "set-saturn-wasm-jit": {
      const enabled = Boolean(msg.enabled);
      core.setSaturnUseWasmJit?.(enabled);
      const effective = getSaturnRuntimeConfig(core)?.useWasmJit ?? enabled;
      return {
        response: {
          type: "saturn-wasm-jit-updated",
          enabled: effective,
        },
      };
    }
  }
}

/**
 * Hot-swaps a large (>64 MiB) Sega Saturn CD-ROM disc (`.cue` / `.chd` / `.iso` / `.bin`)
 * backed by `FileReaderSyncBlockDevice` or OPFS `OpfsSyncHandleBlockDevice` into
 * `SATURN_MEDIA_SLOT.DISC` (slot 0) without resetting the running machine or copying into RAM.
 */
export function swapSaturnDiscDevice(
  core: CoreInstance,
  blockStorage: WorkerBlockStorageBridge,
  name: string,
  device: SyncBlockDevice,
): SaturnDiscSwapResult {
  blockStorage.mount(SATURN_MEDIA_SLOT.DISC, device);
  const hostStreamed = Boolean(
    core.swapSaturnHostDisc
      ? core.swapSaturnHostDisc(name, SATURN_MEDIA_SLOT.DISC, device.byteLength)
      : core.mountHostMedia?.(
          SATURN_MEDIA_SLOT.DISC,
          name,
          SATURN_MEDIA_SLOT.DISC,
          device.byteLength,
          false,
        ),
  );
  if (!hostStreamed) {
    const headerSample = new Uint8Array(Math.min(65536, device.byteLength));
    if (headerSample.byteLength > 0) {
      device.readSync(0, headerSample);
    }
    if (core.swapSaturnDisc) {
      core.swapSaturnDisc(name, headerSample, device.byteLength);
    } else {
      core.mountMedia(SATURN_MEDIA_SLOT.DISC, name, headerSample, device.byteLength, false);
    }
  }
  return {
    name,
    hostStreamed,
    backing: device.kind,
    byteLength: device.byteLength,
  };
}

/**
 * Hot-swaps an in-memory (<=64 MiB) Sega Saturn disc image without resetting RAM.
 */
export function swapSaturnDiscBytes(
  core: CoreInstance,
  blockStorage: WorkerBlockStorageBridge,
  name: string,
  bytes: Uint8Array,
): SaturnDiscSwapResult {
  const dev = new MemoryBlockDevice(name, bytes, false);
  blockStorage.mount(SATURN_MEDIA_SLOT.DISC, dev);
  if (core.swapSaturnDisc) {
    core.swapSaturnDisc(name, bytes, bytes.byteLength);
  } else {
    core.mountMedia(SATURN_MEDIA_SLOT.DISC, name, bytes, bytes.byteLength, false);
  }
  return {
    name,
    hostStreamed: false,
    backing: dev.kind,
    byteLength: bytes.byteLength,
  };
}
