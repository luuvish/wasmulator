// SPDX-License-Identifier: MIT
// Pure PSX worker control dispatcher & >64 MiB disc hot-swap helper shared by
// emulator-worker.ts and Node unit tests.

import {
  DEFAULT_PSX_RUNTIME_CONFIG,
  DEFAULT_PSX_VIDEO_OPTIONS,
  PSX_MEDIA_SLOT,
  type CoreInstance,
  type PsxRuntimeConfig,
  type PsxVideoOptions,
} from "../abi/types.js";
import {
  MemoryBlockDevice,
  type BlockBackingKind,
  type SyncBlockDevice,
  type WorkerBlockStorageBridge,
} from "../storage/block-storage.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type PsxControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-psx-region" }
  | { type: "set-psx-video-options" }
  | { type: "set-psx-controller-mode" }
>;

export interface PsxControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
}

export interface PsxDiscSwapResult {
  readonly name: string;
  readonly hostStreamed: boolean;
  readonly backing: BlockBackingKind;
  readonly byteLength: number;
}

export function normalizePsxVideoOptions(
  options: Partial<PsxVideoOptions> | null | undefined,
): PsxVideoOptions {
  if (!options || typeof options !== "object") {
    return { ...DEFAULT_PSX_VIDEO_OPTIONS };
  }
  const rawScale = options.resolutionScale;
  const resolutionScale: 1 | 2 | 3 | 4 =
    rawScale === 2 || rawScale === 3 || rawScale === 4 ? rawScale : 1;
  return {
    resolutionScale,
    pgxpEnabled:
      typeof options.pgxpEnabled === "boolean"
        ? options.pgxpEnabled
        : DEFAULT_PSX_VIDEO_OPTIONS.pgxpEnabled,
    dithering:
      typeof options.dithering === "boolean"
        ? options.dithering
        : DEFAULT_PSX_VIDEO_OPTIONS.dithering,
    trueColor24:
      typeof options.trueColor24 === "boolean"
        ? options.trueColor24
        : DEFAULT_PSX_VIDEO_OPTIONS.trueColor24,
    deinterlace: options.deinterlace === "bob" ? "bob" : "weave",
  };
}

export function getPsxRuntimeConfig(core: CoreInstance): PsxRuntimeConfig | undefined {
  if (core.descriptor.slug !== "psx") {
    return undefined;
  }
  return {
    region: core.getPsxRegion?.() ?? DEFAULT_PSX_RUNTIME_CONFIG.region,
    videoOptions: normalizePsxVideoOptions(core.getPsxVideoOptions?.()),
    controllerMode: core.getPsxControllerMode?.() ?? DEFAULT_PSX_RUNTIME_CONFIG.controllerMode,
  };
}

export function dispatchPsxControlMessage(
  core: CoreInstance,
  msg: PsxControlMessage,
): PsxControlDispatchResult {
  switch (msg.type) {
    case "set-psx-region": {
      core.setPsxRegion?.(msg.region);
      return {
        clearRewind: true,
        response: {
          type: "psx-region-updated",
          region: core.getPsxRegion?.() ?? msg.region,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
        },
      };
    }

    case "set-psx-video-options": {
      const normalized = normalizePsxVideoOptions(msg.options);
      core.setPsxVideoOptions?.(normalized);
      return {
        response: {
          type: "psx-video-options-updated",
          options: normalizePsxVideoOptions(core.getPsxVideoOptions?.() ?? normalized),
        },
      };
    }

    case "set-psx-controller-mode": {
      const mode = msg.mode === "digital" ? "digital" : "dualshock";
      core.setPsxControllerMode?.(mode);
      return {
        response: {
          type: "psx-controller-mode-updated",
          mode: core.getPsxControllerMode?.() ?? mode,
        },
      };
    }
  }
}

/**
 * Hot-swaps a large (>64 MiB) PSX CD-ROM disc (`FileReaderSyncBlockDevice` or OPFS
 * `OpfsSyncHandleBlockDevice`) into `PSX_MEDIA_SLOT.DISC` (slot 0) without resetting the
 * running machine or copying the disc into RAM.
 */
export function swapPsxDiscDevice(
  core: CoreInstance,
  blockStorage: WorkerBlockStorageBridge,
  name: string,
  device: SyncBlockDevice,
): PsxDiscSwapResult {
  blockStorage.mount(PSX_MEDIA_SLOT.DISC, device);
  const hostStreamed = Boolean(
    core.swapPsxHostDisc
      ? core.swapPsxHostDisc(name, PSX_MEDIA_SLOT.DISC, device.byteLength)
      : core.mountHostMedia?.(
          PSX_MEDIA_SLOT.DISC,
          name,
          PSX_MEDIA_SLOT.DISC,
          device.byteLength,
          false,
        ),
  );
  if (!hostStreamed) {
    const headerSample = new Uint8Array(Math.min(65536, device.byteLength));
    if (headerSample.byteLength > 0) {
      device.readSync(0, headerSample);
    }
    if (core.swapPsxDisc) {
      core.swapPsxDisc(name, headerSample, device.byteLength);
    } else {
      core.mountMedia(PSX_MEDIA_SLOT.DISC, name, headerSample, device.byteLength, false);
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
 * Hot-swaps an in-memory (<=64 MiB) PSX disc or homebrew executable without resetting RAM.
 */
export function swapPsxDiscBytes(
  core: CoreInstance,
  blockStorage: WorkerBlockStorageBridge,
  name: string,
  bytes: Uint8Array,
): PsxDiscSwapResult {
  const dev = new MemoryBlockDevice(name, bytes, false);
  blockStorage.mount(PSX_MEDIA_SLOT.DISC, dev);
  if (core.swapPsxDisc) {
    core.swapPsxDisc(name, bytes, bytes.byteLength);
  } else {
    core.mountMedia(PSX_MEDIA_SLOT.DISC, name, bytes, bytes.byteLength, false);
  }
  return {
    name,
    hostStreamed: false,
    backing: dev.kind,
    byteLength: bytes.byteLength,
  };
}
