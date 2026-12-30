// SPDX-License-Identifier: MIT
// Pure Sega Dreamcast (DC) worker control dispatcher & >64 MiB GD-ROM disc hot-swap helper
// shared by emulator-worker.ts and Node unit tests. Manages region/cable timing (VGA 60 Hz,
// NTSC 59.94 Hz, PAL 50 Hz), PowerVR2 1x-4x internal resolution scaling, WebGPU OIT toggle,
// 2-volume Modifier Shadows toggle, 16:9 widescreen, 48x32 VMU LCD bezel toggle, and 4P Maple
// bus accessories (VMU + Jump Pack Rumble).

import {
  DC_MEDIA_SLOT,
  DEFAULT_DC_RUNTIME_CONFIG,
  DEFAULT_DC_VIDEO_OPTIONS,
  type CoreInstance,
  type Dc3dScale,
  type DcCableKind,
  type DcMaplePorts,
  type DcMapleSlotKind,
  type DcRegion,
  type DcRuntimeConfig,
  type DcVideoOptions,
} from "../abi/types.js";
import {
  MemoryBlockDevice,
  type BlockBackingKind,
  type SyncBlockDevice,
  type WorkerBlockStorageBridge,
} from "../storage/block-storage.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type DcControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-dc-config" }
  | { type: "set-dc-region" }
  | { type: "set-dc-cable" }
  | { type: "set-dc-video-options" }
  | { type: "set-dc-maple-port" }
>;

export interface DcControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
  readonly scale3d?: Dc3dScale;
}

export interface DcDiscSwapResult {
  readonly name: string;
  readonly hostStreamed: boolean;
  readonly backing: BlockBackingKind;
  readonly byteLength: number;
}

/** Recommended rewind stride for Dreamcast (16 MiB RAM + 8 MiB VRAM + 2 MiB AICA = 26 MiB; stride 6-10). */
export const DC_REWIND_STRIDE_DEFAULT = 8;

export function recommendedDcRewindStride(): number {
  return DC_REWIND_STRIDE_DEFAULT;
}

export function normalizeDcRegion(region: unknown): DcRegion {
  if (region === "ntsc-u" || region === "ntsc-j" || region === "pal") return region;
  return "auto";
}

export function normalizeDcCable(cable: unknown): DcCableKind {
  if (cable === "rgb" || cable === "composite") return cable;
  return "vga";
}

export function normalizeDcScale(scale: unknown): Dc3dScale {
  const n = Number(scale);
  if (n === 2 || n === 3 || n === 4) return n;
  return 1;
}

export function normalizeDcMapleSlot(slot: unknown): DcMapleSlotKind {
  if (slot === "vmu-only" || slot === "rumble-only" || slot === "none") return slot;
  return "vmu-rumble";
}

export function normalizeDcMaplePorts(
  ports: readonly unknown[] | null | undefined,
): DcMaplePorts {
  if (!Array.isArray(ports)) {
    return [...DEFAULT_DC_RUNTIME_CONFIG.maplePorts] as DcMaplePorts;
  }
  return [
    normalizeDcMapleSlot(ports[0]),
    normalizeDcMapleSlot(ports[1]),
    normalizeDcMapleSlot(ports[2]),
    normalizeDcMapleSlot(ports[3]),
  ];
}

export function normalizeDcVideoOptions(
  options: Partial<DcVideoOptions> | null | undefined,
): DcVideoOptions {
  if (!options || typeof options !== "object") {
    return { ...DEFAULT_DC_VIDEO_OPTIONS };
  }
  return {
    internalScale: normalizeDcScale(options.internalScale),
    oitEnabled:
      typeof options.oitEnabled === "boolean"
        ? options.oitEnabled
        : DEFAULT_DC_VIDEO_OPTIONS.oitEnabled,
    modifierVolumes:
      typeof options.modifierVolumes === "boolean"
        ? options.modifierVolumes
        : DEFAULT_DC_VIDEO_OPTIONS.modifierVolumes,
    widescreen16x9:
      typeof options.widescreen16x9 === "boolean"
        ? options.widescreen16x9
        : DEFAULT_DC_VIDEO_OPTIONS.widescreen16x9,
    showVmuLcd:
      typeof options.showVmuLcd === "boolean"
        ? options.showVmuLcd
        : DEFAULT_DC_VIDEO_OPTIONS.showVmuLcd,
  };
}

export function normalizeDcRuntimeConfig(
  config: Partial<DcRuntimeConfig> | null | undefined,
): DcRuntimeConfig {
  if (!config || typeof config !== "object") {
    return {
      ...DEFAULT_DC_RUNTIME_CONFIG,
      maplePorts: [...DEFAULT_DC_RUNTIME_CONFIG.maplePorts] as DcMaplePorts,
      videoOptions: { ...DEFAULT_DC_VIDEO_OPTIONS },
    };
  }
  return {
    region: normalizeDcRegion(config.region),
    cable: normalizeDcCable(config.cable),
    maplePorts: normalizeDcMaplePorts(config.maplePorts),
    videoOptions: normalizeDcVideoOptions(config.videoOptions),
  };
}

export function getDcRuntimeConfig(core: CoreInstance): DcRuntimeConfig | undefined {
  if (core.descriptor.slug !== "dc") {
    return undefined;
  }
  return normalizeDcRuntimeConfig(core.getDcConfig?.());
}

export function dispatchDcControlMessage(
  core: CoreInstance,
  msg: DcControlMessage,
): DcControlDispatchResult {
  switch (msg.type) {
    case "set-dc-config": {
      const prev = getDcRuntimeConfig(core);
      const normalized = normalizeDcRuntimeConfig(msg.config);
      if (core.setDcConfig) {
        core.setDcConfig(normalized);
      } else {
        core.setDcRegion?.(normalized.region);
        core.setDcCable?.(normalized.cable);
        core.setDcVideoOptions?.(normalized.videoOptions);
        for (let p = 0; p < 4; p++) {
          core.setDcMaplePort?.(p, normalized.maplePorts[p]!);
        }
      }
      const effective = getDcRuntimeConfig(core) ?? normalized;
      const clearRewind =
        !prev || prev.region !== effective.region || prev.cable !== effective.cable;
      const recommendedRewindStride = recommendedDcRewindStride();
      return {
        clearRewind,
        recommendedRewindStride,
        scale3d: effective.videoOptions.internalScale,
        response: {
          type: "dc-config-updated",
          config: effective,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride,
        },
      };
    }

    case "set-dc-region": {
      const region = normalizeDcRegion(msg.region);
      core.setDcRegion?.(region);
      const effective = getDcRuntimeConfig(core);
      return {
        clearRewind: true,
        response: {
          type: "dc-region-updated",
          region: core.getDcRegion?.() ?? effective?.region ?? region,
          cable: effective?.cable ?? DEFAULT_DC_RUNTIME_CONFIG.cable,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
        },
      };
    }

    case "set-dc-cable": {
      const cable = normalizeDcCable(msg.cable);
      core.setDcCable?.(cable);
      const effective = getDcRuntimeConfig(core) ?? {
        ...normalizeDcRuntimeConfig(null),
        cable,
      };
      return {
        clearRewind: true,
        response: {
          type: "dc-region-updated",
          region: effective.region,
          cable: effective.cable,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
        },
      };
    }

    case "set-dc-video-options": {
      const normalized = normalizeDcVideoOptions(msg.options);
      core.setDcVideoOptions?.(normalized);
      const effective = getDcRuntimeConfig(core)?.videoOptions ?? normalized;
      return {
        scale3d: effective.internalScale,
        response: {
          type: "dc-video-options-updated",
          options: effective,
        },
      };
    }

    case "set-dc-maple-port": {
      const port = Math.max(0, Math.min(3, Math.trunc(msg.port)));
      const slot = normalizeDcMapleSlot(msg.slot);
      core.setDcMaplePort?.(port, slot);
      const maplePorts =
        getDcRuntimeConfig(core)?.maplePorts ??
        (() => {
          const fallback = normalizeDcMaplePorts(null);
          fallback[port] = slot;
          return fallback;
        })();
      return {
        response: {
          type: "dc-maple-port-updated",
          port,
          slot: maplePorts[port]!,
          maplePorts,
        },
      };
    }
  }
}

/**
 * Hot-swaps a large (>64 MiB) Dreamcast GD-ROM disc (`.gdi` / `.chd` / `.cdi`) backed by
 * `FileReaderSyncBlockDevice` or OPFS `OpfsSyncHandleBlockDevice` into `DC_MEDIA_SLOT.DISC`
 * (slot 0) without resetting the running machine or copying the disc into RAM.
 */
export function swapDcDiscDevice(
  core: CoreInstance,
  blockStorage: WorkerBlockStorageBridge,
  name: string,
  device: SyncBlockDevice,
): DcDiscSwapResult {
  blockStorage.mount(DC_MEDIA_SLOT.DISC, device);
  const hostStreamed = Boolean(
    core.swapDcHostDisc
      ? core.swapDcHostDisc(name, DC_MEDIA_SLOT.DISC, device.byteLength)
      : core.mountHostMedia?.(
          DC_MEDIA_SLOT.DISC,
          name,
          DC_MEDIA_SLOT.DISC,
          device.byteLength,
          false,
        ),
  );
  if (!hostStreamed) {
    const headerSample = new Uint8Array(Math.min(65536, device.byteLength));
    if (headerSample.byteLength > 0) {
      device.readSync(0, headerSample);
    }
    if (core.swapDcDisc) {
      core.swapDcDisc(name, headerSample, device.byteLength);
    } else {
      core.mountMedia(DC_MEDIA_SLOT.DISC, name, headerSample, device.byteLength, false);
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
 * Hot-swaps an in-memory (<=64 MiB) Dreamcast disc or homebrew `.elf`/`.bin` image without resetting RAM.
 */
export function swapDcDiscBytes(
  core: CoreInstance,
  blockStorage: WorkerBlockStorageBridge,
  name: string,
  bytes: Uint8Array,
): DcDiscSwapResult {
  const dev = new MemoryBlockDevice(name, bytes, false);
  blockStorage.mount(DC_MEDIA_SLOT.DISC, dev);
  if (core.swapDcDisc) {
    core.swapDcDisc(name, bytes, bytes.byteLength);
  } else {
    core.mountMedia(DC_MEDIA_SLOT.DISC, name, bytes, bytes.byteLength, false);
  }
  return {
    name,
    hostStreamed: false,
    backing: dev.kind,
    byteLength: bytes.byteLength,
  };
}
