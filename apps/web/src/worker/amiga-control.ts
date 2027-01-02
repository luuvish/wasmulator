// SPDX-License-Identifier: MIT
// Pure Commodore Amiga 500/1200 worker protocol control dispatcher, sparse CoW OPFS HDD
// (`WCOV`) persistence helpers, adaptive rewind stride recommender, and LocalServer camelCase
// payload builder shared by emulator-worker.ts, app-shell.ts, and Node unit tests.

import {
  AMIGA_MEDIA_SLOT,
  DEFAULT_AMIGA_A1200_CONFIG,
  DEFAULT_AMIGA_A500_CONFIG,
  DEFAULT_AMIGA_RUNTIME_CONFIG,
  type AmigaAudioFilterMode,
  type AmigaChipRamKb,
  type AmigaCowStats,
  type AmigaDeinterlaceMode,
  type AmigaFastRamMb,
  type AmigaModel,
  type AmigaRegion,
  type AmigaRuntimeConfig,
  type AmigaSlowRamKb,
  type CoreInstance,
} from "../abi/types.js";
import { amigaCowOverlayKey, type OpfsStore } from "../storage/opfs-store.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type AmigaControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-amiga-config" }
  | { type: "set-amiga-model" }
  | { type: "set-amiga-region" }
  | { type: "set-amiga-video-options" }
  | { type: "set-amiga-audio-options" }
  | { type: "set-amiga-floppy-turbo" }
  | { type: "set-amiga-cd32-pad" }
  | { type: "amiga-import-cow-overlay" }
  | { type: "amiga-reset-cow-overlay" }
>;

export interface AmigaControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
}

export interface AmigaCowRestoreResult {
  readonly restored: boolean;
  readonly key: string;
  readonly overlayBytes: number;
  readonly stats: AmigaCowStats | null;
  readonly warning?: string;
}

export interface AmigaCowFlushResult {
  readonly flushed: boolean;
  readonly readOnlyBlocked: boolean;
  readonly key: string;
  readonly bytesWritten: number;
  readonly stats: AmigaCowStats | null;
}

export interface AmigaCowResetResult {
  readonly reset: boolean;
  readonly readOnlyBlocked: boolean;
  readonly key: string;
  readonly stats: AmigaCowStats | null;
}

/** Frame polling stride (~4 Hz) for Amiga CoW `.hdf` HDD telemetry. */
export const AMIGA_TELEMETRY_POLL_STRIDE = 15;

export function shouldPollAmigaFrameTelemetry(
  stepCounter: number,
  hddDirty: boolean,
  storagePanelOpen: boolean,
): { readonly pollCow: boolean } {
  const onCadence = stepCounter % AMIGA_TELEMETRY_POLL_STRIDE === 0;
  return {
    pollCow: hddDirty || (storagePanelOpen && onCadence),
  };
}

export function hasAmigaTelemetryChanged(
  prevCow: AmigaCowStats | null,
  nextCow: AmigaCowStats | null,
): boolean {
  return (
    prevCow?.mounted !== nextCow?.mounted ||
    prevCow?.dirtyBlocks !== nextCow?.dirtyBlocks ||
    prevCow?.totalOverlayBytes !== nextCow?.totalOverlayBytes ||
    prevCow?.baseSizeBytes !== nextCow?.baseSizeBytes
  );
}

export function normalizeAmigaModel(model: unknown): AmigaModel {
  return model === "a1200" ? "a1200" : "a500";
}

export function normalizeAmigaRegion(region: unknown): AmigaRegion {
  return region === "ntsc" ? "ntsc" : "pal";
}

export function normalizeAmigaChipRamKb(
  chipRamKb: unknown,
  model: AmigaModel = "a500",
): AmigaChipRamKb {
  const raw = typeof chipRamKb === "number" ? chipRamKb : Number(chipRamKb);
  if (model === "a1200") {
    return 2048;
  }
  if (raw === 1024 || raw === 2048 || raw === 512) {
    return raw;
  }
  return DEFAULT_AMIGA_A500_CONFIG.chipRamKb;
}

export function normalizeAmigaSlowRamKb(
  slowRamKb: unknown,
  model: AmigaModel = "a500",
): AmigaSlowRamKb {
  if (model === "a1200") {
    return 0;
  }
  const raw = typeof slowRamKb === "number" ? slowRamKb : Number(slowRamKb);
  if (raw === 0 || raw === 512) {
    return raw;
  }
  return DEFAULT_AMIGA_A500_CONFIG.slowRamKb;
}

export function normalizeAmigaFastRamMb(
  fastRamMb: unknown,
  model: AmigaModel = "a500",
): AmigaFastRamMb {
  const raw = typeof fastRamMb === "number" ? fastRamMb : Number(fastRamMb);
  if (raw === 0 || raw === 2 || raw === 4 || raw === 8) {
    return raw;
  }
  return model === "a1200"
    ? DEFAULT_AMIGA_A1200_CONFIG.fastRamMb
    : DEFAULT_AMIGA_A500_CONFIG.fastRamMb;
}

export function normalizeAmigaDeinterlace(mode: unknown): AmigaDeinterlaceMode {
  return mode === "bob" ? "bob" : "weave";
}

export function normalizeAmigaAudioFilter(mode: unknown): AmigaAudioFilterMode {
  return mode === "on" || mode === "off" ? mode : "auto";
}

export function clampAmigaStereoSeparation(value: unknown): number {
  const raw = typeof value === "number" ? value : Number(value);
  if (!Number.isFinite(raw)) {
    return DEFAULT_AMIGA_RUNTIME_CONFIG.stereoSeparation;
  }
  return Math.max(0, Math.min(100, Math.round(raw)));
}

/** Returns canonical model defaults (`a500`: 512K Chip / 512K Slow / 0M Fast; `a1200`: 2048K Chip / 0K Slow / 4M Fast). */
export function defaultAmigaConfigForModel(model: AmigaModel): AmigaRuntimeConfig {
  return model === "a1200"
    ? { ...DEFAULT_AMIGA_A1200_CONFIG }
    : { ...DEFAULT_AMIGA_A500_CONFIG };
}

export function normalizeAmigaRuntimeConfig(
  config: Partial<AmigaRuntimeConfig> | null | undefined,
): AmigaRuntimeConfig {
  if (!config || typeof config !== "object") {
    return { ...DEFAULT_AMIGA_RUNTIME_CONFIG };
  }
  const model = normalizeAmigaModel(config.model);
  const defaults = defaultAmigaConfigForModel(model);
  const region = normalizeAmigaRegion(config.region);
  const chipRamKb =
    config.chipRamKb !== undefined
      ? normalizeAmigaChipRamKb(config.chipRamKb, model)
      : defaults.chipRamKb;
  const slowRamKb =
    config.slowRamKb !== undefined
      ? normalizeAmigaSlowRamKb(config.slowRamKb, model)
      : defaults.slowRamKb;
  const fastRamMb =
    config.fastRamMb !== undefined
      ? normalizeAmigaFastRamMb(config.fastRamMb, model)
      : defaults.fastRamMb;
  const deinterlace = normalizeAmigaDeinterlace(config.deinterlace);
  const audioFilter = normalizeAmigaAudioFilter(config.audioFilter);
  const stereoSeparation =
    config.stereoSeparation !== undefined
      ? clampAmigaStereoSeparation(config.stereoSeparation)
      : defaults.stereoSeparation;
  const floppyTurbo =
    typeof config.floppyTurbo === "boolean" ? config.floppyTurbo : defaults.floppyTurbo;
  const cd32Pad = typeof config.cd32Pad === "boolean" ? config.cd32Pad : defaults.cd32Pad;
  return {
    model,
    region,
    chipRamKb,
    slowRamKb,
    fastRamMb,
    deinterlace,
    audioFilter,
    stereoSeparation,
    floppyTurbo,
    cd32Pad,
  };
}

/**
 * Recommends adaptive Dirty-Page XOR+lz4 Rewind stride per `docs/systems/amiga.md`:
 * - A500 OCS/ECS: stride `1..=4`
 * - A1200 AGA: stride `4..=6` (within the 64 MiB wasm32 rewind cap).
 */
export function recommendedAmigaRewindStride(
  model: AmigaModel,
  chipRamKb: number,
  slowRamKb: number,
  fastRamMb: number,
): number {
  const totalMb = (chipRamKb + slowRamKb) / 1024 + fastRamMb;
  if (model === "a1200") {
    if (totalMb >= 8) return 6;
    if (totalMb >= 4) return 5;
    return 4;
  }
  if (totalMb >= 6) return 4;
  if (totalMb >= 3) return 3;
  if (totalMb > 1) return 2;
  return 1;
}

export interface AmigaServerConfigPatch {
  amigaModel?: AmigaModel;
  amigaRegion?: AmigaRegion;
  amigaChipRamKb?: AmigaChipRamKb;
  amigaSlowRamKb?: AmigaSlowRamKb;
  amigaFastRamMb?: AmigaFastRamMb;
  amigaDeinterlace?: AmigaDeinterlaceMode;
  amigaAudioFilter?: AmigaAudioFilterMode;
  amigaStereoSep?: number;
  amigaFloppyTurbo?: boolean;
  amigaCd32Pad?: boolean;
}

/**
 * Builds the locked camelCase Local Native Server `set_config` JSON payload for Commodore Amiga:
 * `{ amigaModel, amigaRegion, amigaChipRamKb, amigaSlowRamKb, amigaFastRamMb,
 *    amigaDeinterlace, amigaAudioFilter, amigaStereoSep, amigaFloppyTurbo, amigaCd32Pad }`.
 */
export function buildAmigaServerConfigPayload(
  config: AmigaRuntimeConfig,
): AmigaServerConfigPatch & Record<string, unknown> {
  const norm = normalizeAmigaRuntimeConfig(config);
  return {
    amigaModel: norm.model,
    amigaRegion: norm.region,
    amigaChipRamKb: norm.chipRamKb,
    amigaSlowRamKb: norm.slowRamKb,
    amigaFastRamMb: norm.fastRamMb,
    amigaDeinterlace: norm.deinterlace,
    amigaAudioFilter: norm.audioFilter,
    amigaStereoSep: norm.stereoSeparation,
    amigaFloppyTurbo: norm.floppyTurbo,
    amigaCd32Pad: norm.cd32Pad,
  };
}

export function getAmigaRuntimeConfig(core: CoreInstance): AmigaRuntimeConfig | undefined {
  if (core.descriptor.slug !== "amiga") {
    return undefined;
  }
  return normalizeAmigaRuntimeConfig(core.getAmigaConfig?.());
}

export function queryAmigaCowStats(core: CoreInstance): AmigaCowStats | null {
  if (core.descriptor.slug !== "amiga") {
    return null;
  }
  return core.getAmigaCowStats?.() ?? null;
}

export function dispatchAmigaControlMessage(
  core: CoreInstance,
  msg: AmigaControlMessage,
): AmigaControlDispatchResult {
  switch (msg.type) {
    case "amiga-import-cow-overlay": {
      core.importCowOverlay?.(msg.slotId, msg.bytes);
      const stats = queryAmigaCowStats(core);
      return {
        clearRewind: true,
        ...(stats ? { response: { type: "amiga-cow-stats", stats } } : {}),
      };
    }

    case "amiga-reset-cow-overlay": {
      core.importCowOverlay?.(msg.slotId, new Uint8Array(0));
      const stats = queryAmigaCowStats(core);
      return {
        clearRewind: true,
        ...(stats ? { response: { type: "amiga-cow-stats", stats } } : {}),
      };
    }

    case "set-amiga-config": {
      const prev = getAmigaRuntimeConfig(core);
      const normalized = normalizeAmigaRuntimeConfig(msg.config);
      if (core.setAmigaConfig) {
        core.setAmigaConfig(normalized);
      } else {
        core.setAmigaModel?.(
          normalized.model,
          normalized.chipRamKb,
          normalized.slowRamKb,
          normalized.fastRamMb,
        );
        core.setAmigaRegion?.(normalized.region);
        core.setAmigaVideoOptions?.(normalized.deinterlace);
        core.setAmigaAudioOptions?.(normalized.audioFilter, normalized.stereoSeparation);
        core.setAmigaFloppyTurbo?.(normalized.floppyTurbo);
        core.setAmigaCd32Pad?.(normalized.cd32Pad);
      }
      const effective = getAmigaRuntimeConfig(core) ?? normalized;
      const stride = recommendedAmigaRewindStride(
        effective.model,
        effective.chipRamKb,
        effective.slowRamKb,
        effective.fastRamMb,
      );
      const clearRewind =
        !prev ||
        prev.model !== effective.model ||
        prev.region !== effective.region ||
        prev.chipRamKb !== effective.chipRamKb ||
        prev.slowRamKb !== effective.slowRamKb ||
        prev.fastRamMb !== effective.fastRamMb;
      return {
        clearRewind,
        recommendedRewindStride: stride,
        response: {
          type: "amiga-config-updated",
          config: effective,
          displayName: core.descriptor.displayName,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride: stride,
        },
      };
    }

    case "set-amiga-model": {
      const prev = getAmigaRuntimeConfig(core) ?? { ...DEFAULT_AMIGA_RUNTIME_CONFIG };
      const model = normalizeAmigaModel(msg.model);
      const modelChanged = prev.model !== model;
      const defaults = defaultAmigaConfigForModel(model);
      const chipRamKb = normalizeAmigaChipRamKb(
        msg.chipRamKb ?? (modelChanged ? defaults.chipRamKb : prev.chipRamKb),
        model,
      );
      const slowRamKb = normalizeAmigaSlowRamKb(
        msg.slowRamKb ?? (modelChanged ? defaults.slowRamKb : prev.slowRamKb),
        model,
      );
      const fastRamMb = normalizeAmigaFastRamMb(
        msg.fastRamMb ?? (modelChanged ? defaults.fastRamMb : prev.fastRamMb),
        model,
      );
      core.setAmigaModel?.(model, chipRamKb, slowRamKb, fastRamMb);
      const effective = getAmigaRuntimeConfig(core) ?? {
        ...prev,
        model,
        chipRamKb,
        slowRamKb,
        fastRamMb,
      };
      const stride = recommendedAmigaRewindStride(
        effective.model,
        effective.chipRamKb,
        effective.slowRamKb,
        effective.fastRamMb,
      );
      return {
        clearRewind:
          prev.model !== effective.model ||
          prev.chipRamKb !== effective.chipRamKb ||
          prev.slowRamKb !== effective.slowRamKb ||
          prev.fastRamMb !== effective.fastRamMb,
        recommendedRewindStride: stride,
        response: {
          type: "amiga-config-updated",
          config: effective,
          displayName: core.descriptor.displayName,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride: stride,
        },
      };
    }

    case "set-amiga-region": {
      const region = normalizeAmigaRegion(msg.region);
      core.setAmigaRegion?.(region);
      const effective = getAmigaRuntimeConfig(core)?.region ?? region;
      return {
        clearRewind: true,
        response: {
          type: "amiga-region-updated",
          region: effective,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
        },
      };
    }

    case "set-amiga-video-options": {
      const deinterlace = normalizeAmigaDeinterlace(msg.deinterlace);
      core.setAmigaVideoOptions?.(deinterlace);
      const effective = getAmigaRuntimeConfig(core)?.deinterlace ?? deinterlace;
      return {
        response: {
          type: "amiga-video-options-updated",
          deinterlace: effective,
        },
      };
    }

    case "set-amiga-audio-options": {
      const audioFilter = normalizeAmigaAudioFilter(msg.audioFilter);
      const stereoSeparation = clampAmigaStereoSeparation(msg.stereoSeparation);
      core.setAmigaAudioOptions?.(audioFilter, stereoSeparation);
      const effective = getAmigaRuntimeConfig(core);
      return {
        response: {
          type: "amiga-audio-options-updated",
          audioFilter: effective?.audioFilter ?? audioFilter,
          stereoSeparation: effective?.stereoSeparation ?? stereoSeparation,
        },
      };
    }

    case "set-amiga-floppy-turbo": {
      const enabled = Boolean(msg.enabled);
      core.setAmigaFloppyTurbo?.(enabled);
      const effective = getAmigaRuntimeConfig(core)?.floppyTurbo ?? enabled;
      return {
        response: {
          type: "amiga-floppy-turbo-updated",
          enabled: effective,
        },
      };
    }

    case "set-amiga-cd32-pad": {
      const enabled = Boolean(msg.enabled);
      core.setAmigaCd32Pad?.(enabled);
      const effective = getAmigaRuntimeConfig(core)?.cd32Pad ?? enabled;
      return {
        response: {
          type: "amiga-cd32-pad-updated",
          enabled: effective,
        },
      };
    }
  }
}

/**
 * Restores a persisted sparse `WCOV` Copy-on-Write Amiga `.hdf` HDD overlay from OPFS into
 * `AMIGA_MEDIA_SLOT.HDF0` (`slotId = 4`) without duplicating the immutable base image.
 */
export async function restoreAmigaCowOverlayFromOpfs(
  core: CoreInstance,
  opfs: OpfsStore,
  imageName: string,
  slotId: number = AMIGA_MEDIA_SLOT.HDF0,
): Promise<AmigaCowRestoreResult> {
  const key = amigaCowOverlayKey(imageName);
  const saved = await opfs.readCowOverlay(key);
  if (saved && saved.byteLength > 0) {
    try {
      core.importCowOverlay?.(slotId, saved);
      return {
        restored: true,
        key,
        overlayBytes: saved.byteLength,
        stats: queryAmigaCowStats(core),
      };
    } catch (err) {
      try {
        core.importCowOverlay?.(slotId, new Uint8Array(0));
      } catch {
        // Keep base HDD mounted intact
      }
      const detail = err instanceof Error ? err.message : String(err);
      return {
        restored: false,
        key,
        overlayBytes: 0,
        stats: queryAmigaCowStats(core),
        warning: `Ignored incompatible or corrupted Amiga CoW overlay '${key}' (${detail}); falling back to a fresh overlay.`,
      };
    }
  }
  return {
    restored: false,
    key,
    overlayBytes: 0,
    stats: queryAmigaCowStats(core),
  };
}

export async function flushAmigaCowOverlayToOpfs(
  core: CoreInstance,
  opfs: OpfsStore,
  imageName: string,
  readOnlyConflict = false,
  slotId: number = AMIGA_MEDIA_SLOT.HDF0,
): Promise<AmigaCowFlushResult> {
  const key = amigaCowOverlayKey(imageName);
  if (readOnlyConflict) {
    return {
      flushed: false,
      readOnlyBlocked: true,
      key,
      bytesWritten: 0,
      stats: queryAmigaCowStats(core),
    };
  }
  const overlayBytes = core.exportCowOverlay?.(slotId) ?? null;
  if (!overlayBytes || overlayBytes.byteLength === 0) {
    return {
      flushed: false,
      readOnlyBlocked: false,
      key,
      bytesWritten: 0,
      stats: queryAmigaCowStats(core),
    };
  }
  await opfs.writeCowOverlay(key, overlayBytes);
  return {
    flushed: true,
    readOnlyBlocked: false,
    key,
    bytesWritten: overlayBytes.byteLength,
    stats: queryAmigaCowStats(core),
  };
}

export async function resetAmigaCowOverlayInOpfs(
  core: CoreInstance,
  opfs: OpfsStore,
  imageName: string,
  readOnlyConflict = false,
  slotId: number = AMIGA_MEDIA_SLOT.HDF0,
): Promise<AmigaCowResetResult> {
  const key = amigaCowOverlayKey(imageName);
  if (readOnlyConflict) {
    return {
      reset: false,
      readOnlyBlocked: true,
      key,
      stats: queryAmigaCowStats(core),
    };
  }
  core.importCowOverlay?.(slotId, new Uint8Array(0));
  await opfs.deleteCowOverlay(key);
  return {
    reset: true,
    readOnlyBlocked: false,
    key,
    stats: queryAmigaCowStats(core),
  };
}
