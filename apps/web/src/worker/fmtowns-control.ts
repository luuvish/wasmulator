// SPDX-License-Identifier: MIT
// Pure Fujitsu FM Towns worker protocol control dispatcher, sparse CoW OPFS SCSI HDD (`WCOV`)
// persistence helpers, multi-file `.cue`+`.bin` CD-ROM bundle mounter, and LocalServer camelCase
// payload builder shared by emulator-worker.ts, app-shell.ts, and Node unit tests.

import {
  DEFAULT_FMTOWNS_RUNTIME_CONFIG,
  FMTOWNS_MEDIA_SLOT,
  FMTOWNS_RAM_MAX_MB,
  FMTOWNS_RAM_MIN_MB,
  type CoreInstance,
  type FmTownsCowStats,
  type FmTownsJitStats,
  type FmTownsMachineProfile,
  type FmTownsRuntimeConfig,
  type FmTownsScanlineMode,
} from "../abi/types.js";
import {
  MemoryBlockDevice,
  type BlockBackingKind,
  type SyncBlockDevice,
  type WorkerBlockStorageBridge,
} from "../storage/block-storage.js";
import { fmtownsCowOverlayKey, type OpfsStore } from "../storage/opfs-store.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";
import type { SaturnCueMountResult, SaturnCueTrackSource } from "./saturn-control.js";

export type FmTownsControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-fmtowns-config" }
  | { type: "set-fmtowns-profile" }
  | { type: "set-fmtowns-video-options" }
  | { type: "set-fmtowns-wasm-jit" }
  | { type: "fmtowns-import-cow-overlay" }
  | { type: "fmtowns-reset-cow-overlay" }
>;

export interface FmTownsControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
}

export interface FmTownsDiscSwapResult {
  readonly name: string;
  readonly hostStreamed: boolean;
  readonly backing: BlockBackingKind;
  readonly byteLength: number;
}

export interface FmTownsCowRestoreResult {
  readonly restored: boolean;
  readonly key: string;
  readonly overlayBytes: number;
  readonly stats: FmTownsCowStats | null;
  readonly warning?: string;
}

export interface FmTownsCowFlushResult {
  readonly flushed: boolean;
  readonly readOnlyBlocked: boolean;
  readonly key: string;
  readonly bytesWritten: number;
  readonly stats: FmTownsCowStats | null;
}

export interface FmTownsCowResetResult {
  readonly reset: boolean;
  readonly readOnlyBlocked: boolean;
  readonly key: string;
  readonly stats: FmTownsCowStats | null;
}

/** Frame polling stride (~4 Hz) for FM Towns CoW SCSI HDD & Stage 2 JIT telemetry. */
export const FMTOWNS_TELEMETRY_POLL_STRIDE = 15;

export function shouldPollFmTownsFrameTelemetry(
  stepCounter: number,
  hddDirty: boolean,
  storagePanelOpen: boolean,
): { readonly pollCow: boolean; readonly pollJit: boolean } {
  const onCadence = stepCounter % FMTOWNS_TELEMETRY_POLL_STRIDE === 0;
  return {
    pollCow: hddDirty || (storagePanelOpen && onCadence),
    pollJit: storagePanelOpen && onCadence,
  };
}

export function hasFmTownsTelemetryChanged(
  prevCow: FmTownsCowStats | null,
  nextCow: FmTownsCowStats | null,
  prevJit: FmTownsJitStats | null,
  nextJit: FmTownsJitStats | null,
): boolean {
  const cowChanged =
    prevCow?.mounted !== nextCow?.mounted ||
    prevCow?.dirtyBlocks !== nextCow?.dirtyBlocks ||
    prevCow?.totalOverlayBytes !== nextCow?.totalOverlayBytes ||
    prevCow?.baseSizeBytes !== nextCow?.baseSizeBytes;
  if (cowChanged) return true;
  return (
    prevJit?.enabled !== nextJit?.enabled ||
    prevJit?.blocksCompiled !== nextJit?.blocksCompiled ||
    prevJit?.blocksExecuted !== nextJit?.blocksExecuted ||
    prevJit?.smcInvalidations !== nextJit?.smcInvalidations ||
    prevJit?.bailouts !== nextJit?.bailouts
  );
}

export function normalizeFmTownsProfile(profile: unknown): FmTownsMachineProfile {
  return profile === "fmtowns16" || profile === "fmtowns20" ? profile : "fmtowns33";
}

export function clampFmTownsRamMb(
  ramMb: unknown,
  profile: FmTownsMachineProfile = "fmtowns33",
): number {
  const raw = typeof ramMb === "number" ? ramMb : Number(ramMb);
  const fallback =
    profile === "fmtowns16" ? 2 : profile === "fmtowns20" ? 4 : DEFAULT_FMTOWNS_RUNTIME_CONFIG.ramMb;
  const clamped = Number.isFinite(raw)
    ? Math.max(FMTOWNS_RAM_MIN_MB, Math.min(FMTOWNS_RAM_MAX_MB, Math.round(raw)))
    : fallback;
  if (profile === "fmtowns16") return Math.min(6, clamped);
  if (profile === "fmtowns20") return Math.min(10, clamped);
  return clamped;
}

export function normalizeFmTownsScanlineMode(mode: unknown): FmTownsScanlineMode {
  return mode === "15khz" || mode === "31khz" ? mode : "off";
}

export function normalizeFmTownsRuntimeConfig(
  config: Partial<FmTownsRuntimeConfig> | null | undefined,
): FmTownsRuntimeConfig {
  if (!config || typeof config !== "object") {
    return { ...DEFAULT_FMTOWNS_RUNTIME_CONFIG };
  }
  const profile = normalizeFmTownsProfile(config.profile);
  const ramMb = clampFmTownsRamMb(config.ramMb, profile);
  const scanlineMode = normalizeFmTownsScanlineMode(config.scanlineMode);
  const useWasmJit =
    typeof config.useWasmJit === "boolean"
      ? config.useWasmJit
      : DEFAULT_FMTOWNS_RUNTIME_CONFIG.useWasmJit;
  return { profile, ramMb, scanlineMode, useWasmJit };
}

/**
 * Recommends adaptive Dirty-Page XOR+lz4 Rewind stride strictly within `4..=8` per
 * `docs/systems/fmtowns.md` (2–32 MiB RAM within the 64 MiB wasm32 rewind cap).
 */
export function recommendedFmTownsRewindStride(
  profile: FmTownsMachineProfile,
  ramMb: number,
): number {
  const clamped = clampFmTownsRamMb(ramMb, profile);
  if (clamped >= 16) return 8;
  if (clamped >= 8) return 6;
  if (clamped >= 4) return 5;
  return 4;
}

export interface FmTownsServerConfigPatch {
  fmtownsProfile?: FmTownsMachineProfile;
  fmtownsRamMb?: number;
  fmtownsScanlineMode?: FmTownsScanlineMode;
}

/**
 * Builds the locked camelCase Local Native Server `set_config` JSON payload for Fujitsu FM Towns.
 * Browser-only `useWasmJit` is intentionally omitted so Local Native Server Cranelift JIT
 * remains unaffected.
 */
export function buildFmTownsServerConfigPayload(
  config: FmTownsRuntimeConfig,
): FmTownsServerConfigPatch & Record<string, unknown> {
  const norm = normalizeFmTownsRuntimeConfig(config);
  return {
    fmtownsProfile: norm.profile,
    fmtownsRamMb: norm.ramMb,
    fmtownsScanlineMode: norm.scanlineMode,
  };
}

export function getFmTownsRuntimeConfig(core: CoreInstance): FmTownsRuntimeConfig | undefined {
  if (core.descriptor.slug !== "fmtowns") {
    return undefined;
  }
  return normalizeFmTownsRuntimeConfig(core.getFmTownsConfig?.());
}

export function queryFmTownsCowStats(core: CoreInstance): FmTownsCowStats | null {
  if (core.descriptor.slug !== "fmtowns") {
    return null;
  }
  return core.getFmTownsCowStats?.() ?? null;
}

export function queryFmTownsJitStats(core: CoreInstance): FmTownsJitStats | null {
  if (core.descriptor.slug !== "fmtowns") {
    return null;
  }
  return core.getFmTownsJitStats?.() ?? null;
}

export function dispatchFmTownsControlMessage(
  core: CoreInstance,
  msg: FmTownsControlMessage,
): FmTownsControlDispatchResult {
  switch (msg.type) {
    case "fmtowns-import-cow-overlay": {
      core.importCowOverlay?.(msg.slotId, msg.bytes);
      const stats = queryFmTownsCowStats(core);
      return {
        clearRewind: true,
        ...(stats ? { response: { type: "fmtowns-cow-stats", stats } } : {}),
      };
    }

    case "fmtowns-reset-cow-overlay": {
      core.importCowOverlay?.(msg.slotId, new Uint8Array(0));
      const stats = queryFmTownsCowStats(core);
      return {
        clearRewind: true,
        ...(stats ? { response: { type: "fmtowns-cow-stats", stats } } : {}),
      };
    }

    case "set-fmtowns-config": {
      const prev = getFmTownsRuntimeConfig(core);
      const normalized = normalizeFmTownsRuntimeConfig(msg.config);
      if (core.setFmTownsConfig) {
        core.setFmTownsConfig(normalized);
      } else {
        core.setFmTownsProfile?.(normalized.profile, normalized.ramMb);
        core.setFmTownsVideoOptions?.(normalized.scanlineMode);
        core.setFmTownsUseWasmJit?.(normalized.useWasmJit);
      }
      const effective = getFmTownsRuntimeConfig(core) ?? normalized;
      const stride = recommendedFmTownsRewindStride(effective.profile, effective.ramMb);
      const clearRewind =
        !prev || prev.profile !== effective.profile || prev.ramMb !== effective.ramMb;
      return {
        clearRewind,
        recommendedRewindStride: stride,
        response: {
          type: "fmtowns-config-updated",
          config: effective,
          displayName: core.descriptor.displayName,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride: stride,
        },
      };
    }

    case "set-fmtowns-profile": {
      const prev = getFmTownsRuntimeConfig(core) ?? { ...DEFAULT_FMTOWNS_RUNTIME_CONFIG };
      const profile = normalizeFmTownsProfile(msg.profile);
      const ramMb = clampFmTownsRamMb(msg.ramMb ?? prev.ramMb, profile);
      core.setFmTownsProfile?.(profile, ramMb);
      const effective = getFmTownsRuntimeConfig(core) ?? { ...prev, profile, ramMb };
      const stride = recommendedFmTownsRewindStride(effective.profile, effective.ramMb);
      return {
        clearRewind: prev.profile !== effective.profile || prev.ramMb !== effective.ramMb,
        recommendedRewindStride: stride,
        response: {
          type: "fmtowns-config-updated",
          config: effective,
          displayName: core.descriptor.displayName,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride: stride,
        },
      };
    }

    case "set-fmtowns-video-options": {
      const scanlineMode = normalizeFmTownsScanlineMode(msg.scanlineMode);
      core.setFmTownsVideoOptions?.(scanlineMode);
      const effective = getFmTownsRuntimeConfig(core)?.scanlineMode ?? scanlineMode;
      return {
        response: {
          type: "fmtowns-video-options-updated",
          scanlineMode: effective,
        },
      };
    }

    case "set-fmtowns-wasm-jit": {
      const enabled = Boolean(msg.enabled);
      core.setFmTownsUseWasmJit?.(enabled);
      const effective = getFmTownsRuntimeConfig(core)?.useWasmJit ?? enabled;
      return {
        response: {
          type: "fmtowns-wasm-jit-updated",
          enabled: effective,
        },
      };
    }
  }
}

export async function restoreFmTownsCowOverlayFromOpfs(
  core: CoreInstance,
  opfs: OpfsStore,
  imageName: string,
  slotId: number = FMTOWNS_MEDIA_SLOT.HDD0,
): Promise<FmTownsCowRestoreResult> {
  const key = fmtownsCowOverlayKey(imageName);
  const saved = await opfs.readCowOverlay(key);
  if (saved && saved.byteLength > 0) {
    try {
      core.importCowOverlay?.(slotId, saved);
      return {
        restored: true,
        key,
        overlayBytes: saved.byteLength,
        stats: queryFmTownsCowStats(core),
      };
    } catch (err) {
      try {
        core.importCowOverlay?.(slotId, new Uint8Array(0));
      } catch {
        // Keep base SCSI HDD mounted intact
      }
      const detail = err instanceof Error ? err.message : String(err);
      return {
        restored: false,
        key,
        overlayBytes: 0,
        stats: queryFmTownsCowStats(core),
        warning: `Ignored incompatible or corrupted FM Towns CoW overlay '${key}' (${detail}); falling back to a fresh overlay.`,
      };
    }
  }
  return {
    restored: false,
    key,
    overlayBytes: 0,
    stats: queryFmTownsCowStats(core),
  };
}

export async function flushFmTownsCowOverlayToOpfs(
  core: CoreInstance,
  opfs: OpfsStore,
  imageName: string,
  readOnlyConflict = false,
  slotId: number = FMTOWNS_MEDIA_SLOT.HDD0,
): Promise<FmTownsCowFlushResult> {
  const key = fmtownsCowOverlayKey(imageName);
  if (readOnlyConflict) {
    return {
      flushed: false,
      readOnlyBlocked: true,
      key,
      bytesWritten: 0,
      stats: queryFmTownsCowStats(core),
    };
  }
  const overlayBytes = core.exportCowOverlay?.(slotId) ?? null;
  if (!overlayBytes || overlayBytes.byteLength === 0) {
    return {
      flushed: false,
      readOnlyBlocked: false,
      key,
      bytesWritten: 0,
      stats: queryFmTownsCowStats(core),
    };
  }
  await opfs.writeCowOverlay(key, overlayBytes);
  return {
    flushed: true,
    readOnlyBlocked: false,
    key,
    bytesWritten: overlayBytes.byteLength,
    stats: queryFmTownsCowStats(core),
  };
}

export async function resetFmTownsCowOverlayInOpfs(
  core: CoreInstance,
  opfs: OpfsStore,
  imageName: string,
  readOnlyConflict = false,
  slotId: number = FMTOWNS_MEDIA_SLOT.HDD0,
): Promise<FmTownsCowResetResult> {
  const key = fmtownsCowOverlayKey(imageName);
  if (readOnlyConflict) {
    return {
      reset: false,
      readOnlyBlocked: true,
      key,
      stats: queryFmTownsCowStats(core),
    };
  }
  core.importCowOverlay?.(slotId, new Uint8Array(0));
  await opfs.deleteCowOverlay(key);
  return {
    reset: true,
    readOnlyBlocked: false,
    key,
    stats: queryFmTownsCowStats(core),
  };
}

/** Hot-swaps a large (>64 MiB) FM Towns CD-ROM disc into `FMTOWNS_MEDIA_SLOT.CDROM` (slot 0). */
export function swapFmTownsDiscDevice(
  core: CoreInstance,
  blockStorage: WorkerBlockStorageBridge,
  name: string,
  device: SyncBlockDevice,
): FmTownsDiscSwapResult {
  blockStorage.mount(FMTOWNS_MEDIA_SLOT.CDROM, device);
  const hostStreamed = Boolean(
    core.swapFmTownsHostDisc
      ? core.swapFmTownsHostDisc(name, FMTOWNS_MEDIA_SLOT.CDROM, device.byteLength)
      : core.mountHostMedia?.(
          FMTOWNS_MEDIA_SLOT.CDROM,
          name,
          FMTOWNS_MEDIA_SLOT.CDROM,
          device.byteLength,
          false,
        ),
  );
  if (!hostStreamed) {
    const headerSample = new Uint8Array(Math.min(65536, device.byteLength));
    if (headerSample.byteLength > 0) {
      device.readSync(0, headerSample);
    }
    if (core.swapFmTownsDisc) {
      core.swapFmTownsDisc(name, headerSample, device.byteLength);
    } else {
      core.mountMedia(FMTOWNS_MEDIA_SLOT.CDROM, name, headerSample, device.byteLength, false);
    }
  }
  return {
    name,
    hostStreamed,
    backing: device.kind,
    byteLength: device.byteLength,
  };
}

export function swapFmTownsDiscBytes(
  core: CoreInstance,
  blockStorage: WorkerBlockStorageBridge,
  name: string,
  bytes: Uint8Array,
): FmTownsDiscSwapResult {
  const dev = new MemoryBlockDevice(name, bytes, false);
  blockStorage.mount(FMTOWNS_MEDIA_SLOT.CDROM, dev);
  if (core.swapFmTownsDisc) {
    core.swapFmTownsDisc(name, bytes, bytes.byteLength);
  } else {
    core.mountMedia(FMTOWNS_MEDIA_SLOT.CDROM, name, bytes, bytes.byteLength, false);
  }
  return {
    name,
    hostStreamed: false,
    backing: dev.kind,
    byteLength: bytes.byteLength,
  };
}

export function mountFmTownsCueBundle(
  core: CoreInstance,
  cueName: string,
  cueText: string,
  tracks: ReadonlyArray<{ readonly name: string; readonly bytes: Uint8Array }>,
  swap = false,
): SaturnCueMountResult {
  const hasManifestFn = swap
    ? typeof core.swapFmTownsCueManifest === "function" ||
      typeof core.loadFmTownsCueManifest === "function"
    : typeof core.loadFmTownsCueManifest === "function";
  if (typeof core.mountFmTownsCueTrack !== "function" || !hasManifestFn) {
    return {
      ok: false,
      supported: false,
      cueName,
      tracksMounted: 0,
      totalBytes: 0,
      error:
        "Active FM Towns core does not expose multi-track .cue methods (mount_cue_track / load_cue_manifest).",
    };
  }
  if (tracks.length === 0) {
    return {
      ok: false,
      supported: true,
      cueName,
      tracksMounted: 0,
      totalBytes: 0,
      error: `Cannot mount FM Towns .cue '${cueName}' without companion track files.`,
    };
  }
  let totalBytes = new TextEncoder().encode(cueText).byteLength;
  let tracksMounted = 0;
  try {
    for (const track of tracks) {
      if (!core.mountFmTownsCueTrack(track.name, track.bytes)) {
        return {
          ok: false,
          supported: false,
          cueName,
          tracksMounted,
          totalBytes,
          error: "Loaded FM Towns WASM binary does not export mount_cue_track.",
        };
      }
      totalBytes += track.bytes.byteLength;
      tracksMounted++;
    }
    const mounted =
      swap && typeof core.swapFmTownsCueManifest === "function"
        ? core.swapFmTownsCueManifest(cueText)
        : core.loadFmTownsCueManifest?.(cueText) ?? false;
    if (!mounted) {
      return {
        ok: false,
        supported: false,
        cueName,
        tracksMounted,
        totalBytes,
        error: "Loaded FM Towns WASM binary does not export load_cue_manifest.",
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

export async function mountFmTownsCueBundleAsync(
  core: CoreInstance,
  cueName: string,
  cueText: string,
  tracks: readonly SaturnCueTrackSource[],
  swap = false,
): Promise<SaturnCueMountResult> {
  const hasManifestFn = swap
    ? typeof core.swapFmTownsCueManifest === "function" ||
      typeof core.loadFmTownsCueManifest === "function"
    : typeof core.loadFmTownsCueManifest === "function";
  if (typeof core.mountFmTownsCueTrack !== "function" || !hasManifestFn) {
    return {
      ok: false,
      supported: false,
      cueName,
      tracksMounted: 0,
      totalBytes: 0,
      error:
        "Active FM Towns core does not expose multi-track .cue methods (mount_cue_track / load_cue_manifest).",
    };
  }
  if (tracks.length === 0) {
    return {
      ok: false,
      supported: true,
      cueName,
      tracksMounted: 0,
      totalBytes: 0,
      error: `Cannot mount FM Towns .cue '${cueName}' without companion track files.`,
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
      if (!core.mountFmTownsCueTrack(track.name, bytes)) {
        return {
          ok: false,
          supported: false,
          cueName,
          tracksMounted,
          totalBytes,
          error: "Loaded FM Towns WASM binary does not export mount_cue_track.",
        };
      }
      totalBytes += bytes.byteLength;
      tracksMounted++;
    }
    const mounted =
      swap && typeof core.swapFmTownsCueManifest === "function"
        ? core.swapFmTownsCueManifest(cueText)
        : core.loadFmTownsCueManifest?.(cueText) ?? false;
    if (!mounted) {
      return {
        ok: false,
        supported: false,
        cueName,
        tracksMounted,
        totalBytes,
        error: "Loaded FM Towns WASM binary does not export load_cue_manifest.",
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
