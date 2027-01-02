// SPDX-License-Identifier: MIT
// Pure IBM PC / MS-DOS worker protocol control dispatcher, sparse CoW OPFS IDE HDD (`WCOV`)
// persistence helpers, multi-file `.cue`+`.bin` CD-ROM bundle mounter, and LocalServer camelCase
// payload builder shared by emulator-worker.ts, app-shell.ts, and Node unit tests.

import {
  DEFAULT_DOS_RUNTIME_CONFIG,
  DOS_MEDIA_SLOT,
  DOS_RAM_MAX_MB,
  DOS_RAM_MIN_MB,
  type CoreInstance,
  type DosCowStats,
  type DosJitStats,
  type DosMachineProfile,
  type DosRuntimeConfig,
} from "../abi/types.js";
import {
  MemoryBlockDevice,
  type BlockBackingKind,
  type SyncBlockDevice,
  type WorkerBlockStorageBridge,
} from "../storage/block-storage.js";
import { dosCowOverlayKey, type OpfsStore } from "../storage/opfs-store.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";
import type { SaturnCueMountResult, SaturnCueTrackSource } from "./saturn-control.js";

export type DosControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-dos-config" }
  | { type: "set-dos-profile" }
  | { type: "set-dos-video-options" }
  | { type: "set-dos-wasm-jit" }
  | { type: "dos-import-cow-overlay" }
  | { type: "dos-reset-cow-overlay" }
>;

export interface DosControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
}

export interface DosDiscSwapResult {
  readonly name: string;
  readonly hostStreamed: boolean;
  readonly backing: BlockBackingKind;
  readonly byteLength: number;
}

export interface DosCowRestoreResult {
  readonly restored: boolean;
  readonly key: string;
  readonly overlayBytes: number;
  readonly stats: DosCowStats | null;
  readonly warning?: string;
}

export interface DosCowFlushResult {
  readonly flushed: boolean;
  readonly readOnlyBlocked: boolean;
  readonly key: string;
  readonly bytesWritten: number;
  readonly stats: DosCowStats | null;
}

export interface DosCowResetResult {
  readonly reset: boolean;
  readonly readOnlyBlocked: boolean;
  readonly key: string;
  readonly stats: DosCowStats | null;
}

/** Frame polling stride (~4 Hz) for DOS CoW HDD & Stage 2 JIT telemetry. */
export const DOS_TELEMETRY_POLL_STRIDE = 15;

export function shouldPollDosFrameTelemetry(
  stepCounter: number,
  hddDirty: boolean,
  storagePanelOpen: boolean,
): { readonly pollCow: boolean; readonly pollJit: boolean } {
  const onCadence = stepCounter % DOS_TELEMETRY_POLL_STRIDE === 0;
  return {
    pollCow: hddDirty || (storagePanelOpen && onCadence),
    pollJit: storagePanelOpen && onCadence,
  };
}

export function hasDosTelemetryChanged(
  prevCow: DosCowStats | null,
  nextCow: DosCowStats | null,
  prevJit: DosJitStats | null,
  nextJit: DosJitStats | null,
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

export function normalizeDosProfile(profile: unknown): DosMachineProfile {
  return profile === "pcxt8086" || profile === "pcat286" ? profile : "pc386dx";
}

export function clampDosRamMb(ramMb: unknown, profile: DosMachineProfile = "pc386dx"): number {
  const raw = typeof ramMb === "number" ? ramMb : Number(ramMb);
  const fallback =
    profile === "pcxt8086" ? 1 : profile === "pcat286" ? 2 : DEFAULT_DOS_RUNTIME_CONFIG.ramMb;
  const clamped = Number.isFinite(raw)
    ? Math.max(DOS_RAM_MIN_MB, Math.min(DOS_RAM_MAX_MB, Math.round(raw)))
    : fallback;
  if (profile === "pcxt8086") return 1;
  if (profile === "pcat286") return Math.min(4, clamped);
  return clamped;
}

export function normalizeDosRuntimeConfig(
  config: Partial<DosRuntimeConfig> | null | undefined,
): DosRuntimeConfig {
  if (!config || typeof config !== "object") {
    return { ...DEFAULT_DOS_RUNTIME_CONFIG };
  }
  const profile = normalizeDosProfile(config.profile);
  const ramMb = clampDosRamMb(config.ramMb, profile);
  const cgaComposite =
    typeof config.cgaComposite === "boolean"
      ? config.cgaComposite
      : DEFAULT_DOS_RUNTIME_CONFIG.cgaComposite;
  const useWasmJit =
    typeof config.useWasmJit === "boolean"
      ? config.useWasmJit
      : DEFAULT_DOS_RUNTIME_CONFIG.useWasmJit;
  return { profile, ramMb, cgaComposite, useWasmJit };
}

/**
 * Recommends adaptive Dirty-Page XOR+lz4 Rewind stride strictly within `4..=8` per
 * `docs/systems/dos.md` (1–64 MiB RAM within the 64 MiB wasm32 rewind cap).
 */
export function recommendedDosRewindStride(profile: DosMachineProfile, ramMb: number): number {
  const clamped = clampDosRamMb(ramMb, profile);
  if (clamped >= 32) return 8;
  if (clamped >= 16) return 6;
  if (clamped >= 4) return 5;
  return 4;
}

export interface DosServerConfigPatch {
  dosProfile?: DosMachineProfile;
  dosRamMb?: number;
  dosCgaComposite?: boolean;
}

/**
 * Builds the locked camelCase Local Native Server `set_config` JSON payload for MS-DOS.
 * Browser-only `useWasmJit` is intentionally omitted so Local Native Server Cranelift JIT
 * remains unaffected.
 */
export function buildDosServerConfigPayload(
  config: DosRuntimeConfig,
): DosServerConfigPatch & Record<string, unknown> {
  const norm = normalizeDosRuntimeConfig(config);
  return {
    dosProfile: norm.profile,
    dosRamMb: norm.ramMb,
    dosCgaComposite: norm.cgaComposite,
  };
}

export function getDosRuntimeConfig(core: CoreInstance): DosRuntimeConfig | undefined {
  if (core.descriptor.slug !== "dos") {
    return undefined;
  }
  return normalizeDosRuntimeConfig(core.getDosConfig?.());
}

export function queryDosCowStats(core: CoreInstance): DosCowStats | null {
  if (core.descriptor.slug !== "dos") {
    return null;
  }
  return core.getDosCowStats?.() ?? null;
}

export function queryDosJitStats(core: CoreInstance): DosJitStats | null {
  if (core.descriptor.slug !== "dos") {
    return null;
  }
  return core.getDosJitStats?.() ?? null;
}

export function dispatchDosControlMessage(
  core: CoreInstance,
  msg: DosControlMessage,
): DosControlDispatchResult {
  switch (msg.type) {
    case "dos-import-cow-overlay": {
      core.importCowOverlay?.(msg.slotId, msg.bytes);
      const stats = queryDosCowStats(core);
      return {
        clearRewind: true,
        ...(stats ? { response: { type: "dos-cow-stats", stats } } : {}),
      };
    }

    case "dos-reset-cow-overlay": {
      core.importCowOverlay?.(msg.slotId, new Uint8Array(0));
      const stats = queryDosCowStats(core);
      return {
        clearRewind: true,
        ...(stats ? { response: { type: "dos-cow-stats", stats } } : {}),
      };
    }

    case "set-dos-config": {
      const prev = getDosRuntimeConfig(core);
      const normalized = normalizeDosRuntimeConfig(msg.config);
      if (core.setDosConfig) {
        core.setDosConfig(normalized);
      } else {
        core.setDosProfile?.(normalized.profile, normalized.ramMb);
        core.setDosVideoOptions?.(normalized.cgaComposite);
        core.setDosUseWasmJit?.(normalized.useWasmJit);
      }
      const effective = getDosRuntimeConfig(core) ?? normalized;
      const stride = recommendedDosRewindStride(effective.profile, effective.ramMb);
      const clearRewind =
        !prev || prev.profile !== effective.profile || prev.ramMb !== effective.ramMb;
      return {
        clearRewind,
        recommendedRewindStride: stride,
        response: {
          type: "dos-config-updated",
          config: effective,
          displayName: core.descriptor.displayName,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride: stride,
        },
      };
    }

    case "set-dos-profile": {
      const prev = getDosRuntimeConfig(core) ?? { ...DEFAULT_DOS_RUNTIME_CONFIG };
      const profile = normalizeDosProfile(msg.profile);
      const ramMb = clampDosRamMb(msg.ramMb ?? prev.ramMb, profile);
      core.setDosProfile?.(profile, ramMb);
      const effective = getDosRuntimeConfig(core) ?? { ...prev, profile, ramMb };
      const stride = recommendedDosRewindStride(effective.profile, effective.ramMb);
      return {
        clearRewind: prev.profile !== effective.profile || prev.ramMb !== effective.ramMb,
        recommendedRewindStride: stride,
        response: {
          type: "dos-config-updated",
          config: effective,
          displayName: core.descriptor.displayName,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride: stride,
        },
      };
    }

    case "set-dos-video-options": {
      const cgaComposite = Boolean(msg.cgaComposite);
      core.setDosVideoOptions?.(cgaComposite);
      const effective = getDosRuntimeConfig(core)?.cgaComposite ?? cgaComposite;
      return {
        response: {
          type: "dos-video-options-updated",
          cgaComposite: effective,
        },
      };
    }

    case "set-dos-wasm-jit": {
      const enabled = Boolean(msg.enabled);
      core.setDosUseWasmJit?.(enabled);
      const effective = getDosRuntimeConfig(core)?.useWasmJit ?? enabled;
      return {
        response: {
          type: "dos-wasm-jit-updated",
          enabled: effective,
        },
      };
    }
  }
}

/**
 * Restores a persisted sparse `WCOV` Copy-on-Write IDE HDD overlay from OPFS into DOS `HDD_C`
 * (`slotId = 2`) without duplicating the immutable base `.img`/`.vhd` image.
 */
export async function restoreDosCowOverlayFromOpfs(
  core: CoreInstance,
  opfs: OpfsStore,
  imageName: string,
  slotId: number = DOS_MEDIA_SLOT.HDD_C,
): Promise<DosCowRestoreResult> {
  const key = dosCowOverlayKey(imageName);
  const saved = await opfs.readCowOverlay(key);
  if (saved && saved.byteLength > 0) {
    try {
      core.importCowOverlay?.(slotId, saved);
      return {
        restored: true,
        key,
        overlayBytes: saved.byteLength,
        stats: queryDosCowStats(core),
      };
    } catch (err) {
      try {
        core.importCowOverlay?.(slotId, new Uint8Array(0));
      } catch {
        // Base HDD remains mounted cleanly
      }
      const detail = err instanceof Error ? err.message : String(err);
      return {
        restored: false,
        key,
        overlayBytes: 0,
        stats: queryDosCowStats(core),
        warning: `Ignored incompatible or corrupted MS-DOS CoW overlay '${key}' (${detail}); falling back to a fresh overlay.`,
      };
    }
  }
  return {
    restored: false,
    key,
    overlayBytes: 0,
    stats: queryDosCowStats(core),
  };
}

export async function flushDosCowOverlayToOpfs(
  core: CoreInstance,
  opfs: OpfsStore,
  imageName: string,
  readOnlyConflict = false,
  slotId: number = DOS_MEDIA_SLOT.HDD_C,
): Promise<DosCowFlushResult> {
  const key = dosCowOverlayKey(imageName);
  if (readOnlyConflict) {
    return {
      flushed: false,
      readOnlyBlocked: true,
      key,
      bytesWritten: 0,
      stats: queryDosCowStats(core),
    };
  }
  const overlayBytes = core.exportCowOverlay?.(slotId) ?? null;
  if (!overlayBytes || overlayBytes.byteLength === 0) {
    return {
      flushed: false,
      readOnlyBlocked: false,
      key,
      bytesWritten: 0,
      stats: queryDosCowStats(core),
    };
  }
  await opfs.writeCowOverlay(key, overlayBytes);
  return {
    flushed: true,
    readOnlyBlocked: false,
    key,
    bytesWritten: overlayBytes.byteLength,
    stats: queryDosCowStats(core),
  };
}

export async function resetDosCowOverlayInOpfs(
  core: CoreInstance,
  opfs: OpfsStore,
  imageName: string,
  readOnlyConflict = false,
  slotId: number = DOS_MEDIA_SLOT.HDD_C,
): Promise<DosCowResetResult> {
  const key = dosCowOverlayKey(imageName);
  if (readOnlyConflict) {
    return {
      reset: false,
      readOnlyBlocked: true,
      key,
      stats: queryDosCowStats(core),
    };
  }
  core.importCowOverlay?.(slotId, new Uint8Array(0));
  await opfs.deleteCowOverlay(key);
  return {
    reset: true,
    readOnlyBlocked: false,
    key,
    stats: queryDosCowStats(core),
  };
}

/** Hot-swaps a large (>64 MiB) DOS CD-ROM disc into `DOS_MEDIA_SLOT.CDROM` (slot 3). */
export function swapDosDiscDevice(
  core: CoreInstance,
  blockStorage: WorkerBlockStorageBridge,
  name: string,
  device: SyncBlockDevice,
): DosDiscSwapResult {
  blockStorage.mount(DOS_MEDIA_SLOT.CDROM, device);
  const hostStreamed = Boolean(
    core.swapDosHostDisc
      ? core.swapDosHostDisc(name, DOS_MEDIA_SLOT.CDROM, device.byteLength)
      : core.mountHostMedia?.(
          DOS_MEDIA_SLOT.CDROM,
          name,
          DOS_MEDIA_SLOT.CDROM,
          device.byteLength,
          false,
        ),
  );
  if (!hostStreamed) {
    const headerSample = new Uint8Array(Math.min(65536, device.byteLength));
    if (headerSample.byteLength > 0) {
      device.readSync(0, headerSample);
    }
    if (core.swapDosDisc) {
      core.swapDosDisc(name, headerSample, device.byteLength);
    } else {
      core.mountMedia(DOS_MEDIA_SLOT.CDROM, name, headerSample, device.byteLength, false);
    }
  }
  return {
    name,
    hostStreamed,
    backing: device.kind,
    byteLength: device.byteLength,
  };
}

export function swapDosDiscBytes(
  core: CoreInstance,
  blockStorage: WorkerBlockStorageBridge,
  name: string,
  bytes: Uint8Array,
): DosDiscSwapResult {
  const dev = new MemoryBlockDevice(name, bytes, false);
  blockStorage.mount(DOS_MEDIA_SLOT.CDROM, dev);
  if (core.swapDosDisc) {
    core.swapDosDisc(name, bytes, bytes.byteLength);
  } else {
    core.mountMedia(DOS_MEDIA_SLOT.CDROM, name, bytes, bytes.byteLength, false);
  }
  return {
    name,
    hostStreamed: false,
    backing: dev.kind,
    byteLength: bytes.byteLength,
  };
}

export function mountDosCueBundle(
  core: CoreInstance,
  cueName: string,
  cueText: string,
  tracks: ReadonlyArray<{ readonly name: string; readonly bytes: Uint8Array }>,
  swap = false,
): SaturnCueMountResult {
  const hasManifestFn = swap
    ? typeof core.swapDosCueManifest === "function" ||
      typeof core.loadDosCueManifest === "function"
    : typeof core.loadDosCueManifest === "function";
  if (typeof core.mountDosCueTrack !== "function" || !hasManifestFn) {
    return {
      ok: false,
      supported: false,
      cueName,
      tracksMounted: 0,
      totalBytes: 0,
      error:
        "Active DOS core does not expose multi-track .cue methods (mount_cue_track / load_cue_manifest).",
    };
  }
  if (tracks.length === 0) {
    return {
      ok: false,
      supported: true,
      cueName,
      tracksMounted: 0,
      totalBytes: 0,
      error: `Cannot mount DOS .cue '${cueName}' without companion track files.`,
    };
  }
  let totalBytes = new TextEncoder().encode(cueText).byteLength;
  let tracksMounted = 0;
  try {
    for (const track of tracks) {
      if (!core.mountDosCueTrack(track.name, track.bytes)) {
        return {
          ok: false,
          supported: false,
          cueName,
          tracksMounted,
          totalBytes,
          error: "Loaded DOS WASM binary does not export mount_cue_track.",
        };
      }
      totalBytes += track.bytes.byteLength;
      tracksMounted++;
    }
    const mounted =
      swap && typeof core.swapDosCueManifest === "function"
        ? core.swapDosCueManifest(cueText)
        : core.loadDosCueManifest?.(cueText) ?? false;
    if (!mounted) {
      return {
        ok: false,
        supported: false,
        cueName,
        tracksMounted,
        totalBytes,
        error: "Loaded DOS WASM binary does not export load_cue_manifest.",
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

export async function mountDosCueBundleAsync(
  core: CoreInstance,
  cueName: string,
  cueText: string,
  tracks: readonly SaturnCueTrackSource[],
  swap = false,
): Promise<SaturnCueMountResult> {
  const hasManifestFn = swap
    ? typeof core.swapDosCueManifest === "function" ||
      typeof core.loadDosCueManifest === "function"
    : typeof core.loadDosCueManifest === "function";
  if (typeof core.mountDosCueTrack !== "function" || !hasManifestFn) {
    return {
      ok: false,
      supported: false,
      cueName,
      tracksMounted: 0,
      totalBytes: 0,
      error:
        "Active DOS core does not expose multi-track .cue methods (mount_cue_track / load_cue_manifest).",
    };
  }
  if (tracks.length === 0) {
    return {
      ok: false,
      supported: true,
      cueName,
      tracksMounted: 0,
      totalBytes: 0,
      error: `Cannot mount DOS .cue '${cueName}' without companion track files.`,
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
      if (!core.mountDosCueTrack(track.name, bytes)) {
        return {
          ok: false,
          supported: false,
          cueName,
          tracksMounted,
          totalBytes,
          error: "Loaded DOS WASM binary does not export mount_cue_track.",
        };
      }
      totalBytes += bytes.byteLength;
      tracksMounted++;
    }
    const mounted =
      swap && typeof core.swapDosCueManifest === "function"
        ? core.swapDosCueManifest(cueText)
        : core.loadDosCueManifest?.(cueText) ?? false;
    if (!mounted) {
      return {
        ok: false,
        supported: false,
        cueName,
        tracksMounted,
        totalBytes,
        error: "Loaded DOS WASM binary does not export load_cue_manifest.",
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
