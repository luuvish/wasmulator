// SPDX-License-Identifier: MIT
// Pure NEC PC-9801 / PC-9821 worker protocol control dispatcher & sparse CoW OPFS HDD overlay
// persistence helpers shared by emulator-worker.ts and Node unit tests.

import {
  AMIGA_MEDIA_SLOT,
  C64_MEDIA_SLOT,
  DEFAULT_PC98_RUNTIME_CONFIG,
  DOS_MEDIA_SLOT,
  FMTOWNS_MEDIA_SLOT,
  MCD_MEDIA_SLOT,
  PC98_MEDIA_SLOT,
  PCE_MEDIA_SLOT,
  X68K_MEDIA_SLOT,
  type CoreInstance,
  type Pc98CowStats,
  type Pc98DiskSlotInfo,
  type Pc98JitStats,
  type Pc98MachineProfile,
  type Pc98RuntimeConfig,
  type Pc98SoundBoard,
  type SystemSlug,
} from "../abi/types.js";
import type { BlockBackingKind, WorkerBlockStorageBridge } from "../storage/block-storage.js";
import { pc98CowOverlayKey, type OpfsStore } from "../storage/opfs-store.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type Pc98ControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-pc98-profile" }
  | { type: "pc98-select-disk" }
  | { type: "pc98-import-cow-overlay" }
  | { type: "pc98-reset-cow-overlay" }
>;

export interface Pc98ControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
}

export interface Pc98CowRestoreResult {
  readonly restored: boolean;
  readonly key: string;
  readonly overlayBytes: number;
  readonly stats: Pc98CowStats | null;
  readonly warning?: string;
}

/** Frame polling stride (~4 Hz at 56.42/60 Hz) for PC-98 CoW & Stage 2 JIT telemetry. */
export const PC98_TELEMETRY_POLL_STRIDE = 15;

/**
 * Gates per-frame PC-98 JSON telemetry queries (`pc98_cow_stats_json` / `pc98_jit_stats_json`)
 * to eliminate 60 Hz JSON allocation churn while still surfacing HDD writes immediately and
 * updating the Storage Panel at ~4 Hz when open.
 */
export function shouldPollPc98FrameTelemetry(
  stepCounter: number,
  hddDirty: boolean,
  storagePanelOpen: boolean,
): { readonly pollCow: boolean; readonly pollJit: boolean } {
  const onCadence = stepCounter % PC98_TELEMETRY_POLL_STRIDE === 0;
  return {
    pollCow: hddDirty || (storagePanelOpen && onCadence),
    pollJit: storagePanelOpen && onCadence,
  };
}

/**
 * Returns whether either PC-98 CoW overlay or Stage 2 JIT telemetry changed meaningfully
 * so `app-shell.ts` refreshes an open Storage Panel without redundant DOM redraws.
 */
export function hasPc98TelemetryChanged(
  prevCow: Pc98CowStats | null,
  nextCow: Pc98CowStats | null,
  prevJit: Pc98JitStats | null,
  nextJit: Pc98JitStats | null,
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

/**
 * Returns `true` when `(systemSlug, slotId)` is a sparse `WCOV` Copy-on-Write HDD slot
 * (`PC-98 HDD0`, `DOS HDD_C`, `FM Towns HDD0`, `Amiga HDF0`).
 */
export function isWcovHddMediaSlot(systemSlug: SystemSlug, slotId: number): boolean {
  return (
    (systemSlug === "pc98" && slotId === PC98_MEDIA_SLOT.HDD0) ||
    (systemSlug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C) ||
    (systemSlug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0) ||
    (systemSlug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0)
  );
}

/**
 * Returns `true` when `(systemSlug, slotId)` is any Copy-on-Write HDD slot
 * (`X68000 HDD0` plus all sparse `WCOV` HDD slots).
 */
export function isCowHddMediaSlot(systemSlug: SystemSlug, slotId: number): boolean {
  return (
    (systemSlug === "x68k" && slotId === X68K_MEDIA_SLOT.HDD0) ||
    isWcovHddMediaSlot(systemSlug, slotId)
  );
}

/**
 * Determines whether a pinned OPFS `OpfsSyncHandleBlockDevice` should be opened writable.
 * CoW-backed HDD slots (X68000, PC-98, DOS, FM Towns, Amiga) ALWAYS keep the pinned base
 * read-only so all guest writes stay strictly inside the sparse `WCOV` overlay.
 */
export function shouldOpenPinnedBlockDeviceWritable(
  systemSlug: SystemSlug,
  slotId: number,
  slotWritable: boolean,
): boolean {
  if (isCowHddMediaSlot(systemSlug, slotId)) {
    return false;
  }
  return slotWritable;
}

/**
 * Resolves the updated `activeMediaBacking` label after ejecting `ejectedSlotId`, including
 * PC-98 HDD0 (slot 2) and CD-ROM (slot 3) alongside PCE CD-ROM² and X68k HDD0.
 */
export function resolveActiveMediaBackingAfterEject(
  systemSlug: SystemSlug | undefined,
  ejectedSlotId: number,
  blockStorage: Pick<WorkerBlockStorageBridge, "get">,
  currentBacking: BlockBackingKind | undefined,
): BlockBackingKind | undefined {
  const affectsPrimaryBacking =
    ejectedSlotId === 0 ||
    (systemSlug === "pce" && ejectedSlotId === PCE_MEDIA_SLOT.CDROM_DISC) ||
    (systemSlug === "x68k" && ejectedSlotId === X68K_MEDIA_SLOT.HDD0) ||
    (systemSlug === "pc98" &&
      (ejectedSlotId === PC98_MEDIA_SLOT.HDD0 || ejectedSlotId === PC98_MEDIA_SLOT.CDROM)) ||
    (systemSlug === "dos" &&
      (ejectedSlotId === DOS_MEDIA_SLOT.HDD_C ||
        ejectedSlotId === DOS_MEDIA_SLOT.CDROM ||
        ejectedSlotId === DOS_MEDIA_SLOT.EXEC)) ||
    (systemSlug === "fmtowns" &&
      (ejectedSlotId === FMTOWNS_MEDIA_SLOT.CDROM ||
        ejectedSlotId === FMTOWNS_MEDIA_SLOT.HDD0)) ||
    (systemSlug === "mcd" && ejectedSlotId === MCD_MEDIA_SLOT.DISC) ||
    (systemSlug === "c64" &&
      (ejectedSlotId === C64_MEDIA_SLOT.DISK8 ||
        ejectedSlotId === C64_MEDIA_SLOT.TAPE ||
        ejectedSlotId === C64_MEDIA_SLOT.PRG ||
        ejectedSlotId === C64_MEDIA_SLOT.EASYFLASH)) ||
    (systemSlug === "amiga" &&
      (ejectedSlotId === AMIGA_MEDIA_SLOT.DF1 ||
        ejectedSlotId === AMIGA_MEDIA_SLOT.DF2 ||
        ejectedSlotId === AMIGA_MEDIA_SLOT.DF3 ||
        ejectedSlotId === AMIGA_MEDIA_SLOT.HDF0));
  if (!affectsPrimaryBacking) {
    return currentBacking;
  }
  const slot0Kind = blockStorage.get(0)?.kind;
  if (slot0Kind) return slot0Kind;
  if (systemSlug === "pce") {
    return blockStorage.get(PCE_MEDIA_SLOT.CDROM_DISC)?.kind;
  }
  if (systemSlug === "x68k") {
    return blockStorage.get(X68K_MEDIA_SLOT.HDD0)?.kind;
  }
  if (systemSlug === "pc98") {
    return (
      blockStorage.get(PC98_MEDIA_SLOT.HDD0)?.kind ??
      blockStorage.get(PC98_MEDIA_SLOT.CDROM)?.kind ??
      blockStorage.get(PC98_MEDIA_SLOT.FDD1)?.kind
    );
  }
  if (systemSlug === "dos") {
    return (
      blockStorage.get(DOS_MEDIA_SLOT.HDD_C)?.kind ??
      blockStorage.get(DOS_MEDIA_SLOT.CDROM)?.kind ??
      blockStorage.get(DOS_MEDIA_SLOT.EXEC)?.kind ??
      blockStorage.get(DOS_MEDIA_SLOT.FDD_B)?.kind
    );
  }
  if (systemSlug === "fmtowns") {
    return (
      blockStorage.get(FMTOWNS_MEDIA_SLOT.HDD0)?.kind ??
      blockStorage.get(FMTOWNS_MEDIA_SLOT.FDD0)?.kind ??
      blockStorage.get(FMTOWNS_MEDIA_SLOT.FDD1)?.kind
    );
  }
  if (systemSlug === "mcd") {
    return blockStorage.get(MCD_MEDIA_SLOT.DISC)?.kind;
  }
  if (systemSlug === "c64") {
    return (
      blockStorage.get(C64_MEDIA_SLOT.PRG)?.kind ??
      blockStorage.get(C64_MEDIA_SLOT.DISK8)?.kind ??
      blockStorage.get(C64_MEDIA_SLOT.EASYFLASH)?.kind ??
      blockStorage.get(C64_MEDIA_SLOT.TAPE)?.kind
    );
  }
  if (systemSlug === "amiga") {
    return (
      blockStorage.get(AMIGA_MEDIA_SLOT.HDF0)?.kind ??
      blockStorage.get(AMIGA_MEDIA_SLOT.DF1)?.kind ??
      blockStorage.get(AMIGA_MEDIA_SLOT.DF2)?.kind ??
      blockStorage.get(AMIGA_MEDIA_SLOT.DF3)?.kind
    );
  }
  return undefined;
}

/**
 * Checks OPFS `floppies/` for persisted writable edits before falling back to an immutable
 * pinned library entry (used when mounting pinned writable PC-98 `.fdi`/`.d88`/`.d98`/etc.
 * floppies so saved floppy writes are never ignored).
 */
export async function readPersistedPinnedFloppyOverride(
  opfs: OpfsStore,
  opfsKey: string,
  slotWritable: boolean,
  isCowHdd: boolean,
): Promise<Uint8Array | null> {
  if (!slotWritable || isCowHdd) {
    return null;
  }
  return opfs.readFloppyImage(opfsKey);
}

export interface Pc98CowFlushResult {
  readonly flushed: boolean;
  readonly readOnlyBlocked: boolean;
  readonly key: string;
  readonly bytesWritten: number;
  readonly stats: Pc98CowStats | null;
}

export interface Pc98CowResetResult {
  readonly reset: boolean;
  readonly readOnlyBlocked: boolean;
  readonly key: string;
  readonly stats: Pc98CowStats | null;
}

export function normalizePc98RuntimeConfig(
  config: Partial<Pc98RuntimeConfig> | null | undefined,
): Pc98RuntimeConfig {
  if (!config || typeof config !== "object") {
    return { ...DEFAULT_PC98_RUNTIME_CONFIG };
  }
  const profile: Pc98MachineProfile =
    config.profile === "pc9801vm" || config.profile === "pc9801vx"
      ? config.profile
      : "pc9821";
  const soundBoard: Pc98SoundBoard =
    config.soundBoard === "26k" ||
    config.soundBoard === "86" ||
    config.soundBoard === "86-cs4231"
      ? config.soundBoard
      : "auto";
  const scanlines24k =
    typeof config.scanlines24k === "boolean"
      ? config.scanlines24k
      : DEFAULT_PC98_RUNTIME_CONFIG.scanlines24k;
  return { profile, soundBoard, scanlines24k };
}

export function getPc98RuntimeConfig(core: CoreInstance): Pc98RuntimeConfig | undefined {
  if (core.descriptor.slug !== "pc98") {
    return undefined;
  }
  return normalizePc98RuntimeConfig(core.getPc98Config?.());
}

/**
 * Queries multi-disk `.d88` archive status for PC-98 Floppy Drive 1 (`0`) or Drive 2 (`1`).
 */
export function queryPc98DiskInfo(core: CoreInstance, slotId: number): Pc98DiskSlotInfo | null {
  if (core.descriptor.slug !== "pc98") {
    return null;
  }
  if (slotId !== PC98_MEDIA_SLOT.FDD0 && slotId !== PC98_MEDIA_SLOT.FDD1) {
    return null;
  }
  return core.getPc98DiskInfo?.(slotId) ?? null;
}

/**
 * Queries sparse Copy-on-Write HDD overlay telemetry for PC-98 Hard Disk 1 (`HDD0`, slot 2).
 */
export function queryPc98CowStats(core: CoreInstance): Pc98CowStats | null {
  if (core.descriptor.slug !== "pc98") {
    return null;
  }
  return core.getPc98CowStats?.() ?? null;
}

/**
 * Queries Stage 2 dynamic WASM-JIT telemetry for PC-9821 (80386DX + x87) workloads.
 */
export function queryPc98JitStats(core: CoreInstance): Pc98JitStats | null {
  if (core.descriptor.slug !== "pc98") {
    return null;
  }
  return core.getPc98JitStats?.() ?? null;
}

/**
 * Executes a PC-9801 / PC-9821 worker control message against a live `CoreInstance`
 * (`WasmHybridCore` or `MockCore`) and returns the typed reply.
 */
export function dispatchPc98ControlMessage(
  core: CoreInstance,
  msg: Pc98ControlMessage,
): Pc98ControlDispatchResult {
  if (msg.type === "pc98-select-disk") {
    const info =
      core.selectPc98Disk?.(msg.slotId, msg.diskIndex) ?? queryPc98DiskInfo(core, msg.slotId);
    return {
      clearRewind: false,
      ...(info ? { response: { type: "pc98-disk-info", info } } : {}),
    };
  }

  if (msg.type === "pc98-import-cow-overlay") {
    core.importCowOverlay?.(msg.slotId, msg.bytes);
    const stats = queryPc98CowStats(core);
    return {
      clearRewind: true,
      ...(stats ? { response: { type: "pc98-cow-stats", stats } } : {}),
    };
  }

  if (msg.type === "pc98-reset-cow-overlay") {
    core.importCowOverlay?.(msg.slotId, new Uint8Array(0));
    const stats = queryPc98CowStats(core);
    return {
      clearRewind: true,
      ...(stats ? { response: { type: "pc98-cow-stats", stats } } : {}),
    };
  }

  const prev = normalizePc98RuntimeConfig(core.getPc98Config?.());
  const next = normalizePc98RuntimeConfig({
    profile: msg.profile,
    soundBoard: msg.soundBoard,
    scanlines24k: msg.scanlines24k,
  });

  core.setPc98Profile?.(next.profile, next.soundBoard, next.scanlines24k);
  const updated = normalizePc98RuntimeConfig(core.getPc98Config?.() ?? next);
  const hardwareChanged =
    prev.profile !== updated.profile || prev.soundBoard !== updated.soundBoard;

  return {
    clearRewind: hardwareChanged,
    response: {
      type: "pc98-profile-updated",
      profile: updated.profile,
      soundBoard: updated.soundBoard,
      scanlines24k: updated.scanlines24k,
      displayName: core.descriptor.displayName,
      nativeFpsNum: core.descriptor.nativeFpsNum,
      nativeFpsDen: core.descriptor.nativeFpsDen,
    },
  };
}

/**
 * Restores any previously persisted sparse `WCOV` Copy-on-Write HDD overlay from OPFS into
 * the mounted PC-98 HDD slot (`slotId = 2`) without duplicating the immutable base HDD image.
 */
export async function restorePc98CowOverlayFromOpfs(
  core: CoreInstance,
  opfs: OpfsStore,
  imageName: string,
  slotId: number = PC98_MEDIA_SLOT.HDD0,
): Promise<Pc98CowRestoreResult> {
  const key = pc98CowOverlayKey(imageName);
  const saved = await opfs.readCowOverlay(key);
  if (saved && saved.byteLength > 0) {
    try {
      core.importCowOverlay?.(slotId, saved);
      return {
        restored: true,
        key,
        overlayBytes: saved.byteLength,
        stats: queryPc98CowStats(core),
      };
    } catch (err) {
      try {
        core.importCowOverlay?.(slotId, new Uint8Array(0));
      } catch {
        // Ignore secondary reset failure; mounted base image remains intact
      }
      const detail = err instanceof Error ? err.message : String(err);
      return {
        restored: false,
        key,
        overlayBytes: 0,
        stats: queryPc98CowStats(core),
        warning: `Ignored incompatible or corrupted PC-98 CoW overlay '${key}' (${detail}); falling back to a fresh overlay.`,
      };
    }
  }
  return {
    restored: false,
    key,
    overlayBytes: 0,
    stats: queryPc98CowStats(core),
  };
}

/**
 * Flushes only the sparse `WCOV` dirty-block overlay for PC-98 HDD0 (`slotId = 2`) into OPFS,
 * honoring multi-tab Read-Only lock conflict protection and avoiding full-HDD duplication.
 */
export async function flushPc98CowOverlayToOpfs(
  core: CoreInstance,
  opfs: OpfsStore,
  imageName: string,
  readOnlyConflict = false,
  slotId: number = PC98_MEDIA_SLOT.HDD0,
): Promise<Pc98CowFlushResult> {
  const key = pc98CowOverlayKey(imageName);
  if (readOnlyConflict) {
    return {
      flushed: false,
      readOnlyBlocked: true,
      key,
      bytesWritten: 0,
      stats: queryPc98CowStats(core),
    };
  }
  const overlayBytes = core.exportCowOverlay?.(slotId) ?? null;
  if (!overlayBytes || overlayBytes.byteLength === 0) {
    return {
      flushed: false,
      readOnlyBlocked: false,
      key,
      bytesWritten: 0,
      stats: queryPc98CowStats(core),
    };
  }
  await opfs.writeCowOverlay(key, overlayBytes);
  return {
    flushed: true,
    readOnlyBlocked: false,
    key,
    bytesWritten: overlayBytes.byteLength,
    stats: queryPc98CowStats(core),
  };
}

/**
 * Resets the mounted PC-98 HDD0 CoW overlay back to the clean base disk image and removes
 * its persisted sparse `WCOV` file from OPFS.
 */
export async function resetPc98CowOverlayInOpfs(
  core: CoreInstance,
  opfs: OpfsStore,
  imageName: string,
  readOnlyConflict = false,
  slotId: number = PC98_MEDIA_SLOT.HDD0,
): Promise<Pc98CowResetResult> {
  const key = pc98CowOverlayKey(imageName);
  if (readOnlyConflict) {
    return {
      reset: false,
      readOnlyBlocked: true,
      key,
      stats: queryPc98CowStats(core),
    };
  }
  core.importCowOverlay?.(slotId, new Uint8Array(0));
  await opfs.deleteCowOverlay(key);
  return {
    reset: true,
    readOnlyBlocked: false,
    key,
    stats: queryPc98CowStats(core),
  };
}
