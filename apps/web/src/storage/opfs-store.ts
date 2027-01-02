// SPDX-License-Identifier: MIT
// Automatic OPFS persistence for battery saves, writable floppies (.dsk), SaveStates (.wstate),
// settings, local BYO firmware (`firmware/<system>/<slot_id>`), and optional "Pin to OPFS Library"
// with quota inspection and one-click eviction.

import {
  AMIGA_ADF_DD_SIZE_BYTES,
  AMIGA_ADF_HD_SIZE_BYTES,
  AMIGA_FIRMWARE_SIZES,
  ATARI_7800_BIOS_NTSC_SIZE_BYTES,
  ATARI_7800_BIOS_PAL_SIZE_BYTES,
  ATARI_HSC_NVRAM_SIZE_BYTES,
  ATARI_SAVEKEY_EEPROM_SIZE_BYTES,
  C64_FIRMWARE_SIZES,
  COLECO_BIOS_SIZE_BYTES,
  COLECO_EEPROM_DEFAULT_SIZE_BYTES,
  CPS_EEPROM_SIZE_BYTES,
  DC_BIOS_SIZE_BYTES,
  DC_FLASH_SIZE_BYTES,
  DOS_FIRMWARE_SIZES,
  DOS_FLOPPY_MAX_BYTES,
  FMTOWNS_CMOS_SIZE_BYTES,
  FMTOWNS_FIRMWARE_SIZES,
  GB_BOOT_ROM_SIZE_BYTES,
  GB_MBC3_RTC_BYTES,
  GBC_BOOT_ROM_SIZE_BYTES,
  LYNX_BOOT_ROM_SIZE_BYTES,
  LYNX_EEPROM_DEFAULT_SIZE_BYTES,
  MCD_BIOS_SIZE_BYTES,
  MCD_BRAM_CART_SIZE_BYTES,
  MCD_BRAM_INT_SIZE_BYTES,
  NEOGEO_BIOS_SIZE_BYTES,
  NEOGEO_MEMCARD_SIZE_BYTES,
  NEOGEO_MVS_NVRAM_SIZE_BYTES,
  NGP_BIOS_SIZE_BYTES,
  PC98_FIRMWARE_SIZES,
  PCE_BRAM_SIZE_BYTES,
  PSX_BIOS_SIZE_BYTES,
  PSX_MEMORY_CARD_SIZE_BYTES,
  SATURN_BIOS_SIZE_BYTES,
  SATURN_BUP_INT_SIZE_BYTES,
  SEGA32X_BOOT_G_SIZE_BYTES,
  SEGA32X_BOOT_M_SIZE_BYTES,
  SEGA32X_BOOT_S_SIZE_BYTES,
  VB_SRAM_DEFAULT_SIZE_BYTES,
  WS_BOOT_COLOR_SIZE_BYTES,
  WS_BOOT_MONO_SIZE_BYTES,
  WS_SRAM_DEFAULT_SIZE_BYTES,
  X68K_CGROM_SIZE_BYTES,
  X68K_IPL_ROM_SIZE_BYTES,
  X68K_SCSI_ROM_SIZE_BYTES,
  type AtariActiveModel,
  type FirmwareSlotDescriptor,
  type FirmwareStatusKind,
  type GbCartridgeHeaderInfo,
  type GbCartridgeMbcKind,
  type GbMbc3RtcState,
  type LynxEffectiveOrientation,
  type SystemSlug,
} from "../abi/types.js";
import {
  DEFAULT_COW_BLOCK_SIZE,
  decodeWcovOverlay,
  encodeWcovOverlay,
  isValidWcovOverlay,
} from "./cow-overlay.js";
import {
  DebouncedFlushController,
  type FlushReason,
  type FlushStatus,
} from "./debounced-flush.js";
import { isOpfsLockError, OpfsLockManager, type OpfsLockState } from "./opfs-lock.js";

export function classifyFirmwareSlotStatus(
  slot: FirmwareSlotDescriptor,
  installed: boolean,
): { kind: FirmwareStatusKind; label: string } {
  if (installed) {
    return { kind: "loaded", label: "Loaded" };
  }
  if (slot.category === "cbios" || slot.key.startsWith("cbios_")) {
    return { kind: "open-cbios", label: "Open C-BIOS" };
  }
  if (slot.hleAvailable) {
    return { kind: "hle", label: "HLE" };
  }
  return { kind: "missing", label: "Missing" };
}

export interface OpfsQuotaInfo {
  readonly backend: "opfs" | "memory-fallback";
  readonly usageBytes: number;
  readonly quotaBytes: number;
}

export interface StoredFileMeta {
  readonly key: string;
  readonly name: string;
  readonly sizeBytes: number;
  readonly updatedAt: number;
}

export type OpfsNamespace =
  | "saves"
  | "floppies"
  | "cow"
  | "states"
  | "bios"
  | "firmware"
  | "pinned"
  | "ms0"
  | "settings";

function sanitizeSegment(raw: string): string {
  return raw.replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 120) || "default";
}

export class OpfsStore {
  private rootDir: FileSystemDirectoryHandle | null = null;
  private readonly memoryFallback = new Map<string, { bytes: Uint8Array; updatedAt: number }>();
  private initialized = false;
  private usingOpfs = false;

  async init(): Promise<"opfs" | "memory-fallback"> {
    if (this.initialized) {
      return this.usingOpfs ? "opfs" : "memory-fallback";
    }
    this.initialized = true;
    try {
      const storage = globalThis.navigator?.storage;
      if (storage && typeof storage.getDirectory === "function") {
        const root = await storage.getDirectory();
        this.rootDir = await root.getDirectoryHandle("wasmulator", { create: true });
        this.usingOpfs = true;
        return "opfs";
      }
    } catch {
      // Fallback safely to in-memory storage
    }
    this.usingOpfs = false;
    return "memory-fallback";
  }

  get backend(): "opfs" | "memory-fallback" {
    return this.usingOpfs ? "opfs" : "memory-fallback";
  }

  async writeBytes(
    namespace: OpfsNamespace,
    key: string,
    bytes: Uint8Array,
  ): Promise<void> {
    await this.init();
    const safeKey = sanitizeSegment(key);
    if (!this.usingOpfs || !this.rootDir) {
      this.memoryFallback.set(`${namespace}/${safeKey}`, {
        bytes: new Uint8Array(bytes),
        updatedAt: Date.now(),
      });
      return;
    }

    try {
      const dir = await this.rootDir.getDirectoryHandle(namespace, { create: true });
      const fileHandle = await dir.getFileHandle(safeKey, { create: true });
      const writable = await fileHandle.createWritable();
      await writable.write(bytes as unknown as FileSystemWriteChunkType);
      await writable.close();
    } catch (err) {
      if (isOpfsLockError(err)) {
        throw err;
      }
      this.memoryFallback.set(`${namespace}/${safeKey}`, {
        bytes: new Uint8Array(bytes),
        updatedAt: Date.now(),
      });
    }
  }

  async readBytes(namespace: OpfsNamespace, key: string): Promise<Uint8Array | null> {
    await this.init();
    const safeKey = sanitizeSegment(key);
    if (!this.usingOpfs || !this.rootDir) {
      const entry = this.memoryFallback.get(`${namespace}/${safeKey}`);
      return entry ? new Uint8Array(entry.bytes) : null;
    }

    try {
      const dir = await this.rootDir.getDirectoryHandle(namespace, { create: false });
      const fileHandle = await dir.getFileHandle(safeKey, { create: false });
      const file = await fileHandle.getFile();
      return new Uint8Array(await file.arrayBuffer());
    } catch {
      const mem = this.memoryFallback.get(`${namespace}/${safeKey}`);
      return mem ? new Uint8Array(mem.bytes) : null;
    }
  }

  /**
   * Reads up to `maxBytes` from the start of an OPFS entry without materializing large
   * pinned HDD/ISO images into RAM (used for 16 KiB header magic probing before mount).
   */
  async readBytesPrefix(
    namespace: OpfsNamespace,
    key: string,
    maxBytes = 16 * 1024,
  ): Promise<Uint8Array | null> {
    await this.init();
    const safeKey = sanitizeSegment(key);
    const limit = Math.max(0, maxBytes | 0);
    if (!this.usingOpfs || !this.rootDir) {
      const entry = this.memoryFallback.get(`${namespace}/${safeKey}`);
      if (!entry) return null;
      return new Uint8Array(entry.bytes.subarray(0, Math.min(limit, entry.bytes.byteLength)));
    }

    try {
      const dir = await this.rootDir.getDirectoryHandle(namespace, { create: false });
      const fileHandle = await dir.getFileHandle(safeKey, { create: false });
      const file = await fileHandle.getFile();
      const slice = file.slice(0, Math.min(limit, file.size));
      return new Uint8Array(await slice.arrayBuffer());
    } catch {
      const mem = this.memoryFallback.get(`${namespace}/${safeKey}`);
      if (!mem) return null;
      return new Uint8Array(mem.bytes.subarray(0, Math.min(limit, mem.bytes.byteLength)));
    }
  }

  async deleteEntry(namespace: OpfsNamespace, key: string): Promise<void> {
    await this.init();
    const safeKey = sanitizeSegment(key);
    this.memoryFallback.delete(`${namespace}/${safeKey}`);
    if (!this.usingOpfs || !this.rootDir) return;

    try {
      const dir = await this.rootDir.getDirectoryHandle(namespace, { create: false });
      await dir.removeEntry(safeKey);
    } catch {
      // Already removed
    }
  }

  async listEntries(namespace: OpfsNamespace): Promise<StoredFileMeta[]> {
    await this.init();
    const results: StoredFileMeta[] = [];

    if (!this.usingOpfs || !this.rootDir) {
      const prefix = `${namespace}/`;
      for (const [fullKey, entry] of this.memoryFallback.entries()) {
        if (fullKey.startsWith(prefix)) {
          const name = fullKey.slice(prefix.length);
          results.push({
            key: name,
            name,
            sizeBytes: entry.bytes.byteLength,
            updatedAt: entry.updatedAt,
          });
        }
      }
      return results.sort((a, b) => b.updatedAt - a.updatedAt);
    }

    try {
      const dir = await this.rootDir.getDirectoryHandle(namespace, { create: false });
      const iter = (dir as unknown as {
        values?: () => AsyncIterable<FileSystemHandle>;
      }).values;
      if (typeof iter === "function") {
        for await (const handle of iter.call(dir)) {
          if (handle.kind === "file") {
            const file = await (handle as FileSystemFileHandle).getFile();
            results.push({
              key: handle.name,
              name: handle.name,
              sizeBytes: file.size,
              updatedAt: file.lastModified,
            });
          }
        }
      }
    } catch {
      // Directory not created yet
    }

    return results.sort((a, b) => b.updatedAt - a.updatedAt);
  }

  async pinMediaFile(
    key: string,
    file: File,
    onProgress?: (written: number, total: number) => void,
  ): Promise<StoredFileMeta> {
    await this.init();
    const safeKey = sanitizeSegment(key);
    if (!this.usingOpfs || !this.rootDir) {
      const bytes = new Uint8Array(await file.arrayBuffer());
      this.memoryFallback.set(`pinned/${safeKey}`, { bytes, updatedAt: Date.now() });
      onProgress?.(bytes.byteLength, file.size);
      return { key: safeKey, name: file.name, sizeBytes: file.size, updatedAt: Date.now() };
    }

    const dir = await this.rootDir.getDirectoryHandle("pinned", { create: true });
    const handle = await dir.getFileHandle(safeKey, { create: true });
    const writable = await handle.createWritable();

    // Stream in 1 MiB chunks to avoid peak RAM spikes on large ISOs
    const chunkSize = 1024 * 1024;
    let offset = 0;
    try {
      while (offset < file.size) {
        const slice = file.slice(offset, Math.min(file.size, offset + chunkSize));
        const buf = await slice.arrayBuffer();
        await writable.write(buf);
        offset += buf.byteLength;
        onProgress?.(offset, file.size);
      }
      await writable.close();
    } catch (err) {
      await writable.abort().catch(() => {});
      throw err;
    }

    return {
      key: safeKey,
      name: file.name,
      sizeBytes: file.size,
      updatedAt: Date.now(),
    };
  }

  async openPinnedSyncHandle(key: string): Promise<FileSystemSyncAccessHandle | null> {
    await this.init();
    if (!this.usingOpfs || !this.rootDir) return null;
    const safeKey = sanitizeSegment(key);
    const dir = await this.rootDir.getDirectoryHandle("pinned", { create: false });
    const fileHandle = await dir.getFileHandle(safeKey, { create: false });
    if (typeof fileHandle.createSyncAccessHandle !== "function") {
      return null;
    }
    return fileHandle.createSyncAccessHandle();
  }

  async writeFirmware(
    systemSlug: SystemSlug,
    slotKey: string,
    bytes: Uint8Array,
  ): Promise<void> {
    await this.init();
    const safeSystem = sanitizeSegment(systemSlug);
    const safeSlot = sanitizeSegment(slotKey);
    const memKey = `firmware/${safeSystem}/${safeSlot}`;

    if (!this.usingOpfs || !this.rootDir) {
      this.memoryFallback.set(memKey, {
        bytes: new Uint8Array(bytes),
        updatedAt: Date.now(),
      });
      return;
    }

    try {
      const fwDir = await this.rootDir.getDirectoryHandle("firmware", { create: true });
      const sysDir = await fwDir.getDirectoryHandle(safeSystem, { create: true });
      const fileHandle = await sysDir.getFileHandle(safeSlot, { create: true });
      const writable = await fileHandle.createWritable();
      await writable.write(bytes as unknown as FileSystemWriteChunkType);
      await writable.close();
    } catch (err) {
      if (isOpfsLockError(err)) {
        throw err;
      }
      this.memoryFallback.set(memKey, {
        bytes: new Uint8Array(bytes),
        updatedAt: Date.now(),
      });
    }
  }

  async readFirmware(systemSlug: SystemSlug, slotKey: string): Promise<Uint8Array | null> {
    await this.init();
    const safeSystem = sanitizeSegment(systemSlug);
    const safeSlot = sanitizeSegment(slotKey);
    const memKey = `firmware/${safeSystem}/${safeSlot}`;

    if (!this.usingOpfs || !this.rootDir) {
      const entry = this.memoryFallback.get(memKey);
      return entry ? new Uint8Array(entry.bytes) : null;
    }

    try {
      const fwDir = await this.rootDir.getDirectoryHandle("firmware", { create: false });
      const sysDir = await fwDir.getDirectoryHandle(safeSystem, { create: false });
      const fileHandle = await sysDir.getFileHandle(safeSlot, { create: false });
      const file = await fileHandle.getFile();
      return new Uint8Array(await file.arrayBuffer());
    } catch {
      const mem = this.memoryFallback.get(memKey);
      return mem ? new Uint8Array(mem.bytes) : null;
    }
  }

  async deleteFirmware(systemSlug: SystemSlug, slotKey: string): Promise<void> {
    await this.init();
    const safeSystem = sanitizeSegment(systemSlug);
    const safeSlot = sanitizeSegment(slotKey);
    this.memoryFallback.delete(`firmware/${safeSystem}/${safeSlot}`);
    if (!this.usingOpfs || !this.rootDir) return;

    try {
      const fwDir = await this.rootDir.getDirectoryHandle("firmware", { create: false });
      const sysDir = await fwDir.getDirectoryHandle(safeSystem, { create: false });
      await sysDir.removeEntry(safeSlot);
    } catch {
      // Already removed
    }
  }

  async listFirmware(systemSlug: SystemSlug): Promise<StoredFileMeta[]> {
    await this.init();
    const safeSystem = sanitizeSegment(systemSlug);
    const results: StoredFileMeta[] = [];

    if (!this.usingOpfs || !this.rootDir) {
      const prefix = `firmware/${safeSystem}/`;
      for (const [fullKey, entry] of this.memoryFallback.entries()) {
        if (fullKey.startsWith(prefix)) {
          const name = fullKey.slice(prefix.length);
          results.push({
            key: name,
            name,
            sizeBytes: entry.bytes.byteLength,
            updatedAt: entry.updatedAt,
          });
        }
      }
      return results.sort((a, b) => a.key.localeCompare(b.key));
    }

    try {
      const fwDir = await this.rootDir.getDirectoryHandle("firmware", { create: false });
      const sysDir = await fwDir.getDirectoryHandle(safeSystem, { create: false });
      const iter = (sysDir as unknown as {
        values?: () => AsyncIterable<FileSystemHandle>;
      }).values;
      if (typeof iter === "function") {
        for await (const handle of iter.call(sysDir)) {
          if (handle.kind === "file") {
            const file = await (handle as FileSystemFileHandle).getFile();
            results.push({
              key: handle.name,
              name: handle.name,
              sizeBytes: file.size,
              updatedAt: file.lastModified,
            });
          }
        }
      }
    } catch {
      // Directory not created yet
    }

    return results.sort((a, b) => a.key.localeCompare(b.key));
  }

  async writeFloppyImage(key: string, bytes: Uint8Array): Promise<void> {
    await this.writeBytes("floppies", key, bytes);
  }

  async readFloppyImage(key: string): Promise<Uint8Array | null> {
    return this.readBytes("floppies", key);
  }

  async deleteFloppyImage(key: string): Promise<void> {
    await this.deleteEntry("floppies", key);
  }

  async listFloppyImages(): Promise<StoredFileMeta[]> {
    return this.listEntries("floppies");
  }

  async writeCowOverlay(key: string, bytes: Uint8Array): Promise<void> {
    await this.writeBytes("cow", key, bytes);
  }

  async readCowOverlay(key: string): Promise<Uint8Array | null> {
    return this.readBytes("cow", key);
  }

  async deleteCowOverlay(key: string): Promise<void> {
    await this.deleteEntry("cow", key);
  }

  async listCowOverlays(): Promise<StoredFileMeta[]> {
    return this.listEntries("cow");
  }

  async saveJson<T>(key: string, value: T): Promise<void> {
    const encoded = new TextEncoder().encode(JSON.stringify(value));
    await this.writeBytes("settings", key, encoded);
  }

  async loadJson<T>(key: string): Promise<T | null> {
    const bytes = await this.readBytes("settings", key);
    if (!bytes) return null;
    try {
      return JSON.parse(new TextDecoder().decode(bytes)) as T;
    } catch {
      return null;
    }
  }

  async getQuotaInfo(): Promise<OpfsQuotaInfo> {
    await this.init();
    if (typeof navigator !== "undefined" && navigator.storage?.estimate) {
      try {
        const est = await navigator.storage.estimate();
        return {
          backend: this.backend,
          usageBytes: est.usage ?? 0,
          quotaBytes: est.quota ?? 0,
        };
      } catch {
        // Ignore estimate error
      }
    }
    let memBytes = 0;
    for (const v of this.memoryFallback.values()) {
      memBytes += v.bytes.byteLength;
    }
    return {
      backend: this.backend,
      usageBytes: memBytes,
      quotaBytes: 0,
    };
  }

  /** Writes a file into the recursive OPFS `wasmulator/ms0/<segments...>` virtual Memory Stick tree. */
  async writeMs0File(ms0Path: string, bytes: Uint8Array): Promise<string> {
    await this.init();
    const norm = normalizeMs0Path(ms0Path);
    if (!norm) {
      throw new Error(`Invalid ms0:/ file path '${ms0Path}'`);
    }
    const memKey = `ms0/${norm}`;
    if (!this.usingOpfs || !this.rootDir) {
      this.memoryFallback.set(memKey, {
        bytes: new Uint8Array(bytes),
        updatedAt: Date.now(),
      });
      return norm;
    }

    try {
      const segments = norm.split("/");
      const fileName = segments.pop()!;
      let dir = await this.rootDir.getDirectoryHandle("ms0", { create: true });
      for (const seg of segments) {
        dir = await dir.getDirectoryHandle(seg, { create: true });
      }
      const fileHandle = await dir.getFileHandle(fileName, { create: true });
      const writable = await fileHandle.createWritable();
      await writable.write(bytes as unknown as FileSystemWriteChunkType);
      await writable.close();
      return norm;
    } catch (err) {
      if (isOpfsLockError(err)) {
        throw err;
      }
      this.memoryFallback.set(memKey, {
        bytes: new Uint8Array(bytes),
        updatedAt: Date.now(),
      });
      return norm;
    }
  }

  /** Reads a file from the recursive OPFS `wasmulator/ms0/<segments...>` virtual Memory Stick tree. */
  async readMs0File(ms0Path: string): Promise<Uint8Array | null> {
    await this.init();
    const norm = normalizeMs0Path(ms0Path);
    if (!norm) return null;
    const memKey = `ms0/${norm}`;
    if (!this.usingOpfs || !this.rootDir) {
      const entry = this.memoryFallback.get(memKey);
      return entry ? new Uint8Array(entry.bytes) : null;
    }

    try {
      const segments = norm.split("/");
      const fileName = segments.pop()!;
      let dir = await this.rootDir.getDirectoryHandle("ms0", { create: false });
      for (const seg of segments) {
        dir = await dir.getDirectoryHandle(seg, { create: false });
      }
      const fileHandle = await dir.getFileHandle(fileName, { create: false });
      const file = await fileHandle.getFile();
      return new Uint8Array(await file.arrayBuffer());
    } catch {
      const mem = this.memoryFallback.get(memKey);
      return mem ? new Uint8Array(mem.bytes) : null;
    }
  }

  /** Deletes a file from the OPFS `wasmulator/ms0/...` virtual Memory Stick tree. */
  async deleteMs0File(ms0Path: string): Promise<void> {
    await this.init();
    const norm = normalizeMs0Path(ms0Path);
    if (!norm) return;
    this.memoryFallback.delete(`ms0/${norm}`);
    if (!this.usingOpfs || !this.rootDir) return;

    try {
      const segments = norm.split("/");
      const fileName = segments.pop()!;
      let dir = await this.rootDir.getDirectoryHandle("ms0", { create: false });
      for (const seg of segments) {
        dir = await dir.getDirectoryHandle(seg, { create: false });
      }
      await dir.removeEntry(fileName);
    } catch {
      // Already removed
    }
  }

  /** Lists all files recursively under `wasmulator/ms0/` (or optional `ms0DirPrefix`). */
  async listMs0Files(ms0DirPrefix = ""): Promise<StoredFileMeta[]> {
    await this.init();
    const normPrefix = normalizeMs0Path(ms0DirPrefix);
    const results: StoredFileMeta[] = [];

    if (!this.usingOpfs || !this.rootDir) {
      const base = normPrefix ? `ms0/${normPrefix}/` : "ms0/";
      for (const [fullKey, entry] of this.memoryFallback.entries()) {
        if (fullKey.startsWith(base) || (normPrefix && fullKey === `ms0/${normPrefix}`)) {
          const relPath = fullKey.slice("ms0/".length);
          results.push({
            key: relPath,
            name: relPath,
            sizeBytes: entry.bytes.byteLength,
            updatedAt: entry.updatedAt,
          });
        }
      }
      return results.sort((a, b) => a.key.localeCompare(b.key));
    }

    const walk = async (dir: FileSystemDirectoryHandle, relDir: string): Promise<void> => {
      const iter = (dir as unknown as {
        values?: () => AsyncIterable<FileSystemHandle>;
      }).values;
      if (typeof iter !== "function") return;
      for await (const handle of iter.call(dir)) {
        const nextRel = relDir ? `${relDir}/${handle.name}` : handle.name;
        if (handle.kind === "file") {
          const file = await (handle as FileSystemFileHandle).getFile();
          results.push({
            key: nextRel,
            name: nextRel,
            sizeBytes: file.size,
            updatedAt: file.lastModified,
          });
        } else if (handle.kind === "directory") {
          await walk(handle as FileSystemDirectoryHandle, nextRel);
        }
      }
    };

    try {
      let dir = await this.rootDir.getDirectoryHandle("ms0", { create: false });
      if (normPrefix) {
        for (const seg of normPrefix.split("/")) {
          dir = await dir.getDirectoryHandle(seg, { create: false });
        }
      }
      await walk(dir, normPrefix);
    } catch {
      // Directory not created yet
    }

    return results.sort((a, b) => a.key.localeCompare(b.key));
  }
}

export const PSP_MS0_LOCK_KEY = "psp-ms0";
export const MCD_BRAM_LOCK_KEY = "mcd-bram";
export const FMTOWNS_CMOS_LOCK_KEY = "fmtowns-cmos";
export const ATARI_HSC_LOCK_KEY = "atari-hsc";

/**
 * Normalizes a PSP Memory Stick path (`ms0:/PSP/SAVEDATA/FOO/DATA.BIN`, `ms0:PSP/...`, or
 * relative `PSP/SAVEDATA/...`) into a safe forward-slash relative path without traversal (`..`).
 */
export function normalizeMs0Path(rawPath: string): string {
  const stripped = rawPath
    .trim()
    .replace(/^ms0:\/*/i, "")
    .replace(/\\/g, "/");
  const out: string[] = [];
  for (const part of stripped.split("/")) {
    const seg = part.trim();
    if (!seg || seg === ".") continue;
    if (seg === "..") {
      throw new Error(`Path traversal rejected in ms0:/ path '${rawPath}'`);
    }
    out.push(sanitizeSegment(seg));
  }
  return out.join("/");
}

export interface PspMediaHeaderInspection {
  readonly format: "iso" | "cso" | "pbp" | "elf" | "prx" | "encrypted-psp" | "unknown";
  readonly encrypted: boolean;
  readonly notice?: string;
}

/**
 * Clean-room magic header inspector for PSP media images (`.iso`, `.cso`, `.pbp`, `.elf`, `.prx`).
 * Detects encrypted `~PSP` binaries cleanly and produces a neutral informational notice without
 * attempting any proprietary decryption (zero Kirk keys).
 */
export function inspectPspMediaHeader(
  filename: string,
  headerBytes: Uint8Array,
): PspMediaHeaderInspection {
  const lower = filename.toLowerCase();
  if (headerBytes.byteLength >= 4) {
    const b0 = headerBytes[0]!;
    const b1 = headerBytes[1]!;
    const b2 = headerBytes[2]!;
    const b3 = headerBytes[3]!;
    // "~PSP" (0x7E 0x50 0x53 0x50) encrypted PRX/EBOOT binary
    if (b0 === 0x7e && b1 === 0x50 && b2 === 0x53 && b3 === 0x50) {
      return {
        format: "encrypted-psp",
        encrypted: true,
        notice:
          "Encrypted PSP executable detected (~PSP). wasmulator is clean-room and contains zero proprietary decryption keys — please supply an unencrypted homebrew ELF/PBP or user-decrypted image.",
      };
    }
    // "CISO" compressed ISO
    if (b0 === 0x43 && b1 === 0x49 && b2 === 0x53 && b3 === 0x4f) {
      return { format: "cso", encrypted: false };
    }
    // "\x00PBP" EBOOT.PBP container
    if (b0 === 0x00 && b1 === 0x50 && b2 === 0x42 && b3 === 0x50) {
      // Check DATA.PSP offset (u32 LE at offset 0x20) for embedded encrypted ~PSP
      if (headerBytes.byteLength >= 0x24) {
        const view = new DataView(headerBytes.buffer, headerBytes.byteOffset, headerBytes.byteLength);
        const dataPspOff = view.getUint32(0x20, true);
        if (
          dataPspOff + 4 <= headerBytes.byteLength &&
          headerBytes[dataPspOff] === 0x7e &&
          headerBytes[dataPspOff + 1] === 0x50 &&
          headerBytes[dataPspOff + 2] === 0x53 &&
          headerBytes[dataPspOff + 3] === 0x50
        ) {
          return {
            format: "encrypted-psp",
            encrypted: true,
            notice:
              "Encrypted EBOOT.PBP detected (~PSP payload). wasmulator contains zero proprietary decryption keys — only unencrypted homebrew or user-decrypted images are supported.",
          };
        }
      }
      return { format: "pbp", encrypted: false };
    }
    // "\x7fELF"
    if (b0 === 0x7f && b1 === 0x45 && b2 === 0x4c && b3 === 0x46) {
      return { format: lower.endsWith(".prx") ? "prx" : "elf", encrypted: false };
    }
  }
  if (lower.endsWith(".cso")) return { format: "cso", encrypted: false };
  if (lower.endsWith(".iso")) return { format: "iso", encrypted: false };
  if (lower.endsWith(".pbp")) return { format: "pbp", encrypted: false };
  if (lower.endsWith(".prx")) return { format: "prx", encrypted: false };
  if (lower.endsWith(".elf")) return { format: "elf", encrypted: false };
  return { format: "unknown", encrypted: false };
}

export interface VirtualMs0Snapshot {
  readonly files: readonly StoredFileMeta[];
  readonly totalBytes: number;
  readonly dirtyCount: number;
  readonly readOnly: boolean;
  readonly lockState: OpfsLockState;
  readonly flushStatus: FlushStatus;
}

/**
 * OPFS-backed PSP Virtual Memory Stick (`ms0:/`) directory store with:
 * - In-memory dirty write buffer coalesced via 2-second debounced auto-flush (+ immediate flush on
 *   pause / manual save / eject / pagehide / visibilitychange)
 * - `BroadcastChannel("wasmulator-opfs-locks")` exclusive multi-tab lock guard +
 *   `NoModificationAllowedError` non-destructive Read-Only fallback.
 */
export class VirtualMemoryStickStore {
  private readonly opfs: OpfsStore;
  private readonly locks: OpfsLockManager;
  private readonly flushCtrl: DebouncedFlushController;
  private readonly pendingWrites = new Map<string, Uint8Array>();
  private readonly pendingDeletes = new Set<string>();
  private readonly cache = new Map<string, Uint8Array>();
  private readonly listeners = new Set<() => void>();
  private lockState: OpfsLockState = { resourceKey: PSP_MS0_LOCK_KEY, status: "released" };
  private unsubLock: (() => void) | null = null;
  private unsubFlush: (() => void) | null = null;

  constructor(opfs: OpfsStore, locks: OpfsLockManager, debounceMs = 2000) {
    this.opfs = opfs;
    this.locks = locks;
    this.flushCtrl = new DebouncedFlushController((reason) => this.flushPendingToOpfs(reason), debounceMs);
    this.unsubLock = this.locks.onChange((state) => {
      if (state.resourceKey === PSP_MS0_LOCK_KEY) {
        this.lockState = state;
        this.emit();
      }
    });
    this.unsubFlush = this.flushCtrl.onStatus(() => this.emit());
  }

  onChange(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  async acquireLock(probeTimeoutMs = 60): Promise<OpfsLockState> {
    this.lockState = await this.locks.acquire(PSP_MS0_LOCK_KEY, probeTimeoutMs);
    this.emit();
    return this.lockState;
  }

  releaseLock(): void {
    this.locks.release(PSP_MS0_LOCK_KEY);
    this.lockState = this.locks.getState(PSP_MS0_LOCK_KEY);
    this.emit();
  }

  isReadOnly(): boolean {
    return this.lockState.status === "read-only-conflict" || this.locks.isReadOnly(PSP_MS0_LOCK_KEY);
  }

  getLockState(): OpfsLockState {
    return this.lockState;
  }

  getFlushStatus(): FlushStatus {
    return this.flushCtrl.getStatus();
  }

  /**
   * Queues a write into `ms0:/<path>` and starts the 2-second debounced OPFS flush timer.
   * Rejects non-destructively when in Read-Only multi-tab lock conflict mode.
   */
  writeFile(ms0Path: string, bytes: Uint8Array): { readonly ok: boolean; readonly path: string; readonly readOnlyBlocked?: boolean } {
    const norm = normalizeMs0Path(ms0Path);
    if (!norm) {
      throw new Error(`Invalid ms0:/ path '${ms0Path}'`);
    }
    if (this.isReadOnly()) {
      return { ok: false, path: norm, readOnlyBlocked: true };
    }
    const copy = new Uint8Array(bytes);
    this.cache.set(norm, copy);
    this.pendingDeletes.delete(norm);
    this.pendingWrites.set(norm, copy);
    this.flushCtrl.markDirty();
    this.emit();
    return { ok: true, path: norm };
  }

  async readFile(ms0Path: string): Promise<Uint8Array | null> {
    const norm = normalizeMs0Path(ms0Path);
    if (!norm || this.pendingDeletes.has(norm)) return null;
    const cached = this.cache.get(norm);
    if (cached) return new Uint8Array(cached);
    const loaded = await this.opfs.readMs0File(norm);
    if (loaded) {
      this.cache.set(norm, new Uint8Array(loaded));
    }
    return loaded;
  }

  deleteFile(ms0Path: string): { readonly ok: boolean; readonly path: string; readonly readOnlyBlocked?: boolean } {
    const norm = normalizeMs0Path(ms0Path);
    if (!norm) return { ok: false, path: "" };
    if (this.isReadOnly()) {
      return { ok: false, path: norm, readOnlyBlocked: true };
    }
    this.cache.delete(norm);
    this.pendingWrites.delete(norm);
    this.pendingDeletes.add(norm);
    this.flushCtrl.markDirty();
    this.emit();
    return { ok: true, path: norm };
  }

  async flushNow(reason: FlushReason): Promise<boolean> {
    if (this.isReadOnly()) return false;
    return this.flushCtrl.flushNow(reason);
  }

  async listFiles(dirPrefix = ""): Promise<StoredFileMeta[]> {
    const normPrefix = dirPrefix ? normalizeMs0Path(dirPrefix) : "";
    const persisted = await this.opfs.listMs0Files(normPrefix);
    const byKey = new Map<string, StoredFileMeta>();
    for (const item of persisted) {
      if (!this.pendingDeletes.has(item.key)) {
        byKey.set(item.key, item);
      }
    }
    const now = Date.now();
    for (const [key, bytes] of this.pendingWrites.entries()) {
      if (!normPrefix || key.startsWith(`${normPrefix}/`) || key === normPrefix) {
        byKey.set(key, {
          key,
          name: key,
          sizeBytes: bytes.byteLength,
          updatedAt: now,
        });
      }
    }
    return Array.from(byKey.values()).sort((a, b) => a.key.localeCompare(b.key));
  }

  async getSnapshot(): Promise<VirtualMs0Snapshot> {
    const files = await this.listFiles();
    let totalBytes = 0;
    for (const f of files) totalBytes += f.sizeBytes;
    return {
      files,
      totalBytes,
      dirtyCount: this.pendingWrites.size + this.pendingDeletes.size,
      readOnly: this.isReadOnly(),
      lockState: this.lockState,
      flushStatus: this.flushCtrl.getStatus(),
    };
  }

  dispose(): void {
    this.unsubLock?.();
    this.unsubFlush?.();
    this.flushCtrl.dispose();
    this.listeners.clear();
  }

  private async flushPendingToOpfs(_reason: FlushReason): Promise<void> {
    if (this.isReadOnly()) return;
    const writes = Array.from(this.pendingWrites.entries());
    const deletes = Array.from(this.pendingDeletes.values());
    this.pendingWrites.clear();
    this.pendingDeletes.clear();

    try {
      for (const [path, bytes] of writes) {
        await this.opfs.writeMs0File(path, bytes);
      }
      for (const path of deletes) {
        await this.opfs.deleteMs0File(path);
      }
    } catch (err) {
      // Restore un-flushed entries safely
      for (const [path, bytes] of writes) {
        if (!this.pendingWrites.has(path)) this.pendingWrites.set(path, bytes);
      }
      for (const path of deletes) {
        this.pendingDeletes.add(path);
      }
      if (isOpfsLockError(err)) {
        this.lockState = this.locks.markSyncHandleConflict(
          PSP_MS0_LOCK_KEY,
          "ms0:/ Memory Stick OPFS lock held by another tab (NoModificationAllowedError).",
        );
        this.emit();
        return;
      }
      throw err;
    }
    this.emit();
  }

  private emit(): void {
    for (const fn of this.listeners) {
      fn();
    }
  }
}

/**
 * Clean-room Game Boy / Game Boy Color cartridge header inspector (`$0134..$0149`).
 * Extracts CGB compatibility (`$0143`), MBC hardware type (`$0147`: ROM Only, MBC1, MBC2,
 * MBC3/+RTC, MBC5/+Rumble, HuC1, MMM01), and external RAM capacity (`$0149`, incl. MBC30 64 KiB).
 */
export function inspectGbCartridgeHeader(bytes: Uint8Array): GbCartridgeHeaderInfo {
  if (bytes.byteLength < 0x0150) {
    return {
      title: "",
      cgbFlag: 0,
      cgbSupported: false,
      cgbOnly: false,
      cartridgeType: 0,
      mbcKind: "rom-only",
      hasBattery: false,
      hasRtc: false,
      hasRumble: false,
      ramSizeBytes: 0,
    };
  }

  const cgbFlag = bytes[0x0143]!;
  const cgbOnly = cgbFlag === 0xc0;
  const cgbSupported = cgbFlag === 0x80 || cgbFlag === 0xc0;
  const titleEnd = cgbSupported ? 0x0143 : 0x0144;
  let title = "";
  for (let i = 0x0134; i < titleEnd; i++) {
    const ch = bytes[i]!;
    if (ch === 0) break;
    if (ch >= 0x20 && ch <= 0x7e) {
      title += String.fromCharCode(ch);
    }
  }

  const cartridgeType = bytes[0x0147]!;
  let mbcKind: GbCartridgeMbcKind = "unknown";
  let hasBattery = false;
  let hasRtc = false;
  let hasRumble = false;

  switch (cartridgeType) {
    case 0x00:
    case 0x08:
      mbcKind = "rom-only";
      break;
    case 0x09:
      mbcKind = "rom-only";
      hasBattery = true;
      break;
    case 0x01:
    case 0x02:
      mbcKind = "mbc1";
      break;
    case 0x03:
      mbcKind = "mbc1";
      hasBattery = true;
      break;
    case 0x05:
      mbcKind = "mbc2";
      break;
    case 0x06:
      mbcKind = "mbc2";
      hasBattery = true;
      break;
    case 0x0b:
    case 0x0c:
      mbcKind = "mmm01";
      break;
    case 0x0d:
      mbcKind = "mmm01";
      hasBattery = true;
      break;
    case 0x0f:
    case 0x10:
      mbcKind = "mbc3";
      hasBattery = true;
      hasRtc = true;
      break;
    case 0x11:
    case 0x12:
      mbcKind = "mbc3";
      break;
    case 0x13:
      mbcKind = "mbc3";
      hasBattery = true;
      break;
    case 0x19:
    case 0x1a:
      mbcKind = "mbc5";
      break;
    case 0x1b:
      mbcKind = "mbc5";
      hasBattery = true;
      break;
    case 0x1c:
    case 0x1d:
      mbcKind = "mbc5";
      hasRumble = true;
      break;
    case 0x1e:
      mbcKind = "mbc5";
      hasBattery = true;
      hasRumble = true;
      break;
    case 0xff:
      mbcKind = "huc1";
      hasBattery = true;
      break;
    default:
      mbcKind = "unknown";
      break;
  }

  const ramCode = bytes[0x0149]!;
  let ramSizeBytes = 0;
  if (mbcKind === "mbc2") {
    ramSizeBytes = 512;
  } else {
    switch (ramCode) {
      case 0x00:
        ramSizeBytes = 0;
        break;
      case 0x01:
        ramSizeBytes = 2048;
        break;
      case 0x02:
        ramSizeBytes = 8192;
        break;
      case 0x03:
        ramSizeBytes = 32768;
        break;
      case 0x04:
        ramSizeBytes = 131072;
        break;
      case 0x05:
        ramSizeBytes = 65536;
        break;
      default:
        ramSizeBytes = 8192;
        break;
    }
  }

  return {
    title: title.trim(),
    cgbFlag,
    cgbSupported,
    cgbOnly,
    cartridgeType,
    mbcKind,
    hasBattery,
    hasRtc,
    hasRumble,
    ramSizeBytes,
  };
}

/**
 * Validates optional BYO GB / GBC boot ROM slot byte sizes (`gb-boot`: 256 B, `gbc-boot`: 2304 B).
 */
export function validateGbBootRomBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  if (slotKey === "gb-boot" && bytes.byteLength !== GB_BOOT_ROM_SIZE_BYTES) {
    return {
      ok: false,
      error: `Invalid DMG boot ROM size (${bytes.byteLength} B). Expected exactly ${GB_BOOT_ROM_SIZE_BYTES} B.`,
    };
  }
  if (slotKey === "gbc-boot" && bytes.byteLength !== GBC_BOOT_ROM_SIZE_BYTES) {
    return {
      ok: false,
      error: `Invalid CGB boot ROM size (${bytes.byteLength} B). Expected exactly ${GBC_BOOT_ROM_SIZE_BYTES} B.`,
    };
  }
  return { ok: true };
}

export function createDefaultGbMbc3Rtc(timestampUnixSec = Math.floor(Date.now() / 1000)): GbMbc3RtcState {
  return {
    seconds: 0,
    minutes: 0,
    hours: 0,
    daysLow: 0,
    daysHigh: 0,
    latchedSeconds: 0,
    latchedMinutes: 0,
    latchedHours: 0,
    latchedDaysLow: 0,
    latchedDaysHigh: 0,
    timestampUnixSec: Math.max(0, Math.floor(timestampUnixSec)),
  };
}

/**
 * Encodes MBC3 RTC state into the standard 48-byte little-endian binary footer layout:
 * 5 live registers (`u32 LE` × 5) + 5 latched registers (`u32 LE` × 5) + Unix epoch seconds (`u64 LE`).
 */
export function encodeGbMbc3Rtc(state: GbMbc3RtcState): Uint8Array {
  const out = new Uint8Array(GB_MBC3_RTC_BYTES);
  const view = new DataView(out.buffer);
  view.setUint32(0, state.seconds & 0x3f, true);
  view.setUint32(4, state.minutes & 0x3f, true);
  view.setUint32(8, state.hours & 0x1f, true);
  view.setUint32(12, state.daysLow & 0xff, true);
  view.setUint32(16, state.daysHigh & 0xc1, true);
  view.setUint32(20, state.latchedSeconds & 0x3f, true);
  view.setUint32(24, state.latchedMinutes & 0x3f, true);
  view.setUint32(28, state.latchedHours & 0x1f, true);
  view.setUint32(32, state.latchedDaysLow & 0xff, true);
  view.setUint32(36, state.latchedDaysHigh & 0xc1, true);
  view.setBigUint64(40, BigInt(Math.max(0, Math.floor(state.timestampUnixSec))), true);
  return out;
}

/**
 * Decodes a 48-byte little-endian MBC3 RTC binary payload.
 */
export function decodeGbMbc3Rtc(bytes: Uint8Array): GbMbc3RtcState {
  if (bytes.byteLength < GB_MBC3_RTC_BYTES) {
    throw new Error(
      `Invalid MBC3 RTC payload (${bytes.byteLength} B). Expected ${GB_MBC3_RTC_BYTES} bytes.`,
    );
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, GB_MBC3_RTC_BYTES);
  return {
    seconds: view.getUint32(0, true) & 0x3f,
    minutes: view.getUint32(4, true) & 0x3f,
    hours: view.getUint32(8, true) & 0x1f,
    daysLow: view.getUint32(12, true) & 0xff,
    daysHigh: view.getUint32(16, true) & 0xc1,
    latchedSeconds: view.getUint32(20, true) & 0x3f,
    latchedMinutes: view.getUint32(24, true) & 0x3f,
    latchedHours: view.getUint32(28, true) & 0x1f,
    latchedDaysLow: view.getUint32(32, true) & 0xff,
    latchedDaysHigh: view.getUint32(36, true) & 0xc1,
    timestampUnixSec: Number(view.getBigUint64(40, true)),
  };
}

/**
 * Packs cartridge battery SRAM and optional 48-byte MBC3 RTC state into one OPFS `.sav` blob.
 */
export function packGbBatteryAndRtc(
  sram: Uint8Array,
  rtc: GbMbc3RtcState | null,
): Uint8Array {
  if (!rtc) {
    return new Uint8Array(sram);
  }
  const rtcBytes = encodeGbMbc3Rtc(rtc);
  const out = new Uint8Array(sram.byteLength + GB_MBC3_RTC_BYTES);
  out.set(sram, 0);
  out.set(rtcBytes, sram.byteLength);
  return out;
}

/**
 * Unpacks an OPFS `.sav` blob into battery SRAM plus optional 48-byte MBC3 RTC tail.
 */
export function unpackGbBatteryAndRtc(
  bytes: Uint8Array,
  expectedSramBytes: number,
): { readonly sram: Uint8Array; readonly rtc: GbMbc3RtcState | null } {
  const sramLen = Math.max(0, expectedSramBytes | 0);
  if (bytes.byteLength === GB_MBC3_RTC_BYTES && sramLen === 0) {
    return {
      sram: new Uint8Array(0),
      rtc: decodeGbMbc3Rtc(bytes),
    };
  }
  if (sramLen > 0 && bytes.byteLength >= sramLen + GB_MBC3_RTC_BYTES) {
    return {
      sram: new Uint8Array(bytes.subarray(0, sramLen)),
      rtc: decodeGbMbc3Rtc(bytes.subarray(sramLen, sramLen + GB_MBC3_RTC_BYTES)),
    };
  }
  return {
    sram: new Uint8Array(bytes),
    rtc: null,
  };
}

/** Standard 8-byte formatted PC Engine 2 KiB BRAM header (`"HUBM"` + end `$8800` + free `$8010`). */
export const PCE_BRAM_HUBM_HEADER = new Uint8Array([
  0x48, 0x55, 0x42, 0x4d, 0x00, 0x88, 0x10, 0x80,
]);

/**
 * Creates a clean-room formatted 2 KiB (`2048`-byte) PC Engine Backup RAM (BRAM) image
 * initialized with the standard `HUBM` header.
 */
export function createFormattedPceBram(): Uint8Array {
  const bram = new Uint8Array(PCE_BRAM_SIZE_BYTES);
  bram.set(PCE_BRAM_HUBM_HEADER, 0);
  return bram;
}

export function hasPceBramHubmHeader(bytes: Uint8Array): boolean {
  return (
    bytes.byteLength >= 4 &&
    bytes[0] === 0x48 &&
    bytes[1] === 0x55 &&
    bytes[2] === 0x42 &&
    bytes[3] === 0x4d
  );
}

/**
 * Normalizes a BRAM byte array to exact 2 KiB (`2048` bytes), zero-padding shorter buffers
 * or clamping longer buffers without modifying valid `HUBM` data.
 */
export function normalizePceBramBytes(bytes: Uint8Array): Uint8Array {
  const out = new Uint8Array(PCE_BRAM_SIZE_BYTES);
  out.set(bytes.subarray(0, PCE_BRAM_SIZE_BYTES), 0);
  return out;
}

/**
 * Validates an optional local BYO PCE System Card ROM image (`pce-syscard`):
 * accepts standard System Card v1/v2 (128 KiB), Super System Card v3 / Arcade Card (256 KiB),
 * and open homebrew stubs (8 KiB–1 MiB, with optional 512-byte copier header).
 */
export function validatePceSysCardBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  if (slotKey !== "pce-syscard") {
    return { ok: true };
  }
  const len = bytes.byteLength;
  const effectiveLen = len % 8192 === 512 ? len - 512 : len;
  if (effectiveLen < 8192 || effectiveLen > 1024 * 1024 || effectiveLen % 8192 !== 0) {
    return {
      ok: false,
      error: `Invalid PCE System Card size (${len} B). Expected an 8 KiB-aligned ROM between 8 KiB and 1 MiB (e.g. 128 KiB / 256 KiB, optional 512 B header).`,
    };
  }
  return { ok: true };
}

/**
 * Validates optional BYO PSX BIOS slot byte size (`psx-bios`: 512 KiB = 524,288 bytes).
 */
export function validatePsxBiosBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  if (slotKey === "psx-bios" && bytes.byteLength !== PSX_BIOS_SIZE_BYTES) {
    return {
      ok: false,
      error: `Invalid PSX BIOS size (${bytes.byteLength} B). Expected exactly ${PSX_BIOS_SIZE_BYTES} B (512 KiB).`,
    };
  }
  return { ok: true };
}

/**
 * Returns a concise clean-room size hint for PC-8801 optional BYO firmware slots so users
 * clearly see split 128 KiB Kanji Lv1 + 128 KiB Kanji Lv2 vs combined 256 KiB Lv1+Lv2,
 * 2 KiB / 8 KiB Disk BIOS, and 32 KiB N-BASIC ROM requirements.
 */
export function getPc88FirmwareSlotHint(slotKey: string): string | undefined {
  switch (slotKey) {
    case "pc88-n88":
      return "32 KiB";
    case "pc88-n88-0":
    case "pc88-n88-1":
    case "pc88-n88-2":
    case "pc88-n88-3":
      return "8 KiB";
    case "pc88-n80":
      return "32 KiB (BYO N-mode)";
    case "pc88-disk":
      return "2 KiB or 8 KiB";
    case "pc88-kanji":
      return "128 KiB (Lv1) or 256 KiB (combined Lv1+Lv2)";
    case "pc88-kanji2":
      return "128 KiB (Lv2 when split from Lv1)";
    default:
      return undefined;
  }
}

/**
 * Validates optional local BYO PC-8801 ROM image sizes across all 9 locked firmware slots:
 * - `pc88-n88`: 32 KiB (32,768 B)
 * - `pc88-n88-0..3`: 8 KiB (8,192 B) each
 * - `pc88-n80`: 32 KiB (32,768 B)
 * - `pc88-disk`: 2 KiB (2,048 B) or 8 KiB (8,192 B)
 * - `pc88-kanji`: 128 KiB (131,072 B, Lv1) or 256 KiB (262,144 B, combined Lv1+Lv2)
 * - `pc88-kanji2`: 128 KiB (131,072 B, Lv2 split from Lv1)
 */
export function validatePc88FirmwareBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  const len = bytes.byteLength;
  switch (slotKey) {
    case "pc88-n88":
      if (len !== 32768) {
        return {
          ok: false,
          error: `Invalid PC-8801 N88-BASIC Main ROM size (${len} B). Expected exactly 32768 B (32 KiB).`,
        };
      }
      return { ok: true };
    case "pc88-n88-0":
    case "pc88-n88-1":
    case "pc88-n88-2":
    case "pc88-n88-3":
      if (len !== 8192) {
        return {
          ok: false,
          error: `Invalid PC-8801 Ext ROM '${slotKey}' size (${len} B). Expected exactly 8192 B (8 KiB).`,
        };
      }
      return { ok: true };
    case "pc88-n80":
      if (len !== 32768) {
        return {
          ok: false,
          error: `Invalid PC-8801 N-BASIC ROM size (${len} B). Expected exactly 32768 B (32 KiB).`,
        };
      }
      return { ok: true };
    case "pc88-disk":
      if (len !== 2048 && len !== 8192) {
        return {
          ok: false,
          error: `Invalid PC-8801 Sub-CPU Disk BIOS size (${len} B). Expected 2048 B (2 KiB) or 8192 B (8 KiB).`,
        };
      }
      return { ok: true };
    case "pc88-kanji":
      if (len !== 131072 && len !== 262144) {
        return {
          ok: false,
          error: `Invalid PC-8801 Kanji ROM size (${len} B). Expected 131072 B (128 KiB Lv1) or 262144 B (256 KiB combined Lv1+Lv2).`,
        };
      }
      return { ok: true };
    case "pc88-kanji2":
      if (len !== 131072) {
        return {
          ok: false,
          error: `Invalid PC-8801 Kanji Lv2 ROM size (${len} B). Expected exactly 131072 B (128 KiB).`,
        };
      }
      return { ok: true };
    default:
      return { ok: true };
  }
}

export interface PceMediaHeaderInspection {
  readonly format: "hucard" | "supergrafx" | "chd" | "cue" | "bin" | "unknown";
  readonly hasCopierHeader: boolean;
  readonly isOptical: boolean;
}

/**
 * Clean-room media inspector for PC Engine / SuperGrafx HuCards (`.pce`, `.sgx`) and
 * CD-ROM² optical disc images (`.cue`, `.bin`, `.chd` MComprHD magic).
 */
export function inspectPceMediaHeader(
  filename: string,
  headerBytes: Uint8Array,
  totalSize = headerBytes.byteLength,
): PceMediaHeaderInspection {
  const lower = filename.toLowerCase();
  // CHD magic "MComprHD" (4D 43 6F 6D 70 72 48 44)
  if (
    headerBytes.byteLength >= 8 &&
    headerBytes[0] === 0x4d &&
    headerBytes[1] === 0x43 &&
    headerBytes[2] === 0x6f &&
    headerBytes[3] === 0x6d &&
    headerBytes[4] === 0x70 &&
    headerBytes[5] === 0x72 &&
    headerBytes[6] === 0x48 &&
    headerBytes[7] === 0x44
  ) {
    return { format: "chd", hasCopierHeader: false, isOptical: true };
  }
  if (lower.endsWith(".chd")) {
    return { format: "chd", hasCopierHeader: false, isOptical: true };
  }
  if (lower.endsWith(".cue")) {
    return { format: "cue", hasCopierHeader: false, isOptical: true };
  }
  if (lower.endsWith(".bin")) {
    return { format: "bin", hasCopierHeader: false, isOptical: true };
  }
  const hasCopierHeader = totalSize > 512 && totalSize % 8192 === 512;
  if (lower.endsWith(".sgx")) {
    return { format: "supergrafx", hasCopierHeader, isOptical: false };
  }
  if (lower.endsWith(".pce")) {
    return { format: "hucard", hasCopierHeader, isOptical: false };
  }
  return { format: "unknown", hasCopierHeader: false, isOptical: false };
}

/**
 * Formats a clean-room blank 128 KiB PSX Memory Card image (1024 frames × 128 bytes):
 * - Frame 0: `"MC"` header (`0x4D, 0x43`) with zero-filled body and XOR checksum at byte 127
 * - Frames 1..15: free directory entries (`0xA0` status + `0xFFFF` next-block link + XOR checksum)
 * - Frames 16..35: broken sector list initialized to `0xFFFFFFFF` + XOR checksum
 */
export function createBlankPsxMemoryCard(): Uint8Array {
  const card = new Uint8Array(PSX_MEMORY_CARD_SIZE_BYTES);
  // Frame 0: Header frame ("MC" + zeros + XOR checksum)
  card[0] = 0x4d;
  card[1] = 0x43;
  card[127] = 0x4d ^ 0x43;

  // Frames 1..15: 15 free directory slot entries
  for (let slot = 1; slot <= 15; slot++) {
    const base = slot * 128;
    card[base] = 0xa0; // Free block state
    card[base + 8] = 0xff; // Next block pointer = 0xFFFF (none)
    card[base + 9] = 0xff;
    let xor = 0;
    for (let i = 0; i < 127; i++) xor ^= card[base + i]!;
    card[base + 127] = xor & 0xff;
  }

  // Frames 16..35: Empty broken-sector list
  for (let idx = 16; idx <= 35; idx++) {
    const base = idx * 128;
    card[base] = 0xff;
    card[base + 1] = 0xff;
    card[base + 2] = 0xff;
    card[base + 3] = 0xff;
    card[base + 8] = 0xff;
    card[base + 9] = 0xff;
    let xor = 0;
    for (let i = 0; i < 127; i++) xor ^= card[base + i]!;
    card[base + 127] = xor & 0xff;
  }

  return card;
}

export interface PsxMediaHeaderInspection {
  readonly format: "psexe" | "chd" | "cue" | "cd-bin-2352" | "cd-iso-2048" | "m3u" | "unknown";
  readonly isPsx: boolean;
  readonly isPspUmd: boolean;
}

/**
 * Clean-room header inspector for PSX discs and homebrew executables (`PS-X EXE`, CHD v4/v5
 * `MComprHD`, `.cue`, raw 2352B CD-ROM sync, and ISO9660 PVD) ensuring zero collision with
 * PSP UMD `.iso`/`.cso` images.
 */
export function inspectPsxMediaHeader(
  filename: string,
  headerBytes: Uint8Array,
): PsxMediaHeaderInspection {
  const lower = filename.toLowerCase();
  const matchAscii = (offset: number, text: string): boolean => {
    if (offset < 0 || offset + text.length > headerBytes.byteLength) return false;
    for (let i = 0; i < text.length; i++) {
      if (headerBytes[offset + i] !== text.charCodeAt(i)) return false;
    }
    return true;
  };

  if (matchAscii(0, "PS-X EXE")) {
    return { format: "psexe", isPsx: true, isPspUmd: false };
  }
  if (matchAscii(0, "MComprHD")) {
    return { format: "chd", isPsx: true, isPspUmd: false };
  }
  if (matchAscii(0, "CISO") || matchAscii(0, "~PSP")) {
    return { format: "unknown", isPsx: false, isPspUmd: true };
  }

  let hasRawSync = headerBytes.byteLength >= 12 && headerBytes[0] === 0x00 && headerBytes[11] === 0x00;
  if (hasRawSync) {
    for (let i = 1; i <= 10; i++) {
      if (headerBytes[i] !== 0xff) {
        hasRawSync = false;
        break;
      }
    }
  }
  if (hasRawSync) {
    return { format: "cd-bin-2352", isPsx: true, isPspUmd: false };
  }

  const pvdOffsets = [0x8000, 16 * 2352 + 24, 16 * 2352 + 16];
  const psxSysId = String.fromCharCode(
    0x50,
    0x4c,
    0x41,
    0x59,
    0x53,
    0x54,
    0x41,
    0x54,
    0x49,
    0x4f,
    0x4e,
  );
  for (const off of pvdOffsets) {
    if (off + 40 <= headerBytes.byteLength && headerBytes[off] === 0x01 && matchAscii(off + 1, "CD001")) {
      if (matchAscii(off + 8, "PSP GAME")) {
        return { format: "unknown", isPsx: false, isPspUmd: true };
      }
      if (matchAscii(off + 8, psxSysId) || matchAscii(off + 0x400, "CD-XA001")) {
        return {
          format: off === 0x8000 ? "cd-iso-2048" : "cd-bin-2352",
          isPsx: true,
          isPspUmd: false,
        };
      }
    }
  }

  if (lower.endsWith(".cue")) return { format: "cue", isPsx: true, isPspUmd: false };
  if (lower.endsWith(".chd")) return { format: "chd", isPsx: true, isPspUmd: false };
  if (lower.endsWith(".psexe") || lower.endsWith(".psx")) {
    return { format: "psexe", isPsx: true, isPspUmd: false };
  }
  if (lower.endsWith(".m3u")) return { format: "m3u", isPsx: true, isPspUmd: false };
  return { format: "unknown", isPsx: false, isPspUmd: lower.endsWith(".iso") || lower.endsWith(".cso") };
}

/**
 * Validates optional local BYO Sega Master System / Game Gear BIOS images (`sms-bios`, `gg-bios`).
 * Accepts standard 1 KiB–512 KiB BIOS ROMs (with optional 512-byte copier header).
 */
export function validateSmsFirmwareBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  if (slotKey !== "sms-bios" && slotKey !== "gg-bios") {
    return { ok: true };
  }
  const len = bytes.byteLength;
  const effectiveLen = len > 512 && len % 1024 === 512 ? len - 512 : len;
  if (effectiveLen < 1024 || effectiveLen > 512 * 1024 || effectiveLen % 1024 !== 0) {
    return {
      ok: false,
      error: `Invalid ${slotKey} ROM size (${len} B). Expected a 1 KiB-aligned BIOS image between 1 KiB and 512 KiB.`,
    };
  }
  return { ok: true };
}

/** Standard Sharp X68000 2HD `.xdf` floppy byte size (77 cyl × 2 heads × 8 sec × 1024 B). */
export const X68K_XDF_STANDARD_SIZE_BYTES = 1_261_568;

/**
 * Validates optional local BYO X68000 / X68030 ROM slot byte sizes:
 * - `x68k-ipl`:   128 KiB (`131,072` B)
 * - `x68k-cgrom`: 768 KiB (`786,432` B)
 * - `x68k-scsi`:    8 KiB (`8,192` B)
 */
export function validateX68kFirmwareBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  if (slotKey === "x68k-ipl" && bytes.byteLength !== X68K_IPL_ROM_SIZE_BYTES) {
    return {
      ok: false,
      error: `Invalid X68000 IPL ROM size (${bytes.byteLength} B). Expected exactly ${X68K_IPL_ROM_SIZE_BYTES} B (128 KiB).`,
    };
  }
  if (slotKey === "x68k-cgrom" && bytes.byteLength !== X68K_CGROM_SIZE_BYTES) {
    return {
      ok: false,
      error: `Invalid X68000 CGROM size (${bytes.byteLength} B). Expected exactly ${X68K_CGROM_SIZE_BYTES} B (768 KiB).`,
    };
  }
  if (slotKey === "x68k-scsi" && bytes.byteLength !== X68K_SCSI_ROM_SIZE_BYTES) {
    return {
      ok: false,
      error: `Invalid X68000 SCSI ROM size (${bytes.byteLength} B). Expected exactly ${X68K_SCSI_ROM_SIZE_BYTES} B (8 KiB).`,
    };
  }
  return { ok: true };
}

export interface MdMediaHeaderInspection {
  readonly format: "md-flat" | "smd-interleaved" | "unknown";
  readonly hasCopierHeader: boolean;
  readonly regionHint: "auto" | "ntsc-u" | "ntsc-j" | "pal";
}

/**
 * Clean-room header inspector for Mega Drive cartridges (`.md`, `.gen`, `.smd`).
 * Recognizes Super Magic Drive 512-byte copier headers and `$01F0..$01FF` region tags (`J`/`U`/`E`).
 */
export function inspectMdMediaHeader(
  filename: string,
  bytes: Uint8Array,
): MdMediaHeaderInspection {
  const lower = filename.toLowerCase();
  const isSmdCopier =
    bytes.byteLength >= 512 &&
    bytes[8] === 0xaa &&
    bytes[9] === 0xbb &&
    bytes[10] === 0x06;
  if (isSmdCopier || lower.endsWith(".smd")) {
    return {
      format: "smd-interleaved",
      hasCopierHeader: isSmdCopier || (bytes.byteLength > 512 && bytes.byteLength % 16384 === 512),
      regionHint: "auto",
    };
  }

  let regionHint: "auto" | "ntsc-u" | "ntsc-j" | "pal" = "auto";
  if (bytes.byteLength >= 0x200) {
    let regionStr = "";
    for (let i = 0x1f0; i < 0x200; i++) {
      const ch = bytes[i]!;
      if (ch >= 0x20 && ch <= 0x7e) {
        regionStr += String.fromCharCode(ch);
      }
    }
    const upper = regionStr.trim().toUpperCase();
    if (upper.includes("U")) regionHint = "ntsc-u";
    else if (upper.includes("J")) regionHint = "ntsc-j";
    else if (upper.includes("E")) regionHint = "pal";
  }

  if (lower.endsWith(".md") || lower.endsWith(".gen") || bytes.byteLength >= 0x200) {
    return { format: "md-flat", hasCopierHeader: false, regionHint };
  }
  return { format: "unknown", hasCopierHeader: false, regionHint: "auto" };
}

export interface SmsMediaHeaderInspection {
  readonly format: "sms" | "gg" | "sg1000" | "unknown";
  readonly hasTmrSegaHeader: boolean;
  readonly hasCopierHeader: boolean;
  readonly suggestedProfile: "sms-ntsc" | "sms-pal" | "sms-japan-fm" | "game-gear" | "sg1000";
}

/**
 * Clean-room header inspector for Sega Master System, Game Gear & SG-1000 cartridges
 * (`.sms`, `.gg`, `.sg`) with `"TMR SEGA"` header detection (`$7FF0` / `$3FF0` / `$1FF0`).
 */
export function inspectSmsMediaHeader(
  filename: string,
  bytes: Uint8Array,
): SmsMediaHeaderInspection {
  const lower = filename.toLowerCase();
  const hasCopierHeader = bytes.byteLength > 512 && bytes.byteLength % 16384 === 512;
  const baseOffset = hasCopierHeader ? 512 : 0;

  const matchTmr = (off: number): boolean => {
    const abs = baseOffset + off;
    if (abs + 16 > bytes.byteLength) return false;
    const sig = "TMR SEGA";
    for (let i = 0; i < sig.length; i++) {
      if (bytes[abs + i] !== sig.charCodeAt(i)) return false;
    }
    return true;
  };

  let headerOff = -1;
  for (const off of [0x7ff0, 0x3ff0, 0x1ff0]) {
    if (matchTmr(off)) {
      headerOff = baseOffset + off;
      break;
    }
  }
  const hasTmrSegaHeader = headerOff >= 0;

  if (lower.endsWith(".sg")) {
    return {
      format: "sg1000",
      hasTmrSegaHeader,
      hasCopierHeader,
      suggestedProfile: "sg1000",
    };
  }
  if (lower.endsWith(".gg")) {
    return {
      format: "gg",
      hasTmrSegaHeader,
      hasCopierHeader,
      suggestedProfile: "game-gear",
    };
  }

  let suggestedProfile: "sms-ntsc" | "sms-pal" | "sms-japan-fm" | "game-gear" | "sg1000" =
    "sms-ntsc";
  let format: "sms" | "gg" | "sg1000" | "unknown" = lower.endsWith(".sms") ? "sms" : "unknown";

  if (hasTmrSegaHeader) {
    const regionNibble = (bytes[headerOff + 15]! >>> 4) & 0x0f;
    if (regionNibble === 3) {
      suggestedProfile = "sms-japan-fm";
      format = "sms";
    } else if (regionNibble === 4) {
      suggestedProfile = "sms-ntsc";
      format = "sms";
    } else if (regionNibble === 5 || regionNibble === 6 || regionNibble === 7) {
      suggestedProfile = "game-gear";
      format = "gg";
    }
  }

  return { format, hasTmrSegaHeader, hasCopierHeader, suggestedProfile };
}

export const PC98_COW_BLOCK_SIZE = DEFAULT_COW_BLOCK_SIZE;
export const PC98_WCOV_MAGIC = "WCOV";

export { decodeWcovOverlay, encodeWcovOverlay, isValidWcovOverlay };

/**
 * Deterministic OPFS key for a PC-9801 / PC-9821 sparse HDD Copy-on-Write (`WCOV`) overlay.
 * Only dirty 4 KiB sectors are stored here — never the immutable base `.hdi`/`.nhd`/`.thd` image.
 */
export function pc98CowOverlayKey(imageName: string): string {
  return `pc98-hdd0-${sanitizeSegment(imageName)}.wcov`;
}

/**
 * Returns a concise clean-room size hint for NEC PC-9801 / PC-9821 optional BYO firmware slots.
 */
export function getPc98FirmwareSlotHint(slotKey: string): string | undefined {
  switch (slotKey) {
    case "pc98-bios":
      return "96 KiB ($E8000–$FFFFF)";
    case "pc98-font":
      return "256 KiB or 288 KiB (ANK + JIS Kanji)";
    case "pc98-sound":
      return "16 KiB ($CC000–$CFFFF)";
    case "pc98-itf":
      return "32 KiB (ITF Boot ROM)";
    default:
      return undefined;
  }
}

/**
 * Validates optional local BYO NEC PC-9801 / PC-9821 ROM image sizes across all 4 locked slots:
 * - `pc98-bios`: 96 KiB (`98,304` B)
 * - `pc98-font`: 256 KiB (`262,144` B) or 288 KiB (`294,912` B)
 * - `pc98-sound`: 16 KiB (`16,384` B)
 * - `pc98-itf`: 32 KiB (`32,768` B)
 */
export function validatePc98FirmwareBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  const len = bytes.byteLength;
  switch (slotKey) {
    case "pc98-bios":
      if (len !== PC98_FIRMWARE_SIZES.BIOS) {
        return {
          ok: false,
          error: `Invalid PC-98 System BIOS ROM size (${len} B). Expected exactly ${PC98_FIRMWARE_SIZES.BIOS} B (96 KiB).`,
        };
      }
      return { ok: true };
    case "pc98-font":
      if (len !== PC98_FIRMWARE_SIZES.FONT_256K && len !== PC98_FIRMWARE_SIZES.FONT_288K) {
        return {
          ok: false,
          error: `Invalid PC-98 JIS Font ROM size (${len} B). Expected ${PC98_FIRMWARE_SIZES.FONT_256K} B (256 KiB) or ${PC98_FIRMWARE_SIZES.FONT_288K} B (288 KiB).`,
        };
      }
      return { ok: true };
    case "pc98-sound":
      if (len !== PC98_FIRMWARE_SIZES.SOUND) {
        return {
          ok: false,
          error: `Invalid PC-98 Sound BIOS ROM size (${len} B). Expected exactly ${PC98_FIRMWARE_SIZES.SOUND} B (16 KiB).`,
        };
      }
      return { ok: true };
    case "pc98-itf":
      if (len !== PC98_FIRMWARE_SIZES.ITF) {
        return {
          ok: false,
          error: `Invalid PC-98 ITF ROM size (${len} B). Expected exactly ${PC98_FIRMWARE_SIZES.ITF} B (32 KiB).`,
        };
      }
      return { ok: true };
    default:
      return { ok: true };
  }
}

export interface X68kMediaHeaderInspection {
  readonly format: "xdf" | "dim" | "hdf" | "hds" | "unknown";
  readonly isFloppy: boolean;
  readonly isHdd: boolean;
  readonly dimMediaType?: "2HD" | "2HS" | "2HC" | "2HDE" | "2HQ" | "unknown";
  readonly hasScsiSignature?: boolean;
}

/**
 * Clean-room media inspector for Sharp X68000 / X68030 floppy (`.xdf`, `.dim`) and
 * SASI/SCSI HDD (`.hdf`, `.hds`) images.
 */
export function inspectX68kMediaHeader(
  filename: string,
  headerBytes: Uint8Array,
  totalSize = headerBytes.byteLength,
): X68kMediaHeaderInspection {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".dim")) {
    const mediaCode = headerBytes.byteLength >= 1 ? headerBytes[0]! : 0xff;
    const dimMediaType =
      mediaCode === 0x00
        ? "2HD"
        : mediaCode === 0x01
          ? "2HS"
          : mediaCode === 0x02
            ? "2HC"
            : mediaCode === 0x03
              ? "2HDE"
              : mediaCode === 0x09
                ? "2HQ"
                : "unknown";
    return { format: "dim", isFloppy: true, isHdd: false, dimMediaType };
  }
  if (lower.endsWith(".xdf") || totalSize === X68K_XDF_STANDARD_SIZE_BYTES) {
    return { format: "xdf", isFloppy: true, isHdd: false };
  }
  const hasScsiSignature =
    headerBytes.byteLength >= 8 &&
    headerBytes[0] === 0x58 && // 'X'
    headerBytes[1] === 0x36 && // '6'
    headerBytes[2] === 0x38 && // '8'
    headerBytes[3] === 0x53 && // 'S'
    headerBytes[4] === 0x43 && // 'C'
    headerBytes[5] === 0x53 && // 'S'
    headerBytes[6] === 0x49 && // 'I'
    headerBytes[7] === 0x31; // '1'
  if (lower.endsWith(".hds") || hasScsiSignature) {
    return { format: "hds", isFloppy: false, isHdd: true, hasScsiSignature };
  }
  if (lower.endsWith(".hdf")) {
    return { format: "hdf", isFloppy: false, isHdd: true, hasScsiSignature };
  }
  return { format: "unknown", isFloppy: false, isHdd: false };
}

/**
 * Returns a concise clean-room size hint for Sega Dreamcast optional BYO firmware slots.
 */
export function getDcFirmwareSlotHint(slotKey: string): string | undefined {
  switch (slotKey) {
    case "dc-bios":
      return "2 MiB (Boot ROM, optional BYO override for Clean-Room HLE)";
    case "dc-flash":
      return "128 KiB (System Flash, optional BYO override)";
    default:
      return undefined;
  }
}

/**
 * Validates optional local BYO Sega Dreamcast BIOS / Flash image sizes:
 * - `dc-bios`: 2 MiB (`2,097,152` B)
 * - `dc-flash`: 128 KiB (`131,072` B)
 */
export function validateDcFirmwareBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  const len = bytes.byteLength;
  if (slotKey === "dc-bios" && len !== DC_BIOS_SIZE_BYTES) {
    return {
      ok: false,
      error: `Invalid Dreamcast BIOS ROM size (${len} B). Expected exactly ${DC_BIOS_SIZE_BYTES} B (2 MiB).`,
    };
  }
  if (slotKey === "dc-flash" && len !== DC_FLASH_SIZE_BYTES) {
    return {
      ok: false,
      error: `Invalid Dreamcast Flash ROM size (${len} B). Expected exactly ${DC_FLASH_SIZE_BYTES} B (128 KiB).`,
    };
  }
  return { ok: true };
}

/** Standard 16-byte Sega Saturn Backup RAM format header ("BackUpRam Format"). */
export const SATURN_BUP_MAGIC_HEADER = "BackUpRam Format";

/**
 * Creates a clean-room formatted Sega Saturn Backup RAM image (32 KiB internal or
 * 512 KiB / 4 MiB cartridge) initialized with the standard 4× `"BackUpRam Format"` header block.
 */
export function createFormattedSaturnBackupRam(
  sizeBytes = SATURN_BUP_INT_SIZE_BYTES,
): Uint8Array {
  const len = Math.max(SATURN_BUP_INT_SIZE_BYTES, sizeBytes | 0);
  const out = new Uint8Array(len);
  for (let rep = 0; rep < 4; rep++) {
    const base = rep * 16;
    for (let i = 0; i < SATURN_BUP_MAGIC_HEADER.length; i++) {
      out[base + i] = SATURN_BUP_MAGIC_HEADER.charCodeAt(i);
    }
  }
  return out;
}

/** Returns a concise clean-room size hint for Sega Saturn optional BYO firmware slots. */
export function getSaturnFirmwareSlotHint(slotKey: string): string | undefined {
  if (slotKey === "saturn-bios") {
    return "512 KiB (Boot ROM, optional BYO override for Clean-Room HLE)";
  }
  return undefined;
}

/**
 * Validates optional local BYO Sega Saturn BIOS image size (`saturn-bios`: exact 512 KiB).
 */
export function validateSaturnFirmwareBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  if (slotKey === "saturn-bios" && bytes.byteLength !== SATURN_BIOS_SIZE_BYTES) {
    return {
      ok: false,
      error: `Invalid Saturn BIOS ROM size (${bytes.byteLength} B). Expected exactly ${SATURN_BIOS_SIZE_BYTES} B (512 KiB).`,
    };
  }
  return { ok: true };
}

/** Returns a concise clean-room size hint for Sega 32X optional BYO boot ROM slots. */
export function getSega32xFirmwareSlotHint(slotKey: string): string | undefined {
  switch (slotKey) {
    case "32x-g":
      return "256 B (68k Genesis Boot ROM, optional BYO override for Clean-Room HLE)";
    case "32x-m":
      return "2 KiB (Master SH-2 Boot ROM, optional BYO override)";
    case "32x-s":
      return "1 KiB (Slave SH-2 Boot ROM, optional BYO override)";
    default:
      return undefined;
  }
}

/**
 * Validates optional local BYO Sega 32X Boot ROM slot byte sizes:
 * - `32x-g`: 256 B (68k security/adapter boot ROM)
 * - `32x-m`: 2 KiB (`2,048` B Master SH-2 boot ROM)
 * - `32x-s`: 1 KiB (`1,024` B Slave SH-2 boot ROM)
 */
export function validateSega32xFirmwareBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  const len = bytes.byteLength;
  if (slotKey === "32x-g" && len !== SEGA32X_BOOT_G_SIZE_BYTES) {
    return {
      ok: false,
      error: `Invalid 32X 68k Boot ROM size (${len} B). Expected exactly ${SEGA32X_BOOT_G_SIZE_BYTES} B (256 B).`,
    };
  }
  if (slotKey === "32x-m" && len !== SEGA32X_BOOT_M_SIZE_BYTES) {
    return {
      ok: false,
      error: `Invalid 32X Master SH-2 Boot ROM size (${len} B). Expected exactly ${SEGA32X_BOOT_M_SIZE_BYTES} B (2 KiB).`,
    };
  }
  if (slotKey === "32x-s" && len !== SEGA32X_BOOT_S_SIZE_BYTES) {
    return {
      ok: false,
      error: `Invalid 32X Slave SH-2 Boot ROM size (${len} B). Expected exactly ${SEGA32X_BOOT_S_SIZE_BYTES} B (1 KiB).`,
    };
  }
  return { ok: true };
}

export interface Sega32xMediaHeaderInspection {
  readonly format: "32x" | "unknown";
  readonly hasSega32xHeader: boolean;
  readonly hasMarsSecurityBlock: boolean;
  readonly regionHint: "auto" | "ntsc-u" | "ntsc-j" | "pal";
}

/**
 * Clean-room header inspector for Sega 32X cartridges (`.32x`), checking `"SEGA 32X"` at `$0100`,
 * `"MARS CHECK MODE"` at `$03C0`, and `$01F0..$01FF` region flags (`U`/`J`/`E`).
 */
export function inspectSega32xMediaHeader(
  filename: string,
  bytes: Uint8Array,
): Sega32xMediaHeaderInspection {
  const lower = filename.toLowerCase();
  const matchAscii = (offset: number, ascii: string): boolean => {
    if (offset + ascii.length > bytes.byteLength) return false;
    for (let i = 0; i < ascii.length; i++) {
      if (bytes[offset + i] !== ascii.charCodeAt(i)) return false;
    }
    return true;
  };
  const hasSega32xHeader = matchAscii(0x100, "SEGA 32X");
  const hasMarsSecurityBlock = matchAscii(0x3c0, "MARS CHECK MODE");

  let regionHint: "auto" | "ntsc-u" | "ntsc-j" | "pal" = "auto";
  if (bytes.byteLength >= 0x200) {
    let regionStr = "";
    for (let i = 0x1f0; i < 0x200; i++) {
      const ch = bytes[i]!;
      if (ch >= 0x20 && ch <= 0x7e) regionStr += String.fromCharCode(ch);
    }
    const upper = regionStr.trim().toUpperCase();
    if (upper.includes("U")) regionHint = "ntsc-u";
    else if (upper.includes("J")) regionHint = "ntsc-j";
    else if (upper.includes("E")) regionHint = "pal";
  }

  return {
    format: lower.endsWith(".32x") || hasSega32xHeader || hasMarsSecurityBlock ? "32x" : "unknown",
    hasSega32xHeader,
    hasMarsSecurityBlock,
    regionHint,
  };
}

/** Returns a concise clean-room size hint for SNK Neo Geo optional BYO BIOS slot. */
export function getNeoGeoFirmwareSlotHint(slotKey: string): string | undefined {
  if (slotKey === "neogeo-bios") {
    return "128 KiB (System BIOS ROM, optional BYO override for Clean-Room HLE)";
  }
  return undefined;
}

/**
 * Validates optional local BYO SNK Neo Geo BIOS image size (`neogeo-bios`: exact 128 KiB).
 */
export function validateNeoGeoFirmwareBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  if (slotKey === "neogeo-bios" && bytes.byteLength !== NEOGEO_BIOS_SIZE_BYTES) {
    return {
      ok: false,
      error: `Invalid Neo Geo BIOS ROM size (${bytes.byteLength} B). Expected exactly ${NEOGEO_BIOS_SIZE_BYTES} B (128 KiB).`,
    };
  }
  return { ok: true };
}

/** Creates a clean-room blank 2 KiB SNK Neo Geo AES Memory Card buffer. */
export function createFormattedNeoGeoMemcard(
  sizeBytes = NEOGEO_MEMCARD_SIZE_BYTES,
): Uint8Array {
  const len = Math.max(NEOGEO_MEMCARD_SIZE_BYTES, sizeBytes | 0);
  return new Uint8Array(len);
}

/** Creates a clean-room blank 64 KiB SNK Neo Geo MVS Backup NVRAM buffer. */
export function createFormattedNeoGeoNvram(
  sizeBytes = NEOGEO_MVS_NVRAM_SIZE_BYTES,
): Uint8Array {
  const len = Math.max(NEOGEO_MVS_NVRAM_SIZE_BYTES, sizeBytes | 0);
  return new Uint8Array(len);
}

/** Creates a clean-room blank 128 B Capcom CPS 93C46 Serial EEPROM / NVRAM buffer. */
export function createFormattedCpsEeprom(
  sizeBytes = CPS_EEPROM_SIZE_BYTES,
): Uint8Array {
  const len = Math.max(CPS_EEPROM_SIZE_BYTES, sizeBytes | 0);
  const out = new Uint8Array(len);
  out.fill(0xff);
  return out;
}

export interface NeoGeoMediaHeaderInspection {
  readonly format: "neo" | "zip" | "rom" | "unknown";
  readonly hasNeoContainerMagic: boolean;
  readonly hasNeoGeoPromMagic: boolean;
  readonly pSizeBytes: number;
  readonly sSizeBytes: number;
  readonly mSizeBytes: number;
  readonly v1SizeBytes: number;
  readonly v2SizeBytes: number;
  readonly cSizeBytes: number;
}

/**
 * Clean-room header inspector for unencrypted SNK Neo Geo `.neo` containers (`NEO\x01` / `NEO\x00`),
 * `.zip` ROM archives, and raw unencrypted 68k P-ROM images (`"NEO-GEO"` or byte-swapped
 * `"EN-OEG"` at `$100`).
 * Strictly zero proprietary decryption keys or commercial ROM hashes.
 */
export function inspectNeoGeoMediaHeader(
  filename: string,
  bytes: Uint8Array,
): NeoGeoMediaHeaderInspection {
  const lower = filename.toLowerCase();
  const hasNeoContainerMagic =
    bytes.byteLength >= 4 &&
    bytes[0] === 0x4e &&
    bytes[1] === 0x45 &&
    bytes[2] === 0x4f &&
    (bytes[3] === 0x01 || bytes[3] === 0x00);

  const matchAsciiAt = (offset: number, ascii: string): boolean => {
    if (offset + ascii.length > bytes.byteLength) return false;
    for (let i = 0; i < ascii.length; i++) {
      if (bytes[offset + i] !== ascii.charCodeAt(i)) {
        return false;
      }
    }
    return true;
  };
  const hasNeoGeoPromMagic =
    matchAsciiAt(0x100, "NEO-GEO") || matchAsciiAt(0x100, "EN-OEG");

  let pSizeBytes = 0;
  let sSizeBytes = 0;
  let mSizeBytes = 0;
  let v1SizeBytes = 0;
  let v2SizeBytes = 0;
  let cSizeBytes = 0;
  if (hasNeoContainerMagic && bytes.byteLength >= 28) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    pSizeBytes = view.getUint32(4, true);
    sSizeBytes = view.getUint32(8, true);
    mSizeBytes = view.getUint32(12, true);
    v1SizeBytes = view.getUint32(16, true);
    v2SizeBytes = view.getUint32(20, true);
    cSizeBytes = view.getUint32(24, true);
  }

  const isZip =
    lower.endsWith(".zip") ||
    (bytes.byteLength >= 4 &&
      bytes[0] === 0x50 &&
      bytes[1] === 0x4b &&
      bytes[2] === 0x03 &&
      bytes[3] === 0x04);

  const format: NeoGeoMediaHeaderInspection["format"] = hasNeoContainerMagic || lower.endsWith(".neo")
    ? "neo"
    : isZip
      ? "zip"
      : hasNeoGeoPromMagic || lower.endsWith(".bin") || lower.endsWith(".rom")
        ? "rom"
        : "unknown";

  return {
    format,
    hasNeoContainerMagic,
    hasNeoGeoPromMagic,
    pSizeBytes,
    sSizeBytes,
    mSizeBytes,
    v1SizeBytes,
    v2SizeBytes,
    cSizeBytes,
  };
}

export interface CpsMediaHeaderInspection {
  readonly format: "cps1" | "cps2" | "cps" | "zip" | "rom" | "unknown";
  readonly suggestedBoard: "auto" | "cps1" | "cps1-qsound" | "cps2";
}

/**
 * Clean-room header inspector for unencrypted Capcom CPS-1 / CPS-2 ROM sets (`.cps`, `.cps1`,
 * `.cps2`, `.zip`, `.bin`, `.rom`). Strictly zero Kabuki/CPS-2 XOR keys or QSound DSP ROMs.
 */
export function inspectCpsMediaHeader(
  filename: string,
  bytes: Uint8Array,
): CpsMediaHeaderInspection {
  const lower = filename.toLowerCase();
  const matchAscii = (offset: number, ascii: string): boolean => {
    if (offset + ascii.length > bytes.byteLength) return false;
    for (let i = 0; i < ascii.length; i++) {
      if (bytes[offset + i] !== ascii.charCodeAt(i)) return false;
    }
    return true;
  };
  if (matchAscii(0, "CPSQ")) {
    return { format: "cps1", suggestedBoard: "cps1-qsound" };
  }
  if (lower.endsWith(".cps2") || matchAscii(0, "CPS2")) {
    return { format: "cps2", suggestedBoard: "cps2" };
  }
  if (lower.endsWith(".cps1") || matchAscii(0, "CPS1")) {
    return { format: "cps1", suggestedBoard: "cps1" };
  }
  if (lower.endsWith(".cps")) {
    return { format: "cps", suggestedBoard: "auto" };
  }
  if (
    lower.endsWith(".zip") ||
    (bytes.byteLength >= 4 &&
      bytes[0] === 0x50 &&
      bytes[1] === 0x4b &&
      bytes[2] === 0x03 &&
      bytes[3] === 0x04)
  ) {
    return { format: "zip", suggestedBoard: "auto" };
  }
  if (lower.endsWith(".bin") || lower.endsWith(".rom")) {
    return { format: "rom", suggestedBoard: "auto" };
  }
  return { format: "unknown", suggestedBoard: "auto" };
}

/** Returns a concise clean-room size hint for Bandai WonderSwan optional BYO boot ROM slot. */
export function getWsFirmwareSlotHint(slotKey: string): string | undefined {
  if (slotKey === "ws-boot") {
    return "4 KiB (Mono) or 8 KiB (Color / SwanCrystal), optional BYO override";
  }
  return undefined;
}

/**
 * Validates optional local BYO WonderSwan Boot ROM slot (`ws-boot`: 4 KiB Mono or 8 KiB Color).
 */
export function validateWsFirmwareBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  if (
    slotKey === "ws-boot" &&
    bytes.byteLength !== WS_BOOT_MONO_SIZE_BYTES &&
    bytes.byteLength !== WS_BOOT_COLOR_SIZE_BYTES
  ) {
    return {
      ok: false,
      error: `Invalid WonderSwan Boot ROM size (${bytes.byteLength} B). Expected ${WS_BOOT_MONO_SIZE_BYTES} B (4 KiB Mono) or ${WS_BOOT_COLOR_SIZE_BYTES} B (8 KiB Color).`,
    };
  }
  return { ok: true };
}

/** Returns a concise clean-room size hint for SNK Neo Geo Pocket optional BYO BIOS slot. */
export function getNgpFirmwareSlotHint(slotKey: string): string | undefined {
  if (slotKey === "ngp-bios") {
    return "64 KiB (System BIOS ROM, optional BYO override for Clean-Room HLE)";
  }
  return undefined;
}

/**
 * Validates optional local BYO SNK Neo Geo Pocket BIOS image size (`ngp-bios`: exact 64 KiB).
 */
export function validateNgpFirmwareBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  if (slotKey === "ngp-bios" && bytes.byteLength !== NGP_BIOS_SIZE_BYTES) {
    return {
      ok: false,
      error: `Invalid Neo Geo Pocket BIOS ROM size (${bytes.byteLength} B). Expected exactly ${NGP_BIOS_SIZE_BYTES} B (64 KiB).`,
    };
  }
  return { ok: true };
}

/** Creates a clean-room blank WonderSwan battery SRAM buffer (default 32 KiB). */
export function createFormattedWsSram(
  sizeBytes = WS_SRAM_DEFAULT_SIZE_BYTES,
): Uint8Array {
  const len = Math.max(128, sizeBytes | 0);
  return new Uint8Array(len);
}

/** Creates a clean-room empty Neo Geo Pocket sparse Flash save buffer. */
export function createFormattedNgpFlashSave(sizeBytes = 0): Uint8Array {
  const len = Math.max(0, sizeBytes | 0);
  return new Uint8Array(len);
}

/** Creates a clean-room blank Virtual Boy battery SRAM buffer (default 8 KiB). */
export function createFormattedVbSram(
  sizeBytes = VB_SRAM_DEFAULT_SIZE_BYTES,
): Uint8Array {
  const len = Math.max(1024, sizeBytes | 0);
  return new Uint8Array(len);
}

export interface WsCartridgeHeaderInspection {
  readonly format: "ws" | "wsc" | "unknown";
  readonly colorSupported: boolean;
  readonly isVertical: boolean;
  readonly hasRtc: boolean;
  readonly saveTypeCode: number;
  readonly sramBytes: number;
  readonly eepromBytes: number;
}

/**
 * Clean-room inspector for Bandai WonderSwan / Color cartridges (`.ws`, `.wsc`), parsing the
 * standard 10-byte ROM footer at `bytes.length - 10` (color flag, orientation bit 0, save type,
 * and Seiko S-3511A RTC flag).
 */
export function inspectWsCartridgeHeader(
  filename: string,
  bytes: Uint8Array,
): WsCartridgeHeaderInspection {
  const lower = filename.toLowerCase();
  const hasFooter = bytes.byteLength >= 16;
  const footerBase = bytes.byteLength - 10;
  const colorFlag = hasFooter ? bytes[footerBase + 1]! : 0;
  const saveTypeCode = hasFooter ? bytes[footerBase + 5]! : 0;
  const flags = hasFooter ? bytes[footerBase + 6]! : 0;
  const rtcFlag = hasFooter ? bytes[footerBase + 7]! : 0;

  const colorBitSet = (colorFlag & 0x01) !== 0;
  const colorSupported = colorBitSet || lower.endsWith(".wsc");
  const isVertical = (flags & 0x01) !== 0;
  const hasRtc = (rtcFlag & 0x01) !== 0;

  let sramBytes = 0;
  let eepromBytes = 0;
  switch (saveTypeCode) {
    case 0x01:
      sramBytes = 8 * 1024;
      break;
    case 0x02:
      sramBytes = 32 * 1024;
      break;
    case 0x03:
      sramBytes = 128 * 1024;
      break;
    case 0x04:
      sramBytes = 256 * 1024;
      break;
    case 0x05:
      sramBytes = 512 * 1024;
      break;
    case 0x10:
      eepromBytes = 128;
      break;
    case 0x20:
      eepromBytes = 2048;
      break;
    case 0x50:
      eepromBytes = 1024;
      break;
    default:
      break;
  }

  const format: WsCartridgeHeaderInspection["format"] = lower.endsWith(".wsc") || colorBitSet
    ? "wsc"
    : lower.endsWith(".ws")
      ? "ws"
      : "unknown";

  return {
    format,
    colorSupported,
    isVertical,
    hasRtc,
    saveTypeCode,
    sramBytes,
    eepromBytes,
  };
}

export interface NgpCartridgeHeaderInspection {
  readonly format: "ngp" | "ngc" | "unknown";
  readonly hasSnkHeader: boolean;
  readonly colorSupported: boolean;
  readonly systemCode: number;
}

/**
 * Clean-room inspector for SNK Neo Geo Pocket / Color cartridges (`.ngp`, `.ngc`, `.npc`),
 * inspecting the 28-byte license header and system code byte at offset `$23` (`0x10` = Color).
 */
export function inspectNgpCartridgeHeader(
  filename: string,
  bytes: Uint8Array,
): NgpCartridgeHeaderInspection {
  const lower = filename.toLowerCase();
  const matchAscii = (offset: number, ascii: string): boolean => {
    if (offset + ascii.length > bytes.byteLength) return false;
    for (let i = 0; i < ascii.length; i++) {
      if (bytes[offset + i] !== ascii.charCodeAt(i)) return false;
    }
    return true;
  };
  const hasSnkHeader =
    matchAscii(0, "LICENSED BY SNK CORPORATION") ||
    matchAscii(0, " COPYRIGHT BY SNK CORPORATION");
  const systemCode = bytes.byteLength > 0x23 ? bytes[0x23]! : 0;
  const colorSupported = systemCode === 0x10 || lower.endsWith(".ngc");
  const format: NgpCartridgeHeaderInspection["format"] = colorSupported
    ? "ngc"
    : lower.endsWith(".ngp") || lower.endsWith(".npc") || hasSnkHeader
      ? "ngp"
      : "unknown";
  return {
    format,
    hasSnkHeader,
    colorSupported,
    systemCode,
  };
}

export interface VbCartridgeHeaderInspection {
  readonly format: "vb" | "unknown";
  readonly hasHeaderFooter: boolean;
  readonly byteLength: number;
}

/**
 * Clean-room inspector for Nintendo Virtual Boy cartridges (`.vb`, `.vboy`, `.bin`).
 */
export function inspectVbCartridgeHeader(
  filename: string,
  bytes: Uint8Array,
): VbCartridgeHeaderInspection {
  const lower = filename.toLowerCase();
  const hasHeaderFooter = bytes.byteLength >= 0x220;
  const format: VbCartridgeHeaderInspection["format"] =
    lower.endsWith(".vb") || lower.endsWith(".vboy") || lower.endsWith(".bin")
      ? "vb"
      : "unknown";
  return {
    format,
    hasHeaderFooter,
    byteLength: bytes.byteLength,
  };
}

// ---------------------------------------------------------------------------
// Phase 19: MS-DOS, FM Towns, and Sega Mega-CD OPFS / Firmware / Media Helpers
// ---------------------------------------------------------------------------

/** Deterministic OPFS key for an MS-DOS sparse IDE HDD Copy-on-Write (`WCOV`) overlay. */
export function dosCowOverlayKey(imageName: string): string {
  return `dos-hdd-c-${sanitizeSegment(imageName)}.wcov`;
}

/** Deterministic OPFS key for a Fujitsu FM Towns sparse SCSI HDD Copy-on-Write (`WCOV`) overlay. */
export function fmtownsCowOverlayKey(imageName: string): string {
  return `fmtowns-hdd0-${sanitizeSegment(imageName)}.wcov`;
}

/** Returns a concise clean-room size hint for MS-DOS optional BYO firmware slots. */
export function getDosFirmwareSlotHint(slotKey: string): string | undefined {
  switch (slotKey) {
    case "dos-bios":
      return "64 KiB or 128 KiB (PC/AT System BIOS ROM, optional BYO override for HLE)";
    case "dos-vgabios":
      return "32 KiB or 64 KiB (VGA / VBE Video BIOS ROM, optional BYO override)";
    default:
      return undefined;
  }
}

/**
 * Validates optional local BYO MS-DOS BIOS slot byte sizes:
 * - `dos-bios`: 64 KiB (`65,536` B) or 128 KiB (`131,072` B)
 * - `dos-vgabios`: 32 KiB (`32,768` B) or 64 KiB (`65,536` B)
 */
export function validateDosFirmwareBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  const len = bytes.byteLength;
  if (
    slotKey === "dos-bios" &&
    len !== DOS_FIRMWARE_SIZES.BIOS_64K &&
    len !== DOS_FIRMWARE_SIZES.BIOS_128K
  ) {
    return {
      ok: false,
      error: `Invalid MS-DOS System BIOS ROM size (${len} B). Expected ${DOS_FIRMWARE_SIZES.BIOS_64K} B (64 KiB) or ${DOS_FIRMWARE_SIZES.BIOS_128K} B (128 KiB).`,
    };
  }
  if (
    slotKey === "dos-vgabios" &&
    len !== DOS_FIRMWARE_SIZES.VGABIOS_32K &&
    len !== DOS_FIRMWARE_SIZES.VGABIOS_64K
  ) {
    return {
      ok: false,
      error: `Invalid MS-DOS VGA BIOS ROM size (${len} B). Expected ${DOS_FIRMWARE_SIZES.VGABIOS_32K} B (32 KiB) or ${DOS_FIRMWARE_SIZES.VGABIOS_64K} B (64 KiB).`,
    };
  }
  return { ok: true };
}

/** Returns a concise clean-room size hint for FM Towns optional BYO firmware slots. */
export function getFmTownsFirmwareSlotHint(slotKey: string): string | undefined {
  switch (slotKey) {
    case "fmtowns-sys":
      return "256 KiB (FMT_SYS.ROM System Boot ROM, optional BYO override for HLE)";
    case "fmtowns-dos":
      return "512 KiB (FMT_DOS.ROM Towns OS ROM, optional BYO override)";
    case "fmtowns-f20":
      return "512 KiB (FMT_F20.ROM 20-dot Kanji Font ROM, optional BYO override)";
    case "fmtowns-fnt":
      return "256 KiB (FMT_FNT.ROM 16-dot Kanji Font ROM, optional BYO override)";
    default:
      return undefined;
  }
}

/**
 * Validates optional local BYO Fujitsu FM Towns ROM image sizes across all 4 locked slots:
 * - `fmtowns-sys`: 256 KiB (`262,144` B)
 * - `fmtowns-dos`: 512 KiB (`524,288` B)
 * - `fmtowns-f20`: 512 KiB (`524,288` B)
 * - `fmtowns-fnt`: 256 KiB (`262,144` B)
 */
export function validateFmTownsFirmwareBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  const len = bytes.byteLength;
  if (slotKey === "fmtowns-sys" && len !== FMTOWNS_FIRMWARE_SIZES.SYS) {
    return {
      ok: false,
      error: `Invalid FM Towns System ROM size (${len} B). Expected exactly ${FMTOWNS_FIRMWARE_SIZES.SYS} B (256 KiB).`,
    };
  }
  if (slotKey === "fmtowns-dos" && len !== FMTOWNS_FIRMWARE_SIZES.DOS) {
    return {
      ok: false,
      error: `Invalid FM Towns DOS ROM size (${len} B). Expected exactly ${FMTOWNS_FIRMWARE_SIZES.DOS} B (512 KiB).`,
    };
  }
  if (slotKey === "fmtowns-f20" && len !== FMTOWNS_FIRMWARE_SIZES.F20) {
    return {
      ok: false,
      error: `Invalid FM Towns 20-dot Font ROM size (${len} B). Expected exactly ${FMTOWNS_FIRMWARE_SIZES.F20} B (512 KiB).`,
    };
  }
  if (slotKey === "fmtowns-fnt" && len !== FMTOWNS_FIRMWARE_SIZES.FNT) {
    return {
      ok: false,
      error: `Invalid FM Towns 16-dot Font ROM size (${len} B). Expected exactly ${FMTOWNS_FIRMWARE_SIZES.FNT} B (256 KiB).`,
    };
  }
  return { ok: true };
}

/** Returns a concise clean-room size hint for Sega Mega-CD optional BYO BIOS slots. */
export function getMcdFirmwareSlotHint(slotKey: string): string | undefined {
  switch (slotKey) {
    case "mcd-bios-jp":
      return "128 KiB (Mega-CD Japan BIOS ROM, optional BYO override for HLE)";
    case "mcd-bios-us":
      return "128 KiB (Sega CD USA BIOS ROM, optional BYO override for HLE)";
    case "mcd-bios-eu":
      return "128 KiB (Mega-CD Europe BIOS ROM, optional BYO override for HLE)";
    default:
      return undefined;
  }
}

/**
 * Validates optional local BYO Sega Mega-CD BIOS ROM slot byte sizes (`128 KiB` each).
 */
export function validateMcdFirmwareBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  if (
    (slotKey === "mcd-bios-jp" || slotKey === "mcd-bios-us" || slotKey === "mcd-bios-eu") &&
    bytes.byteLength !== MCD_BIOS_SIZE_BYTES
  ) {
    return {
      ok: false,
      error: `Invalid Mega-CD BIOS ROM '${slotKey}' size (${bytes.byteLength} B). Expected exactly ${MCD_BIOS_SIZE_BYTES} B (128 KiB).`,
    };
  }
  return { ok: true };
}

/** Creates a clean-room blank 8 KiB Fujitsu FM Towns battery-backed CMOS RAM buffer. */
export function createFormattedFmTownsCmos(
  sizeBytes = FMTOWNS_CMOS_SIZE_BYTES,
): Uint8Array {
  return new Uint8Array(Math.max(FMTOWNS_CMOS_SIZE_BYTES, sizeBytes | 0));
}

/** Standard Sega Mega-CD formatted BRAM footer marker ("SEGA_CD_ROM"). */
export const MCD_BRAM_FORMAT_MAGIC = "SEGA_CD_ROM";

const MCD_BRAM_FOOTER_HEADER = new Uint8Array([
  0x5f, 0x5f, 0x5f, 0x5f, 0x5f, 0x5f, 0x5f, 0x5f,
  0x5f, 0x5f, 0x5f, 0x00, 0x00, 0x00, 0x00, 0x40,
]); // "___________\0\0\0\0\x40"

const MCD_BRAM_FOOTER_MAGIC_A = new Uint8Array([
  0x53, 0x45, 0x47, 0x41, 0x5f, 0x43, 0x44, 0x5f,
  0x52, 0x4f, 0x4d, 0x00, 0x01, 0x00, 0x00, 0x00,
]); // "SEGA_CD_ROM\0\x01\0\0\0"

const MCD_BRAM_FOOTER_MAGIC_B = new Uint8Array([
  0x52, 0x41, 0x4d, 0x5f, 0x43, 0x41, 0x52, 0x54,
  0x52, 0x49, 0x44, 0x47, 0x45, 0x5f, 0x5f, 0x5f,
]); // "RAM_CARTRIDGE___"

/**
 * Creates a clean-room formatted Sega Mega-CD Backup RAM buffer (8 KiB internal or
 * 128 KiB Backup RAM Cartridge) initialized with the exact official 64-byte Sega Mega-CD
 * BRAM footer matching `sys-mcd/src/bram.rs::format_bram()` byte-for-byte.
 */
export function createFormattedMcdBram(
  sizeBytes: number = MCD_BRAM_INT_SIZE_BYTES,
): Uint8Array {
  const len = Math.max(MCD_BRAM_INT_SIZE_BYTES, Math.min(MCD_BRAM_CART_SIZE_BYTES, sizeBytes | 0));
  const out = new Uint8Array(len);
  const footer = len - 64;
  // +0x00..+0x10: "___________\0\0\0\0\x40"
  out.set(MCD_BRAM_FOOTER_HEADER, footer);
  // +0x10..+0x18: 4x 16-bit big-endian copies of freeBlocks = (byteLen / 64) - 1
  const freeBlocks = Math.max(0, (len >>> 6) - 1) & 0xffff;
  const fbHi = (freeBlocks >>> 8) & 0xff;
  const fbLo = freeBlocks & 0xff;
  for (let i = 0; i < 4; i++) {
    out[footer + 0x10 + i * 2] = fbHi;
    out[footer + 0x10 + i * 2 + 1] = fbLo;
  }
  // +0x18..+0x20: 4x 16-bit big-endian copies of fileCount = 0 (already zeroed)
  // +0x20..+0x30: "SEGA_CD_ROM\0\x01\0\0\0"
  out.set(MCD_BRAM_FOOTER_MAGIC_A, footer + 0x20);
  // +0x30..+0x40: "RAM_CARTRIDGE___"
  out.set(MCD_BRAM_FOOTER_MAGIC_B, footer + 0x30);
  return out;
}

export interface DosMediaHeaderInspection {
  readonly format: "exe" | "com" | "floppy" | "hdd" | "cdrom" | "unknown";
  readonly hasMzHeader: boolean;
  readonly hasVhdSignature: boolean;
  readonly hasBootSectorSignature: boolean;
}

export function inspectDosMediaHeader(
  filename: string,
  bytes: Uint8Array,
  totalSize = bytes.byteLength,
): DosMediaHeaderInspection {
  const lower = filename.toLowerCase();
  const hasMzHeader = bytes.byteLength >= 2 && bytes[0] === 0x4d && bytes[1] === 0x5a;
  const hasVhdSignature =
    bytes.byteLength >= 8 &&
    bytes[0] === 0x63 && // 'c'
    bytes[1] === 0x6f && // 'o'
    bytes[2] === 0x6e && // 'n'
    bytes[3] === 0x65 && // 'e'
    bytes[4] === 0x63 && // 'c'
    bytes[5] === 0x74 && // 't'
    bytes[6] === 0x69 && // 'i'
    bytes[7] === 0x78; // 'x'
  const hasBootSectorSignature =
    bytes.byteLength >= 512 && bytes[510] === 0x55 && bytes[511] === 0xaa;
  if (lower.endsWith(".exe") || (hasMzHeader && !lower.endsWith(".img"))) {
    return { format: "exe", hasMzHeader, hasVhdSignature, hasBootSectorSignature };
  }
  if (lower.endsWith(".com")) {
    return { format: "com", hasMzHeader, hasVhdSignature, hasBootSectorSignature };
  }
  if (lower.endsWith(".vhd") || hasVhdSignature || (lower.endsWith(".img") && totalSize > DOS_FLOPPY_MAX_BYTES)) {
    return { format: "hdd", hasMzHeader, hasVhdSignature, hasBootSectorSignature };
  }
  if (lower.endsWith(".cue") || lower.endsWith(".chd") || lower.endsWith(".iso") || lower.endsWith(".bin")) {
    return { format: "cdrom", hasMzHeader, hasVhdSignature, hasBootSectorSignature };
  }
  if (lower.endsWith(".ima") || lower.endsWith(".img")) {
    return { format: "floppy", hasMzHeader, hasVhdSignature, hasBootSectorSignature };
  }
  return { format: "unknown", hasMzHeader, hasVhdSignature, hasBootSectorSignature };
}

export interface FmTownsMediaHeaderInspection {
  readonly format: "cdrom" | "floppy" | "hdd" | "cmos" | "unknown";
  readonly hasIso9660Pvd: boolean;
}

export function inspectFmTownsMediaHeader(
  filename: string,
  bytes: Uint8Array,
): FmTownsMediaHeaderInspection {
  const lower = filename.toLowerCase();
  const hasIsoAt = (off: number): boolean =>
    off + 6 <= bytes.byteLength &&
    bytes[off] === 0x01 &&
    bytes[off + 1] === 0x43 &&
    bytes[off + 2] === 0x44 &&
    bytes[off + 3] === 0x30 &&
    bytes[off + 4] === 0x30 &&
    bytes[off + 5] === 0x31;
  const hasIso9660Pvd = hasIsoAt(0x8000) || hasIsoAt(16 * 2352 + 16) || hasIsoAt(16 * 2352 + 24);
  if (lower.endsWith(".cmos") || lower.endsWith(".sav")) {
    return { format: "cmos", hasIso9660Pvd };
  }
  if (lower.endsWith(".hdi") || lower.endsWith(".hd0")) {
    return { format: "hdd", hasIso9660Pvd };
  }
  if (lower.endsWith(".d88") || lower.endsWith(".fdi")) {
    return { format: "floppy", hasIso9660Pvd };
  }
  if (lower.endsWith(".cue") || lower.endsWith(".chd") || lower.endsWith(".iso") || lower.endsWith(".bin") || hasIso9660Pvd) {
    return { format: "cdrom", hasIso9660Pvd };
  }
  return { format: "unknown", hasIso9660Pvd };
}

export interface McdMediaHeaderInspection {
  readonly format: "cdrom" | "bram" | "unknown";
  readonly hasSegaDiscHeader: boolean;
  readonly regionHint: "auto" | "jp" | "us" | "eu";
}

export function inspectMcdMediaHeader(
  filename: string,
  bytes: Uint8Array,
): McdMediaHeaderInspection {
  const lower = filename.toLowerCase();
  const matchAscii = (off: number, ascii: string): boolean => {
    if (off + ascii.length > bytes.byteLength) return false;
    for (let i = 0; i < ascii.length; i++) {
      if (bytes[off + i] !== ascii.charCodeAt(i)) return false;
    }
    return true;
  };
  let baseOff = -1;
  for (const off of [0, 16, 24]) {
    if (
      matchAscii(off, "SEGADISCSYSTEM") ||
      matchAscii(off, "SEGABOOTDISC") ||
      matchAscii(off, "SEGADATADISC")
    ) {
      baseOff = off;
      break;
    }
  }
  const hasSegaDiscHeader = baseOff >= 0;
  let regionHint: "auto" | "jp" | "us" | "eu" = "auto";
  if (hasSegaDiscHeader && baseOff + 0x200 <= bytes.byteLength) {
    let regionStr = "";
    for (let i = baseOff + 0x1f0; i < baseOff + 0x200; i++) {
      const ch = bytes[i]!;
      if (ch >= 0x20 && ch <= 0x7e) regionStr += String.fromCharCode(ch);
    }
    const upper = regionStr.trim().toUpperCase();
    if (upper.includes("U")) regionHint = "us";
    else if (upper.includes("J")) regionHint = "jp";
    else if (upper.includes("E")) regionHint = "eu";
  }
  if (lower.endsWith(".brm") || lower.endsWith(".sav") || lower.endsWith(".srm")) {
    return { format: "bram", hasSegaDiscHeader, regionHint };
  }
  if (
    hasSegaDiscHeader ||
    lower.endsWith(".cue") ||
    lower.endsWith(".chd") ||
    lower.endsWith(".bin") ||
    lower.endsWith(".iso") ||
    lower.endsWith(".m3u")
  ) {
    return { format: "cdrom", hasSegaDiscHeader, regionHint };
  }
  return { format: "unknown", hasSegaDiscHeader, regionHint };
}

// ---------------------------------------------------------------------------
// Phase 20: Commodore 64 & Commodore Amiga OPFS / Firmware / Media Helpers
// ---------------------------------------------------------------------------

/** Deterministic OPFS key for a Commodore Amiga sparse IDE/Autoconfig HDD CoW (`WCOV`) overlay. */
export function amigaCowOverlayKey(imageName: string): string {
  return `amiga-hdf0-${sanitizeSegment(imageName)}.wcov`;
}

/** Returns a concise clean-room size hint for Commodore 64 optional BYO ROM slots. */
export function getC64FirmwareSlotHint(slotKey: string): string | undefined {
  switch (slotKey) {
    case "c64-kernal":
      return "8 KiB (C64 Kernal ROM, optional BYO override for HLE Kernal)";
    case "c64-basic":
      return "8 KiB (C64 BASIC v2 ROM, optional BYO override for HLE BASIC)";
    case "c64-chargen":
      return "4 KiB (C64 Character Generator ROM, optional BYO override for PETSCII font)";
    case "c64-1541":
      return "16 KiB (Commodore 1541 DOS ROM, optional BYO for cycle-synced true 1541 drive)";
    default:
      return undefined;
  }
}

/**
 * Validates optional local BYO Commodore 64 ROM slot byte sizes:
 * - `c64-kernal`: 8 KiB (`8,192` B)
 * - `c64-basic`: 8 KiB (`8,192` B)
 * - `c64-chargen`: 4 KiB (`4,096` B)
 * - `c64-1541`: 16 KiB (`16,384` B)
 */
export function validateC64FirmwareBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  const len = bytes.byteLength;
  if (slotKey === "c64-kernal" && len !== C64_FIRMWARE_SIZES.KERNAL) {
    return {
      ok: false,
      error: `Invalid C64 Kernal ROM size (${len} B). Expected exactly ${C64_FIRMWARE_SIZES.KERNAL} B (8 KiB).`,
    };
  }
  if (slotKey === "c64-basic" && len !== C64_FIRMWARE_SIZES.BASIC) {
    return {
      ok: false,
      error: `Invalid C64 BASIC ROM size (${len} B). Expected exactly ${C64_FIRMWARE_SIZES.BASIC} B (8 KiB).`,
    };
  }
  if (slotKey === "c64-chargen" && len !== C64_FIRMWARE_SIZES.CHARGEN) {
    return {
      ok: false,
      error: `Invalid C64 Character ROM size (${len} B). Expected exactly ${C64_FIRMWARE_SIZES.CHARGEN} B (4 KiB).`,
    };
  }
  if (slotKey === "c64-1541" && len !== C64_FIRMWARE_SIZES.DRIVE_1541) {
    return {
      ok: false,
      error: `Invalid Commodore 1541 Drive ROM size (${len} B). Expected exactly ${C64_FIRMWARE_SIZES.DRIVE_1541} B (16 KiB).`,
    };
  }
  return { ok: true };
}

/** Returns a concise clean-room size hint for Commodore Amiga optional BYO Kickstart slot. */
export function getAmigaFirmwareSlotHint(slotKey: string): string | undefined {
  if (slotKey === "amiga-kickstart") {
    return "256 KiB (Kickstart 1.x) or 512 KiB (Kickstart 2.x/3.x), optional BYO override for HLE Boot Stub";
  }
  return undefined;
}

/**
 * Validates optional local BYO Commodore Amiga Kickstart ROM byte sizes:
 * - `amiga-kickstart`: 256 KiB (`262,144` B) or 512 KiB (`524,288` B)
 */
export function validateAmigaFirmwareBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  if (slotKey === "amiga-kickstart") {
    const len = bytes.byteLength;
    if (
      len !== AMIGA_FIRMWARE_SIZES.KICKSTART_256K &&
      len !== AMIGA_FIRMWARE_SIZES.KICKSTART_512K
    ) {
      return {
        ok: false,
        error: `Invalid Amiga Kickstart ROM size (${len} B). Expected ${AMIGA_FIRMWARE_SIZES.KICKSTART_256K} B (256 KiB) or ${AMIGA_FIRMWARE_SIZES.KICKSTART_512K} B (512 KiB).`,
      };
    }
  }
  return { ok: true };
}

export interface C64MediaHeaderInspection {
  readonly format: "crt" | "easyflash" | "d64" | "g64" | "t64" | "tap" | "prg" | "unknown";
  readonly crtHardwareType?: number;
  readonly isEasyFlash: boolean;
  readonly prgLoadAddress?: number;
}

export function inspectC64MediaHeader(
  filename: string,
  bytes: Uint8Array,
): C64MediaHeaderInspection {
  const lower = filename.toLowerCase();
  const matchAscii = (off: number, ascii: string): boolean => {
    if (off + ascii.length > bytes.byteLength) return false;
    for (let i = 0; i < ascii.length; i++) {
      if (bytes[off + i] !== ascii.charCodeAt(i)) return false;
    }
    return true;
  };
  if (matchAscii(0, "C64 CARTRIDGE   ") && bytes.byteLength >= 0x18) {
    const hwType = ((bytes[0x16]! << 8) | bytes[0x17]!) >>> 0;
    const isEasyFlash = hwType === 32;
    return {
      format: isEasyFlash ? "easyflash" : "crt",
      crtHardwareType: hwType,
      isEasyFlash,
    };
  }
  if (lower.endsWith(".ef") || (lower.endsWith(".crt") && /(?:^|[._-])(?:easyflash|ef)(?:[._-]|$)/.test(lower))) {
    return { format: "easyflash", isEasyFlash: true };
  }
  if (lower.endsWith(".crt")) {
    return { format: "crt", isEasyFlash: false };
  }
  if (matchAscii(0, "GCR-1541") || lower.endsWith(".g64")) {
    return { format: "g64", isEasyFlash: false };
  }
  if (lower.endsWith(".d64")) {
    return { format: "d64", isEasyFlash: false };
  }
  if (matchAscii(0, "C64-TAPE-RAW") || lower.endsWith(".tap")) {
    return { format: "tap", isEasyFlash: false };
  }
  if (
    matchAscii(0, "C64 tape image file") ||
    matchAscii(0, "C64S tape image file") ||
    lower.endsWith(".t64")
  ) {
    return { format: "t64", isEasyFlash: false };
  }
  if (lower.endsWith(".prg")) {
    const prgLoadAddress =
      bytes.byteLength >= 2 ? (bytes[0]! | (bytes[1]! << 8)) >>> 0 : undefined;
    return { format: "prg", isEasyFlash: false, prgLoadAddress };
  }
  return { format: "unknown", isEasyFlash: false };
}

export interface AmigaMediaHeaderInspection {
  readonly format: "adf-dd" | "adf-hd" | "hdf-rdb" | "hdf-ofs-ffs" | "hdf" | "unknown";
  readonly hasDosSignature: boolean;
  readonly hasRdbSignature: boolean;
  readonly isBootableDos: boolean;
}

export function inspectAmigaMediaHeader(
  filename: string,
  bytes: Uint8Array,
  totalSize = bytes.byteLength,
): AmigaMediaHeaderInspection {
  const lower = filename.toLowerCase();
  const matchAscii = (off: number, ascii: string): boolean => {
    if (off + ascii.length > bytes.byteLength) return false;
    for (let i = 0; i < ascii.length; i++) {
      if (bytes[off + i] !== ascii.charCodeAt(i)) return false;
    }
    return true;
  };
  const hasDosSignature =
    bytes.byteLength >= 4 &&
    matchAscii(0, "DOS") &&
    (bytes[3] ?? 0xff) <= 7;
  let hasRdbSignature = false;
  for (let blk = 0; blk < 16; blk++) {
    const off = blk * 512;
    if (off + 4 > bytes.byteLength) break;
    if (matchAscii(off, "RDSK")) {
      hasRdbSignature = true;
      break;
    }
  }
  if (lower.endsWith(".adf")) {
    const isHd = totalSize >= AMIGA_ADF_HD_SIZE_BYTES;
    return {
      format: isHd ? "adf-hd" : "adf-dd",
      hasDosSignature,
      hasRdbSignature,
      isBootableDos: hasDosSignature && totalSize >= AMIGA_ADF_DD_SIZE_BYTES,
    };
  }
  if (lower.endsWith(".hdf") || hasRdbSignature) {
    return {
      format: hasRdbSignature ? "hdf-rdb" : hasDosSignature ? "hdf-ofs-ffs" : "hdf",
      hasDosSignature,
      hasRdbSignature,
      isBootableDos: hasDosSignature,
    };
  }
  return {
    format: "unknown",
    hasDosSignature,
    hasRdbSignature,
    isBootableDos: false,
  };
}

// ---------------------------------------------------------------------------
// Phase 21: ColecoVision, Atari 2600/7800, and Atari Lynx Firmware & Media Helpers
// ---------------------------------------------------------------------------

/** Returns a concise clean-room size hint for ColecoVision optional BYO OS7 BIOS slot. */
export function getColecoFirmwareSlotHint(slotKey: string): string | undefined {
  if (slotKey === "coleco-bios") {
    return "8 KiB (ColecoVision OS7 BIOS ROM, optional BYO override for Clean-Room HLE OS7)";
  }
  return undefined;
}

/** Validates optional local BYO ColecoVision BIOS ROM size (`8,192` B = 8 KiB). */
export function validateColecoFirmwareBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  if (slotKey === "coleco-bios" && bytes.byteLength !== COLECO_BIOS_SIZE_BYTES) {
    return {
      ok: false,
      error: `Invalid ColecoVision BIOS ROM size (${bytes.byteLength} B). Expected exactly ${COLECO_BIOS_SIZE_BYTES} B (8 KiB).`,
    };
  }
  return { ok: true };
}

/** Returns a concise clean-room size hint for Atari 7800 optional BYO BIOS slot. */
export function getAtariFirmwareSlotHint(slotKey: string): string | undefined {
  if (slotKey === "a7800-bios") {
    return "4 KiB (NTSC 7800 BIOS) or 16 KiB (PAL 7800 BIOS), optional BYO override for direct boot";
  }
  return undefined;
}

/** Validates optional local BYO Atari 7800 BIOS ROM size (`4,096` B NTSC or `16,384` B PAL). */
export function validateAtariFirmwareBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  if (slotKey === "a7800-bios") {
    const len = bytes.byteLength;
    if (
      len !== ATARI_7800_BIOS_NTSC_SIZE_BYTES &&
      len !== ATARI_7800_BIOS_PAL_SIZE_BYTES
    ) {
      return {
        ok: false,
        error: `Invalid Atari 7800 BIOS ROM size (${len} B). Expected ${ATARI_7800_BIOS_NTSC_SIZE_BYTES} B (4 KiB NTSC) or ${ATARI_7800_BIOS_PAL_SIZE_BYTES} B (16 KiB PAL).`,
      };
    }
  }
  return { ok: true };
}

/** Returns a concise clean-room size hint for Atari Lynx optional BYO Boot ROM slot. */
export function getLynxFirmwareSlotHint(slotKey: string): string | undefined {
  if (slotKey === "lynx-boot") {
    return "512 B (Atari Lynx Boot ROM, optional BYO override for Clean-Room HLE Boot)";
  }
  return undefined;
}

/** Validates optional local BYO Atari Lynx Boot ROM size (`512` B). */
export function validateLynxFirmwareBytes(
  slotKey: string,
  bytes: Uint8Array,
): { readonly ok: boolean; readonly error?: string } {
  if (slotKey === "lynx-boot" && bytes.byteLength !== LYNX_BOOT_ROM_SIZE_BYTES) {
    return {
      ok: false,
      error: `Invalid Atari Lynx Boot ROM size (${bytes.byteLength} B). Expected exactly ${LYNX_BOOT_ROM_SIZE_BYTES} B (512 B).`,
    };
  }
  return { ok: true };
}

/** Creates a clean-room erased ColecoVision serial EEPROM / SRAM save buffer (`0xFF` erased). */
export function createFormattedColecoEeprom(
  sizeBytes = COLECO_EEPROM_DEFAULT_SIZE_BYTES,
): Uint8Array {
  const out = new Uint8Array(Math.max(256, sizeBytes | 0));
  out.fill(0xff);
  return out;
}

/** Creates a clean-room blank 4 KiB Atari 7800 High Score Cart battery NVRAM buffer. */
export function createFormattedAtariHscNvram(
  sizeBytes = ATARI_HSC_NVRAM_SIZE_BYTES,
): Uint8Array {
  return new Uint8Array(Math.max(ATARI_HSC_NVRAM_SIZE_BYTES, sizeBytes | 0));
}

/** Creates a clean-room erased 32 KiB Atari SaveKey / AtariVox I²C 24LC256 EEPROM buffer. */
export function createFormattedAtariSaveKeyEeprom(
  sizeBytes = ATARI_SAVEKEY_EEPROM_SIZE_BYTES,
): Uint8Array {
  const out = new Uint8Array(Math.max(ATARI_SAVEKEY_EEPROM_SIZE_BYTES, sizeBytes | 0));
  out.fill(0xff);
  return out;
}

/** Creates a clean-room erased Atari Lynx 93C46–93C86 serial EEPROM buffer (`0xFF` erased). */
export function createFormattedLynxEeprom(
  sizeBytes = LYNX_EEPROM_DEFAULT_SIZE_BYTES,
): Uint8Array {
  const out = new Uint8Array(Math.max(128, sizeBytes | 0));
  out.fill(0xff);
  return out;
}

export interface ColecoMediaHeaderInspection {
  readonly format: "col" | "megacart" | "save" | "unknown";
  readonly hasOs7Header: boolean;
  readonly skipBiosTitleScreen: boolean;
  readonly isMegaCart: boolean;
}

export function inspectColecoMediaHeader(
  filename: string,
  bytes: Uint8Array,
): ColecoMediaHeaderInspection {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".sav") || lower.endsWith(".eep") || lower.endsWith(".srm")) {
    return {
      format: "save",
      hasOs7Header: false,
      skipBiosTitleScreen: false,
      isMegaCart: false,
    };
  }
  const hasAa55 = bytes.byteLength >= 2 && bytes[0] === 0xaa && bytes[1] === 0x55;
  const has55Aa = bytes.byteLength >= 2 && bytes[0] === 0x55 && bytes[1] === 0xaa;
  const hasOs7Header = hasAa55 || has55Aa;
  const isMegaCart = bytes.byteLength > 32768;
  return {
    format:
      isMegaCart
        ? "megacart"
        : hasOs7Header || lower.endsWith(".col") || lower.endsWith(".rom") || lower.endsWith(".bin")
          ? "col"
          : "unknown",
    hasOs7Header,
    skipBiosTitleScreen: has55Aa,
    isMegaCart,
  };
}

export interface AtariMediaHeaderInspection {
  readonly format: "a26" | "a78" | "hsc" | "savekey" | "unknown";
  readonly detectedModel: AtariActiveModel;
  readonly hasA78Header: boolean;
  readonly tvRegionHint: "ntsc" | "pal";
  readonly hasPokey4000: boolean;
  readonly hasPokey0450: boolean;
  readonly hasSuperGameRam: boolean;
}

export function inspectAtariMediaHeader(
  filename: string,
  bytes: Uint8Array,
): AtariMediaHeaderInspection {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".hsc") || lower.endsWith(".nv") || lower.endsWith(".nvram")) {
    return {
      format: "hsc",
      detectedModel: "atari7800",
      hasA78Header: false,
      tvRegionHint: "ntsc",
      hasPokey4000: false,
      hasPokey0450: false,
      hasSuperGameRam: false,
    };
  }
  if (lower.endsWith(".eep")) {
    return {
      format: "savekey",
      detectedModel: "atari2600",
      hasA78Header: false,
      tvRegionHint: "ntsc",
      hasPokey4000: false,
      hasPokey0450: false,
      hasSuperGameRam: false,
    };
  }
  const matchAscii = (off: number, ascii: string): boolean => {
    if (off + ascii.length > bytes.byteLength) return false;
    for (let i = 0; i < ascii.length; i++) {
      if (bytes[off + i] !== ascii.charCodeAt(i)) return false;
    }
    return true;
  };
  const hasA78Header = bytes.byteLength >= 128 && matchAscii(1, "ATARI7800");
  if (hasA78Header || lower.endsWith(".a78")) {
    const cartTypeLo = hasA78Header ? (bytes[54] ?? 0) : 0;
    const cartTypeHi = hasA78Header ? (bytes[53] ?? 0) : 0;
    const tvType = hasA78Header ? (bytes[57] ?? 0) : 0;
    const tvRegionHint: "ntsc" | "pal" = (tvType & 0x01) !== 0 ? "pal" : "ntsc";
    const hasPokey4000 = (cartTypeLo & 0x01) !== 0;
    const hasPokey0450 = (cartTypeHi & 0x01) !== 0;
    const hasSuperGameRam = (cartTypeLo & 0x04) !== 0;
    return {
      format: "a78",
      detectedModel: "atari7800",
      hasA78Header,
      tvRegionHint,
      hasPokey4000,
      hasPokey0450,
      hasSuperGameRam,
    };
  }
  const is2600 = lower.endsWith(".a26") || lower.endsWith(".bin");
  return {
    format: is2600 ? "a26" : "unknown",
    detectedModel: "atari2600",
    hasA78Header: false,
    tvRegionHint: "ntsc",
    hasPokey4000: false,
    hasPokey0450: false,
    hasSuperGameRam: false,
  };
}

export interface LynxMediaHeaderInspection {
  readonly format: "lnx" | "o-bll" | "lyx" | "eeprom" | "unknown";
  readonly hasLnxHeader: boolean;
  readonly headerOrientation: LynxEffectiveOrientation;
  readonly audinBankswitch: boolean;
  readonly eepromType: number;
}

export function inspectLynxMediaHeader(
  filename: string,
  bytes: Uint8Array,
): LynxMediaHeaderInspection {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".eep") || lower.endsWith(".sav")) {
    return {
      format: "eeprom",
      hasLnxHeader: false,
      headerOrientation: "normal",
      audinBankswitch: false,
      eepromType: 0,
    };
  }
  const hasLnxHeader =
    bytes.byteLength >= 64 &&
    bytes[0] === 0x4c && // 'L'
    bytes[1] === 0x59 && // 'Y'
    bytes[2] === 0x4e && // 'N'
    bytes[3] === 0x58; // 'X'
  if (hasLnxHeader) {
    const rotByte = bytes[58] ?? 0;
    const headerOrientation: LynxEffectiveOrientation =
      rotByte === 1 ? "left-90" : rotByte === 2 ? "right-90" : "normal";
    const audinBankswitch = (bytes[59] ?? 0) !== 0;
    const eepromType = bytes[60] ?? 0;
    return {
      format: "lnx",
      hasLnxHeader: true,
      headerOrientation,
      audinBankswitch,
      eepromType,
    };
  }
  const isBll =
    bytes.byteLength >= 10 &&
    bytes[0] === 0x80 &&
    bytes[1] === 0x08 &&
    bytes[6] === 0x42 && // 'B'
    bytes[7] === 0x53 && // 'S'
    bytes[8] === 0x39 && // '9'
    bytes[9] === 0x33; // '3'
  if (isBll || lower.endsWith(".o")) {
    return {
      format: "o-bll",
      hasLnxHeader: false,
      headerOrientation: "normal",
      audinBankswitch: false,
      eepromType: 0,
    };
  }
  if (lower.endsWith(".lyx") || lower.endsWith(".lnx") || lower.endsWith(".bin") || lower.endsWith(".rom")) {
    return {
      format: "lyx",
      hasLnxHeader: false,
      headerOrientation: "normal",
      audinBankswitch: false,
      eepromType: 0,
    };
  }
  return {
    format: "unknown",
    hasLnxHeader: false,
    headerOrientation: "normal",
    audinBankswitch: false,
    eepromType: 0,
  };
}
