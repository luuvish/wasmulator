// SPDX-License-Identifier: MIT
// Pure SNK Neo Geo worker protocol control dispatcher & unencrypted multi-file P/C/S/M/V
// ROM bundle packer shared by emulator-worker.ts, app-shell.ts, and Node unit tests.
// Strictly zero proprietary decryption keys or commercial game names/hashes.

import {
  DEFAULT_NEOGEO_RUNTIME_CONFIG,
  type CoreInstance,
  type NeoGeoBiosMode,
  type NeoGeoMachineMode,
  type NeoGeoRegion,
  type NeoGeoRuntimeConfig,
} from "../abi/types.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type NeoGeoControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-neogeo-config" }
  | { type: "set-neogeo-machine-mode" }
  | { type: "set-neogeo-region" }
  | { type: "set-neogeo-video-options" }
  | { type: "set-neogeo-bios-mode" }
  | { type: "set-neogeo-dip-switches" }
>;

export interface NeoGeoControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
}

/** Recommended 1-frame Dirty-Page XOR+lz4 rewind stride for SNK Neo Geo (64 KiB 68k RAM + VRAM/Palette/Z80 RAM). */
export const NEOGEO_REWIND_STRIDE_DEFAULT = 1;

export function recommendedNeoGeoRewindStride(): number {
  return NEOGEO_REWIND_STRIDE_DEFAULT;
}

export function normalizeNeoGeoMachineMode(mode: unknown): NeoGeoMachineMode {
  return mode === "mvs" ? "mvs" : "aes";
}

export function normalizeNeoGeoRegion(region: unknown): NeoGeoRegion {
  return region === "jp" || region === "eu" ? region : "us";
}

export function normalizeNeoGeoBiosMode(mode: unknown): NeoGeoBiosMode {
  return mode === "hle" || mode === "bios" ? mode : "auto";
}

export function normalizeNeoGeoDipSwitches(dip: unknown): number {
  const n = Number(dip);
  if (!Number.isFinite(n)) return DEFAULT_NEOGEO_RUNTIME_CONFIG.dipSwitches;
  return Math.max(0, Math.min(255, Math.trunc(n)));
}

export function normalizeNeoGeoRuntimeConfig(
  config: Partial<NeoGeoRuntimeConfig> | null | undefined,
): NeoGeoRuntimeConfig {
  if (!config || typeof config !== "object") {
    return { ...DEFAULT_NEOGEO_RUNTIME_CONFIG };
  }
  return {
    machineMode: normalizeNeoGeoMachineMode(config.machineMode),
    region: normalizeNeoGeoRegion(config.region),
    cropOverscan:
      typeof config.cropOverscan === "boolean"
        ? config.cropOverscan
        : DEFAULT_NEOGEO_RUNTIME_CONFIG.cropOverscan,
    spriteLimit:
      typeof config.spriteLimit === "boolean"
        ? config.spriteLimit
        : DEFAULT_NEOGEO_RUNTIME_CONFIG.spriteLimit,
    biosMode: normalizeNeoGeoBiosMode(config.biosMode),
    dipSwitches: normalizeNeoGeoDipSwitches(config.dipSwitches),
  };
}

export function getNeoGeoRuntimeConfig(core: CoreInstance): NeoGeoRuntimeConfig | undefined {
  if (core.descriptor.slug !== "neogeo") {
    return undefined;
  }
  return normalizeNeoGeoRuntimeConfig(core.getNeoGeoConfig?.());
}

/**
 * Executes a SNK Neo Geo worker protocol control message against a live `CoreInstance`
 * (`WasmHybridCore` or `MockCore`) and returns the typed `WorkerToMainMessage` reply.
 */
export function dispatchNeoGeoControlMessage(
  core: CoreInstance,
  msg: NeoGeoControlMessage,
): NeoGeoControlDispatchResult {
  switch (msg.type) {
    case "set-neogeo-config": {
      const prev = getNeoGeoRuntimeConfig(core);
      const normalized = normalizeNeoGeoRuntimeConfig(msg.config);
      if (core.setNeoGeoConfig) {
        core.setNeoGeoConfig(normalized);
      } else {
        core.setNeoGeoMachineMode?.(normalized.machineMode);
        core.setNeoGeoRegion?.(normalized.region);
        core.setNeoGeoVideoOptions?.(normalized.cropOverscan, normalized.spriteLimit);
        core.setNeoGeoBiosMode?.(normalized.biosMode);
        core.setNeoGeoDipSwitches?.(normalized.dipSwitches);
      }
      const effective = getNeoGeoRuntimeConfig(core) ?? normalized;
      const clearRewind =
        !prev ||
        prev.machineMode !== effective.machineMode ||
        prev.region !== effective.region ||
        prev.biosMode !== effective.biosMode;
      const recommendedRewindStride = recommendedNeoGeoRewindStride();
      return {
        clearRewind,
        recommendedRewindStride,
        response: {
          type: "neogeo-config-updated",
          config: effective,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride,
        },
      };
    }

    case "set-neogeo-machine-mode": {
      const machineMode = normalizeNeoGeoMachineMode(msg.machineMode);
      core.setNeoGeoMachineMode?.(machineMode);
      const effective = getNeoGeoRuntimeConfig(core);
      return {
        clearRewind: true,
        response: {
          type: "neogeo-machine-mode-updated",
          machineMode: effective?.machineMode ?? machineMode,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
        },
      };
    }

    case "set-neogeo-region": {
      const region = normalizeNeoGeoRegion(msg.region);
      core.setNeoGeoRegion?.(region);
      const effective = getNeoGeoRuntimeConfig(core);
      return {
        clearRewind: true,
        response: {
          type: "neogeo-region-updated",
          region: effective?.region ?? region,
        },
      };
    }

    case "set-neogeo-video-options": {
      const cropOverscan = Boolean(msg.cropOverscan);
      const spriteLimit = Boolean(msg.spriteLimit);
      core.setNeoGeoVideoOptions?.(cropOverscan, spriteLimit);
      const effective = getNeoGeoRuntimeConfig(core);
      return {
        response: {
          type: "neogeo-video-options-updated",
          cropOverscan: effective?.cropOverscan ?? cropOverscan,
          spriteLimit: effective?.spriteLimit ?? spriteLimit,
        },
      };
    }

    case "set-neogeo-bios-mode": {
      const biosMode = normalizeNeoGeoBiosMode(msg.biosMode);
      core.setNeoGeoBiosMode?.(biosMode);
      const effective = getNeoGeoRuntimeConfig(core);
      return {
        clearRewind: true,
        response: {
          type: "neogeo-bios-mode-updated",
          biosMode: effective?.biosMode ?? biosMode,
        },
      };
    }

    case "set-neogeo-dip-switches": {
      const dipSwitches = normalizeNeoGeoDipSwitches(msg.dipSwitches);
      core.setNeoGeoDipSwitches?.(dipSwitches);
      const effective = getNeoGeoRuntimeConfig(core);
      return {
        response: {
          type: "neogeo-dip-switches-updated",
          dipSwitches: effective?.dipSwitches ?? dipSwitches,
        },
      };
    }
  }
}

export type NeoGeoRomPartKind = "p" | "c" | "s" | "m" | "v" | "other";

export interface NeoGeoBundleClassification<T extends { readonly name: string }> {
  readonly pFiles: T[];
  readonly cFiles: T[];
  readonly sFiles: T[];
  readonly mFiles: T[];
  readonly vFiles: T[];
  readonly vAFiles: T[];
  readonly vBFiles: T[];
  readonly otherFiles: T[];
  readonly looksLikeNeoGeoBundle: boolean;
}

/**
 * Natural numeric filename comparator so multi-chip ROM parts sort in chip-index order
 * (`c1`, `c2`, ..., `c9`, `c10` instead of lexicographic `c1`, `c10`, `c2`).
 */
export function compareNaturalRomNames(a: string, b: string): number {
  const baseA = a.trim().split(/[/\\]/).pop()?.toLowerCase() ?? "";
  const baseB = b.trim().split(/[/\\]/).pop()?.toLowerCase() ?? "";
  const partsA = baseA.match(/\d+|\D+/g) ?? [];
  const partsB = baseB.match(/\d+|\D+/g) ?? [];
  const len = Math.min(partsA.length, partsB.length);
  for (let i = 0; i < len; i++) {
    const ta = partsA[i]!;
    const tb = partsB[i]!;
    const aNum = ta.charCodeAt(0) >= 0x30 && ta.charCodeAt(0) <= 0x39;
    const bNum = tb.charCodeAt(0) >= 0x30 && tb.charCodeAt(0) <= 0x39;
    if (aNum && bNum) {
      const stripA = ta.replace(/^0+/, "") || "0";
      const stripB = tb.replace(/^0+/, "") || "0";
      if (stripA.length !== stripB.length) {
        return stripA.length - stripB.length;
      }
      if (stripA !== stripB) {
        return stripA < stripB ? -1 : 1;
      }
      if (ta.length !== tb.length) {
        return ta.length - tb.length;
      }
    } else if (ta !== tb) {
      return ta < tb ? -1 : 1;
    }
  }
  if (partsA.length !== partsB.length) {
    return partsA.length - partsB.length;
  }
  if (baseA !== baseB) {
    return baseA < baseB ? -1 : 1;
  }
  return a === b ? 0 : a < b ? -1 : 1;
}

export function sortRomFilesNatural<T extends { readonly name: string }>(files: readonly T[]): T[] {
  return [...files].sort((a, b) => compareNaturalRomNames(a.name, b.name));
}

/**
 * Classifies a filename inside a dropped unencrypted Neo Geo P/C/S/M/V ROM set:
 * - Standard MAME extensions: `.p*`, `.sp*`, `.ep*`, `.c*`, `.s*`, `.m*`, `.v*`, `.prom/.crom/.srom/.mrom/.vrom`
 * - Stem-tagged `.bin`/`.rom`: `*-p1.bin`, `*-sp2.rom`, `*-ep1.bin`, `*-c10.bin`, `*-vroma0.bin`, etc.
 * - Extensionless Darksoft names: `prom`, `crom0`, `srom`, `m1rom`, `vroma0`, `vromb0`.
 */
export function classifyNeoGeoRomPartName(filename: string): NeoGeoRomPartKind {
  const base = filename.trim().split(/[/\\]/).pop()?.toLowerCase() ?? "";
  if (!base) return "other";
  if (
    /\.(?:p\d+|sp\d+|ep\d+|prom\d*)$/i.test(base) ||
    /(?:^|[-_.])(?:p\d+|sp\d+|ep\d+|prom\d*)\.(?:bin|rom)$/i.test(base) ||
    /^prom\d*$/i.test(base)
  ) {
    return "p";
  }
  if (
    /\.(?:c\d+|crom\d*)$/i.test(base) ||
    /(?:^|[-_.])(?:c\d+|crom\d*)\.(?:bin|rom)$/i.test(base) ||
    /^crom\d*$/i.test(base)
  ) {
    return "c";
  }
  if (
    /\.(?:s\d+|srom\d*)$/i.test(base) ||
    /(?:^|[-_.])(?:s\d+|srom\d*)\.(?:bin|rom)$/i.test(base) ||
    /^srom\d*$/i.test(base)
  ) {
    return "s";
  }
  if (
    /\.(?:m\d+|m\d*rom\d*)$/i.test(base) ||
    /(?:^|[-_.])(?:m\d+|m\d*rom\d*)\.(?:bin|rom)$/i.test(base) ||
    /^m\d*rom\d*$/i.test(base)
  ) {
    return "m";
  }
  if (
    /\.(?:v\d+|vrom[ab]?\d*)$/i.test(base) ||
    /(?:^|[-_.])(?:v\d+|vrom[ab]?\d*)\.(?:bin|rom)$/i.test(base) ||
    /^vrom[ab]?\d*$/i.test(base)
  ) {
    return "v";
  }
  return "other";
}

function classifyNeoGeoVromBank(filename: string): "a" | "b" | "generic" {
  const base = filename.trim().split(/[/\\]/).pop()?.toLowerCase() ?? "";
  if (/(?:^|[-_.])vromb\d*(?:\.(?:bin|rom))?$/i.test(base) || /\.vromb\d*$/i.test(base)) {
    return "b";
  }
  if (/(?:^|[-_.])vroma\d*(?:\.(?:bin|rom))?$/i.test(base) || /\.vroma\d*$/i.test(base)) {
    return "a";
  }
  return "generic";
}

export function classifyNeoGeoBundleFiles<T extends { readonly name: string }>(
  files: readonly T[],
): NeoGeoBundleClassification<T> {
  const pFiles: T[] = [];
  const cFiles: T[] = [];
  const sFiles: T[] = [];
  const mFiles: T[] = [];
  const vFiles: T[] = [];
  const vAFiles: T[] = [];
  const vBFiles: T[] = [];
  const otherFiles: T[] = [];
  for (const file of sortRomFilesNatural(files)) {
    const kind = classifyNeoGeoRomPartName(file.name);
    if (kind === "p") pFiles.push(file);
    else if (kind === "c") cFiles.push(file);
    else if (kind === "s") sFiles.push(file);
    else if (kind === "m") mFiles.push(file);
    else if (kind === "v") {
      vFiles.push(file);
      const bank = classifyNeoGeoVromBank(file.name);
      if (bank === "b") vBFiles.push(file);
      else vAFiles.push(file);
    } else otherFiles.push(file);
  }
  const recognizedCount = pFiles.length + cFiles.length + sFiles.length + mFiles.length + vFiles.length;
  const looksLikeNeoGeoBundle =
    files.length > 1 && recognizedCount >= 2 && (pFiles.length > 0 || cFiles.length > 0);
  return {
    pFiles,
    cFiles,
    sFiles,
    mFiles,
    vFiles,
    vAFiles,
    vBFiles,
    otherFiles,
    looksLikeNeoGeoBundle,
  };
}

// Standard IEEE 802.3 CRC-32 LUT for clean-room uncompressed STORE ZIP container packing.
const CRC32_IEEE_TABLE = new Uint32Array(256);
(() => {
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    CRC32_IEEE_TABLE[i] = c >>> 0;
  }
})();

function crc32Ieee(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.byteLength; i++) {
    crc = CRC32_IEEE_TABLE[(crc ^ bytes[i]!) & 0xff]! ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

export interface RomBundleEntry {
  readonly name: string;
  readonly bytes: Uint8Array;
}

/**
 * Packs a multi-file unencrypted arcade ROM set into a standard zero-dependency uncompressed
 * PKZIP STORE (`method = 0`) archive suitable for slot 0 `mountMedia` on Neo Geo & CPS cores.
 * Strictly zero encryption or compression transforms.
 */
export function packUncompressedRomBundleZip(entries: readonly RomBundleEntry[]): Uint8Array {
  const encoder = new TextEncoder();
  const normalized = entries.map((e) => {
    const cleanName = e.name.trim().split(/[/\\]/).pop() || "rom.bin";
    const nameBytes = encoder.encode(cleanName);
    const crc = crc32Ieee(e.bytes);
    return {
      nameBytes,
      bytes: e.bytes,
      crc,
    };
  });

  let localTotal = 0;
  let centralTotal = 0;
  for (const item of normalized) {
    localTotal += 30 + item.nameBytes.byteLength + item.bytes.byteLength;
    centralTotal += 46 + item.nameBytes.byteLength;
  }
  const eocdSize = 22;
  const out = new Uint8Array(localTotal + centralTotal + eocdSize);
  const view = new DataView(out.buffer);

  let offset = 0;
  const localOffsets: number[] = [];
  for (const item of normalized) {
    localOffsets.push(offset);
    // Local file header signature (PK\x03\x04)
    view.setUint32(offset, 0x04034b50, true);
    view.setUint16(offset + 4, 20, true); // Version needed (2.0)
    view.setUint16(offset + 6, 0x0800, true); // UTF-8 filename flag
    view.setUint16(offset + 8, 0, true); // Compression method 0 (STORE)
    view.setUint16(offset + 10, 0, true); // Mod time
    view.setUint16(offset + 12, 0, true); // Mod date
    view.setUint32(offset + 14, item.crc, true);
    view.setUint32(offset + 18, item.bytes.byteLength >>> 0, true);
    view.setUint32(offset + 22, item.bytes.byteLength >>> 0, true);
    view.setUint16(offset + 26, item.nameBytes.byteLength, true);
    view.setUint16(offset + 28, 0, true); // Extra field len
    out.set(item.nameBytes, offset + 30);
    offset += 30 + item.nameBytes.byteLength;
    out.set(item.bytes, offset);
    offset += item.bytes.byteLength;
  }

  const centralDirOffset = offset;
  for (let i = 0; i < normalized.length; i++) {
    const item = normalized[i]!;
    // Central directory file header signature (PK\x01\x02)
    view.setUint32(offset, 0x02014b50, true);
    view.setUint16(offset + 4, 20, true); // Version made by
    view.setUint16(offset + 6, 20, true); // Version needed
    view.setUint16(offset + 8, 0x0800, true); // UTF-8 flag
    view.setUint16(offset + 10, 0, true); // STORE
    view.setUint16(offset + 12, 0, true);
    view.setUint16(offset + 14, 0, true);
    view.setUint32(offset + 16, item.crc, true);
    view.setUint32(offset + 20, item.bytes.byteLength >>> 0, true);
    view.setUint32(offset + 24, item.bytes.byteLength >>> 0, true);
    view.setUint16(offset + 28, item.nameBytes.byteLength, true);
    view.setUint16(offset + 30, 0, true); // Extra len
    view.setUint16(offset + 32, 0, true); // Comment len
    view.setUint16(offset + 34, 0, true); // Disk number start
    view.setUint16(offset + 36, 0, true); // Internal attrs
    view.setUint32(offset + 38, 0, true); // External attrs
    view.setUint32(offset + 42, localOffsets[i]! >>> 0, true);
    out.set(item.nameBytes, offset + 46);
    offset += 46 + item.nameBytes.byteLength;
  }

  // End of central directory record (PK\x05\x06)
  view.setUint32(offset, 0x06054b50, true);
  view.setUint16(offset + 4, 0, true);
  view.setUint16(offset + 6, 0, true);
  view.setUint16(offset + 8, normalized.length, true);
  view.setUint16(offset + 10, normalized.length, true);
  view.setUint32(offset + 12, centralTotal >>> 0, true);
  view.setUint32(offset + 16, centralDirOffset >>> 0, true);
  view.setUint16(offset + 20, 0, true);

  return out;
}

/** Minimal streamable Blob/File contract for zero-copy virtual STORE ZIP construction. */
export interface StreamableRomFileLike {
  readonly name: string;
  readonly size: number;
  slice(start?: number, end?: number): { arrayBuffer(): Promise<ArrayBuffer> };
}

/** Default 1 MiB chunk window used for bounded-RAM streaming CRC-32 calculation. */
export const ROM_BUNDLE_CRC_CHUNK_BYTES = 1024 * 1024;

export interface StreamingRomBundleZipParts<T extends StreamableRomFileLike> {
  readonly parts: ReadonlyArray<Uint8Array | T>;
  readonly totalBytes: number;
  readonly entryCount: number;
  readonly entryNames: readonly string[];
}

/**
 * Computes IEEE 802.3 CRC-32 over an arbitrarily large `File`/`Blob` in small slices
 * (default 1 MiB) so multi-file `> 64 MiB` Neo Geo ROM sets never buffer into JS heap RAM.
 */
export async function computeBlobCrc32Streaming(
  file: Pick<StreamableRomFileLike, "size" | "slice">,
  chunkSize = ROM_BUNDLE_CRC_CHUNK_BYTES,
): Promise<number> {
  const step = Math.max(4096, chunkSize | 0);
  let crc = 0xffffffff;
  for (let offset = 0; offset < file.size; offset += step) {
    const end = Math.min(file.size, offset + step);
    const buf = await file.slice(offset, end).arrayBuffer();
    const chunk = new Uint8Array(buf);
    for (let i = 0; i < chunk.byteLength; i++) {
      crc = CRC32_IEEE_TABLE[(crc ^ chunk[i]!) & 0xff]! ^ (crc >>> 8);
    }
  }
  return (crc ^ 0xffffffff) >>> 0;
}

/**
 * Builds the zero-copy Blob part sequence `[hdr0, file0, hdr1, file1, ..., cdAndEocd]` for a
 * valid PKZIP STORE (`method = 0`) archive referencing raw `File` handles directly without
 * buffering payload bytes into a contiguous `ArrayBuffer`.
 */
export async function buildUncompressedRomBundleZipParts<T extends StreamableRomFileLike>(
  files: readonly T[],
  options?: { readonly chunkSize?: number; readonly sortNatural?: boolean },
): Promise<StreamingRomBundleZipParts<T>> {
  const ordered = options?.sortNatural === false ? [...files] : sortRomFilesNatural(files);
  const chunkSize = options?.chunkSize ?? ROM_BUNDLE_CRC_CHUNK_BYTES;
  const encoder = new TextEncoder();

  const normalized: Array<{
    readonly file: T;
    readonly cleanName: string;
    readonly nameBytes: Uint8Array;
    readonly size: number;
    readonly crc: number;
  }> = [];

  for (const file of ordered) {
    const cleanName = file.name.trim().split(/[/\\]/).pop() || "rom.bin";
    const nameBytes = encoder.encode(cleanName);
    const crc = await computeBlobCrc32Streaming(file, chunkSize);
    normalized.push({
      file,
      cleanName,
      nameBytes,
      size: Math.max(0, Math.trunc(file.size)),
      crc,
    });
  }

  const parts: Array<Uint8Array | T> = [];
  const localOffsets: number[] = [];
  let offset = 0;
  let centralTotal = 0;

  for (const item of normalized) {
    localOffsets.push(offset);
    const lfh = new Uint8Array(30 + item.nameBytes.byteLength);
    const view = new DataView(lfh.buffer);
    view.setUint32(0, 0x04034b50, true); // Local file header signature (PK\x03\x04)
    view.setUint16(4, 20, true); // Version needed (2.0)
    view.setUint16(6, 0x0800, true); // UTF-8 filename flag
    view.setUint16(8, 0, true); // Compression method 0 (STORE)
    view.setUint16(10, 0, true); // Mod time
    view.setUint16(12, 0, true); // Mod date
    view.setUint32(14, item.crc >>> 0, true);
    view.setUint32(18, item.size >>> 0, true);
    view.setUint32(22, item.size >>> 0, true);
    view.setUint16(26, item.nameBytes.byteLength, true);
    view.setUint16(28, 0, true); // Extra field len
    lfh.set(item.nameBytes, 30);

    parts.push(lfh, item.file);
    offset += lfh.byteLength + item.size;
    centralTotal += 46 + item.nameBytes.byteLength;
  }

  const centralDirOffset = offset;
  const cdAndEocd = new Uint8Array(centralTotal + 22);
  const cdView = new DataView(cdAndEocd.buffer);
  let cdPos = 0;
  for (let i = 0; i < normalized.length; i++) {
    const item = normalized[i]!;
    cdView.setUint32(cdPos, 0x02014b50, true); // Central directory file header (PK\x01\x02)
    cdView.setUint16(cdPos + 4, 20, true); // Version made by
    cdView.setUint16(cdPos + 6, 20, true); // Version needed
    cdView.setUint16(cdPos + 8, 0x0800, true); // UTF-8 flag
    cdView.setUint16(cdPos + 10, 0, true); // STORE
    cdView.setUint16(cdPos + 12, 0, true);
    cdView.setUint16(cdPos + 14, 0, true);
    cdView.setUint32(cdPos + 16, item.crc >>> 0, true);
    cdView.setUint32(cdPos + 20, item.size >>> 0, true);
    cdView.setUint32(cdPos + 24, item.size >>> 0, true);
    cdView.setUint16(cdPos + 28, item.nameBytes.byteLength, true);
    cdView.setUint16(cdPos + 30, 0, true); // Extra len
    cdView.setUint16(cdPos + 32, 0, true); // Comment len
    cdView.setUint16(cdPos + 34, 0, true); // Disk number start
    cdView.setUint16(cdPos + 36, 0, true); // Internal attrs
    cdView.setUint32(cdPos + 38, 0, true); // External attrs
    cdView.setUint32(cdPos + 42, localOffsets[i]! >>> 0, true);
    cdAndEocd.set(item.nameBytes, cdPos + 46);
    cdPos += 46 + item.nameBytes.byteLength;
  }

  // End of central directory record (PK\x05\x06)
  cdView.setUint32(cdPos, 0x06054b50, true);
  cdView.setUint16(cdPos + 4, 0, true);
  cdView.setUint16(cdPos + 6, 0, true);
  cdView.setUint16(cdPos + 8, normalized.length, true);
  cdView.setUint16(cdPos + 10, normalized.length, true);
  cdView.setUint32(cdPos + 12, centralTotal >>> 0, true);
  cdView.setUint32(cdPos + 16, centralDirOffset >>> 0, true);
  cdView.setUint16(cdPos + 20, 0, true);

  parts.push(cdAndEocd);
  return {
    parts,
    totalBytes: centralDirOffset + cdAndEocd.byteLength,
    entryCount: normalized.length,
    entryNames: normalized.map((n) => n.cleanName),
  };
}

/**
 * Assembles a lazy virtual PKZIP STORE `File` backed directly by raw `File` Blob slices so
 * `FileReaderSyncBlockDevice` (WASM) and `LocalServerCore` Channel 4 (`remote-chunks`) stream
 * multi-file `> 64 MiB` Neo Geo & CPS ROM drops with O(1 MiB) peak JS RAM.
 */
export async function createStreamingRomBundleZipFile(
  files: readonly File[],
  bundleName: string,
  options?: { readonly chunkSize?: number; readonly sortNatural?: boolean },
): Promise<File> {
  const built = await buildUncompressedRomBundleZipParts(files, options);
  const blobParts: BlobPart[] = built.parts.map((part) =>
    part instanceof Uint8Array ? (part.buffer as ArrayBuffer) : part,
  );
  return new File(blobParts, bundleName, { type: "application/zip" });
}
