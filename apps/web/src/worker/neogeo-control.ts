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
  readonly otherFiles: T[];
  readonly looksLikeNeoGeoBundle: boolean;
}

/**
 * Classifies a filename inside a dropped unencrypted Neo Geo P/C/S/M/V ROM set
 * (e.g. `prom.p1`, `crom.c1`, `srom.s1`, `mrom.m1`, `vrom.v1`, or `*-p1.bin`).
 */
export function classifyNeoGeoRomPartName(filename: string): NeoGeoRomPartKind {
  const base = filename.trim().split(/[/\\]/).pop()?.toLowerCase() ?? "";
  if (/\.(p\d+|prom)$/i.test(base) || /(?:^|[-_.])p\d+\.(?:bin|rom)$/i.test(base)) return "p";
  if (/\.(c\d+|crom)$/i.test(base) || /(?:^|[-_.])c\d+\.(?:bin|rom)$/i.test(base)) return "c";
  if (/\.(s\d+|srom)$/i.test(base) || /(?:^|[-_.])s\d+\.(?:bin|rom)$/i.test(base)) return "s";
  if (/\.(m\d+|mrom)$/i.test(base) || /(?:^|[-_.])m\d+\.(?:bin|rom)$/i.test(base)) return "m";
  if (/\.(v\d+|vrom)$/i.test(base) || /(?:^|[-_.])v\d+\.(?:bin|rom)$/i.test(base)) return "v";
  return "other";
}

export function classifyNeoGeoBundleFiles<T extends { readonly name: string }>(
  files: readonly T[],
): NeoGeoBundleClassification<T> {
  const pFiles: T[] = [];
  const cFiles: T[] = [];
  const sFiles: T[] = [];
  const mFiles: T[] = [];
  const vFiles: T[] = [];
  const otherFiles: T[] = [];
  for (const file of files) {
    const kind = classifyNeoGeoRomPartName(file.name);
    if (kind === "p") pFiles.push(file);
    else if (kind === "c") cFiles.push(file);
    else if (kind === "s") sFiles.push(file);
    else if (kind === "m") mFiles.push(file);
    else if (kind === "v") vFiles.push(file);
    else otherFiles.push(file);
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
