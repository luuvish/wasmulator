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
  type SystemSlug,
} from "../abi/types.js";
import {
  MemoryBlockDevice,
  type BlockBackingKind,
  type SyncBlockDevice,
  type WorkerBlockStorageBridge,
} from "../storage/block-storage.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";
import { classifyCpsBundleFiles } from "./cps-control.js";
import { classifyNeoGeoBundleFiles, sortRomFilesNatural } from "./neogeo-control.js";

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

export interface DcGdiTrackMatch<T extends { readonly name: string }> {
  readonly trackName: string;
  readonly file: T;
}

export interface DcGdiMatchResult<T extends { readonly name: string }> {
  readonly referencedTracks: string[];
  readonly matched: DcGdiTrackMatch<T>[];
  readonly missing: string[];
}

export type DroppedMediaSelection<T extends { readonly name: string }> =
  | { readonly kind: "dc-gdi-bundle"; readonly gdiFile: T; readonly companionFiles: T[] }
  | { readonly kind: "saturn-cue-bundle"; readonly cueFile: T; readonly companionFiles: T[] }
  | { readonly kind: "dos-cue-bundle"; readonly cueFile: T; readonly companionFiles: T[] }
  | { readonly kind: "fmtowns-cue-bundle"; readonly cueFile: T; readonly companionFiles: T[] }
  | { readonly kind: "mcd-cue-bundle"; readonly cueFile: T; readonly companionFiles: T[] }
  | {
      readonly kind: "neogeo-rom-bundle";
      readonly files: T[];
      readonly companionSaveFiles?: T[];
    }
  | {
      readonly kind: "cps-rom-bundle";
      readonly files: T[];
      readonly companionSaveFiles?: T[];
    }
  | {
      readonly kind: "single";
      readonly file: T;
      readonly companionSaveFiles?: T[];
    };

export interface DcGdiTrackSource {
  readonly name: string;
  readonly bytes?: Uint8Array;
  readonly file?: { arrayBuffer(): Promise<ArrayBuffer> };
}

export interface DcGdiMountResult {
  readonly ok: boolean;
  readonly supported: boolean;
  readonly gdiName: string;
  readonly tracksMounted: number;
  readonly totalBytes: number;
  readonly error?: string;
}

function gdiBasename(pathLike: string): string {
  const trimmed = pathLike.trim();
  const parts = trimmed.split(/[/\\]/);
  return parts[parts.length - 1] ?? trimmed;
}

/**
 * Parses track filenames referenced in a Dreamcast `.gdi` manifest
 * (`<track_num> <lba> <type> <sector_size> <filename|"quoted filename"> [offset]`).
 */
export function parseGdiTrackFilenames(gdiText: string): string[] {
  const lines = gdiText
    .replace(/^\uFEFF/, "")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);
  if (lines.length === 0) return [];
  const startIdx = /^\d+$/.test(lines[0]!) ? 1 : 0;
  const tracks: string[] = [];
  const lineRe = /^\d+\s+\d+\s+\d+\s+\d+\s+(?:"([^"]+)"|(\S+))(?:\s+\d+)?$/;
  for (let i = startIdx; i < lines.length; i++) {
    const match = lineRe.exec(lines[i]!);
    if (!match) continue;
    const rawName = (match[1] ?? match[2] ?? "").trim();
    if (rawName.length > 0) {
      tracks.push(rawName);
    }
  }
  return tracks;
}

/**
 * Matches companion `.bin`/`.raw` track files dropped/selected alongside a `.gdi` manifest,
 * preferring exact filename match and falling back to case-insensitive basename match.
 */
export function matchGdiTrackFiles<T extends { readonly name: string }>(
  gdiText: string,
  companionFiles: readonly T[],
): DcGdiMatchResult<T> {
  const referencedTracks = parseGdiTrackFilenames(gdiText);
  const byExact = new Map<string, T>();
  const byLowerBase = new Map<string, T>();
  for (const file of companionFiles) {
    byExact.set(file.name, file);
    const baseLower = gdiBasename(file.name).toLowerCase();
    if (!byLowerBase.has(baseLower)) {
      byLowerBase.set(baseLower, file);
    }
  }

  const matched: DcGdiTrackMatch<T>[] = [];
  const missing: string[] = [];
  const seenTracks = new Set<string>();
  for (const trackName of referencedTracks) {
    if (seenTracks.has(trackName)) continue;
    seenTracks.add(trackName);
    const baseName = gdiBasename(trackName);
    const found =
      byExact.get(trackName) ??
      byExact.get(baseName) ??
      byLowerBase.get(baseName.toLowerCase());
    if (found) {
      matched.push({ trackName, file: found });
    } else {
      missing.push(trackName);
    }
  }

  return { referencedTracks, matched, missing };
}

const STANDALONE_ARCADE_CONTAINER_RE = /\.(?:neo|cps|cps1|cps2|zip)$/i;
const ARCADE_SAVE_FILE_RE = /\.(?:mem|mcr|nv|nvram|eep|sav|srm)$/i;

function isStandaloneArcadeContainer(name: string): boolean {
  return STANDALONE_ARCADE_CONTAINER_RE.test(name.trim());
}

function isArcadeSaveFile(name: string): boolean {
  return ARCADE_SAVE_FILE_RE.test(name.trim());
}

/**
 * Classifies a 1-or-more file selection/drop:
 * - If any `.gdi` file is present, groups it with all companion track files into a Dreamcast
 *   multi-track `.gdi` bundle.
 * - When `activeSystem === "saturn"` and any `.cue` file is present, groups it with all
 *   companion track files (`.bin`/`.iso`/`.wav`/`.raw`) into a Sega Saturn multi-track `.cue`
 *   bundle (and catches lone `.cue` drops so raw ASCII text is never passed to `mount_media`).
 * - Excludes standalone arcade containers (`.neo`, `.cps`, `.cps1`, `.cps2`, `.zip`) and save
 *   files (`.mem`, `.mcr`, `.nv`, `.nvram`, `.eep`, `.sav`, `.srm`) from multi-file ZIP bundle
 *   packing.
 * - Prioritizes `activeSystem === "cps"` before `ngClass.looksLikeNeoGeoBundle` so CPS multi-file
 *   sets with shared `p`/`c`/`m`/`v` names are never hijacked to Neo Geo, and detects CPS bundles
 *   cross-system when CPS-specific `g`/`z`/`o`/`q` tags are present.
 */
export function partitionDroppedMediaFiles<T extends { readonly name: string }>(
  files: readonly T[],
  activeSystem?: SystemSlug,
): DroppedMediaSelection<T> | null {
  if (files.length === 0) return null;
  const gdiFile = files.find((f) => f.name.toLowerCase().endsWith(".gdi"));
  if (gdiFile) {
    return {
      kind: "dc-gdi-bundle",
      gdiFile,
      companionFiles: files.filter((f) => f !== gdiFile),
    };
  }
  if (activeSystem === "saturn") {
    const cueFile = files.find((f) => f.name.toLowerCase().endsWith(".cue"));
    if (cueFile) {
      return {
        kind: "saturn-cue-bundle",
        cueFile,
        companionFiles: files.filter((f) => f !== cueFile),
      };
    }
  }
  if (activeSystem === "dos" || activeSystem === "fmtowns" || activeSystem === "mcd") {
    const cueFile = files.find((f) => f.name.toLowerCase().endsWith(".cue"));
    if (cueFile) {
      return {
        kind:
          activeSystem === "dos"
            ? "dos-cue-bundle"
            : activeSystem === "fmtowns"
              ? "fmtowns-cue-bundle"
              : "mcd-cue-bundle",
        cueFile,
        companionFiles: files.filter((f) => f !== cueFile),
      };
    }
  }
  if (files.length > 1) {
    const standaloneContainer = files.find((f) => isStandaloneArcadeContainer(f.name));
    const saveFiles = files.filter((f) => isArcadeSaveFile(f.name));
    const bundleCandidates = files.filter(
      (f) => !isStandaloneArcadeContainer(f.name) && !isArcadeSaveFile(f.name),
    );
    const extraSaves = saveFiles.length > 0 ? { companionSaveFiles: saveFiles } : {};

    if (!standaloneContainer && bundleCandidates.length > 1) {
      if (activeSystem === "cps") {
        return {
          kind: "cps-rom-bundle",
          files: sortRomFilesNatural(bundleCandidates),
          ...extraSaves,
        };
      }
      if (activeSystem === "neogeo") {
        return {
          kind: "neogeo-rom-bundle",
          files: sortRomFilesNatural(bundleCandidates),
          ...extraSaves,
        };
      }
      const cpsClass = classifyCpsBundleFiles(bundleCandidates);
      if (cpsClass.looksLikeCpsBundle) {
        return {
          kind: "cps-rom-bundle",
          files: sortRomFilesNatural(bundleCandidates),
          ...extraSaves,
        };
      }
      const ngClass = classifyNeoGeoBundleFiles(bundleCandidates);
      if (ngClass.looksLikeNeoGeoBundle) {
        return {
          kind: "neogeo-rom-bundle",
          files: sortRomFilesNatural(bundleCandidates),
          ...extraSaves,
        };
      }
    }

    if (standaloneContainer) {
      return {
        kind: "single",
        file: standaloneContainer,
        ...extraSaves,
      };
    }
    if (saveFiles.length > 0) {
      const primary = bundleCandidates[0] ?? files[0]!;
      const remainingSaves = saveFiles.filter((f) => f !== primary);
      return {
        kind: "single",
        file: primary,
        ...(remainingSaves.length > 0 ? { companionSaveFiles: remainingSaves } : {}),
      };
    }
  }
  return { kind: "single", file: files[0]! };
}

/**
 * Synchronously mounts a multi-track `.gdi` bundle into `core` via feature-detected
 * `mountDcGdiTrack` (`WasmulatorDc.mount_gdi_track`) + `loadDcGdiManifest` (`load_gdi_manifest`).
 */
export function mountDcGdiBundle(
  core: CoreInstance,
  gdiName: string,
  gdiText: string,
  tracks: ReadonlyArray<{ readonly name: string; readonly bytes: Uint8Array }>,
): DcGdiMountResult {
  if (
    typeof core.mountDcGdiTrack !== "function" ||
    typeof core.loadDcGdiManifest !== "function"
  ) {
    return {
      ok: false,
      supported: false,
      gdiName,
      tracksMounted: 0,
      totalBytes: 0,
      error:
        "Active Dreamcast core does not expose multi-track .gdi methods (mount_gdi_track / load_gdi_manifest).",
    };
  }

  let totalBytes = new TextEncoder().encode(gdiText).byteLength;
  let tracksMounted = 0;
  try {
    for (const track of tracks) {
      const mounted = core.mountDcGdiTrack(track.name, track.bytes);
      if (!mounted) {
        return {
          ok: false,
          supported: false,
          gdiName,
          tracksMounted,
          totalBytes,
          error:
            "Loaded Dreamcast WASM binary does not export mount_gdi_track (rebuild with npm run build:wasm:dc).",
        };
      }
      totalBytes += track.bytes.byteLength;
      tracksMounted++;
    }
    const loaded = core.loadDcGdiManifest(gdiText);
    if (!loaded) {
      return {
        ok: false,
        supported: false,
        gdiName,
        tracksMounted,
        totalBytes,
        error:
          "Loaded Dreamcast WASM binary does not export load_gdi_manifest (rebuild with npm run build:wasm:dc).",
      };
    }
    return {
      ok: true,
      supported: true,
      gdiName,
      tracksMounted,
      totalBytes,
    };
  } catch (err) {
    return {
      ok: false,
      supported: true,
      gdiName,
      tracksMounted,
      totalBytes,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

/**
 * Streams companion track `File`s one-by-one into `mountDcGdiTrack` before loading the `.gdi`
 * manifest via `loadDcGdiManifest` so peak JS memory holds only one track buffer at a time.
 */
export async function mountDcGdiBundleAsync(
  core: CoreInstance,
  gdiName: string,
  gdiText: string,
  tracks: readonly DcGdiTrackSource[],
): Promise<DcGdiMountResult> {
  if (
    typeof core.mountDcGdiTrack !== "function" ||
    typeof core.loadDcGdiManifest !== "function"
  ) {
    return {
      ok: false,
      supported: false,
      gdiName,
      tracksMounted: 0,
      totalBytes: 0,
      error:
        "Active Dreamcast core does not expose multi-track .gdi methods (mount_gdi_track / load_gdi_manifest).",
    };
  }

  let totalBytes = new TextEncoder().encode(gdiText).byteLength;
  let tracksMounted = 0;
  try {
    for (const track of tracks) {
      const bytes = track.bytes
        ? track.bytes
        : track.file
          ? new Uint8Array(await track.file.arrayBuffer())
          : new Uint8Array(0);
      const mounted = core.mountDcGdiTrack(track.name, bytes);
      if (!mounted) {
        return {
          ok: false,
          supported: false,
          gdiName,
          tracksMounted,
          totalBytes,
          error:
            "Loaded Dreamcast WASM binary does not export mount_gdi_track (rebuild with npm run build:wasm:dc).",
        };
      }
      totalBytes += bytes.byteLength;
      tracksMounted++;
    }
    const loaded = core.loadDcGdiManifest(gdiText);
    if (!loaded) {
      return {
        ok: false,
        supported: false,
        gdiName,
        tracksMounted,
        totalBytes,
        error:
          "Loaded Dreamcast WASM binary does not export load_gdi_manifest (rebuild with npm run build:wasm:dc).",
      };
    }
    return {
      ok: true,
      supported: true,
      gdiName,
      tracksMounted,
      totalBytes,
    };
  } catch (err) {
    return {
      ok: false,
      supported: true,
      gdiName,
      tracksMounted,
      totalBytes,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}
