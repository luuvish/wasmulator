// SPDX-License-Identifier: MIT
// Mirror of crates/core-api platform contracts for apps/web.

export const enum SystemId {
  Nes = 1,
  Msx = 2,
  Snes = 3,
  Nds = 4,
  Psp = 5,
}

export type SystemSlug = "nes" | "msx" | "snes" | "nds" | "psp";

export type ResetKind = "soft" | "hard";

export type PixelFormat = "rgba8888" | "rgb565";

export type InterlaceField = "progressive" | "even" | "odd";

export type TransportMode = "sab" | "transferable";

export type RendererBackendKind = "webgpu" | "webgl2";

export type KeyboardLayoutId = "intl" | "jis" | "korean-2bulsik";

export type MsxMachineProfile =
  | "msx1"
  | "msx2"
  | "msx2plus"
  | "korean-msx2"
  | "korean-msx2plus";

export type MsxRegion = "ntsc" | "pal";

export interface MsxProfileConfig {
  readonly profile: MsxMachineProfile;
  readonly region: MsxRegion;
}

export interface MsxExpansionAudioConfig {
  readonly msxAudio: boolean;
  readonly moonsound: boolean;
}

export const DEFAULT_MSX_EXPANSION_AUDIO: MsxExpansionAudioConfig = {
  msxAudio: false,
  moonsound: false,
};

export interface CassetteStatus {
  readonly loaded: boolean;
  readonly name: string | null;
  readonly blockIndex: number;
  readonly blockCount: number;
  readonly byteOffset: number;
  readonly byteLength: number;
  readonly motorOn: boolean;
}

export type FirmwareStatusKind = "loaded" | "hle" | "open-cbios" | "missing";

export const MSX_MEDIA_SLOT = {
  CART_A: 0,
  CART_B: 1,
  FLOPPY_A: 2,
  FLOPPY_B: 3,
  CASSETTE: 4,
} as const;

export interface DisplayDescriptor {
  readonly id: number;
  readonly maxWidth: number;
  readonly maxHeight: number;
  readonly parNum: number;
  readonly parDen: number;
  readonly aspectNum: number;
  readonly aspectDen: number;
  readonly touchCapable: boolean;
}

export type InputDeviceKind =
  | {
      readonly kind: "gamepad";
      readonly buttons: readonly string[];
      readonly axes: readonly string[];
    }
  | {
      readonly kind: "keyboard-matrix";
      readonly rows: number;
      readonly cols: number;
      readonly layouts: readonly KeyboardLayoutId[];
    }
  | {
      readonly kind: "pointer";
      readonly displayId: number;
      readonly relative: boolean;
      readonly buttons: number;
    }
  | {
      readonly kind: "microphone";
    };

export interface InputPortDescriptor {
  readonly portId: number;
  readonly label: string;
  readonly device: InputDeviceKind;
}

export interface MediaSlotDescriptor {
  readonly slotId: number;
  readonly label: string;
  readonly extensions: readonly string[];
  readonly writable: boolean;
  readonly required: boolean;
  readonly hotSwappable?: boolean;
}

export interface FirmwareSlotDescriptor {
  readonly slotId: number;
  readonly key: string;
  readonly label: string;
  readonly required: boolean;
  readonly hleAvailable?: boolean;
  readonly expectedSizeBytes?: number;
  readonly category?: "cbios" | "bios" | "extension" | "wavebank";
}

export interface SystemDescriptor {
  readonly id: SystemId;
  readonly slug: SystemSlug;
  readonly displayName: string;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly displays: readonly DisplayDescriptor[];
  readonly inputPorts: readonly InputPortDescriptor[];
  readonly mediaSlots: readonly MediaSlotDescriptor[];
  readonly firmwareSlots: readonly FirmwareSlotDescriptor[];
  readonly supportsGpu3d: boolean;
  readonly supportsSaveState: boolean;
  readonly defaultRewindStride: number;
}

export interface VideoSurfaceView {
  readonly displayId: number;
  readonly width: number;
  readonly height: number;
  readonly strideBytes: number;
  readonly format: PixelFormat;
  readonly pixels: Uint8Array;
  readonly interlacedField: InterlaceField;
}

export interface FrameStats {
  readonly frameIndex: number;
  readonly cyclesExecuted: number;
  readonly audioFramesProduced: number;
  readonly workerMs: number;
  readonly dirtyPagesCount: number;
}

export type CheatKind = "ram-write" | "rom-compare-replace";

export interface CheatEntry {
  readonly id: string;
  readonly name: string;
  readonly code: string;
  readonly kind: CheatKind;
  enabled: boolean;
  readonly addr: number;
  readonly size: 1 | 2 | 4;
  readonly value: number;
  readonly compare?: number;
}

export type RamSearchOp =
  | "exact"
  | "changed"
  | "unchanged"
  | "increased"
  | "decreased"
  | "lt"
  | "gt";

export interface RamSearchHit {
  readonly addr: number;
  readonly value: number;
  readonly previous: number;
}

export interface RewindStats {
  readonly enabled: boolean;
  readonly bufferedFrames: number;
  readonly usedBytes: number;
  readonly maxBytes: number;
  readonly stride: number;
}

export interface MovieStats {
  readonly state: "idle" | "recording" | "playing";
  readonly frameIndex: number;
  readonly totalFrames: number;
}

export interface CoreInstance {
  readonly isMock: boolean;
  readonly handlesNativeRewind: boolean;
  readonly descriptor: SystemDescriptor;
  readonly memoryEpoch: number;
  reset(kind: ResetKind): void;
  mountMedia(
    slotId: number,
    name: string,
    bytes: Uint8Array,
    totalSize?: number,
    writable?: boolean,
  ): void;
  ejectMedia(slotId: number): void;
  mountFirmware?(slotKey: string, bytes: Uint8Array): void;
  clearFirmware?(slotKey: string): void;
  setMsxProfile?(profile: MsxMachineProfile, region: MsxRegion): void;
  getMsxProfile?(): MsxProfileConfig;
  setMsxExpansionAudio?(msxAudio: boolean, moonsound: boolean): void;
  getMsxExpansionAudio?(): MsxExpansionAudioConfig;
  getMediaBytes?(slotId: number): Uint8Array | null;
  consumeDirtyMediaSlots?(): number[];
  cassetteControl?(action: "rewind" | "fast-forward" | "seek", blockIndex?: number): CassetteStatus;
  getCassetteStatus?(): CassetteStatus;
  getOpl4WavebankLoaded?(): boolean;
  setPalette(rgb192: Uint8Array | null): void;
  setAudioSampleRate(sampleRate: number): void;
  setDrcRatio(ratio: number): void;
  runFrame(inputBytes: Uint8Array, skipVideo?: boolean): FrameStats;
  getVideoSurface(displayId?: number): VideoSurfaceView;
  getAudioSamples(): Float32Array;
  saveState(): Uint8Array;
  loadState(bytes: Uint8Array): void;
  setRewindConfig?(enabled: boolean, maxMiB: number, stride: number): void;
  rewindFrames?(steps: number): number | null;
  getRewindStats?(): RewindStats;
  syncCheats(cheats: readonly CheatEntry[]): void;
  readRam(offset: number, length: number): Uint8Array;
  writeRam(offset: number, data: Uint8Array): void;
  getRamSize(): number;
  getBatteryRam(): Uint8Array | null;
  loadBatteryRam(bytes: Uint8Array): void;
  consumeBatteryDirty(): boolean;
  dispose(): void;
}

export const SYSTEM_SLUGS: readonly SystemSlug[] = ["nes", "msx", "snes", "nds", "psp"];

export function systemSlugFromId(id: SystemId): SystemSlug {
  switch (id) {
    case SystemId.Nes:
      return "nes";
    case SystemId.Msx:
      return "msx";
    case SystemId.Snes:
      return "snes";
    case SystemId.Nds:
      return "nds";
    case SystemId.Psp:
      return "psp";
  }
}

export function systemIdFromSlug(slug: SystemSlug): SystemId {
  switch (slug) {
    case "nes":
      return SystemId.Nes;
    case "msx":
      return SystemId.Msx;
    case "snes":
      return SystemId.Snes;
    case "nds":
      return SystemId.Nds;
    case "psp":
      return SystemId.Psp;
  }
}

export function detectSystemFromFilename(filename: string): SystemSlug | null {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".nes") || lower.endsWith(".unf") || lower.endsWith(".fds")) return "nes";
  if (
    lower.endsWith(".mx1") ||
    lower.endsWith(".mx2") ||
    lower.endsWith(".rom") ||
    lower.endsWith(".dsk") ||
    lower.endsWith(".cas")
  ) {
    return "msx";
  }
  if (lower.endsWith(".sfc") || lower.endsWith(".smc")) return "snes";
  if (lower.endsWith(".nds") || lower.endsWith(".srl")) return "nds";
  if (
    lower.endsWith(".iso") ||
    lower.endsWith(".cso") ||
    lower.endsWith(".pbp") ||
    lower.endsWith(".elf") ||
    lower.endsWith(".prx")
  ) {
    return "psp";
  }
  return null;
}

export function detectMediaSlotForFilename(
  slug: SystemSlug,
  filename: string,
  occupiedSlots?: ReadonlySet<number>,
): number {
  const lower = filename.toLowerCase();
  if (slug === "msx") {
    if (lower.endsWith(".dsk")) {
      if (occupiedSlots?.has(MSX_MEDIA_SLOT.FLOPPY_A) && !occupiedSlots.has(MSX_MEDIA_SLOT.FLOPPY_B)) {
        return MSX_MEDIA_SLOT.FLOPPY_B;
      }
      return MSX_MEDIA_SLOT.FLOPPY_A;
    }
    if (lower.endsWith(".cas")) {
      return MSX_MEDIA_SLOT.CASSETTE;
    }
    if (lower.endsWith(".rom") || lower.endsWith(".mx1") || lower.endsWith(".mx2")) {
      if (occupiedSlots?.has(MSX_MEDIA_SLOT.CART_A) && !occupiedSlots.has(MSX_MEDIA_SLOT.CART_B)) {
        return MSX_MEDIA_SLOT.CART_B;
      }
      return MSX_MEDIA_SLOT.CART_A;
    }
    return MSX_MEDIA_SLOT.CART_A;
  }
  return 0;
}

export function nativeFps(desc: SystemDescriptor): number {
  return desc.nativeFpsNum / Math.max(1, desc.nativeFpsDen);
}
