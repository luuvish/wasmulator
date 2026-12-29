// SPDX-License-Identifier: MIT
// Built-in clean-room interactive test-pattern mock core adapter (used until per-system .wasm is placed in public/wasm/).

import { generateNtscYiqPalette } from "../renderer/calibration.js";
import {
  createEmptyInputFrame,
  PAD_BIT,
  POINTER_FLAG,
  unpackInputFrame,
} from "./input-frame.js";
import { decodeWmlt, encodeWmlt } from "./rewind-and-containers.js";
import {
  DEFAULT_MSX_EXPANSION_AUDIO,
  DEFAULT_SNES_VIDEO_OPTIONS,
  MSX_MEDIA_SLOT,
  SNES_MEDIA_SLOT,
  SNES_NTSC_FPS,
  SNES_PAL_FPS,
  SystemId,
  systemIdFromSlug,
  type CassetteStatus,
  type CheatEntry,
  type CoreInstance,
  type FrameStats,
  type InterlaceField,
  type MsxExpansionAudioConfig,
  type MsxMachineProfile,
  type MsxProfileConfig,
  type MsxRegion,
  type ResetKind,
  type SnesMousePort,
  type SnesRegion,
  type SnesVideoOptions,
  type SystemDescriptor,
  type SystemSlug,
  type VideoSurfaceView,
} from "./types.js";

const MOCK_SCHEMA_VERSION = 1;
const MOCK_WRAM_SIZE = 2048;
const MOCK_BATTERY_RAM_SIZE = 8192;

/** Standard 8-byte MSX `.cas` cassette header marker (`1F A6 DE BA CC 13 7D 74`). */
export const MSX_CAS_HEADER_MAGIC = new Uint8Array([
  0x1f, 0xa6, 0xde, 0xba, 0xcc, 0x13, 0x7d, 0x74,
]);

/**
 * Scans an MSX `.cas` tape image byte-by-byte for standard 8-byte block headers
 * (`1F A6 DE BA CC 13 7D 74`), supporting both 8-byte-aligned and unaligned `.cas` blocks.
 */
export function parseCasBlockOffsets(bytes: Uint8Array): number[] {
  const offsets: number[] = [];
  if (bytes.byteLength < MSX_CAS_HEADER_MAGIC.length) {
    return offsets;
  }
  const matchesAt = (pos: number): boolean => {
    for (let j = 0; j < MSX_CAS_HEADER_MAGIC.length; j++) {
      if (bytes[pos + j] !== MSX_CAS_HEADER_MAGIC[j]) return false;
    }
    return true;
  };
  for (let i = 0; i <= bytes.byteLength - MSX_CAS_HEADER_MAGIC.length; i++) {
    if (matchesAt(i)) {
      offsets.push(i);
      i += MSX_CAS_HEADER_MAGIC.length - 1;
    }
  }
  return offsets;
}

export function msxProfileDisplayName(profile: MsxMachineProfile): string {
  switch (profile) {
    case "msx1":
      return "MSX1";
    case "msx2":
      return "MSX2";
    case "msx2plus":
      return "MSX2+";
    case "korean-msx2":
      return "MSX2 (Korean)";
    case "korean-msx2plus":
      return "MSX2+ (Korean)";
  }
}

export function createSystemDescriptor(slug: SystemSlug): SystemDescriptor {
  switch (slug) {
    case "nes":
      return {
        id: SystemId.Nes,
        slug: "nes",
        displayName: "NES",
        nativeFpsNum: 39375000,
        nativeFpsDen: 655171,
        displays: [
          {
            id: 0,
            maxWidth: 256,
            maxHeight: 240,
            parNum: 8,
            parDen: 7,
            aspectNum: 4,
            aspectDen: 3,
            touchCapable: false,
          },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "Player 1 Pad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "B", "A", "SELECT", "START"],
              axes: [],
            },
          },
          {
            portId: 1,
            label: "Player 2 Pad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "B", "A", "SELECT", "START"],
              axes: [],
            },
          },
        ],
        mediaSlots: [
          {
            slotId: 0,
            label: "Cartridge",
            extensions: [".nes", ".unf", ".fds"],
            writable: false,
            required: true,
          },
        ],
        firmwareSlots: [],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    case "msx":
      return {
        id: SystemId.Msx,
        slug: "msx",
        displayName: "MSX2+",
        nativeFpsNum: 60,
        nativeFpsDen: 1,
        displays: [
          {
            id: 0,
            maxWidth: 512,
            maxHeight: 424,
            parNum: 1,
            parDen: 1,
            aspectNum: 4,
            aspectDen: 3,
            touchCapable: false,
          },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "Port A Pad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "A", "B"],
              axes: [],
            },
          },
          {
            portId: 1,
            label: "Port B Pad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "A", "B"],
              axes: [],
            },
          },
          {
            portId: 2,
            label: "MSX Keyboard",
            device: {
              kind: "keyboard-matrix",
              rows: 11,
              cols: 8,
              layouts: ["intl", "jis", "korean-2bulsik"],
            },
          },
          {
            portId: 3,
            label: "MSX Mouse",
            device: {
              kind: "pointer",
              displayId: 0,
              relative: true,
              buttons: 2,
            },
          },
        ],
        mediaSlots: [
          {
            slotId: MSX_MEDIA_SLOT.CART_A,
            label: "Cartridge A",
            extensions: [".rom", ".mx1", ".mx2"],
            writable: false,
            required: false,
            hotSwappable: false,
          },
          {
            slotId: MSX_MEDIA_SLOT.CART_B,
            label: "Cartridge B",
            extensions: [".rom", ".mx1", ".mx2"],
            writable: false,
            required: false,
            hotSwappable: false,
          },
          {
            slotId: MSX_MEDIA_SLOT.FLOPPY_A,
            label: "Floppy A",
            extensions: [".dsk"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: MSX_MEDIA_SLOT.FLOPPY_B,
            label: "Floppy B",
            extensions: [".dsk"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: MSX_MEDIA_SLOT.CASSETTE,
            label: "Cassette",
            extensions: [".cas"],
            writable: false,
            required: false,
            hotSwappable: true,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "cbios_main",
            label: "Open C-BIOS Main ROM",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 32768,
            category: "cbios",
          },
          {
            slotId: 1,
            key: "cbios_logo",
            label: "Open C-BIOS Logo ROM",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 16384,
            category: "cbios",
          },
          {
            slotId: 2,
            key: "cbios_sub",
            label: "Open C-BIOS Sub ROM",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 16384,
            category: "cbios",
          },
          {
            slotId: 3,
            key: "main",
            label: "BYO MAIN BIOS",
            required: false,
            hleAvailable: false,
            expectedSizeBytes: 32768,
            category: "bios",
          },
          {
            slotId: 4,
            key: "sub",
            label: "BYO SUB BIOS (MSX2/2+)",
            required: false,
            hleAvailable: false,
            expectedSizeBytes: 16384,
            category: "bios",
          },
          {
            slotId: 5,
            key: "disk",
            label: "BYO DISK BIOS (FDC)",
            required: false,
            hleAvailable: false,
            expectedSizeBytes: 16384,
            category: "bios",
          },
          {
            slotId: 6,
            key: "fmpac",
            label: "BYO FM-PAC / MSX-MUSIC ROM",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 16384,
            category: "extension",
          },
          {
            slotId: 7,
            key: "kanji",
            label: "BYO Kanji Font ROM",
            required: false,
            hleAvailable: false,
            expectedSizeBytes: 131072,
            category: "extension",
          },
          {
            slotId: 8,
            key: "hangul",
            label: "BYO Korean Hangul ROM",
            required: false,
            hleAvailable: false,
            expectedSizeBytes: 32768,
            category: "extension",
          },
          {
            slotId: 9,
            key: "opl4_wavebank",
            label: "OPL4 PCM Wavebank (BYO / Open)",
            required: false,
            hleAvailable: false,
            expectedSizeBytes: 2097152,
            category: "wavebank",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    case "snes":
      return {
        id: SystemId.Snes,
        slug: "snes",
        displayName: "SNES",
        nativeFpsNum: SNES_NTSC_FPS.num,
        nativeFpsDen: SNES_NTSC_FPS.den,
        displays: [
          {
            id: 0,
            maxWidth: 512,
            maxHeight: 448,
            parNum: 8,
            parDen: 7,
            aspectNum: 4,
            aspectDen: 3,
            touchCapable: false,
          },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "Player 1 Pad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "B", "A", "Y", "X", "L", "R", "SELECT", "START"],
              axes: [],
            },
          },
          {
            portId: 1,
            label: "Player 2 Pad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "B", "A", "Y", "X", "L", "R", "SELECT", "START"],
              axes: [],
            },
          },
          {
            portId: 2,
            label: "SNES Mouse",
            device: {
              kind: "pointer",
              displayId: 0,
              relative: true,
              buttons: 2,
            },
          },
        ],
        mediaSlots: [
          {
            slotId: SNES_MEDIA_SLOT.CARTRIDGE,
            label: "Cartridge",
            extensions: [".sfc", ".smc", ".fig", ".swc"],
            writable: false,
            required: true,
            hotSwappable: false,
          },
          {
            slotId: SNES_MEDIA_SLOT.SRAM,
            label: "Battery Save (SRAM)",
            extensions: [".srm", ".sav"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "snes-dsp1",
            label: "DSP-1 uPD77C25 (Optional BYO LLE)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 8192,
            category: "extension",
          },
          {
            slotId: 1,
            key: "snes-dsp1b",
            label: "DSP-1B uPD77C25 (Optional BYO LLE)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 8192,
            category: "extension",
          },
          {
            slotId: 2,
            key: "snes-dsp2",
            label: "DSP-2 uPD77C25 (Optional BYO LLE)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 8192,
            category: "extension",
          },
          {
            slotId: 3,
            key: "snes-dsp3",
            label: "DSP-3 uPD77C25 (Optional BYO LLE)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 8192,
            category: "extension",
          },
          {
            slotId: 4,
            key: "snes-dsp4",
            label: "DSP-4 uPD77C25 (Optional BYO LLE)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 8192,
            category: "extension",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    case "nds":
      return {
        id: SystemId.Nds,
        slug: "nds",
        displayName: "NDS",
        nativeFpsNum: 33513982,
        nativeFpsDen: 560190,
        displays: [
          { id: 0, maxWidth: 256, maxHeight: 192, parNum: 1, parDen: 1, aspectNum: 4, aspectDen: 3, touchCapable: false },
          { id: 1, maxWidth: 256, maxHeight: 192, parNum: 1, parDen: 1, aspectNum: 4, aspectDen: 3, touchCapable: true },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "Handheld Pad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "B", "A", "Y", "X", "L", "R", "SELECT", "START", "LID"],
              axes: [],
            },
          },
          {
            portId: 1,
            label: "Touch Screen",
            device: { kind: "pointer", displayId: 1, relative: false, buttons: 1 },
          },
          { portId: 2, label: "Microphone", device: { kind: "microphone" } },
        ],
        mediaSlots: [
          { slotId: 0, label: "Game Card", extensions: [".nds", ".srl"], writable: false, required: true },
        ],
        firmwareSlots: [
          { slotId: 0, key: "nds-bios7", label: "Optional BYO ARM7 BIOS", required: false },
          { slotId: 1, key: "nds-bios9", label: "Optional BYO ARM9 BIOS", required: false },
          { slotId: 2, key: "nds-firmware", label: "Optional BYO Firmware", required: false },
        ],
        supportsGpu3d: true,
        supportsSaveState: true,
        defaultRewindStride: 6,
      };
    case "psp":
      return {
        id: SystemId.Psp,
        slug: "psp",
        displayName: "PSP",
        nativeFpsNum: 60000,
        nativeFpsDen: 1001,
        displays: [
          { id: 0, maxWidth: 480, maxHeight: 272, parNum: 1, parDen: 1, aspectNum: 16, aspectDen: 9, touchCapable: false },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "Handheld Controls",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "N", "S", "E", "W", "L", "R", "SELECT", "START", "HOME"],
              axes: ["ANALOG_X", "ANALOG_Y"],
            },
          },
        ],
        mediaSlots: [
          { slotId: 0, label: "Disc / Homebrew", extensions: [".iso", ".cso", ".pbp", ".elf", ".prx"], writable: false, required: true },
        ],
        firmwareSlots: [
          { slotId: 0, key: "psp-font", label: "Optional BYO Font", required: false },
        ],
        supportsGpu3d: true,
        supportsSaveState: true,
        defaultRewindStride: 8,
      };
  }
}

interface MockMediaSlotState {
  name: string;
  bytes: Uint8Array;
  writable: boolean;
  dirty: boolean;
}

export class MockCore implements CoreInstance {
  readonly isMock = true;
  readonly handlesNativeRewind = false;
  descriptor: SystemDescriptor;
  readonly memoryEpoch = 1;

  private readonly maxWidth: number;
  private readonly maxHeight: number;
  private width: number;
  private height: number;
  private interlacedField: InterlaceField = "progressive";
  private readonly rgba: Uint8Array;
  private readonly wram = new Uint8Array(MOCK_WRAM_SIZE);
  private readonly batteryRam = new Uint8Array(MOCK_BATTERY_RAM_SIZE);
  private batteryDirty = false;
  private paletteRgb: Uint8Array = generateNtscYiqPalette();
  private sampleRate = 48000;
  private drcRatio = 1.0;
  private audioBuffer = new Float32Array(2048 * 2);
  private lastAudioFrames = 0;
  private phase = 0;

  private frameIndex = 0;
  private p1X = 96;
  private p1Y = 120;
  private p2X = 160;
  private p2Y = 120;
  private mouseX = 128;
  private mouseY = 106;
  private mouseButtons = 0;
  private mediaFingerprint = new Uint8Array(32);
  private mediaColorSeed = 0;
  private activeCheats: readonly CheatEntry[] = [];
  private readonly decodedInput = createEmptyInputFrame();

  private readonly mediaSlots = new Map<number, MockMediaSlotState>();
  private readonly firmwareSlots = new Map<string, Uint8Array>();
  private msxProfile: MsxProfileConfig = { profile: "msx2plus", region: "ntsc" };
  private msxExpansionAudio: MsxExpansionAudioConfig = { ...DEFAULT_MSX_EXPANSION_AUDIO };
  private snesRegion: SnesRegion = "ntsc";
  private snesVideoOptions: SnesVideoOptions = { ...DEFAULT_SNES_VIDEO_OPTIONS };
  private snesMousePort: SnesMousePort = -1;
  private cassetteBlocks: number[] = [];
  private cassetteBlockIndex = 0;
  private cassetteMotorOn = false;

  constructor(slug: SystemSlug = "nes") {
    this.descriptor = createSystemDescriptor(slug);
    const primary = this.descriptor.displays[0]!;
    this.maxWidth = primary.maxWidth;
    this.maxHeight = primary.maxHeight;
    // MSX starts in standard 256x212 and SNES starts in standard NTSC 256x224;
    // both dynamically switch up to their max hi-res/interlace dimensions with zero reallocs.
    if (slug === "msx") {
      this.width = 256;
      this.height = 212;
    } else if (slug === "snes") {
      this.width = 256;
      this.height = 224;
    } else {
      this.width = primary.maxWidth;
      this.height = primary.maxHeight;
    }
    this.rgba = new Uint8Array(this.maxWidth * this.maxHeight * 4);
    this.reset("hard");
  }

  setDisplayMode(
    width: number,
    height: number,
    field: InterlaceField = "progressive",
  ): void {
    this.width = Math.max(1, Math.min(this.maxWidth, width | 0));
    this.height = Math.max(1, Math.min(this.maxHeight, height | 0));
    this.interlacedField = field;
  }

  reset(kind: ResetKind): void {
    this.frameIndex = 0;
    this.p1X = Math.floor(this.width * 0.35);
    this.p1Y = Math.floor(this.height * 0.5);
    this.p2X = Math.floor(this.width * 0.65);
    this.p2Y = Math.floor(this.height * 0.5);
    this.mouseX = Math.floor(this.width * 0.5);
    this.mouseY = Math.floor(this.height * 0.5);
    this.mouseButtons = 0;
    this.phase = 0;
    if (kind === "hard") {
      this.wram.fill(0);
    }
    this.syncWramFromState();
  }

  mountMedia(
    slotId: number,
    name: string,
    bytes: Uint8Array,
    _totalSize?: number,
    writable?: boolean,
  ): void {
    const slotDesc = this.descriptor.mediaSlots.find((s) => s.slotId === slotId);
    const isWritable = writable ?? slotDesc?.writable ?? false;
    const isHotSwappable = slotDesc?.hotSwappable ?? false;
    const copy = new Uint8Array(bytes);

    this.mediaSlots.set(slotId, {
      name,
      bytes: copy,
      writable: isWritable,
      dirty: false,
    });

    if (this.descriptor.slug === "msx" && slotId === MSX_MEDIA_SLOT.CASSETTE) {
      this.cassetteBlocks = parseCasBlockOffsets(copy);
      this.cassetteBlockIndex = 0;
      this.cassetteMotorOn = false;
    }

    if (this.descriptor.slug === "snes" && slotId === SNES_MEDIA_SLOT.SRAM) {
      this.batteryRam.fill(0);
      this.batteryRam.set(copy.subarray(0, this.batteryRam.length));
      this.batteryDirty = false;
      return;
    }

    if (slotId === 0 || !isHotSwappable) {
      // Compute lightweight deterministic fingerprint from filename & header bytes
      this.mediaFingerprint.fill(0);
      let hash = 0x811c9dc5;
      for (let i = 0; i < name.length; i++) {
        hash = Math.imul(hash ^ name.charCodeAt(i), 0x01000193) >>> 0;
      }
      const sampleLimit = Math.min(copy.byteLength, 4096);
      for (let i = 0; i < sampleLimit; i++) {
        hash = Math.imul(hash ^ copy[i]!, 0x01000193) >>> 0;
        this.mediaFingerprint[i & 31] = (this.mediaFingerprint[i & 31]! ^ copy[i]!) & 0xff;
      }
      this.mediaColorSeed = hash & 0x3f;
      this.reset("hard");
    }
  }

  ejectMedia(slotId: number): void {
    const slotDesc = this.descriptor.mediaSlots.find((s) => s.slotId === slotId);
    this.mediaSlots.delete(slotId);
    if (this.descriptor.slug === "msx" && slotId === MSX_MEDIA_SLOT.CASSETTE) {
      this.cassetteBlocks = [];
      this.cassetteBlockIndex = 0;
      this.cassetteMotorOn = false;
    }
    if (this.descriptor.slug === "snes" && slotId === SNES_MEDIA_SLOT.SRAM) {
      this.batteryRam.fill(0);
      this.batteryDirty = false;
      return;
    }
    if (slotId === 0 || !slotDesc?.hotSwappable) {
      this.mediaFingerprint.fill(0);
      this.mediaColorSeed = 0;
      this.reset("hard");
    }
  }

  mountFirmware(slotKey: string, bytes: Uint8Array): void {
    this.firmwareSlots.set(slotKey, new Uint8Array(bytes));
    if (slotKey === "opl4_wavebank") {
      this.msxExpansionAudio = {
        ...this.msxExpansionAudio,
        moonsound: true,
      };
    }
  }

  clearFirmware(slotKey: string): void {
    this.firmwareSlots.delete(slotKey);
  }

  getOpl4WavebankLoaded(): boolean {
    return this.firmwareSlots.has("opl4_wavebank");
  }

  setMsxProfile(profile: MsxMachineProfile, region: MsxRegion): void {
    this.msxProfile = { profile, region };
    if (this.descriptor.slug === "msx") {
      this.descriptor = {
        ...this.descriptor,
        displayName: msxProfileDisplayName(profile),
        nativeFpsNum: region === "pal" ? 50 : 60,
        nativeFpsDen: 1,
      };
    }
  }

  getMsxProfile(): MsxProfileConfig {
    return this.msxProfile;
  }

  setMsxExpansionAudio(msxAudio: boolean, moonsound: boolean): void {
    this.msxExpansionAudio = {
      msxAudio: Boolean(msxAudio),
      moonsound: Boolean(moonsound),
    };
  }

  getMsxExpansionAudio(): MsxExpansionAudioConfig {
    return this.msxExpansionAudio;
  }

  setSnesRegion(region: SnesRegion): void {
    this.snesRegion = region === "pal" ? "pal" : "ntsc";
    if (this.descriptor.slug === "snes") {
      const fps = this.snesRegion === "pal" ? SNES_PAL_FPS : SNES_NTSC_FPS;
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
      if (this.height === 224 || this.height === 239) {
        this.height = this.snesRegion === "pal" ? 239 : 224;
      }
    }
  }

  getSnesRegion(): SnesRegion {
    return this.snesRegion;
  }

  setSnesVideoOptions(options: SnesVideoOptions): void {
    this.snesVideoOptions = {
      pseudoHiresBlend: Boolean(options.pseudoHiresBlend),
      deinterlace: options.deinterlace === "bob" ? "bob" : "weave",
    };
  }

  getSnesVideoOptions(): SnesVideoOptions {
    return this.snesVideoOptions;
  }

  setSnesMousePort(port: SnesMousePort): void {
    this.snesMousePort = port === 0 || port === 1 ? port : -1;
  }

  getSnesMousePort(): SnesMousePort {
    return this.snesMousePort;
  }

  getMediaBytes(slotId: number): Uint8Array | null {
    const slot = this.mediaSlots.get(slotId);
    if (slot) {
      return new Uint8Array(slot.bytes);
    }
    if (this.descriptor.slug === "snes" && slotId === SNES_MEDIA_SLOT.SRAM) {
      return new Uint8Array(this.batteryRam);
    }
    return null;
  }

  writeMediaSectorByte(slotId: number, offset: number, value: number): boolean {
    const slot = this.mediaSlots.get(slotId);
    if (!slot || !slot.writable || offset < 0 || offset >= slot.bytes.byteLength) {
      return false;
    }
    slot.bytes[offset] = value & 0xff;
    slot.dirty = true;
    return true;
  }

  consumeDirtyMediaSlots(): number[] {
    const dirty: number[] = [];
    for (const [slotId, slot] of this.mediaSlots.entries()) {
      if (slot.writable && slot.dirty) {
        slot.dirty = false;
        dirty.push(slotId);
      }
    }
    return dirty;
  }

  cassetteControl(
    action: "rewind" | "fast-forward" | "seek",
    blockIndex?: number,
  ): CassetteStatus {
    const count = this.cassetteBlocks.length;
    if (action === "rewind") {
      this.cassetteBlockIndex = 0;
    } else if (action === "fast-forward") {
      if (count > 0) {
        this.cassetteBlockIndex = Math.min(count - 1, this.cassetteBlockIndex + 1);
      }
    } else if (action === "seek" && blockIndex !== undefined && count > 0) {
      this.cassetteBlockIndex = Math.max(0, Math.min(count - 1, blockIndex | 0));
    }
    return this.getCassetteStatus();
  }

  getCassetteStatus(): CassetteStatus {
    const cas = this.mediaSlots.get(MSX_MEDIA_SLOT.CASSETTE);
    if (!cas) {
      return {
        loaded: false,
        name: null,
        blockIndex: 0,
        blockCount: 0,
        byteOffset: 0,
        byteLength: 0,
        motorOn: false,
      };
    }
    const byteOffset = this.cassetteBlocks[this.cassetteBlockIndex] ?? 0;
    return {
      loaded: true,
      name: cas.name,
      blockIndex: this.cassetteBlockIndex,
      blockCount: this.cassetteBlocks.length,
      byteOffset,
      byteLength: cas.bytes.byteLength,
      motorOn: this.cassetteMotorOn,
    };
  }

  setPalette(rgb192: Uint8Array | null): void {
    this.paletteRgb = rgb192 ? new Uint8Array(rgb192.subarray(0, 192)) : generateNtscYiqPalette();
  }

  setAudioSampleRate(sampleRate: number): void {
    this.sampleRate = Math.max(8000, Math.min(192000, sampleRate | 0));
  }

  setDrcRatio(ratio: number): void {
    this.drcRatio = Math.max(0.95, Math.min(1.05, ratio));
  }

  syncCheats(cheats: readonly CheatEntry[]): void {
    this.activeCheats = cheats;
  }

  readRam(offset: number, length: number): Uint8Array {
    const start = Math.max(0, Math.min(this.wram.length, offset | 0));
    const end = Math.max(start, Math.min(this.wram.length, start + (length | 0)));
    return new Uint8Array(this.wram.subarray(start, end));
  }

  writeRam(offset: number, data: Uint8Array): void {
    const start = Math.max(0, Math.min(this.wram.length, offset | 0));
    const count = Math.min(data.length, this.wram.length - start);
    this.wram.set(data.subarray(0, count), start);
    this.syncStateFromWram();
  }

  getRamSize(): number {
    return this.wram.length;
  }

  getBatteryRam(): Uint8Array | null {
    if (this.descriptor.slug === "snes") {
      const sramSlot = this.mediaSlots.get(SNES_MEDIA_SLOT.SRAM);
      if (sramSlot) {
        return new Uint8Array(sramSlot.bytes);
      }
    }
    return new Uint8Array(this.batteryRam);
  }

  loadBatteryRam(bytes: Uint8Array): void {
    this.batteryRam.fill(0);
    this.batteryRam.set(bytes.subarray(0, this.batteryRam.length));
    if (this.descriptor.slug === "snes") {
      this.mediaSlots.set(SNES_MEDIA_SLOT.SRAM, {
        name: "battery.srm",
        bytes: new Uint8Array(bytes),
        writable: true,
        dirty: false,
      });
    }
    this.batteryDirty = false;
  }

  consumeBatteryDirty(): boolean {
    const wasDirty = this.batteryDirty;
    this.batteryDirty = false;
    return wasDirty;
  }

  runFrame(inputBytes: Uint8Array, skipVideo = false): FrameStats {
    const t0 = performance.now();
    unpackInputFrame(inputBytes, 0, this.decodedInput);

    // Apply RAM cheats before frame update (zero hot-loop cost pattern)
    for (const cheat of this.activeCheats) {
      if (!cheat.enabled || cheat.kind !== "ram-write") continue;
      if (cheat.addr < this.wram.length) {
        this.wram[cheat.addr] = cheat.value & 0xff;
      }
    }
    this.syncStateFromWram();

    // Update Player 1 & Player 2 sprite positions from live input
    const p1 = this.decodedInput.pad0Buttons;
    const p2 = this.decodedInput.pad1Buttons;
    const speed = (p1 & PAD_BIT.B) !== 0 ? 3 : 2;
    if ((p1 & PAD_BIT.LEFT) !== 0) this.p1X = (this.p1X - speed + this.width) % this.width;
    if ((p1 & PAD_BIT.RIGHT) !== 0) this.p1X = (this.p1X + speed) % this.width;
    if ((p1 & PAD_BIT.UP) !== 0) this.p1Y = (this.p1Y - speed + this.height) % this.height;
    if ((p1 & PAD_BIT.DOWN) !== 0) this.p1Y = (this.p1Y + speed) % this.height;

    if ((p2 & PAD_BIT.LEFT) !== 0) this.p2X = (this.p2X - 2 + this.width) % this.width;
    if ((p2 & PAD_BIT.RIGHT) !== 0) this.p2X = (this.p2X + 2) % this.width;
    if ((p2 & PAD_BIT.UP) !== 0) this.p2Y = (this.p2Y - 2 + this.height) % this.height;
    if ((p2 & PAD_BIT.DOWN) !== 0) this.p2Y = (this.p2Y + 2) % this.height;

    // Update relative MSX Mouse cursor if active
    if (
      (this.decodedInput.pointerFlags & (POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE)) ===
      (POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE)
    ) {
      this.mouseX = Math.max(0, Math.min(this.width - 1, this.mouseX + this.decodedInput.pointerX));
      this.mouseY = Math.max(0, Math.min(this.height - 1, this.mouseY + this.decodedInput.pointerY));
      this.mouseButtons = this.decodedInput.pointerButtons;
    }

    // Persist score-like counter to battery RAM when Start is pressed so OPFS debounced flush can be observed
    if ((p1 & PAD_BIT.START) !== 0) {
      this.batteryRam[0] = ((this.batteryRam[0] ?? 0) + 1) & 0xff;
      this.batteryDirty = true;
      if (this.descriptor.slug === "snes") {
        const sramSlot = this.mediaSlots.get(SNES_MEDIA_SLOT.SRAM);
        if (sramSlot && sramSlot.writable && sramSlot.bytes.byteLength > 0) {
          sramSlot.bytes[0] = this.batteryRam[0]!;
          sramSlot.dirty = true;
        }
      }
    }

    // On MSX with mounted writable floppy, pressing F5 (Row 7 Col 1) marks floppy sector dirty for OPFS testability
    if (
      this.descriptor.slug === "msx" &&
      ((this.decodedInput.keyboardMatrix[7] ?? 0) & (1 << 1)) !== 0
    ) {
      const floppyA = this.mediaSlots.get(MSX_MEDIA_SLOT.FLOPPY_A);
      if (floppyA && floppyA.writable && floppyA.bytes.byteLength > 0) {
        floppyA.bytes[0] = ((floppyA.bytes[0] ?? 0) + 1) & 0xff;
        floppyA.dirty = true;
      }
    }

    this.frameIndex++;
    this.syncWramFromState();

    // Re-apply RAM freezes after update
    for (const cheat of this.activeCheats) {
      if (!cheat.enabled || cheat.kind !== "ram-write") continue;
      if (cheat.addr < this.wram.length) {
        this.wram[cheat.addr] = cheat.value & 0xff;
      }
    }
    this.syncStateFromWram();

    if (!skipVideo) {
      this.renderTestPattern(p1, p2);
    }

    // Generate clean 48 kHz (or host sampleRate) stereo audio
    const fps = this.descriptor.nativeFpsNum / this.descriptor.nativeFpsDen;
    const framesToGen = Math.max(
      128,
      Math.min(2048, Math.round((this.sampleRate / fps) * this.drcRatio)),
    );
    this.lastAudioFrames = framesToGen;

    const toneActive = (p1 & (PAD_BIT.A | PAD_BIT.B)) !== 0 || (p2 & (PAD_BIT.A | PAD_BIT.B)) !== 0;
    const freqHz = (p1 & PAD_BIT.A) !== 0 ? 440 : (p1 & PAD_BIT.B) !== 0 ? 330 : 523.25;
    const phaseStep = (2 * Math.PI * freqHz) / this.sampleRate;

    for (let i = 0; i < framesToGen; i++) {
      let s = 0;
      if (toneActive) {
        s = Math.sin(this.phase) >= 0 ? 0.08 : -0.08;
        this.phase += phaseStep;
        if (this.phase >= 2 * Math.PI) this.phase -= 2 * Math.PI;
      }
      this.audioBuffer[i * 2] = s;
      this.audioBuffer[i * 2 + 1] = s;
    }

    return {
      frameIndex: this.frameIndex,
      cyclesExecuted: 29780,
      audioFramesProduced: framesToGen,
      workerMs: performance.now() - t0,
      dirtyPagesCount: 1,
    };
  }

  getVideoSurface(_displayId = 0): VideoSurfaceView {
    const byteLen = this.width * this.height * 4;
    return {
      displayId: 0,
      width: this.width,
      height: this.height,
      strideBytes: this.width * 4,
      format: "rgba8888",
      pixels: this.rgba.subarray(0, byteLen),
      interlacedField: this.interlacedField,
    };
  }

  getAudioSamples(): Float32Array {
    return this.audioBuffer.subarray(0, this.lastAudioFrames * 2);
  }

  saveState(): Uint8Array {
    // Guest state payload: [frameIndex u32, p1X u16, p1Y u16, p2X u16, p2Y u16, wram (2048 bytes)]
    const payload = new Uint8Array(12 + this.wram.length);
    const view = new DataView(payload.buffer);
    view.setUint32(0, this.frameIndex >>> 0, true);
    view.setUint16(4, this.p1X & 0xffff, true);
    view.setUint16(6, this.p1Y & 0xffff, true);
    view.setUint16(8, this.p2X & 0xffff, true);
    view.setUint16(10, this.p2Y & 0xffff, true);
    payload.set(this.wram, 12);

    return encodeWmlt({
      systemId: systemIdFromSlug(this.descriptor.slug),
      schemaVersion: MOCK_SCHEMA_VERSION,
      mediaFingerprint: this.mediaFingerprint,
      payload,
    });
  }

  loadState(bytes: Uint8Array): void {
    const container = decodeWmlt(bytes);
    if (container.systemId !== this.descriptor.id) {
      throw new Error(
        `SaveState system mismatch (expected ${this.descriptor.id}, got ${container.systemId})`,
      );
    }
    if (container.schemaVersion !== MOCK_SCHEMA_VERSION) {
      throw new Error(
        `SaveState schema mismatch (expected v${MOCK_SCHEMA_VERSION}, got v${container.schemaVersion})`,
      );
    }
    if (container.payload.byteLength < 12 + this.wram.length) {
      throw new Error("SaveState payload size mismatch");
    }
    const view = new DataView(
      container.payload.buffer,
      container.payload.byteOffset,
      12,
    );
    this.frameIndex = view.getUint32(0, true);
    this.p1X = view.getUint16(4, true) % this.width;
    this.p1Y = view.getUint16(6, true) % this.height;
    this.p2X = view.getUint16(8, true) % this.width;
    this.p2Y = view.getUint16(10, true) % this.height;
    this.wram.set(container.payload.subarray(12, 12 + this.wram.length));
  }

  dispose(): void {
    // Nothing to release in mock adapter
  }

  private syncWramFromState(): void {
    this.wram[0] = this.p1X & 0xff;
    this.wram[1] = this.p1Y & 0xff;
    this.wram[2] = this.p2X & 0xff;
    this.wram[3] = this.p2Y & 0xff;
    this.wram[4] = this.frameIndex & 0xff;
    this.wram[5] = (this.frameIndex >> 8) & 0xff;
  }

  private syncStateFromWram(): void {
    this.p1X = this.wram[0]! % this.width;
    this.p1Y = this.wram[1]! % this.height;
    this.p2X = this.wram[2]! % this.width;
    this.p2Y = this.wram[3]! % this.height;
  }

  private setPixelPal(x: number, y: number, palIdx: number): void {
    if (x < 0 || x >= this.width || y < 0 || y >= this.height) return;
    const p = (palIdx & 0x3f) * 3;
    const off = (y * this.width + x) * 4;
    this.rgba[off] = this.paletteRgb[p]!;
    this.rgba[off + 1] = this.paletteRgb[p + 1]!;
    this.rgba[off + 2] = this.paletteRgb[p + 2]!;
    this.rgba[off + 3] = 255;
  }

  private renderTestPattern(p1Buttons: number, p2Buttons: number): void {
    const w = this.width;
    const h = this.height;
    const scroll = this.frameIndex & 0xff;

    // 1. Background grid + 64-color NES palette bar strip at top + overscan marker border
    for (let y = 0; y < h; y++) {
      const inOverscan = h === 240 && (y < 8 || y >= h - 8);
      for (let x = 0; x < w; x++) {
        let palIdx = 0x0f; // dark background
        if (inOverscan) {
          // Visible checkerboard inside top/bottom 8px overscan region to verify crop toggle
          palIdx = ((x >> 3) + (y >> 2)) % 2 === 0 ? 0x16 : 0x00;
        } else if (y >= 16 && y < 48) {
          // Full 64-color palette swatch (16 cols x 4 rows)
          const row = Math.floor((y - 16) / 8) & 3;
          const col = Math.floor((x * 16) / w) & 15;
          palIdx = ((row << 4) | col) ^ (this.mediaColorSeed & 0x00);
        } else if (y === 52 || y === h - 16) {
          palIdx = 0x20; // crisp white rule
        } else {
          // Subtle scrolling checkerboard grid
          const gx = (x + (scroll >> 1)) & 15;
          const gy = y & 15;
          if (gx === 0 || gy === 0) {
            palIdx = (0x01 + (this.mediaColorSeed & 0x0b)) & 0x3f;
          } else {
            palIdx = 0x0f;
          }
        }
        this.setPixelPal(x, y, palIdx);
      }
    }

    // 2. Scanline pulse marker on left edge to make 60fps pacing visibly fluid
    const scanY = 56 + (this.frameIndex * 2) % Math.max(16, h - 76);
    for (let x = 4; x < 12; x++) {
      this.setPixelPal(x, scanY, 0x2a);
      this.setPixelPal(x, scanY + 1, 0x2a);
    }

    // 3. Draw Player 1 controllable 12x12 sprite (bright cyan/gold when A pressed)
    const p1Color = (p1Buttons & PAD_BIT.A) !== 0 ? 0x28 : (p1Buttons & PAD_BIT.B) !== 0 ? 0x16 : 0x2c;
    this.drawSquare(this.p1X - 6, this.p1Y - 6, 12, p1Color, 0x30);

    // 4. Draw Player 2 controllable 12x12 sprite (coral/green)
    const p2Color = (p2Buttons & PAD_BIT.A) !== 0 ? 0x2a : 0x24;
    this.drawSquare(this.p2X - 6, this.p2Y - 6, 12, p2Color, 0x30);

    // 5. On MSX, render active 11x8 keyboard matrix activity indicators & relative mouse reticle
    if (this.descriptor.slug === "msx") {
      for (let row = 0; row < 11; row++) {
        const bits = this.decodedInput.keyboardMatrix[row] ?? 0;
        for (let col = 0; col < 8; col++) {
          const pressed = (bits & (1 << col)) !== 0;
          this.drawSquare(
            18 + row * 8,
            h - 32 + col * 3,
            pressed ? 6 : 2,
            pressed ? 0x2a : 0x00,
            pressed ? 0x30 : 0x00,
          );
        }
      }
      if (this.mouseButtons !== 0 || (this.decodedInput.pointerFlags & POINTER_FLAG.RELATIVE) !== 0) {
        const cursorPal = (this.mouseButtons & 1) !== 0 ? 0x28 : (this.mouseButtons & 2) !== 0 ? 0x16 : 0x30;
        this.drawSquare(this.mouseX - 3, this.mouseY - 3, 7, cursorPal, 0x2c);
      }
    }

    // 6. On SNES, render Pseudo-HiRes calibration swatch, 12-button strip, interlace field handling & SNES Mouse reticle
    if (this.descriptor.slug === "snes") {
      if (h >= 400) {
        this.interlacedField = (this.frameIndex & 1) === 0 ? "even" : "odd";
      }

      // Alternating sub/main column swatch band for verifying Pseudo-HiRes horizontal blending
      const bandTop = Math.min(h - 24, 58);
      const bandBottom = Math.min(h - 16, bandTop + 12);
      for (let y = bandTop; y < bandBottom; y++) {
        for (let x = 16; x < w - 16; x++) {
          const isEvenCol = (x & 1) === 0;
          this.setPixelPal(x, y, isEvenCol ? 0x16 : 0x2c);
        }
        if (this.snesVideoOptions.pseudoHiresBlend) {
          for (let x = 16; x + 1 < w - 16; x += 2) {
            const o0 = (y * w + x) * 4;
            const o1 = o0 + 4;
            const r = (this.rgba[o0]! + this.rgba[o1]!) >> 1;
            const g = (this.rgba[o0 + 1]! + this.rgba[o1 + 1]!) >> 1;
            const b = (this.rgba[o0 + 2]! + this.rgba[o1 + 2]!) >> 1;
            this.rgba[o0] = r;
            this.rgba[o0 + 1] = g;
            this.rgba[o0 + 2] = b;
            this.rgba[o1] = r;
            this.rgba[o1 + 1] = g;
            this.rgba[o1 + 2] = b;
          }
        }
      }

      // In Bob deinterlace mode on 448i surfaces, duplicate active field lines cleanly
      if (h >= 400 && this.snesVideoOptions.deinterlace === "bob") {
        const fieldOffset = this.interlacedField === "odd" ? 1 : 0;
        for (let y = fieldOffset; y + 1 < h; y += 2) {
          const srcStart = y * w * 4;
          const dstY = fieldOffset === 0 ? y + 1 : y - 1;
          if (dstY >= 0 && dstY < h) {
            this.rgba.copyWithin(dstY * w * 4, srcStart, srcStart + w * 4);
          }
        }
      }

      // 12-button live status indicators along the bottom band
      const snesButtons = [
        PAD_BIT.UP,
        PAD_BIT.DOWN,
        PAD_BIT.LEFT,
        PAD_BIT.RIGHT,
        PAD_BIT.B,
        PAD_BIT.A,
        PAD_BIT.Y,
        PAD_BIT.X,
        PAD_BIT.L,
        PAD_BIT.R,
        PAD_BIT.SELECT,
        PAD_BIT.START,
      ];
      for (let i = 0; i < snesButtons.length; i++) {
        const pressed = (p1Buttons & snesButtons[i]!) !== 0;
        this.drawSquare(18 + i * 10, h - 12, 6, pressed ? 0x2a : 0x00, pressed ? 0x30 : 0x01);
      }

      // SNES Mouse relative reticle
      if (this.mouseButtons !== 0 || (this.decodedInput.pointerFlags & POINTER_FLAG.RELATIVE) !== 0) {
        const cursorPal = (this.mouseButtons & 1) !== 0 ? 0x28 : (this.mouseButtons & 2) !== 0 ? 0x16 : 0x30;
        this.drawSquare(this.mouseX - 3, this.mouseY - 3, 7, cursorPal, 0x2c);
      }
    }
  }

  private drawSquare(x0: number, y0: number, size: number, fillPal: number, borderPal: number): void {
    for (let dy = 0; dy < size; dy++) {
      for (let dx = 0; dx < size; dx++) {
        const isBorder = dx === 0 || dy === 0 || dx === size - 1 || dy === size - 1;
        this.setPixelPal(x0 + dx, y0 + dy, isBorder ? borderPal : fillPal);
      }
    }
  }
}
