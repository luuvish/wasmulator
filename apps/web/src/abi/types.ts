// SPDX-License-Identifier: MIT
// Mirror of crates/core/api platform contracts for apps/web.

export const enum SystemId {
  Nes = 1,
  Msx = 2,
  Snes = 3,
  Nds = 4,
  Psp = 5,
  Gba = 6,
  Gb = 7,
  Psx = 8,
  Pce = 9,
  Pc88 = 10,
  Md = 11,
  Sms = 12,
  X68k = 13,
  Pc98 = 14,
  N64 = 15,
  Dc = 16,
  Saturn = 17,
  NeoGeo = 18,
  Cps = 19,
  Ws = 20,
  Ngp = 21,
  Vb = 22,
  Dos = 23,
  FmTowns = 24,
  C64 = 25,
  Amiga = 26,
  Coleco = 27,
  Atari = 28,
  Lynx = 29,
  Sega32x = 30,
  Mcd = 31,
}

export type SystemSlug =
  | "nes"
  | "msx"
  | "snes"
  | "nds"
  | "psp"
  | "gba"
  | "gb"
  | "psx"
  | "pce"
  | "pc88"
  | "md"
  | "sms"
  | "x68k"
  | "pc98"
  | "n64"
  | "dc"
  | "saturn"
  | "32x"
  | "neogeo"
  | "cps"
  | "ws"
  | "ngp"
  | "vb"
  | "dos"
  | "fmtowns"
  | "mcd"
  | "c64"
  | "amiga"
  | "coleco"
  | "atari"
  | "lynx";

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

export type SnesRegion = "ntsc" | "pal";

export type SnesDeinterlaceMode = "weave" | "bob";

/** SNES Mouse port routing: `-1` auto/off, `0` Port 1, `1` Port 2. */
export type SnesMousePort = -1 | 0 | 1;

export interface SnesVideoOptions {
  readonly pseudoHiresBlend: boolean;
  readonly deinterlace: SnesDeinterlaceMode;
}

export const DEFAULT_SNES_VIDEO_OPTIONS: SnesVideoOptions = {
  pseudoHiresBlend: true,
  deinterlace: "weave",
};

export interface SnesRuntimeConfig {
  readonly region: SnesRegion;
  readonly videoOptions: SnesVideoOptions;
  readonly mousePort: SnesMousePort;
}

export const DEFAULT_SNES_RUNTIME_CONFIG: SnesRuntimeConfig = {
  region: "ntsc",
  videoOptions: { ...DEFAULT_SNES_VIDEO_OPTIONS },
  mousePort: -1,
};

export const SNES_MEDIA_SLOT = {
  CARTRIDGE: 0,
  SRAM: 1,
} as const;

export const SNES_NTSC_FPS = {
  num: 39375000,
  den: 655171,
} as const;

export const SNES_PAL_FPS = {
  num: 21281370,
  den: 425568,
} as const;

export const SNES_DSP_FIRMWARE_KEYS = [
  "snes-dsp1",
  "snes-dsp1b",
  "snes-dsp2",
  "snes-dsp3",
  "snes-dsp4",
] as const;

export type NdsDualScreenLayout = "stacked" | "side-by-side" | "hybrid";

export type Nds3dScale = 1 | 2 | 3 | 4;

export interface NdsRuntimeConfig {
  readonly internal3dScale: Nds3dScale;
  readonly dualScreenLayout: NdsDualScreenLayout;
  readonly hingeGapPx: number;
  readonly lcdColorCorrection: boolean;
  readonly lidClosed: boolean;
}

export const DEFAULT_NDS_RUNTIME_CONFIG: NdsRuntimeConfig = {
  internal3dScale: 1,
  dualScreenLayout: "stacked",
  hingeGapPx: 0,
  lcdColorCorrection: true,
  lidClosed: false,
};

export const NDS_MEDIA_SLOT = {
  GAME_CARD: 0,
  SAVE_BACKUP: 1,
} as const;

export const NDS_FPS = {
  num: 33513982,
  den: 560190,
} as const;

export const NDS_FIRMWARE_KEYS = [
  "nds-bios7",
  "nds-bios9",
  "nds-firmware",
] as const;

export type Psp3dScale = 1 | 2 | 3 | 4;

export interface PspRuntimeConfig {
  readonly internal3dScale: Psp3dScale;
  readonly lcdColorCorrection: boolean;
  readonly analogDeadzone: number;
  readonly analogCircularityClamp: boolean;
}

export const DEFAULT_PSP_RUNTIME_CONFIG: PspRuntimeConfig = {
  internal3dScale: 1,
  lcdColorCorrection: true,
  analogDeadzone: 0.15,
  analogCircularityClamp: true,
};

export const PSP_MEDIA_SLOT = {
  UMD_DISC: 0,
  MEMORY_STICK: 1,
} as const;

export const PSP_FPS = {
  num: 60000,
  den: 1001,
} as const;

export const PSP_FIRMWARE_KEYS = ["psp-font"] as const;

export interface GbaVideoOptions {
  readonly lcdColorCorrection: boolean;
}

export const DEFAULT_GBA_VIDEO_OPTIONS: GbaVideoOptions = {
  lcdColorCorrection: true,
};

export interface GbaRuntimeConfig {
  readonly videoOptions: GbaVideoOptions;
}

export const DEFAULT_GBA_RUNTIME_CONFIG: GbaRuntimeConfig = {
  videoOptions: { ...DEFAULT_GBA_VIDEO_OPTIONS },
};

export const GBA_MEDIA_SLOT = {
  CARTRIDGE: 0,
  SAVE: 1,
} as const;

export const GBA_FPS = {
  num: 16777216,
  den: 280896,
} as const;

export const GBA_FIRMWARE_KEYS = ["gba-bios"] as const;

export const GB_DISPLAY_WIDTH = 160;
export const GB_DISPLAY_HEIGHT = 144;

export const GB_FPS = {
  num: 4194304,
  den: 70224,
} as const;

export const GB_MEDIA_SLOT = {
  CARTRIDGE: 0,
  SAVE_RAM: 1,
} as const;

export const GB_FIRMWARE_KEYS = ["gb-boot", "gbc-boot"] as const;
export const GB_BOOT_ROM_SIZE_BYTES = 256;
export const GBC_BOOT_ROM_SIZE_BYTES = 2304;

export type GbHardwareProfile = "auto" | "dmg" | "cgb";

export type GbDmgPalettePreset = "classic-olive" | "pocket-gray" | "custom";

/** Single 8-bit RGB color triple `[r, g, b]` in `0..255`. */
export type GbRgbTriple = [number, number, number];

/** Four DMG monochrome shades ordered lightest (`0`) to darkest (`3`). */
export type GbDmgPaletteColors = [GbRgbTriple, GbRgbTriple, GbRgbTriple, GbRgbTriple];

export const GB_DMG_PALETTE_CLASSIC_OLIVE: GbDmgPaletteColors = [
  [0xe0, 0xf8, 0xd0],
  [0x88, 0xc0, 0x70],
  [0x34, 0x68, 0x56],
  [0x08, 0x18, 0x20],
];

export const GB_DMG_PALETTE_POCKET_GRAY: GbDmgPaletteColors = [
  [0xf0, 0xf4, 0xec],
  [0xa8, 0xb0, 0xa4],
  [0x58, 0x60, 0x58],
  [0x14, 0x18, 0x14],
];

export interface GbRuntimeConfig {
  readonly hardwareProfile: GbHardwareProfile;
  readonly dmgPalettePreset: GbDmgPalettePreset;
  readonly customDmgPalette: GbDmgPaletteColors;
  readonly cgbLcdColorCorrection: boolean;
  readonly lcdDotGridShader: boolean;
}

export const DEFAULT_GB_RUNTIME_CONFIG: GbRuntimeConfig = {
  hardwareProfile: "auto",
  dmgPalettePreset: "classic-olive",
  customDmgPalette: [
    [0xe0, 0xf8, 0xd0],
    [0x88, 0xc0, 0x70],
    [0x34, 0x68, 0x56],
    [0x08, 0x18, 0x20],
  ],
  cgbLcdColorCorrection: true,
  lcdDotGridShader: false,
};

export const GB_MBC3_RTC_BYTES = 48;

export interface GbMbc3RtcState {
  readonly seconds: number;
  readonly minutes: number;
  readonly hours: number;
  readonly daysLow: number;
  readonly daysHigh: number;
  readonly latchedSeconds: number;
  readonly latchedMinutes: number;
  readonly latchedHours: number;
  readonly latchedDaysLow: number;
  readonly latchedDaysHigh: number;
  readonly timestampUnixSec: number;
}

export type GbCartridgeMbcKind =
  | "rom-only"
  | "mbc1"
  | "mbc2"
  | "mbc3"
  | "mbc5"
  | "huc1"
  | "mmm01"
  | "unknown";

export interface GbCartridgeHeaderInfo {
  readonly title: string;
  readonly cgbFlag: number;
  readonly cgbSupported: boolean;
  readonly cgbOnly: boolean;
  readonly cartridgeType: number;
  readonly mbcKind: GbCartridgeMbcKind;
  readonly hasBattery: boolean;
  readonly hasRtc: boolean;
  readonly hasRumble: boolean;
  readonly ramSizeBytes: number;
}

export type PsxRegion = "auto" | "ntsc" | "pal";

export type PsxDeinterlaceMode = "weave" | "bob";

export type PsxControllerMode = "digital" | "dualshock";

export type Psx3dScale = 1 | 2 | 3 | 4;

export interface PsxVideoOptions {
  readonly resolutionScale: Psx3dScale;
  readonly pgxpEnabled: boolean;
  readonly dithering: boolean;
  readonly trueColor24: boolean;
  readonly deinterlace: PsxDeinterlaceMode;
}

export const DEFAULT_PSX_VIDEO_OPTIONS: PsxVideoOptions = {
  resolutionScale: 1,
  pgxpEnabled: true,
  dithering: true,
  trueColor24: false,
  deinterlace: "weave",
};

export interface PsxRuntimeConfig {
  readonly region: PsxRegion;
  readonly videoOptions: PsxVideoOptions;
  readonly controllerMode: PsxControllerMode;
}

export const DEFAULT_PSX_RUNTIME_CONFIG: PsxRuntimeConfig = {
  region: "auto",
  videoOptions: { ...DEFAULT_PSX_VIDEO_OPTIONS },
  controllerMode: "dualshock",
};

export const PSX_MEDIA_SLOT = {
  DISC: 0,
  MC0: 1,
  MC1: 2,
} as const;

export const PSX_FIRMWARE_KEYS = ["psx-bios"] as const;
export const PSX_BIOS_SIZE_BYTES = 524288; // 512 KiB
export const PSX_MEMORY_CARD_SIZE_BYTES = 131072; // 128 KiB

export const PSX_NTSC_FPS = {
  num: 60000,
  den: 1001,
} as const;

export const PSX_PAL_FPS = {
  num: 50,
  den: 1,
} as const;

export const PCE_FPS = {
  num: 21477272,
  den: 358770,
} as const;

export const PCE_DISPLAY_MAX_WIDTH = 512;
export const PCE_DISPLAY_MAX_HEIGHT = 242;
export const PCE_HORIZONTAL_MODES = [256, 341, 512] as const;
export type PceHorizontalMode = (typeof PCE_HORIZONTAL_MODES)[number];

export const PCE_BRAM_SIZE_BYTES = 2048;

export const PCE_MEDIA_SLOT = {
  HUCARD: 0,
  CDROM_DISC: 1,
  BRAM: 2,
} as const;

export const PCE_FIRMWARE_KEYS = ["pce-syscard"] as const;
export const PCE_SYSCARD_EXPECTED_SIZE_BYTES = 262144;

export type PceHardwareProfile =
  | "auto"
  | "pce"
  | "supergrafx"
  | "cdrom2"
  | "super-cdrom2"
  | "arcade-card";

export type PceColorSpace = "rgb" | "composite";

export interface PceVideoOptions {
  readonly colorSpace: PceColorSpace;
  readonly spriteLimit: boolean;
}

export const DEFAULT_PCE_VIDEO_OPTIONS: PceVideoOptions = {
  colorSpace: "rgb",
  spriteLimit: true,
};

export type PcePadMode = "2-button" | "6-button";

export interface PcePadConfig {
  readonly mode: PcePadMode;
  readonly turboI: boolean;
  readonly turboII: boolean;
}

export const DEFAULT_PCE_PAD_CONFIG: PcePadConfig = {
  mode: "2-button",
  turboI: false,
  turboII: false,
};

export interface PceRuntimeConfig {
  readonly hardwareProfile: PceHardwareProfile;
  readonly videoOptions: PceVideoOptions;
  readonly padConfig: PcePadConfig;
}

export const DEFAULT_PCE_RUNTIME_CONFIG: PceRuntimeConfig = {
  hardwareProfile: "auto",
  videoOptions: { ...DEFAULT_PCE_VIDEO_OPTIONS },
  padConfig: { ...DEFAULT_PCE_PAD_CONFIG },
};

export const PC88_DISPLAY_WIDTH = 640;
export const PC88_DISPLAY_HEIGHT = 400;

/** Native 24 kHz 400-line mode refresh rate (`55.42 Hz`). */
export const PC88_FPS_24KHZ = {
  num: 5542,
  den: 100,
} as const;

/** Native 15 kHz 200-line mode refresh rate (`60.05 Hz`). */
export const PC88_FPS_15KHZ = {
  num: 6005,
  den: 100,
} as const;

export const PC88_MEDIA_SLOT = {
  DRIVE_1: 0,
  DRIVE_2: 1,
  CASSETTE: 2,
} as const;

export const PC88_FIRMWARE_KEYS = [
  "pc88-n88",
  "pc88-n88-0",
  "pc88-n88-1",
  "pc88-n88-2",
  "pc88-n88-3",
  "pc88-n80",
  "pc88-disk",
  "pc88-kanji",
  "pc88-kanji2",
] as const;

export interface Pc88DiskSlotInfo {
  readonly slotId: number;
  readonly diskCount: number;
  readonly currentDisk: number;
  readonly diskNames: readonly string[];
}

export type Pc88MachineProfile = "mk2sr" | "ma";

export type Pc88BootMode = "v2" | "v1h" | "v1s" | "n";

export interface Pc88RuntimeConfig {
  readonly profile: Pc88MachineProfile;
  readonly mode: Pc88BootMode;
  readonly scanlines200: boolean;
}

export const DEFAULT_PC88_RUNTIME_CONFIG: Pc88RuntimeConfig = {
  profile: "mk2sr",
  mode: "v2",
  scanlines200: false,
};

export const PC98_DISPLAY_WIDTH = 640;
export const PC98_DISPLAY_HEIGHT_24K = 400;
export const PC98_DISPLAY_HEIGHT_31K = 480;
export const PC98_DISPLAY_MAX_WIDTH = 640;
export const PC98_DISPLAY_MAX_HEIGHT = 480;

/** Native 24.8 kHz 640x400 mode refresh rate (`56.42 Hz`). */
export const PC98_FPS_24KHZ = {
  num: 56420,
  den: 1000,
} as const;

/** Native 31.4 kHz PC-9821 640x480 PEGC mode refresh rate (`60.0 Hz`). */
export const PC98_FPS_31KHZ = {
  num: 60000,
  den: 1000,
} as const;

export const PC98_MEDIA_SLOT = {
  FDD0: 0,
  FDD1: 1,
  HDD0: 2,
  CDROM: 3,
} as const;

export const PC98_FIRMWARE_KEYS = [
  "pc98-bios",
  "pc98-font",
  "pc98-sound",
  "pc98-itf",
] as const;

export const PC98_FIRMWARE_SIZES = {
  BIOS: 98304, // 96 KiB
  FONT_256K: 262144, // 256 KiB
  FONT_288K: 294912, // 288 KiB
  SOUND: 16384, // 16 KiB
  ITF: 32768, // 32 KiB
} as const;

export type Pc98MachineProfile = "pc9801vm" | "pc9801vx" | "pc9821";

export type Pc98SoundBoard = "auto" | "26k" | "86" | "86-cs4231";

export interface Pc98RuntimeConfig {
  readonly profile: Pc98MachineProfile;
  readonly soundBoard: Pc98SoundBoard;
  readonly scanlines24k: boolean;
}

export const DEFAULT_PC98_RUNTIME_CONFIG: Pc98RuntimeConfig = {
  profile: "pc9821",
  soundBoard: "auto",
  scanlines24k: false,
};

export interface Pc98DiskSlotInfo {
  readonly slotId: number;
  readonly diskCount: number;
  readonly currentDisk: number;
  readonly diskNames: readonly string[];
}

export interface Pc98CowStats {
  readonly mounted: boolean;
  readonly dirtyBlocks: number;
  readonly totalOverlayBytes: number;
  readonly baseSizeBytes: number;
}

export interface Pc98JitStats {
  readonly enabled: boolean;
  readonly blocksCompiled: number;
  readonly blocksExecuted: number;
  readonly smcInvalidations: number;
  readonly bailouts: number;
}

export type Pc98HostMediaReadFn = (offset: bigint, out: Uint8Array) => number;

export const MD_DISPLAY_WIDTH = 320;
export const MD_DISPLAY_HEIGHT = 224;
export const MD_DISPLAY_MAX_WIDTH = 320;
export const MD_DISPLAY_MAX_HEIGHT = 448;

/** Mega Drive NTSC native frame rate: `53693175 / (3420 * 262) ≈ 59.9227 Hz`. */
export const MD_NTSC_FPS = {
  num: 53693175,
  den: 896040,
} as const;

/** Mega Drive PAL native frame rate: `53203424 / (3420 * 313) ≈ 49.7015 Hz`. */
export const MD_PAL_FPS = {
  num: 53203424,
  den: 1070460,
} as const;

export type MdRegion = "auto" | "ntsc-u" | "ntsc-j" | "pal";

export const MD_REGION_CODE: Record<MdRegion, number> = {
  auto: 0,
  "ntsc-u": 1,
  "ntsc-j": 2,
  pal: 3,
};

export function mdRegionFromCode(code: number): MdRegion {
  switch (code) {
    case 1:
      return "ntsc-u";
    case 2:
      return "ntsc-j";
    case 3:
      return "pal";
    case 0:
    default:
      return "auto";
  }
}

export type MdPadMode = "3button" | "6button";

export type MdDeinterlaceMode = "weave" | "bob";

export interface MdVideoOptions {
  readonly deinterlace: MdDeinterlaceMode;
  readonly compositeBlend: boolean;
  readonly spriteLimit: boolean;
  readonly ym2612Ladder: boolean;
}

export const DEFAULT_MD_VIDEO_OPTIONS: MdVideoOptions = {
  deinterlace: "weave",
  compositeBlend: false,
  spriteLimit: true,
  ym2612Ladder: true,
};

export interface MdRuntimeConfig {
  readonly region: MdRegion;
  readonly padMode: MdPadMode;
  readonly videoOptions: MdVideoOptions;
}

export const DEFAULT_MD_RUNTIME_CONFIG: MdRuntimeConfig = {
  region: "auto",
  padMode: "6button",
  videoOptions: { ...DEFAULT_MD_VIDEO_OPTIONS },
};

export const MD_MEDIA_SLOT = {
  CARTRIDGE: 0,
  SAVE: 1,
} as const;

export const SMS_DISPLAY_WIDTH = 256;
export const SMS_DISPLAY_HEIGHT = 192;
export const SMS_DISPLAY_MAX_WIDTH = 256;
export const SMS_DISPLAY_MAX_HEIGHT = 240;
export const GG_DISPLAY_WIDTH = 160;
export const GG_DISPLAY_HEIGHT = 144;

/** SMS / Game Gear NTSC native frame rate: `53693175 / (3420 * 262) ≈ 59.9227 Hz`. */
export const SMS_NTSC_FPS = {
  num: 53693175,
  den: 896040,
} as const;

/** SMS PAL native frame rate: `53203424 / (3420 * 313) ≈ 49.7015 Hz`. */
export const SMS_PAL_FPS = {
  num: 53203424,
  den: 1070460,
} as const;

export type SmsProfile =
  | "auto"
  | "sms-ntsc"
  | "sms-pal"
  | "sms-japan-fm"
  | "game-gear"
  | "sg1000";

export const SMS_PROFILE_CODE: Record<SmsProfile, number> = {
  auto: 0,
  "sms-ntsc": 1,
  "sms-pal": 2,
  "sms-japan-fm": 3,
  "game-gear": 4,
  sg1000: 5,
};

export function smsProfileFromCode(code: number): SmsProfile {
  switch (code) {
    case 1:
      return "sms-ntsc";
    case 2:
      return "sms-pal";
    case 3:
      return "sms-japan-fm";
    case 4:
      return "game-gear";
    case 5:
      return "sg1000";
    case 0:
    default:
      return "auto";
  }
}

export type SmsFmMode = "auto" | "on" | "off";

export const SMS_FM_MODE_CODE: Record<SmsFmMode, number> = {
  auto: 0,
  on: 1,
  off: 2,
};

export function smsFmModeFromCode(code: number): SmsFmMode {
  switch (code) {
    case 1:
      return "on";
    case 2:
      return "off";
    case 0:
    default:
      return "auto";
  }
}

export interface SmsVideoOptions {
  readonly fmSoundUnit: SmsFmMode;
  readonly spriteLimit: boolean;
  readonly ggLcdColorCorrection: boolean;
}

export const DEFAULT_SMS_VIDEO_OPTIONS: SmsVideoOptions = {
  fmSoundUnit: "auto",
  spriteLimit: true,
  ggLcdColorCorrection: true,
};

export interface SmsRuntimeConfig {
  readonly profile: SmsProfile;
  readonly videoOptions: SmsVideoOptions;
}

export const DEFAULT_SMS_RUNTIME_CONFIG: SmsRuntimeConfig = {
  profile: "auto",
  videoOptions: { ...DEFAULT_SMS_VIDEO_OPTIONS },
};

export const SMS_MEDIA_SLOT = {
  CARTRIDGE: 0,
  SAVE: 1,
} as const;

export const SMS_FIRMWARE_KEYS = ["sms-bios", "gg-bios"] as const;

export const X68K_DISPLAY_MAX_WIDTH = 1024;
export const X68K_DISPLAY_MAX_HEIGHT = 512;

export const X68K_CRTC_RESOLUTIONS = [
  [256, 256],
  [512, 512],
  [768, 512],
  [1024, 512],
] as const;

/** Native 31 kHz 512-line CRTC refresh rate (`55.45 Hz`). */
export const X68K_FPS_31KHZ = {
  num: 5545,
  den: 100,
} as const;

/** Native 15 kHz 256-line CRTC refresh rate (`61.46 Hz`). */
export const X68K_FPS_15KHZ = {
  num: 6146,
  den: 100,
} as const;

/** Custom raster CRTC refresh rate (`59.94 Hz`). */
export const X68K_FPS_CUSTOM = {
  num: 5994,
  den: 100,
} as const;

export const X68K_MEDIA_SLOT = {
  FDD0: 0,
  FDD1: 1,
  HDD0: 2,
} as const;

export const X68K_FIRMWARE_KEYS = [
  "x68k-ipl",
  "x68k-cgrom",
  "x68k-scsi",
] as const;

export const X68K_IPL_ROM_SIZE_BYTES = 131072; // 128 KiB
export const X68K_CGROM_SIZE_BYTES = 786432; // 768 KiB
export const X68K_SCSI_ROM_SIZE_BYTES = 8192; // 8 KiB

export type X68kMachineProfile = "x68000-ace" | "x68000-xvi" | "x68030";

export const X68K_RAM_MIN_MB = 2;
export const X68K_RAM_MAX_MB = 12;
export const X68K_RAM_SIZES_MB = [2, 4, 6, 8, 10, 12] as const;

export type X68kJoypadMode = "atari-2btn" | "6-button" | "cyberstick";

export interface X68kVideoOptions {
  readonly textEnabled: boolean;
  readonly gvramEnabled: boolean;
  readonly spritesEnabled: boolean;
  readonly bgEnabled: boolean;
  readonly extendedSpriteLimit: boolean;
}

export const DEFAULT_X68K_VIDEO_OPTIONS: X68kVideoOptions = {
  textEnabled: true,
  gvramEnabled: true,
  spritesEnabled: true,
  bgEnabled: true,
  extendedSpriteLimit: false,
};

export interface X68kRuntimeConfig {
  readonly profile: X68kMachineProfile;
  readonly ramMb: number;
  readonly scanlines: boolean;
  readonly videoOptions: X68kVideoOptions;
  readonly joypadMode: X68kJoypadMode;
}

export const DEFAULT_X68K_RUNTIME_CONFIG: X68kRuntimeConfig = {
  profile: "x68000-xvi",
  ramMb: 4,
  scanlines: false,
  videoOptions: { ...DEFAULT_X68K_VIDEO_OPTIONS },
  joypadMode: "6-button",
};

export interface X68kCowOverlayStats {
  readonly mounted: boolean;
  readonly hddName: string | null;
  readonly blockSizeBytes: number;
  readonly baseByteLength: number;
  readonly dirtyBlockCount: number;
  readonly overlayBytes: number;
  readonly dirty: boolean;
  readonly readOnlyLockConflict?: boolean;
}

export const N64_DISPLAY_BASE_WIDTH = 320;
export const N64_DISPLAY_BASE_HEIGHT = 240;
export const N64_DISPLAY_MAX_WIDTH = 640;
export const N64_DISPLAY_MAX_HEIGHT = 480;

/** Nintendo 64 NTSC native refresh rate (`59.94 Hz`). */
export const N64_NTSC_FPS = {
  num: 60000,
  den: 1001,
} as const;

/** Nintendo 64 PAL native refresh rate (`50.00 Hz`). */
export const N64_PAL_FPS = {
  num: 50,
  den: 1,
} as const;

export const N64_MEDIA_SLOT = {
  CARTRIDGE: 0,
  SAVE: 1,
  MEMPAK1: 2,
  MEMPAK2: 3,
  MEMPAK3: 4,
  MEMPAK4: 5,
} as const;

export const N64_EEPROM_4K_BYTES = 512;
export const N64_EEPROM_16K_BYTES = 2048;
export const N64_SRAM_SIZE_BYTES = 32768;
export const N64_FLASHRAM_SIZE_BYTES = 131072;
export const N64_MEMPAK_SIZE_BYTES = 32768;

export type N64Region = "auto" | "ntsc" | "pal";
export type N64RspMode = "lle" | "hle";
export type N64RdpMode = "webgpu-lle" | "hle";
export type N643dScale = 1 | 2 | 3 | 4;
export type N64PakKind = "none" | "mempak" | "rumble";
export type N64ControllerPaks = [N64PakKind, N64PakKind, N64PakKind, N64PakKind];

export interface N64VideoOptions {
  readonly internalScale: N643dScale;
  readonly rdpMode: N64RdpMode;
  readonly viAaDivot: boolean;
  readonly viGamma: boolean;
  readonly widescreen16x9: boolean;
}

export const DEFAULT_N64_VIDEO_OPTIONS: N64VideoOptions = {
  internalScale: 1,
  rdpMode: "webgpu-lle",
  viAaDivot: true,
  viGamma: true,
  widescreen16x9: false,
};

export interface N64RuntimeConfig {
  readonly region: N64Region;
  readonly rspMode: N64RspMode;
  readonly expansionPak: boolean;
  readonly controllerPaks: N64ControllerPaks;
  readonly videoOptions: N64VideoOptions;
}

export const DEFAULT_N64_RUNTIME_CONFIG: N64RuntimeConfig = {
  region: "auto",
  rspMode: "lle",
  expansionPak: true,
  controllerPaks: ["mempak", "mempak", "mempak", "mempak"],
  videoOptions: { ...DEFAULT_N64_VIDEO_OPTIONS },
};

export const DC_DISPLAY_WIDTH = 640;
export const DC_DISPLAY_HEIGHT = 480;
export const DC_VMU_LCD_WIDTH = 48;
export const DC_VMU_LCD_HEIGHT = 32;

/** Sega Dreamcast VGA 480p progressive native refresh rate (`60.00 Hz`). */
export const DC_VGA_FPS = {
  num: 60,
  den: 1,
} as const;

/** Sega Dreamcast NTSC RGB/Composite native refresh rate (`59.94 Hz`). */
export const DC_NTSC_FPS = {
  num: 60000,
  den: 1001,
} as const;

/** Sega Dreamcast PAL native refresh rate (`50.00 Hz`). */
export const DC_PAL_FPS = {
  num: 50,
  den: 1,
} as const;

export const DC_MEDIA_SLOT = {
  DISC: 0,
  VMU_A1: 1,
  VMU_B1: 2,
  VMU_C1: 3,
  VMU_D1: 4,
} as const;

export const DC_FIRMWARE_KEYS = ["dc-bios", "dc-flash"] as const;
export const DC_BIOS_SIZE_BYTES = 2 * 1024 * 1024; // 2 MiB
export const DC_FLASH_SIZE_BYTES = 128 * 1024; // 128 KiB
export const DC_VMU_SIZE_BYTES = 128 * 1024; // 128 KiB

export type DcRegion = "auto" | "ntsc-u" | "ntsc-j" | "pal";
export type DcCableKind = "vga" | "rgb" | "composite";
export type Dc3dScale = 1 | 2 | 3 | 4;
export type DcMapleSlotKind = "vmu-rumble" | "vmu-only" | "rumble-only" | "none";
export type DcMaplePorts = [DcMapleSlotKind, DcMapleSlotKind, DcMapleSlotKind, DcMapleSlotKind];

export interface DcVideoOptions {
  readonly internalScale: Dc3dScale;
  readonly oitEnabled: boolean;
  readonly modifierVolumes: boolean;
  readonly widescreen16x9: boolean;
  readonly showVmuLcd: boolean;
}

export const DEFAULT_DC_VIDEO_OPTIONS: DcVideoOptions = {
  internalScale: 1,
  oitEnabled: true,
  modifierVolumes: true,
  widescreen16x9: false,
  showVmuLcd: true,
};

export interface DcRuntimeConfig {
  readonly region: DcRegion;
  readonly cable: DcCableKind;
  readonly maplePorts: DcMaplePorts;
  readonly videoOptions: DcVideoOptions;
}

export const DEFAULT_DC_RUNTIME_CONFIG: DcRuntimeConfig = {
  region: "auto",
  cable: "vga",
  maplePorts: ["vmu-rumble", "vmu-rumble", "vmu-rumble", "vmu-rumble"],
  videoOptions: { ...DEFAULT_DC_VIDEO_OPTIONS },
};

export const SATURN_DISPLAY_WIDTH = 320;
export const SATURN_DISPLAY_HEIGHT = 224;
export const SATURN_DISPLAY_MAX_WIDTH = 704;
export const SATURN_DISPLAY_MAX_HEIGHT = 512;

/** Sega Saturn NTSC native refresh rate (`59.94 Hz`). */
export const SATURN_NTSC_FPS = {
  num: 60000,
  den: 1001,
} as const;

/** Sega Saturn PAL native refresh rate (`50.00 Hz`). */
export const SATURN_PAL_FPS = {
  num: 50,
  den: 1,
} as const;

export const SATURN_MEDIA_SLOT = {
  DISC: 0,
  BUP_INTERNAL: 1,
  BUP_CART: 2,
} as const;

export const SATURN_FIRMWARE_KEYS = ["saturn-bios"] as const;
export const SATURN_BIOS_SIZE_BYTES = 512 * 1024; // 512 KiB
export const SATURN_BUP_INT_SIZE_BYTES = 32 * 1024; // 32 KiB Internal Backup RAM
export const SATURN_BUP_CART_512K_BYTES = 512 * 1024; // 512 KiB Cart Backup RAM
export const SATURN_BUP_CART_4M_BYTES = 4 * 1024 * 1024; // 4 MiB Cart Backup RAM

export type SaturnRegion = "auto" | "ntsc-j" | "ntsc-u" | "pal";
export type SaturnCartSlot =
  | "auto"
  | "none"
  | "ram-1m"
  | "ram-4m"
  | "bup-512k"
  | "bup-4m"
  | "rom";
export type SaturnPadMode = "standard-6btn" | "3d-pad";
export type SaturnDeinterlaceMode = "weave" | "bob";
export type Saturn3dScale = 1 | 2 | 3 | 4;

export interface SaturnVideoOptions {
  readonly internalScale: Saturn3dScale;
  readonly meshSmoothAlpha: boolean;
  readonly deinterlace: SaturnDeinterlaceMode;
}

export const DEFAULT_SATURN_VIDEO_OPTIONS: SaturnVideoOptions = {
  internalScale: 1,
  meshSmoothAlpha: false,
  deinterlace: "weave",
};

export interface SaturnRuntimeConfig {
  readonly region: SaturnRegion;
  readonly cartSlot: SaturnCartSlot;
  readonly padMode: SaturnPadMode;
  readonly useWasmJit: boolean;
  readonly videoOptions: SaturnVideoOptions;
}

export const DEFAULT_SATURN_RUNTIME_CONFIG: SaturnRuntimeConfig = {
  region: "auto",
  cartSlot: "auto",
  padMode: "standard-6btn",
  useWasmJit: false,
  videoOptions: { ...DEFAULT_SATURN_VIDEO_OPTIONS },
};

export const SEGA32X_DISPLAY_WIDTH = 320;
export const SEGA32X_DISPLAY_HEIGHT = 224;

/** Sega 32X NTSC native refresh rate (`53693175 / (3420 * 262) ≈ 59.9227 Hz`). */
export const SEGA32X_NTSC_FPS = MD_NTSC_FPS;

/** Sega 32X PAL native refresh rate (`53203424 / (3420 * 313) ≈ 49.7015 Hz`). */
export const SEGA32X_PAL_FPS = MD_PAL_FPS;

export const SEGA32X_MEDIA_SLOT = {
  CARTRIDGE: 0,
  SAVE: 1,
} as const;

export const SEGA32X_FIRMWARE_KEYS = ["32x-g", "32x-m", "32x-s"] as const;
export const SEGA32X_BOOT_G_SIZE_BYTES = 256; // 256 B 68k Genesis boot ROM
export const SEGA32X_BOOT_M_SIZE_BYTES = 2048; // 2 KiB Master SH-2 boot ROM
export const SEGA32X_BOOT_S_SIZE_BYTES = 1024; // 1 KiB Slave SH-2 boot ROM

export type Sega32xRegion = "auto" | "ntsc-u" | "ntsc-j" | "pal";
export type Sega32xPadMode = "3button" | "6button";

export interface Sega32xVideoOptions {
  readonly compositeBlend: boolean;
}

export const DEFAULT_SEGA32X_VIDEO_OPTIONS: Sega32xVideoOptions = {
  compositeBlend: false,
};

export interface Sega32xRuntimeConfig {
  readonly region: Sega32xRegion;
  readonly padMode: Sega32xPadMode;
  readonly useWasmJit: boolean;
  readonly videoOptions: Sega32xVideoOptions;
}

export const DEFAULT_SEGA32X_RUNTIME_CONFIG: Sega32xRuntimeConfig = {
  region: "auto",
  padMode: "6button",
  useWasmJit: false,
  videoOptions: { ...DEFAULT_SEGA32X_VIDEO_OPTIONS },
};

export const NEOGEO_DISPLAY_WIDTH = 320;
export const NEOGEO_DISPLAY_CROPPED_WIDTH = 304;
export const NEOGEO_DISPLAY_HEIGHT = 224;

/** SNK Neo Geo AES native refresh rate (`59.5995 Hz`). */
export const NEOGEO_AES_FPS = {
  num: 595995,
  den: 10000,
} as const;

/** SNK Neo Geo MVS native refresh rate (`59.1856 Hz`). */
export const NEOGEO_MVS_FPS = {
  num: 591856,
  den: 10000,
} as const;

export const NEOGEO_MEDIA_SLOT = {
  CART: 0,
  MEMCARD: 1,
  NVRAM: 2,
} as const;

export const NEOGEO_FIRMWARE_KEYS = ["neogeo-bios"] as const;
export const NEOGEO_BIOS_SIZE_BYTES = 128 * 1024; // 128 KiB
export const NEOGEO_MEMCARD_SIZE_BYTES = 2 * 1024; // 2 KiB AES Memory Card
export const NEOGEO_MVS_NVRAM_SIZE_BYTES = 64 * 1024; // 64 KiB MVS Backup NVRAM

export type NeoGeoMachineMode = "aes" | "mvs";
export type NeoGeoRegion = "us" | "jp" | "eu";
export type NeoGeoBiosMode = "auto" | "hle" | "bios";

export interface NeoGeoRuntimeConfig {
  readonly machineMode: NeoGeoMachineMode;
  readonly region: NeoGeoRegion;
  readonly cropOverscan: boolean;
  readonly spriteLimit: boolean;
  readonly biosMode: NeoGeoBiosMode;
  readonly dipSwitches: number; // 0..=255
}

export const DEFAULT_NEOGEO_RUNTIME_CONFIG: NeoGeoRuntimeConfig = {
  machineMode: "aes",
  region: "us",
  cropOverscan: false,
  spriteLimit: true,
  biosMode: "auto",
  dipSwitches: 0,
};

export const CPS_DISPLAY_WIDTH = 384;
export const CPS_DISPLAY_HEIGHT = 224;
export const CPS_TATE_DISPLAY_WIDTH = 224;
export const CPS_TATE_DISPLAY_HEIGHT = 384;
export const CPS_DISPLAY_MAX_WIDTH = 384;
export const CPS_DISPLAY_MAX_HEIGHT = 384;

/** Capcom CPS-1 / CPS-2 native arcade raster refresh rate (`59.6374 Hz`). */
export const CPS_FPS = {
  num: 596374,
  den: 10000,
} as const;

export const CPS_MEDIA_SLOT = {
  ROMSET: 0,
  EEPROM: 1,
} as const;

export const CPS_EEPROM_SIZE_BYTES = 128; // 93C46 Serial EEPROM (64 x 16-bit words)

export type CpsBoardProfile = "auto" | "cps1" | "cps1-qsound" | "cps2";
export type CpsRotation = "normal" | "tate-cw" | "tate-ccw";
export type CpsPlayers = 2 | 4;
export type CpsRegion = "us" | "jp" | "eu";

export interface CpsRuntimeConfig {
  readonly board: CpsBoardProfile;
  readonly rotation: CpsRotation;
  readonly tateRotateControls: boolean;
  readonly players: CpsPlayers;
  readonly region: CpsRegion;
  readonly qsoundEcho: boolean;
  readonly dipA: number; // 0..=255
  readonly dipB: number; // 0..=255
  readonly dipC: number; // 0..=255
}

export const DEFAULT_CPS_RUNTIME_CONFIG: CpsRuntimeConfig = {
  board: "auto",
  rotation: "normal",
  tateRotateControls: true,
  players: 2,
  region: "us",
  qsoundEcho: true,
  dipA: 0xff,
  dipB: 0xff,
  dipC: 0xff,
};

export const WS_DISPLAY_WIDTH = 224;
export const WS_DISPLAY_HEIGHT = 144;
export const WS_TATE_DISPLAY_WIDTH = 144;
export const WS_TATE_DISPLAY_HEIGHT = 224;
export const WS_DISPLAY_MAX_WIDTH = 224;
export const WS_DISPLAY_MAX_HEIGHT = 224;

/** Bandai WonderSwan / Color native LCD refresh rate (`3_072_000 / 40_704 ≈ 75.4717 Hz`). */
export const WS_FPS = {
  num: 3072000,
  den: 40704,
} as const;

export const WS_MEDIA_SLOT = {
  CART: 0,
  SRAM: 1,
} as const;

export const WS_FIRMWARE_KEYS = ["ws-boot"] as const;
export const WS_BOOT_MONO_SIZE_BYTES = 4096; // 4 KiB Mono boot ROM
export const WS_BOOT_COLOR_SIZE_BYTES = 8192; // 8 KiB Color / SwanCrystal boot ROM
export const WS_SRAM_DEFAULT_SIZE_BYTES = 32 * 1024; // 32 KiB default battery SRAM

export type WsModel = "auto" | "mono" | "color" | "swancrystal";
export type WsOrientation = "auto" | "horizontal" | "vertical";
export type WsMonoPalette = "classic" | "grayscale" | "amber";

export interface WsRuntimeConfig {
  readonly model: WsModel;
  readonly orientation: WsOrientation;
  readonly autoRotateControls: boolean;
  readonly lcdColorCorrection: boolean;
  readonly lcdPersistence: boolean;
  readonly monoPalette: WsMonoPalette;
}

export const DEFAULT_WS_RUNTIME_CONFIG: WsRuntimeConfig = {
  model: "auto",
  orientation: "auto",
  autoRotateControls: true,
  lcdColorCorrection: true,
  lcdPersistence: false,
  monoPalette: "classic",
};

export const NGP_DISPLAY_WIDTH = 160;
export const NGP_DISPLAY_HEIGHT = 152;

/** SNK Neo Geo Pocket / Color native LCD refresh rate (`6_144_000 / 102_485 ≈ 59.9502 Hz`). */
export const NGP_FPS = {
  num: 6144000,
  den: 102485,
} as const;

export const NGP_MEDIA_SLOT = {
  CART: 0,
  FLASH: 1,
} as const;

export const NGP_FIRMWARE_KEYS = ["ngp-bios"] as const;
export const NGP_BIOS_SIZE_BYTES = 64 * 1024; // 64 KiB System BIOS ROM

export type NgpModel = "auto" | "mono" | "color";
export type NgpLanguage = "en" | "jp";
export type NgpMonoPalette = "grayscale" | "k1ge-green" | "k1ge-amber" | "k1ge-red";
export type NgpBiosMode = "auto" | "hle" | "bios";

export interface NgpRuntimeConfig {
  readonly model: NgpModel;
  readonly language: NgpLanguage;
  readonly lcdColorCorrection: boolean;
  readonly monoPalette: NgpMonoPalette;
  readonly biosMode: NgpBiosMode;
}

export const DEFAULT_NGP_RUNTIME_CONFIG: NgpRuntimeConfig = {
  model: "auto",
  language: "en",
  lcdColorCorrection: true,
  monoPalette: "grayscale",
  biosMode: "auto",
};

export const VB_DISPLAY_WIDTH = 384;
export const VB_DISPLAY_HEIGHT = 224;
export const VB_SBS_DISPLAY_WIDTH = 768;
export const VB_SBS_DISPLAY_HEIGHT = 224;
export const VB_DISPLAY_MAX_WIDTH = 768;
export const VB_DISPLAY_MAX_HEIGHT = 224;

/** Nintendo Virtual Boy oscillating LED mirror native refresh rate (`20_000_000 / 397_840 ≈ 50.2715 Hz`). */
export const VB_FPS = {
  num: 20000000,
  den: 397840,
} as const;

export const VB_MEDIA_SLOT = {
  CART: 0,
  SRAM: 1,
} as const;

export const VB_SRAM_DEFAULT_SIZE_BYTES = 8 * 1024; // 8 KiB default battery SRAM

export type VbStereoMode =
  | "anaglyph-red-cyan"
  | "2d-red"
  | "2d-grayscale"
  | "sbs-3d"
  | "anaglyph-red-blue";
export type VbEyeSelect = "left" | "right";

export interface VbRuntimeConfig {
  readonly stereoMode: VbStereoMode;
  readonly eyeSelect: VbEyeSelect;
  readonly anaglyphGhosting: number; // 0..=100
  readonly parallaxScale: number; // 0..=200
}

export const DEFAULT_VB_RUNTIME_CONFIG: VbRuntimeConfig = {
  stereoMode: "anaglyph-red-cyan",
  eyeSelect: "left",
  anaglyphGhosting: 0,
  parallaxScale: 100,
};

// ---------------------------------------------------------------------------
// Phase 19: IBM PC / MS-DOS (SystemId = 23, slug "dos")
// ---------------------------------------------------------------------------

export const DOS_DISPLAY_WIDTH = 640;
export const DOS_DISPLAY_HEIGHT = 400;
export const DOS_DISPLAY_MAX_WIDTH = 800;
export const DOS_DISPLAY_MAX_HEIGHT = 600;

/** Native VGA 400-line text & Mode 13h refresh rate (`70.086 Hz`). */
export const DOS_FPS_VGA_70 = {
  num: 70086,
  den: 1000,
} as const;

/** Native CGA / EGA / VGA 480-line refresh rate (`59.94 Hz`). */
export const DOS_FPS_60 = {
  num: 60000,
  den: 1001,
} as const;

export const DOS_MEDIA_SLOT = {
  FDD_A: 0,
  FDD_B: 1,
  HDD_C: 2,
  CDROM: 3,
  EXEC: 4,
} as const;

export const DOS_FIRMWARE_KEYS = ["dos-bios", "dos-vgabios"] as const;
export const DOS_FIRMWARE_SIZES = {
  BIOS_64K: 65536, // 64 KiB
  BIOS_128K: 131072, // 128 KiB
  VGABIOS_32K: 32768, // 32 KiB
  VGABIOS_64K: 65536, // 64 KiB
} as const;

export const DOS_RAM_MIN_MB = 1;
export const DOS_RAM_MAX_MB = 64;
export const DOS_RAM_SIZES_MB = [1, 2, 4, 8, 16, 32, 64] as const;

/** Max standard DOS floppy image size (2.88 MiB); larger `.img` images route to IDE HDD C:. */
export const DOS_FLOPPY_MAX_BYTES = 4 * 1024 * 1024;

export type DosMachineProfile = "pcxt8086" | "pcat286" | "pc386dx";

export interface DosRuntimeConfig {
  readonly profile: DosMachineProfile;
  readonly ramMb: number;
  readonly cgaComposite: boolean;
  readonly useWasmJit: boolean;
}

export const DEFAULT_DOS_RUNTIME_CONFIG: DosRuntimeConfig = {
  profile: "pc386dx",
  ramMb: 16,
  cgaComposite: false,
  useWasmJit: false,
};

export interface DosCowStats {
  readonly mounted: boolean;
  readonly dirtyBlocks: number;
  readonly totalOverlayBytes: number;
  readonly baseSizeBytes: number;
}

export interface DosJitStats {
  readonly enabled: boolean;
  readonly blocksCompiled: number;
  readonly blocksExecuted: number;
  readonly smcInvalidations: number;
  readonly bailouts: number;
}

// ---------------------------------------------------------------------------
// Phase 19: Fujitsu FM Towns (SystemId = 24, slug "fmtowns")
// ---------------------------------------------------------------------------

export const FMTOWNS_DISPLAY_WIDTH = 640;
export const FMTOWNS_DISPLAY_HEIGHT = 480;
export const FMTOWNS_DISPLAY_MAX_WIDTH = 640;
export const FMTOWNS_DISPLAY_MAX_HEIGHT = 480;

/** Standard Fujitsu FM Towns CRTC refresh rate (`59.94 Hz` / `60.0 Hz`). */
export const FMTOWNS_FPS_NTSC = {
  num: 60000,
  den: 1001,
} as const;

export const FMTOWNS_FPS_60 = {
  num: 60,
  den: 1,
} as const;

export const FMTOWNS_MEDIA_SLOT = {
  CDROM: 0,
  FDD0: 1,
  FDD1: 2,
  HDD0: 3,
  CMOS: 4,
} as const;

export const FMTOWNS_FIRMWARE_KEYS = [
  "fmtowns-sys",
  "fmtowns-dos",
  "fmtowns-f20",
  "fmtowns-fnt",
] as const;

export const FMTOWNS_FIRMWARE_SIZES = {
  SYS: 262144, // 256 KiB (FMT_SYS.ROM)
  DOS: 524288, // 512 KiB (FMT_DOS.ROM)
  F20: 524288, // 512 KiB (FMT_F20.ROM 20-dot Kanji)
  FNT: 262144, // 256 KiB (FMT_FNT.ROM 16-dot Kanji)
} as const;

export const FMTOWNS_CMOS_SIZE_BYTES = 8 * 1024; // 8 KiB battery-backed CMOS RAM
export const FMTOWNS_RAM_MIN_MB = 2;
export const FMTOWNS_RAM_MAX_MB = 32;
export const FMTOWNS_RAM_SIZES_MB = [2, 4, 6, 8, 10, 16, 32] as const;

/** Max standard FM Towns floppy `.bin` size (2 MiB); larger `.bin` files are CD-ROM tracks. */
export const FMTOWNS_FLOPPY_BIN_MAX_BYTES = 2 * 1024 * 1024;

export type FmTownsMachineProfile = "fmtowns16" | "fmtowns20" | "fmtowns33";
export type FmTownsScanlineMode = "off" | "15khz" | "31khz";

export interface FmTownsRuntimeConfig {
  readonly profile: FmTownsMachineProfile;
  readonly ramMb: number;
  readonly scanlineMode: FmTownsScanlineMode;
  readonly useWasmJit: boolean;
}

export const DEFAULT_FMTOWNS_RUNTIME_CONFIG: FmTownsRuntimeConfig = {
  profile: "fmtowns33",
  ramMb: 16,
  scanlineMode: "off",
  useWasmJit: false,
};

export interface FmTownsCowStats {
  readonly mounted: boolean;
  readonly dirtyBlocks: number;
  readonly totalOverlayBytes: number;
  readonly baseSizeBytes: number;
}

export interface FmTownsJitStats {
  readonly enabled: boolean;
  readonly blocksCompiled: number;
  readonly blocksExecuted: number;
  readonly smcInvalidations: number;
  readonly bailouts: number;
}

// ---------------------------------------------------------------------------
// Phase 19: Sega Mega-CD / Sega CD (SystemId = 31, slug "mcd")
// ---------------------------------------------------------------------------

export const MCD_DISPLAY_WIDTH = 320;
export const MCD_DISPLAY_HEIGHT = 224;
export const MCD_DISPLAY_MAX_WIDTH = 320;
export const MCD_DISPLAY_MAX_HEIGHT = 480;

/** Mega-CD NTSC native frame rate: `53693175 / (3420 * 262) ≈ 59.9227 Hz`. */
export const MCD_NTSC_FPS = MD_NTSC_FPS;

/** Mega-CD PAL native frame rate: `53203424 / (3420 * 313) ≈ 49.7015 Hz`. */
export const MCD_PAL_FPS = MD_PAL_FPS;

export const MCD_MEDIA_SLOT = {
  DISC: 0,
  BRAM_INTERNAL: 1,
  BRAM_CART: 2,
} as const;

export const MCD_FIRMWARE_KEYS = [
  "mcd-bios-jp",
  "mcd-bios-us",
  "mcd-bios-eu",
] as const;

export const MCD_BIOS_SIZE_BYTES = 128 * 1024; // 128 KiB per region
export const MCD_BRAM_INT_SIZE_BYTES = 8 * 1024; // 8 KiB Internal Backup RAM
export const MCD_BRAM_CART_SIZE_BYTES = 128 * 1024; // 128 KiB Backup RAM Cartridge

export type McdRegion = "auto" | "jp" | "us" | "eu";
export type McdPadMode = "3button" | "6button";
export type McdDeinterlaceMode = "weave" | "bob";

export interface McdVideoOptions {
  readonly deinterlace: McdDeinterlaceMode;
  readonly compositeBlend: boolean;
}

export const DEFAULT_MCD_VIDEO_OPTIONS: McdVideoOptions = {
  deinterlace: "weave",
  compositeBlend: false,
};

export interface McdRuntimeConfig {
  readonly region: McdRegion;
  readonly padMode: McdPadMode;
  readonly bramCartEnabled: boolean;
  readonly videoOptions: McdVideoOptions;
}

export const DEFAULT_MCD_RUNTIME_CONFIG: McdRuntimeConfig = {
  region: "auto",
  padMode: "6button",
  bramCartEnabled: true,
  videoOptions: { ...DEFAULT_MCD_VIDEO_OPTIONS },
};

// ---------------------------------------------------------------------------
// Phase 20: Commodore 64 (SystemId = 25, slug "c64")
// ---------------------------------------------------------------------------

export const C64_DISPLAY_ACTIVE_WIDTH = 320;
export const C64_DISPLAY_ACTIVE_HEIGHT = 200;
export const C64_DISPLAY_PAL_BORDERS_WIDTH = 384;
export const C64_DISPLAY_PAL_BORDERS_HEIGHT = 272;
export const C64_DISPLAY_NTSC_BORDERS_WIDTH = 384;
export const C64_DISPLAY_NTSC_BORDERS_HEIGHT = 242;
export const C64_DISPLAY_WIDTH = C64_DISPLAY_PAL_BORDERS_WIDTH;
export const C64_DISPLAY_HEIGHT = C64_DISPLAY_PAL_BORDERS_HEIGHT;
export const C64_DISPLAY_MAX_WIDTH = 384;
export const C64_DISPLAY_MAX_HEIGHT = 272;

/** Commodore 64 PAL (6569 VIC-II): `985248 / (63 * 312) ≈ 50.1245 Hz`. */
export const C64_PAL_FPS = {
  num: 985248,
  den: 19656,
} as const;

/** Commodore 64 NTSC (6567R8 VIC-II): `1022727 / (65 * 263) ≈ 59.8261 Hz`. */
export const C64_NTSC_FPS = {
  num: 1022727,
  den: 17095,
} as const;

export const C64_MEDIA_SLOT = {
  CARTRIDGE: 0,
  DISK8: 1,
  TAPE: 2,
  PRG: 3,
  EASYFLASH: 4,
} as const;

export const C64_FIRMWARE_KEYS = [
  "c64-kernal",
  "c64-basic",
  "c64-chargen",
  "c64-1541",
] as const;

export const C64_FIRMWARE_SIZES = {
  KERNAL: 8192, // 8 KiB
  BASIC: 8192, // 8 KiB
  CHARGEN: 4096, // 4 KiB
  DRIVE_1541: 16384, // 16 KiB
} as const;

export type C64Region = "pal" | "ntsc";
export type C64SidModel = "6581" | "8580";

export interface C64RuntimeConfig {
  readonly region: C64Region;
  readonly sidModel: C64SidModel;
  readonly digiBoost: boolean;
  readonly showBorders: boolean;
  readonly joySwap: boolean;
  readonly mouse1351: boolean;
  readonly trueDrive1541: boolean;
}

export const DEFAULT_C64_RUNTIME_CONFIG: C64RuntimeConfig = {
  region: "pal",
  sidModel: "6581",
  digiBoost: false,
  showBorders: true,
  joySwap: false,
  mouse1351: false,
  trueDrive1541: false,
};

// ---------------------------------------------------------------------------
// Phase 20: Commodore Amiga 500 / 1200 (SystemId = 26, slug "amiga")
// ---------------------------------------------------------------------------

export const AMIGA_DISPLAY_WIDTH = 320;
export const AMIGA_DISPLAY_HEIGHT = 256;
export const AMIGA_DISPLAY_NTSC_HEIGHT = 200;
export const AMIGA_DISPLAY_MAX_WIDTH = 640;
export const AMIGA_DISPLAY_MAX_HEIGHT = 512;

/** Commodore Amiga PAL refresh rate: `50.00 Hz` (`312`/`313` lines). */
export const AMIGA_PAL_FPS = {
  num: 50,
  den: 1,
} as const;

/** Commodore Amiga NTSC refresh rate: `59.94 Hz` (`60000 / 1001`). */
export const AMIGA_NTSC_FPS = {
  num: 60000,
  den: 1001,
} as const;

export const AMIGA_MEDIA_SLOT = {
  DF0: 0,
  DF1: 1,
  DF2: 2,
  DF3: 3,
  HDF0: 4,
} as const;

export const AMIGA_FIRMWARE_KEYS = ["amiga-kickstart"] as const;

export const AMIGA_FIRMWARE_SIZES = {
  KICKSTART_256K: 262144, // 256 KiB (Kickstart 1.x)
  KICKSTART_512K: 524288, // 512 KiB (Kickstart 2.x / 3.x)
} as const;

export const AMIGA_ADF_DD_SIZE_BYTES = 901120; // 880 KiB (80 tracks * 2 heads * 11 sectors * 512 B)
export const AMIGA_ADF_HD_SIZE_BYTES = 1802240; // 1.76 MiB (80 tracks * 2 heads * 22 sectors * 512 B)

export type AmigaModel = "a500" | "a1200";
export type AmigaRegion = "pal" | "ntsc";
export type AmigaChipRamKb = 512 | 1024 | 2048;
export type AmigaSlowRamKb = 0 | 512;
export type AmigaFastRamMb = 0 | 2 | 4 | 8;
export type AmigaDeinterlaceMode = "weave" | "bob";
export type AmigaAudioFilterMode = "auto" | "on" | "off";

export const AMIGA_CHIP_RAM_OPTIONS_KB = [512, 1024, 2048] as const;
export const AMIGA_SLOW_RAM_OPTIONS_KB = [0, 512] as const;
export const AMIGA_FAST_RAM_OPTIONS_MB = [0, 2, 4, 8] as const;

export interface AmigaRuntimeConfig {
  readonly model: AmigaModel;
  readonly region: AmigaRegion;
  readonly chipRamKb: AmigaChipRamKb;
  readonly slowRamKb: AmigaSlowRamKb;
  readonly fastRamMb: AmigaFastRamMb;
  readonly deinterlace: AmigaDeinterlaceMode;
  readonly audioFilter: AmigaAudioFilterMode;
  readonly stereoSeparation: number;
  readonly floppyTurbo: boolean;
  readonly cd32Pad: boolean;
}

export const DEFAULT_AMIGA_A500_CONFIG: AmigaRuntimeConfig = {
  model: "a500",
  region: "pal",
  chipRamKb: 512,
  slowRamKb: 512,
  fastRamMb: 0,
  deinterlace: "weave",
  audioFilter: "auto",
  stereoSeparation: 70,
  floppyTurbo: false,
  cd32Pad: false,
};

export const DEFAULT_AMIGA_A1200_CONFIG: AmigaRuntimeConfig = {
  model: "a1200",
  region: "pal",
  chipRamKb: 2048,
  slowRamKb: 0,
  fastRamMb: 4,
  deinterlace: "weave",
  audioFilter: "auto",
  stereoSeparation: 70,
  floppyTurbo: false,
  cd32Pad: false,
};

export const DEFAULT_AMIGA_RUNTIME_CONFIG: AmigaRuntimeConfig = {
  ...DEFAULT_AMIGA_A500_CONFIG,
};

export interface AmigaCowStats {
  readonly mounted: boolean;
  readonly dirtyBlocks: number;
  readonly totalOverlayBytes: number;
  readonly baseSizeBytes: number;
}

// ---------------------------------------------------------------------------
// Phase 21: ColecoVision (`coleco`, SystemId = 27),
// Atari 2600/7800 (`atari`, SystemId = 28), and Atari Lynx (`lynx`, SystemId = 29)
// ---------------------------------------------------------------------------

export const COLECO_DISPLAY_WIDTH = 256;
export const COLECO_DISPLAY_HEIGHT = 192;
export const COLECO_DISPLAY_OVERSCAN_WIDTH = 288;
export const COLECO_DISPLAY_OVERSCAN_HEIGHT = 216;
export const COLECO_DISPLAY_MAX_WIDTH = 288;
export const COLECO_DISPLAY_MAX_HEIGHT = 216;

/** ColecoVision NTSC native frame rate: `53693175 / 896040 ≈ 59.9227 Hz`. */
export const COLECO_NTSC_FPS = {
  num: 53693175,
  den: 896040,
} as const;

/** ColecoVision PAL native frame rate: `53203424 / 1070460 ≈ 49.7015 Hz`. */
export const COLECO_PAL_FPS = {
  num: 53203424,
  den: 1070460,
} as const;

export const COLECO_MEDIA_SLOT = {
  CARTRIDGE: 0,
  SAVE: 1,
} as const;

export const COLECO_EEPROM_DEFAULT_SIZE_BYTES = 1024; // 24C08
export const COLECO_EEPROM_24C256_SIZE_BYTES = 32768; // 24C256

export const COLECO_FIRMWARE_KEYS = ["coleco-bios"] as const;
export const COLECO_BIOS_SIZE_BYTES = 8192; // 8 KiB OS7 BIOS

export type ColecoRegion = "ntsc" | "pal";
export type ColecoBiosMode = "auto" | "hle" | "bios";
export type ColecoControllerMode = "standard" | "super-action" | "roller";

export interface ColecoRuntimeConfig {
  readonly region: ColecoRegion;
  readonly sgm: boolean;
  readonly spriteLimit: boolean;
  readonly overscanBorder: boolean;
  readonly biosMode: ColecoBiosMode;
  readonly controller: ColecoControllerMode;
}

export const DEFAULT_COLECO_RUNTIME_CONFIG: ColecoRuntimeConfig = {
  region: "ntsc",
  sgm: false,
  spriteLimit: true,
  overscanBorder: false,
  biosMode: "auto",
  controller: "standard",
};

export const ATARI_2600_DISPLAY_WIDTH = 160;
export const ATARI_2600_ACTIVE_HEIGHT = 192;
export const ATARI_2600_NTSC_HEIGHT = 228;
export const ATARI_2600_PAL_HEIGHT = 256;
export const ATARI_7800_LOW_WIDTH = 160;
export const ATARI_7800_HIGH_WIDTH = 320;
export const ATARI_7800_DISPLAY_HEIGHT = 240;
export const ATARI_DISPLAY_MAX_WIDTH = 320;
export const ATARI_DISPLAY_MAX_HEIGHT = 256;

/** Atari 2600/7800 NTSC native frame rate: `60000 / 1001 ≈ 59.94 Hz`. */
export const ATARI_NTSC_FPS = {
  num: 60000,
  den: 1001,
} as const;

/** Atari 2600/7800 PAL native frame rate: `50 / 1 = 50.00 Hz`. */
export const ATARI_PAL_FPS = {
  num: 50,
  den: 1,
} as const;

export const ATARI_MEDIA_SLOT = {
  CARTRIDGE: 0,
  HSC_NVRAM: 1,
  SAVEKEY_EEPROM: 2,
} as const;

export const ATARI_HSC_NVRAM_SIZE_BYTES = 4096; // 4 KiB High Score Cart NVRAM
export const ATARI_SAVEKEY_EEPROM_SIZE_BYTES = 32768; // 32 KiB 24LC256 SaveKey/AtariVox EEPROM

export const ATARI_FIRMWARE_KEYS = ["a7800-bios"] as const;
export const ATARI_7800_BIOS_NTSC_SIZE_BYTES = 4096; // 4 KiB NTSC 7800 BIOS
export const ATARI_7800_BIOS_PAL_SIZE_BYTES = 16384; // 16 KiB PAL 7800 BIOS

export type AtariModel = "auto" | "atari2600" | "atari7800";
export type AtariActiveModel = "atari2600" | "atari7800";
export type AtariRegion = "ntsc" | "pal";
export type AtariControllerMode = "joystick" | "paddle" | "proline";
export type AtariPokeyMode = "auto" | "off" | "4000" | "0450";

export interface AtariConsoleSwitches {
  readonly bwMode: boolean;
  readonly leftDifficultyA: boolean;
  readonly rightDifficultyA: boolean;
}

export const DEFAULT_ATARI_CONSOLE_SWITCHES: AtariConsoleSwitches = {
  bwMode: false,
  leftDifficultyA: false,
  rightDifficultyA: false,
};

export interface AtariRuntimeConfig {
  readonly model: AtariModel;
  readonly region: AtariRegion;
  readonly phosphorBlend: boolean;
  readonly artifactColors: boolean;
  readonly controller: AtariControllerMode;
  readonly pokey: AtariPokeyMode;
  readonly hscEnabled: boolean;
}

export const DEFAULT_ATARI_RUNTIME_CONFIG: AtariRuntimeConfig = {
  model: "auto",
  region: "ntsc",
  phosphorBlend: false,
  artifactColors: false,
  controller: "joystick",
  pokey: "auto",
  hscEnabled: true,
};

export const LYNX_DISPLAY_WIDTH = 160;
export const LYNX_DISPLAY_HEIGHT = 102;
export const LYNX_TATE_DISPLAY_WIDTH = 102;
export const LYNX_TATE_DISPLAY_HEIGHT = 160;
export const LYNX_DISPLAY_MAX_WIDTH = 160;
export const LYNX_DISPLAY_MAX_HEIGHT = 160;

/** Atari Lynx nominal LCD refresh rate (`60 / 1 Hz`; programmable Mikey Timer 2). */
export const LYNX_FPS = {
  num: 60,
  den: 1,
} as const;

export const LYNX_MEDIA_SLOT = {
  CART: 0,
  EEPROM: 1,
} as const;

export const LYNX_EEPROM_DEFAULT_SIZE_BYTES = 128; // 93C46 (128B .. 93C86 2048B)

export const LYNX_FIRMWARE_KEYS = ["lynx-boot"] as const;
export const LYNX_BOOT_ROM_SIZE_BYTES = 512; // 512 B optional BYO Boot ROM

export type LynxModel = "lynx1" | "lynx2";
export type LynxOrientation = "auto" | "normal" | "left-90" | "right-90";
export type LynxEffectiveOrientation = "normal" | "left-90" | "right-90";
export type LynxBiosMode = "auto" | "hle" | "bios";

export interface LynxRuntimeConfig {
  readonly model: LynxModel;
  readonly orientation: LynxOrientation;
  readonly autoRotateControls: boolean;
  readonly lcdColorCorrection: boolean;
  readonly lcdGrid: boolean;
  readonly biosMode: LynxBiosMode;
}

export const DEFAULT_LYNX_RUNTIME_CONFIG: LynxRuntimeConfig = {
  model: "lynx2",
  orientation: "auto",
  autoRotateControls: true,
  lcdColorCorrection: true,
  lcdGrid: false,
  biosMode: "auto",
};
export type PspUtilityDialogKind = "savedata" | "msgdialog" | "osk";

export type PspUtilitySaveDataMode =
  | "load"
  | "save"
  | "list-load"
  | "list-save"
  | "delete";

export type PspUtilityDialogRequest =
  | {
      readonly kind: "savedata";
      readonly requestId: number;
      readonly mode: PspUtilitySaveDataMode;
      readonly title: string;
      readonly gameTitle: string;
      readonly saveName: string;
      readonly detail: string;
      readonly dataSizeBytes?: number;
      readonly existingSlots?: readonly string[];
    }
  | {
      readonly kind: "msgdialog";
      readonly requestId: number;
      readonly title: string;
      readonly message: string;
      readonly options: "ok" | "yes-no";
      readonly defaultButton?: "ok" | "yes" | "no";
    }
  | {
      readonly kind: "osk";
      readonly requestId: number;
      readonly title: string;
      readonly prompt: string;
      readonly initialText: string;
      readonly maxLength: number;
    };

export interface PspUtilityDialogResponse {
  readonly requestId: number;
  readonly kind: PspUtilityDialogKind;
  readonly status: "confirmed" | "yes" | "no" | "cancelled";
  readonly selectedSlot?: string;
  readonly text?: string;
}

export interface PspMpegPrefetchStats {
  readonly mode: "webcodecs" | "fallback-silent";
  readonly supported: boolean;
  readonly configured: boolean;
  readonly queuedFrames: number;
  readonly submittedUnits: number;
  readonly decodedFrames: number;
  readonly heldFrames: number;
  readonly droppedFrames: number;
  readonly targetLeadFrames: number;
}

export interface DisplayDescriptor {
  readonly id: number;
  readonly label?: string;
  readonly maxWidth: number;
  readonly maxHeight: number;
  readonly parNum: number;
  readonly parDen: number;
  readonly aspectNum: number;
  readonly aspectDen: number;
  readonly touchCapable: boolean;
}

export type SecondaryDisplayRole = "touch-screen" | "auxiliary-lcd";

export interface SecondaryDisplayMeta {
  readonly displayId: number;
  readonly label: string;
  readonly width: number;
  readonly height: number;
  readonly touchCapable: boolean;
  readonly role: SecondaryDisplayRole;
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

/** Per-port `[lowMotor, highMotor]` haptic intensity pair in `0..255`. */
export type RumblePair = [number, number];

/** 4-player rumble intensities (`port 0..3` × `[lowMotor, highMotor]` in `0..255`). */
export type RumbleState = [RumblePair, RumblePair, RumblePair, RumblePair];

export function createZeroRumbleState(): RumbleState {
  return [
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0],
  ];
}

export function normalizeRumbleState(raw: unknown): RumbleState {
  const out = createZeroRumbleState();
  if (!Array.isArray(raw)) return out;
  for (let p = 0; p < 4; p++) {
    const entry = raw[p];
    if (Array.isArray(entry) && entry.length >= 2) {
      const lo = Number(entry[0]);
      const hi = Number(entry[1]);
      out[p] = [
        Number.isFinite(lo) ? Math.max(0, Math.min(255, Math.round(lo))) : 0,
        Number.isFinite(hi) ? Math.max(0, Math.min(255, Math.round(hi))) : 0,
      ];
    }
  }
  return out;
}

export interface FrameStats {
  readonly frameIndex: number;
  readonly cyclesExecuted: number;
  readonly audioFramesProduced: number;
  readonly workerMs: number;
  readonly dirtyPagesCount: number;
  readonly rumble: RumbleState;
}

/** Alias mirroring per-frame runtime summary output across worker/client boundaries. */
export type FrameSummary = FrameStats;

/**
 * Mirror of `wasmulator_wasm_bridge::FrameRunSummary` JSON/scalar shape.
 */
export interface FrameRunSummary {
  readonly frame_number: number;
  readonly cycles_executed: number;
  readonly instructions_executed: number;
  readonly audio_frames_produced: number;
  readonly audio_samples_written: number;
  readonly gpu_command_bytes: number;
  readonly video0_width: number;
  readonly video0_height: number;
  readonly video0_format: number;
  readonly video0_field: number;
  readonly video0_updated: boolean;
  readonly video1_width: number;
  readonly video1_height: number;
  readonly video1_format: number;
  readonly video1_field: number;
  readonly video1_updated: boolean;
  readonly persistent_dirty: boolean;
  readonly memory_epoch: number;
  readonly rumble: RumbleState;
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
  readonly bank?: number;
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
  setSnesRegion?(region: SnesRegion): void;
  getSnesRegion?(): SnesRegion;
  setSnesVideoOptions?(options: SnesVideoOptions): void;
  getSnesVideoOptions?(): SnesVideoOptions;
  setSnesMousePort?(port: SnesMousePort): void;
  getSnesMousePort?(): SnesMousePort;
  setNds3dScale?(scale: Nds3dScale): void;
  getNds3dScale?(): Nds3dScale;
  setPsp3dScale?(scale: Psp3dScale): void;
  getPsp3dScale?(): Psp3dScale;
  setGbaVideoOptions?(options: GbaVideoOptions): void;
  getGbaVideoOptions?(): GbaVideoOptions;
  pollPspUtilityDialog?(): PspUtilityDialogRequest | null;
  respondPspUtilityDialog?(response: PspUtilityDialogResponse): void;
  setGbProfile?(profile: GbHardwareProfile): void;
  getGbProfile?(): GbHardwareProfile;
  setGbDmgPalette?(preset: GbDmgPalettePreset, customColors?: GbDmgPaletteColors): void;
  getGbDmgPalette?(): { readonly preset: GbDmgPalettePreset; readonly colors: GbDmgPaletteColors };
  setGbColorCorrection?(enabled: boolean): void;
  getGbColorCorrection?(): boolean;
  readonly handlesNativeGbColorCorrection?: boolean;
  getGbRtcState?(): GbMbc3RtcState | null;
  setGbRtcState?(rtc: GbMbc3RtcState | null): void;
  setPsxRegion?(region: PsxRegion): void;
  getPsxRegion?(): PsxRegion;
  setPsxVideoOptions?(options: PsxVideoOptions): void;
  getPsxVideoOptions?(): PsxVideoOptions;
  setPsxControllerMode?(mode: PsxControllerMode): void;
  getPsxControllerMode?(): PsxControllerMode;
  setPc88Profile?(profile: Pc88MachineProfile, mode: Pc88BootMode, scanlines200: boolean): void;
  getPc88Config?(): Pc88RuntimeConfig;
  getPc88DiskInfo?(slotId: number): Pc88DiskSlotInfo | null;
  selectPc88Disk?(slotId: number, diskIndex: number): Pc88DiskSlotInfo | null;
  setPc98Profile?(
    profile: Pc98MachineProfile,
    soundBoard: Pc98SoundBoard,
    scanlines24k: boolean,
  ): void;
  getPc98Config?(): Pc98RuntimeConfig;
  getPc98DiskInfo?(slotId: number): Pc98DiskSlotInfo | null;
  selectPc98Disk?(slotId: number, diskIndex: number): Pc98DiskSlotInfo | null;
  importCowOverlay?(slotId: number, overlayBytes: Uint8Array): void;
  exportCowOverlay?(slotId: number): Uint8Array | null;
  getPc98CowStats?(): Pc98CowStats | null;
  getPc98JitStats?(): Pc98JitStats | null;
  mountPc98HostMedia?(
    slotId: number,
    name: string,
    sizeBytes: number,
    readFn: Pc98HostMediaReadFn,
  ): boolean;
  setMdRegion?(region: MdRegion): void;
  getMdRegion?(): MdRegion;
  setMdPadMode?(mode: MdPadMode): void;
  getMdPadMode?(): MdPadMode;
  setMdVideoOptions?(options: MdVideoOptions): void;
  getMdVideoOptions?(): MdVideoOptions;
  setSmsProfile?(profile: SmsProfile): void;
  getSmsProfile?(): SmsProfile;
  setSmsVideoOptions?(options: SmsVideoOptions): void;
  getSmsVideoOptions?(): SmsVideoOptions;
  readonly handlesNativeSmsColorCorrection?: boolean;
  setX68kProfile?(profile: X68kMachineProfile, ramMb?: number): void;
  getX68kProfile?(): X68kMachineProfile;
  setX68kRamMb?(ramMb: number): void;
  getX68kRamMb?(): number;
  setX68kVideoOptions?(options: X68kVideoOptions): void;
  getX68kVideoOptions?(): X68kVideoOptions;
  getX68kConfig?(): X68kRuntimeConfig;
  getX68kCowStats?(): X68kCowOverlayStats;
  exportX68kCowOverlay?(): Uint8Array | null;
  importX68kCowOverlay?(bytes: Uint8Array): void;
  resetX68kCowOverlay?(): void;
  swapPsxDisc?(name: string, bytes: Uint8Array, totalSize?: number): void;
  swapPsxHostDisc?(name: string, handle: number, totalSize: number): boolean;
  setPceProfile?(profile: PceHardwareProfile): void;
  getPceProfile?(): PceHardwareProfile;
  setPceVideoOptions?(options: PceVideoOptions): void;
  getPceVideoOptions?(): PceVideoOptions;
  setPcePadConfig?(config: PcePadConfig): void;
  getPcePadConfig?(): PcePadConfig;
  setN64Region?(region: N64Region): void;
  getN64Region?(): N64Region;
  setN64RspMode?(mode: N64RspMode): void;
  setN64RdpMode?(mode: N64RdpMode): void;
  setN64ExpansionPak?(enabled: boolean): void;
  setN64VideoOptions?(options: N64VideoOptions): void;
  setN64ControllerPak?(port: number, pak: N64PakKind): void;
  setN64Config?(config: N64RuntimeConfig): void;
  getN64Config?(): N64RuntimeConfig;
  setDcRegion?(region: DcRegion): void;
  getDcRegion?(): DcRegion;
  setDcCable?(cable: DcCableKind): void;
  setDcVideoOptions?(options: DcVideoOptions): void;
  setDcMaplePort?(port: number, slot: DcMapleSlotKind): void;
  setDcConfig?(config: DcRuntimeConfig): void;
  getDcConfig?(): DcRuntimeConfig;
  swapDcDisc?(name: string, bytes: Uint8Array, totalSize?: number): void;
  swapDcHostDisc?(name: string, handle: number, totalSize: number): boolean;
  mountDcGdiTrack?(name: string, bytes: Uint8Array): boolean;
  loadDcGdiManifest?(gdiText: string): boolean;
  setSaturnRegion?(region: SaturnRegion): void;
  getSaturnRegion?(): SaturnRegion;
  setSaturnCartSlot?(cartSlot: SaturnCartSlot): void;
  setSaturnPadMode?(padMode: SaturnPadMode): void;
  setSaturnUseWasmJit?(enabled: boolean): void;
  setSaturnVideoOptions?(options: SaturnVideoOptions): void;
  setSaturnConfig?(config: SaturnRuntimeConfig): void;
  getSaturnConfig?(): SaturnRuntimeConfig;
  swapSaturnDisc?(name: string, bytes: Uint8Array, totalSize?: number): void;
  swapSaturnHostDisc?(name: string, handle: number, totalSize: number): boolean;
  mountSaturnCueTrack?(name: string, bytes: Uint8Array): boolean;
  loadSaturnCueManifest?(cueText: string): boolean;
  setSega32xRegion?(region: Sega32xRegion): void;
  getSega32xRegion?(): Sega32xRegion;
  setSega32xPadMode?(mode: Sega32xPadMode): void;
  getSega32xPadMode?(): Sega32xPadMode;
  setSega32xUseWasmJit?(enabled: boolean): void;
  setSega32xVideoOptions?(options: Sega32xVideoOptions): void;
  getSega32xVideoOptions?(): Sega32xVideoOptions;
  setSega32xConfig?(config: Sega32xRuntimeConfig): void;
  getSega32xConfig?(): Sega32xRuntimeConfig;
  setNeoGeoConfig?(config: NeoGeoRuntimeConfig): void;
  getNeoGeoConfig?(): NeoGeoRuntimeConfig;
  setNeoGeoMachineMode?(machineMode: NeoGeoMachineMode): void;
  setNeoGeoRegion?(region: NeoGeoRegion): void;
  setNeoGeoVideoOptions?(cropOverscan: boolean, spriteLimit: boolean): void;
  setNeoGeoBiosMode?(biosMode: NeoGeoBiosMode): void;
  setNeoGeoDipSwitches?(dipSwitches: number): void;
  setCpsConfig?(config: CpsRuntimeConfig): void;
  getCpsConfig?(): CpsRuntimeConfig;
  setCpsBoard?(board: CpsBoardProfile): void;
  setCpsRotation?(rotation: CpsRotation, tateRotateControls?: boolean): void;
  setCpsPlayers?(players: CpsPlayers): void;
  setCpsRegion?(region: CpsRegion): void;
  setCpsQsoundEcho?(enabled: boolean): void;
  setCpsDips?(dipA: number, dipB: number, dipC: number): void;
  setWsConfig?(config: WsRuntimeConfig): void;
  getWsConfig?(): WsRuntimeConfig;
  setWsModel?(model: WsModel): void;
  setWsOrientation?(orientation: WsOrientation, autoRotateControls?: boolean): void;
  setWsVideoOptions?(lcdColorCorrection: boolean, lcdPersistence: boolean): void;
  setWsMonoPalette?(monoPalette: WsMonoPalette): void;
  setNgpConfig?(config: NgpRuntimeConfig): void;
  getNgpConfig?(): NgpRuntimeConfig;
  setNgpModel?(model: NgpModel): void;
  setNgpLanguage?(language: NgpLanguage): void;
  setNgpVideoOptions?(lcdColorCorrection: boolean, monoPalette: NgpMonoPalette): void;
  setNgpBiosMode?(biosMode: NgpBiosMode): void;
  setVbConfig?(config: VbRuntimeConfig): void;
  getVbConfig?(): VbRuntimeConfig;
  setVbStereoMode?(stereoMode: VbStereoMode): void;
  setVbEyeSelect?(eyeSelect: VbEyeSelect): void;
  setVbAnaglyphGhosting?(ghosting: number): void;
  setVbParallaxScale?(scale: number): void;
  setDosConfig?(config: DosRuntimeConfig): void;
  getDosConfig?(): DosRuntimeConfig;
  setDosProfile?(profile: DosMachineProfile, ramMb?: number): void;
  setDosVideoOptions?(cgaComposite: boolean): void;
  setDosUseWasmJit?(enabled: boolean): void;
  getDosCowStats?(): DosCowStats | null;
  getDosJitStats?(): DosJitStats | null;
  swapDosDisc?(name: string, bytes: Uint8Array, totalSize?: number): void;
  swapDosHostDisc?(name: string, handle: number, totalSize: number): boolean;
  mountDosCueTrack?(name: string, bytes: Uint8Array): boolean;
  loadDosCueManifest?(cueText: string): boolean;
  swapDosCueManifest?(cueText: string): boolean;
  setFmTownsConfig?(config: FmTownsRuntimeConfig): void;
  getFmTownsConfig?(): FmTownsRuntimeConfig;
  setFmTownsProfile?(profile: FmTownsMachineProfile, ramMb?: number): void;
  setFmTownsVideoOptions?(scanlineMode: FmTownsScanlineMode): void;
  setFmTownsUseWasmJit?(enabled: boolean): void;
  getFmTownsCowStats?(): FmTownsCowStats | null;
  getFmTownsJitStats?(): FmTownsJitStats | null;
  swapFmTownsDisc?(name: string, bytes: Uint8Array, totalSize?: number): void;
  swapFmTownsHostDisc?(name: string, handle: number, totalSize: number): boolean;
  mountFmTownsCueTrack?(name: string, bytes: Uint8Array): boolean;
  loadFmTownsCueManifest?(cueText: string): boolean;
  swapFmTownsCueManifest?(cueText: string): boolean;
  setMcdConfig?(config: McdRuntimeConfig): void;
  getMcdConfig?(): McdRuntimeConfig;
  setMcdRegion?(region: McdRegion): void;
  getMcdRegion?(): McdRegion;
  setMcdPadMode?(mode: McdPadMode): void;
  setMcdVideoOptions?(options: McdVideoOptions): void;
  setMcdBramCartEnabled?(enabled: boolean): void;
  swapMcdDisc?(name: string, bytes: Uint8Array, totalSize?: number): void;
  swapMcdHostDisc?(name: string, handle: number, totalSize: number): boolean;
  mountMcdCueTrack?(name: string, bytes: Uint8Array): boolean;
  loadMcdCueManifest?(cueText: string): boolean;
  swapMcdCueManifest?(cueText: string): boolean;
  setC64Config?(config: C64RuntimeConfig): void;
  getC64Config?(): C64RuntimeConfig;
  setC64Region?(region: C64Region): void;
  setC64Sid?(sidModel: C64SidModel, digiBoost: boolean): void;
  setC64VideoOptions?(showBorders: boolean): void;
  setC64JoySwap?(joySwap: boolean): void;
  setC64Mouse1351?(enabled: boolean): void;
  setC64TrueDrive1541?(enabled: boolean): void;
  setAmigaConfig?(config: AmigaRuntimeConfig): void;
  getAmigaConfig?(): AmigaRuntimeConfig;
  setAmigaModel?(
    model: AmigaModel,
    chipRamKb?: AmigaChipRamKb,
    slowRamKb?: AmigaSlowRamKb,
    fastRamMb?: AmigaFastRamMb,
  ): void;
  setAmigaRegion?(region: AmigaRegion): void;
  setAmigaVideoOptions?(deinterlace: AmigaDeinterlaceMode): void;
  setAmigaAudioOptions?(audioFilter: AmigaAudioFilterMode, stereoSeparation: number): void;
  setAmigaFloppyTurbo?(enabled: boolean): void;
  setAmigaCd32Pad?(enabled: boolean): void;
  getAmigaCowStats?(): AmigaCowStats | null;
  setColecoConfig?(config: ColecoRuntimeConfig): void;
  getColecoConfig?(): ColecoRuntimeConfig;
  setColecoRegion?(region: ColecoRegion): void;
  setColecoSgm?(enabled: boolean): void;
  setColecoVideoOptions?(spriteLimit: boolean, overscanBorder: boolean): void;
  setColecoBiosMode?(biosMode: ColecoBiosMode): void;
  setColecoController?(controller: ColecoControllerMode): void;
  setAtariConfig?(config: AtariRuntimeConfig): void;
  getAtariConfig?(): AtariRuntimeConfig;
  getAtariActiveModel?(): AtariActiveModel;
  setAtariModel?(model: AtariModel): void;
  setAtariRegion?(region: AtariRegion): void;
  setAtariVideoOptions?(phosphorBlend: boolean, artifactColors: boolean): void;
  setAtariController?(controller: AtariControllerMode): void;
  setAtariPokey?(pokey: AtariPokeyMode): void;
  setAtariHscEnabled?(enabled: boolean): void;
  setLynxConfig?(config: LynxRuntimeConfig): void;
  getLynxConfig?(): LynxRuntimeConfig;
  getLynxEffectiveOrientation?(): LynxEffectiveOrientation;
  setLynxModel?(model: LynxModel): void;
  setLynxOrientation?(orientation: LynxOrientation, autoRotateControls?: boolean): void;
  setLynxVideoOptions?(lcdColorCorrection: boolean, lcdGrid: boolean): void;
  setLynxBiosMode?(biosMode: LynxBiosMode): void;
  mountHostMedia?(
    slotId: number,
    name: string,
    handle: number,
    totalSize: number,
    writable: boolean,
  ): boolean;
  getGpuCommandBuffer?(): Uint8Array | null;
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
  readRam(offset: number, length: number, regionId?: number): Uint8Array;
  writeRam(offset: number, data: Uint8Array, regionId?: number): void;
  getRamSize(regionId?: number): number;
  getBatteryRam(): Uint8Array | null;
  loadBatteryRam(bytes: Uint8Array): void;
  consumeBatteryDirty(): boolean;
  dispose(): void;
}

export const SYSTEM_SLUGS: readonly SystemSlug[] = [
  "nes",
  "msx",
  "snes",
  "nds",
  "psp",
  "gba",
  "gb",
  "psx",
  "pce",
  "pc88",
  "md",
  "sms",
  "x68k",
  "pc98",
  "n64",
  "dc",
  "saturn",
  "32x",
  "neogeo",
  "cps",
  "ws",
  "ngp",
  "vb",
  "dos",
  "fmtowns",
  "mcd",
  "c64",
  "amiga",
  "coleco",
  "atari",
  "lynx",
];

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
    case SystemId.Gba:
      return "gba";
    case SystemId.Gb:
      return "gb";
    case SystemId.Psx:
      return "psx";
    case SystemId.Pce:
      return "pce";
    case SystemId.Pc88:
      return "pc88";
    case SystemId.Md:
      return "md";
    case SystemId.Sms:
      return "sms";
    case SystemId.X68k:
      return "x68k";
    case SystemId.Pc98:
      return "pc98";
    case SystemId.N64:
      return "n64";
    case SystemId.Dc:
      return "dc";
    case SystemId.Saturn:
      return "saturn";
    case SystemId.NeoGeo:
      return "neogeo";
    case SystemId.Cps:
      return "cps";
    case SystemId.Ws:
      return "ws";
    case SystemId.Ngp:
      return "ngp";
    case SystemId.Vb:
      return "vb";
    case SystemId.Dos:
      return "dos";
    case SystemId.FmTowns:
      return "fmtowns";
    case SystemId.C64:
      return "c64";
    case SystemId.Amiga:
      return "amiga";
    case SystemId.Coleco:
      return "coleco";
    case SystemId.Atari:
      return "atari";
    case SystemId.Lynx:
      return "lynx";
    case SystemId.Sega32x:
      return "32x";
    case SystemId.Mcd:
      return "mcd";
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
    case "gba":
      return SystemId.Gba;
    case "gb":
      return SystemId.Gb;
    case "psx":
      return SystemId.Psx;
    case "pce":
      return SystemId.Pce;
    case "pc88":
      return SystemId.Pc88;
    case "md":
      return SystemId.Md;
    case "sms":
      return SystemId.Sms;
    case "x68k":
      return SystemId.X68k;
    case "pc98":
      return SystemId.Pc98;
    case "n64":
      return SystemId.N64;
    case "dc":
      return SystemId.Dc;
    case "saturn":
      return SystemId.Saturn;
    case "neogeo":
      return SystemId.NeoGeo;
    case "cps":
      return SystemId.Cps;
    case "ws":
      return SystemId.Ws;
    case "ngp":
      return SystemId.Ngp;
    case "vb":
      return SystemId.Vb;
    case "dos":
      return SystemId.Dos;
    case "fmtowns":
      return SystemId.FmTowns;
    case "c64":
      return SystemId.C64;
    case "amiga":
      return SystemId.Amiga;
    case "coleco":
      return SystemId.Coleco;
    case "atari":
      return SystemId.Atari;
    case "lynx":
      return SystemId.Lynx;
    case "32x":
      return SystemId.Sega32x;
    case "mcd":
      return SystemId.Mcd;
  }
}

function asciiMatchAt(bytes: Uint8Array, offset: number, ascii: string): boolean {
  if (offset < 0 || offset + ascii.length > bytes.byteLength) return false;
  for (let i = 0; i < ascii.length; i++) {
    if (bytes[offset + i] !== ascii.charCodeAt(i)) return false;
  }
  return true;
}

function hasRawCdSyncHeader(bytes: Uint8Array): boolean {
  if (bytes.byteLength < 12) return false;
  if (bytes[0] !== 0x00 || bytes[11] !== 0x00) return false;
  for (let i = 1; i <= 10; i++) {
    if (bytes[i] !== 0xff) return false;
  }
  return true;
}

/**
 * Inspects optional file header bytes (up to ~40 KiB covering ISO9660 PVD at LBA 16) to
 * cleanly disambiguate PSX executables (`PS-X EXE`), CHD v4/v5 (`MComprHD`), raw 2352-byte
 * CD-ROM images, and PSX CD-XA / ISO9660 discs from PSP UMD `.iso`/`.cso` images.
 */
export function detectSystemFromMedia(
  filename: string,
  headerBytes?: Uint8Array,
  totalByteLength?: number,
): SystemSlug | null {
  const lower = filename.toLowerCase();

  // Explicit header magic checks take priority when header bytes are supplied
  if (headerBytes && headerBytes.byteLength >= 8) {
    // Sega Mega-CD / Sega CD disc header ("SEGADISCSYSTEM" / "SEGABOOTDISC" / "SEGADATADISC")
    // at raw ISO 0x00, Mode 1 +0x10, or Mode 2 Form 1 +0x18
    if (
      asciiMatchAt(headerBytes, 0, "SEGADISCSYSTEM") ||
      asciiMatchAt(headerBytes, 16, "SEGADISCSYSTEM") ||
      asciiMatchAt(headerBytes, 24, "SEGADISCSYSTEM") ||
      asciiMatchAt(headerBytes, 0, "SEGABOOTDISC") ||
      asciiMatchAt(headerBytes, 16, "SEGABOOTDISC") ||
      asciiMatchAt(headerBytes, 24, "SEGABOOTDISC") ||
      asciiMatchAt(headerBytes, 0, "SEGADATADISC") ||
      asciiMatchAt(headerBytes, 16, "SEGADATADISC") ||
      asciiMatchAt(headerBytes, 24, "SEGADATADISC")
    ) {
      return "mcd";
    }
    // Sega Saturn IP.BIN ("SEGA SEGASATURN") at ISO 0x00, Mode 1 +0x10, or Mode 2 Form 1 +0x18
    if (
      asciiMatchAt(headerBytes, 0, "SEGA SEGASATURN") ||
      asciiMatchAt(headerBytes, 16, "SEGA SEGASATURN") ||
      asciiMatchAt(headerBytes, 24, "SEGA SEGASATURN")
    ) {
      return "saturn";
    }
    // Sega Dreamcast IP.BIN ("SEGA SEGAKATANA") at raw 0x00, Mode 1 +0x10, or Mode 2 Form 1 +0x18
    if (
      asciiMatchAt(headerBytes, 0, "SEGA SEGAKATANA") ||
      asciiMatchAt(headerBytes, 16, "SEGA SEGAKATANA") ||
      asciiMatchAt(headerBytes, 24, "SEGA SEGAKATANA")
    ) {
      return "dc";
    }
    // Sega 32X cartridge header at $0100 ("SEGA 32X") or MARS security block at $03C0
    if (
      asciiMatchAt(headerBytes, 0x100, "SEGA 32X") ||
      asciiMatchAt(headerBytes, 0x3c0, "MARS CHECK MODE")
    ) {
      return "32x";
    }
    // Sega Dreamcast Hitachi SH-4 ELF executable ("\x7fELF", e_machine = EM_SH = 42 = 0x2A LE)
    if (
      headerBytes.byteLength >= 20 &&
      headerBytes[0] === 0x7f &&
      headerBytes[1] === 0x45 &&
      headerBytes[2] === 0x4c &&
      headerBytes[3] === 0x46 &&
      headerBytes[5] === 1 &&
      headerBytes[18] === 0x2a &&
      headerBytes[19] === 0x00
    ) {
      return "dc";
    }
    // PS-X EXE executable magic ("PS-X EXE")
    if (asciiMatchAt(headerBytes, 0, "PS-X EXE")) {
      return "psx";
    }
    // Compressed Hunks of Data ("MComprHD")
    if (asciiMatchAt(headerBytes, 0, "MComprHD")) {
      return "psx";
    }
    // PSP compressed ISO ("CISO") or EBOOT ("\x00PBP") or encrypted "~PSP"
    if (
      asciiMatchAt(headerBytes, 0, "CISO") ||
      asciiMatchAt(headerBytes, 0, "~PSP") ||
      (headerBytes[0] === 0x00 &&
        headerBytes[1] === 0x50 &&
        headerBytes[2] === 0x42 &&
        headerBytes[3] === 0x50)
    ) {
      return "psp";
    }
    // Check ISO9660 Primary Volume Descriptor (PVD) at LBA 16 (2048B/sector -> 0x8000)
    // or raw 2352B/sector (Mode 2 Form 1 -> 16*2352 + 24 = 37656; Mode 1 -> 16*2352 + 16 = 37648)
    // BEFORE falling back to raw 2352-byte CD sync -> PSX so raw FM Towns / Mega-CD / Saturn / PSP
    // .bin disc images are classified accurately.
    const pvdOffsets = [0x8000, 16 * 2352 + 24, 16 * 2352 + 16];
    for (const pvdOff of pvdOffsets) {
      if (
        pvdOff + 40 <= headerBytes.byteLength &&
        headerBytes[pvdOff] === 0x01 &&
        asciiMatchAt(headerBytes, pvdOff + 1, "CD001")
      ) {
        if (asciiMatchAt(headerBytes, pvdOff + 8, "PSP GAME")) {
          return "psp";
        }
        if (asciiMatchAt(headerBytes, pvdOff + 8, "SEGA SEGASATURN")) {
          return "saturn";
        }
        if (
          asciiMatchAt(headerBytes, pvdOff + 8, "FM TOWNS") ||
          asciiMatchAt(headerBytes, pvdOff + 8, "FM-TOWNS") ||
          asciiMatchAt(headerBytes, pvdOff + 40, "FM TOWNS") ||
          asciiMatchAt(headerBytes, pvdOff + 40, "FM-TOWNS")
        ) {
          return "fmtowns";
        }
        if (
          asciiMatchAt(headerBytes, pvdOff + 8, "SEGA MEGA-CD") ||
          asciiMatchAt(headerBytes, pvdOff + 8, "SEGA CD")
        ) {
          return "mcd";
        }
        // Standard PSX disc ISO9660 system identifier or CD-XA001 marker at PVD+0x400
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
        if (
          asciiMatchAt(headerBytes, pvdOff + 8, psxSysId) ||
          asciiMatchAt(headerBytes, pvdOff + 0x400, "CD-XA001")
        ) {
          return "psx";
        }
      }
    }
    // Raw 2352-byte CD-ROM sync pattern (00 FF*10 00) — fallback to PSX Mode 2/Mode 1 raw disc image
    if (hasRawCdSyncHeader(headerBytes)) {
      return "psx";
    }
    // Mega Drive / Genesis ROM header at $0100 ("SEGA MEGA DRIVE" / "SEGA GENESIS")
    // or Super Magic Drive (.smd) 512-byte copier header magic (bytes 8..9 = AA BB)
    if (
      asciiMatchAt(headerBytes, 0x100, "SEGA MEGA DRIVE") ||
      asciiMatchAt(headerBytes, 0x100, "SEGA GENESIS") ||
      asciiMatchAt(headerBytes, 0x100, "SEGA SSF") ||
      asciiMatchAt(headerBytes, 0x100, "SEGA EVERDRIVE") ||
      (headerBytes.byteLength >= 512 &&
        headerBytes[8] === 0xaa &&
        headerBytes[9] === 0xbb &&
        headerBytes[10] === 0x06)
    ) {
      return "md";
    }
    // N64 ROM PI DOM1 header magic (.z64 big-endian, .v64 byte-swapped, .n64 word-swapped)
    if (
      (headerBytes[0] === 0x80 &&
        headerBytes[1] === 0x37 &&
        headerBytes[2] === 0x12 &&
        headerBytes[3] === 0x40) ||
      (headerBytes[0] === 0x37 &&
        headerBytes[1] === 0x80 &&
        headerBytes[2] === 0x40 &&
        headerBytes[3] === 0x12) ||
      (headerBytes[0] === 0x40 &&
        headerBytes[1] === 0x12 &&
        headerBytes[2] === 0x37 &&
        headerBytes[3] === 0x80)
    ) {
      return "n64";
    }
    // Master System / Game Gear "TMR SEGA" header at $7FF0 / $3FF0 / $1FF0 (+ optional 512B copier header)
    const smsHeaderOffsets = [0x7ff0, 0x3ff0, 0x1ff0, 0x81f0, 0x41f0, 0x21f0];
    for (const off of smsHeaderOffsets) {
      if (asciiMatchAt(headerBytes, off, "TMR SEGA")) {
        return "sms";
      }
    }
    // SNK Neo Geo unencrypted .neo container magic ("NEO\x01" / "NEO\x00") or 68k P-ROM header
    // ("NEO-GEO" or 16-bit byte-swapped "EN-OEG" at $100)
    if (
      (headerBytes[0] === 0x4e &&
        headerBytes[1] === 0x45 &&
        headerBytes[2] === 0x4f &&
        (headerBytes[3] === 0x01 || headerBytes[3] === 0x00)) ||
      asciiMatchAt(headerBytes, 0x100, "NEO-GEO") ||
      asciiMatchAt(headerBytes, 0x100, "EN-OEG")
    ) {
      return "neogeo";
    }
    // Capcom CPS-1 / CPS-1 QSound / CPS-2 unencrypted container magic ("CPS1" / "CPSQ" / "CPS2")
    if (
      asciiMatchAt(headerBytes, 0, "CPS1") ||
      asciiMatchAt(headerBytes, 0, "CPSQ") ||
      asciiMatchAt(headerBytes, 0, "CPS2")
    ) {
      return "cps";
    }
    // SNK Neo Geo Pocket / Color cartridge header at $00 ("LICENSED BY SNK CORPORATION" / " COPYRIGHT BY SNK CORPORATION")
    if (
      asciiMatchAt(headerBytes, 0, "LICENSED BY SNK CORPORATION") ||
      asciiMatchAt(headerBytes, 0, " COPYRIGHT BY SNK CORPORATION")
    ) {
      return "ngp";
    }
    // IBM PC / MS-DOS Virtual Hard Disk (.vhd "conectix") or MZ DOS executable (.exe)
    if (asciiMatchAt(headerBytes, 0, "conectix")) {
      return "dos";
    }
    if (lower.endsWith(".exe") && headerBytes[0] === 0x4d && headerBytes[1] === 0x5a) {
      return "dos";
    }
    // Commodore 64 cartridge (.crt), GCR disk (.g64), raw tape (.tap), and T64 container magics
    if (
      asciiMatchAt(headerBytes, 0, "C64 CARTRIDGE   ") ||
      asciiMatchAt(headerBytes, 0, "GCR-1541") ||
      asciiMatchAt(headerBytes, 0, "C64-TAPE-RAW") ||
      asciiMatchAt(headerBytes, 0, "C64 tape image file") ||
      asciiMatchAt(headerBytes, 0, "C64S tape image file")
    ) {
      return "c64";
    }
    // Sharp X68000 SASI/SCSI HDD header ("X68SCSI1") takes explicit priority over Amiga .hdf
    if (asciiMatchAt(headerBytes, 0, "X68SCSI1")) {
      return "x68k";
    }
    // Commodore Amiga Rigid Disk Block ("RDSK" in blocks 0..15) or OFS/FFS/SFS/PFS volume
    // header ("DOS\0".."DOS\7", "SFS\0", "PFS\1", "PFS\3", "PDS\3") cleanly disambiguates
    // Amiga .hdf / .adf images from Sharp X68000 .hdf images.
    if (
      (asciiMatchAt(headerBytes, 0, "DOS") && (headerBytes[3] ?? 0xff) <= 7) ||
      (asciiMatchAt(headerBytes, 0, "SFS") && headerBytes[3] === 0) ||
      (asciiMatchAt(headerBytes, 0, "PFS") &&
        (headerBytes[3] === 1 || headerBytes[3] === 3)) ||
      (asciiMatchAt(headerBytes, 0, "PDS") && headerBytes[3] === 3)
    ) {
      return "amiga";
    }
    for (let blk = 0; blk < 16; blk++) {
      const off = blk * 512;
      if (off + 4 > headerBytes.byteLength) break;
      if (asciiMatchAt(headerBytes, off, "RDSK")) {
        return "amiga";
      }
    }
    // Atari 7800 .a78 128-byte header magic ("ATARI7800" at offset 1)
    if (headerBytes.byteLength >= 10 && asciiMatchAt(headerBytes, 1, "ATARI7800")) {
      return "atari";
    }
    // Atari Lynx .lnx 64-byte header magic ("LYNX" at offset 0) or BLL .o executable (0x80 0x08 + "BS93")
    if (
      asciiMatchAt(headerBytes, 0, "LYNX") ||
      (headerBytes.byteLength >= 10 &&
        headerBytes[0] === 0x80 &&
        headerBytes[1] === 0x08 &&
        asciiMatchAt(headerBytes, 6, "BS93"))
    ) {
      return "lynx";
    }
    // ColecoVision cartridge header ($AA55 / $55AA at offset 0 on .col/.bin/.rom).
    // For generic .bin/.rom files, enforce Coleco ROM size bounds (8 KiB..=1 MiB) and exclude
    // Mega Drive ("SEGA" at $0100) so 2 KiB/4 KiB Atari 2600 .bin ROMs starting with
    // TAX; EOR zp,X ($AA $55) or oversized images are never misclassified as ColecoVision.
    const effectiveByteLength =
      totalByteLength !== undefined && totalByteLength > 0
        ? totalByteLength
        : headerBytes.byteLength;
    if (
      (lower.endsWith(".col") ||
        ((lower.endsWith(".bin") || lower.endsWith(".rom")) &&
          effectiveByteLength >= 8192 &&
          effectiveByteLength <= 1_048_576 &&
          !asciiMatchAt(headerBytes, 0x100, "SEGA"))) &&
      headerBytes.byteLength >= 2 &&
      ((headerBytes[0] === 0xaa && headerBytes[1] === 0x55) ||
        (headerBytes[0] === 0x55 && headerBytes[1] === 0xaa))
    ) {
      return "coleco";
    }
  }

  if (lower.endsWith(".cso")) return "psp";
  return detectSystemFromFilename(filename);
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
  if (
    lower.endsWith(".sfc") ||
    lower.endsWith(".smc") ||
    lower.endsWith(".fig") ||
    lower.endsWith(".swc")
  ) {
    return "snes";
  }
  if (lower.endsWith(".nds") || lower.endsWith(".srl") || lower.endsWith(".ids")) return "nds";
  if (
    lower.endsWith(".cue") ||
    lower.endsWith(".chd") ||
    lower.endsWith(".psexe") ||
    lower.endsWith(".psx") ||
    lower.endsWith(".m3u")
  ) {
    return "psx";
  }
  if (
    lower.endsWith(".iso") ||
    lower.endsWith(".cso") ||
    lower.endsWith(".pbp") ||
    lower.endsWith(".elf") ||
    lower.endsWith(".prx")
  ) {
    return "psp";
  }
  if (lower.endsWith(".gba")) return "gba";
  if (lower.endsWith(".gb") || lower.endsWith(".gbc")) return "gb";
  if (lower.endsWith(".pce") || lower.endsWith(".sgx")) return "pce";
  if (
    lower.endsWith(".d88") ||
    lower.endsWith(".d77") ||
    lower.endsWith(".t88") ||
    lower.endsWith(".cmt")
  ) {
    return "pc88";
  }
  if (lower.endsWith(".md") || lower.endsWith(".gen") || lower.endsWith(".smd")) {
    return "md";
  }
  if (lower.endsWith(".sms") || lower.endsWith(".gg") || lower.endsWith(".sg")) {
    return "sms";
  }
  if (
    lower.endsWith(".xdf") ||
    lower.endsWith(".dim") ||
    lower.endsWith(".hdf") ||
    lower.endsWith(".hds")
  ) {
    return "x68k";
  }
  if (
    lower.endsWith(".fdi") ||
    lower.endsWith(".d98") ||
    lower.endsWith(".hdm") ||
    lower.endsWith(".nfd") ||
    lower.endsWith(".flp") ||
    lower.endsWith(".hdi") ||
    lower.endsWith(".nhd") ||
    lower.endsWith(".thd")
  ) {
    return "pc98";
  }
  if (lower.endsWith(".z64") || lower.endsWith(".n64") || lower.endsWith(".v64")) {
    return "n64";
  }
  if (lower.endsWith(".gdi") || lower.endsWith(".cdi")) {
    return "dc";
  }
  if (lower.endsWith(".32x")) {
    return "32x";
  }
  if (lower.endsWith(".neo")) {
    return "neogeo";
  }
  if (lower.endsWith(".cps") || lower.endsWith(".cps1") || lower.endsWith(".cps2")) {
    return "cps";
  }
  if (lower.endsWith(".ws") || lower.endsWith(".wsc")) {
    return "ws";
  }
  if (lower.endsWith(".ngp") || lower.endsWith(".ngc") || lower.endsWith(".npc")) {
    return "ngp";
  }
  if (lower.endsWith(".vb") || lower.endsWith(".vboy")) {
    return "vb";
  }
  if (
    lower.endsWith(".exe") ||
    lower.endsWith(".com") ||
    lower.endsWith(".ima") ||
    lower.endsWith(".vhd")
  ) {
    return "dos";
  }
  if (lower.endsWith(".hd0")) {
    return "fmtowns";
  }
  if (
    lower.endsWith(".prg") ||
    lower.endsWith(".crt") ||
    lower.endsWith(".d64") ||
    lower.endsWith(".g64") ||
    lower.endsWith(".t64") ||
    lower.endsWith(".tap")
  ) {
    return "c64";
  }
  if (lower.endsWith(".adf")) {
    return "amiga";
  }
  if (lower.endsWith(".col")) {
    return "coleco";
  }
  if (lower.endsWith(".a26") || lower.endsWith(".a78")) {
    return "atari";
  }
  if (lower.endsWith(".lnx") || lower.endsWith(".lyx") || lower.endsWith(".o")) {
    return "lynx";
  }
  return null;
}

/** Media slot router for ColecoVision (`coleco`): Cartridge (0) vs EEPROM/SRAM Save (1). */
export function detectColecoMediaSlot(filename: string): number {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".sav") || lower.endsWith(".eep") || lower.endsWith(".srm")) {
    return COLECO_MEDIA_SLOT.SAVE;
  }
  return COLECO_MEDIA_SLOT.CARTRIDGE;
}

/**
 * Media slot router for Atari 2600/7800 (`atari`):
 * - `.hsc`/`.nv`/`.nvram` -> `HSC_NVRAM` (1)
 * - `.eep` -> `SAVEKEY_EEPROM` (2)
 * - `.sav` -> name hint (`savekey`/`vox`/`eep` -> slot 2, `hsc`/`nvram` -> slot 1, else slot 1)
 * - `.a26`/`.a78`/`.bin` -> `CARTRIDGE` (0).
 */
export function detectAtariMediaSlot(
  filename: string,
  occupiedSlots?: ReadonlySet<number>,
): number {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".hsc") || lower.endsWith(".nv") || lower.endsWith(".nvram")) {
    return ATARI_MEDIA_SLOT.HSC_NVRAM;
  }
  if (lower.endsWith(".eep")) {
    return ATARI_MEDIA_SLOT.SAVEKEY_EEPROM;
  }
  if (lower.endsWith(".sav")) {
    if (/(?:^|[._-])(?:savekey|atarivox|vox|eep|eeprom)(?:[._-]|$)/.test(lower)) {
      return ATARI_MEDIA_SLOT.SAVEKEY_EEPROM;
    }
    if (/(?:^|[._-])(?:hsc|highscore|nv|nvram)(?:[._-]|$)/.test(lower)) {
      return ATARI_MEDIA_SLOT.HSC_NVRAM;
    }
    if (
      occupiedSlots?.has(ATARI_MEDIA_SLOT.HSC_NVRAM) &&
      !occupiedSlots.has(ATARI_MEDIA_SLOT.SAVEKEY_EEPROM)
    ) {
      return ATARI_MEDIA_SLOT.SAVEKEY_EEPROM;
    }
    return ATARI_MEDIA_SLOT.HSC_NVRAM;
  }
  return ATARI_MEDIA_SLOT.CARTRIDGE;
}

/** Media slot router for Atari Lynx (`lynx`): Cartridge (0) vs Serial EEPROM (1). */
export function detectLynxMediaSlot(filename: string): number {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".eep") || lower.endsWith(".sav")) {
    return LYNX_MEDIA_SLOT.EEPROM;
  }
  return LYNX_MEDIA_SLOT.CART;
}

/**
 * Header-aware media slot router for Commodore 64 (`c64`) distinguishing EasyFlash `.crt`
 * cartridges (CRT hardware type `32` = `0x0020` big-endian at offset `0x16..0x17`) from
 * standard read-only cartridges, writable 1541 disks (`.d64`/`.g64`), tapes (`.t64`/`.tap`),
 * and instant `.prg` binaries.
 */
export function detectC64MediaSlot(
  filename: string,
  headerBytes?: Uint8Array,
): number {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".d64") || lower.endsWith(".g64")) {
    return C64_MEDIA_SLOT.DISK8;
  }
  if (lower.endsWith(".t64") || lower.endsWith(".tap")) {
    return C64_MEDIA_SLOT.TAPE;
  }
  if (lower.endsWith(".prg")) {
    return C64_MEDIA_SLOT.PRG;
  }
  if (lower.endsWith(".ef") || lower.endsWith(".sav")) {
    return C64_MEDIA_SLOT.EASYFLASH;
  }
  if (lower.endsWith(".crt")) {
    if (
      headerBytes &&
      headerBytes.byteLength >= 0x18 &&
      asciiMatchAt(headerBytes, 0, "C64 CARTRIDGE   ") &&
      ((headerBytes[0x16]! << 8) | headerBytes[0x17]!) === 32
    ) {
      return C64_MEDIA_SLOT.EASYFLASH;
    }
    if (/(?:^|[._-])(?:easyflash|ef)(?:[._-]|$)/.test(lower)) {
      return C64_MEDIA_SLOT.EASYFLASH;
    }
    return C64_MEDIA_SLOT.CARTRIDGE;
  }
  return C64_MEDIA_SLOT.PRG;
}

/**
 * Multi-drive media slot router for Commodore Amiga (`amiga`):
 * - `.hdf` -> `HDF0` (slot 4, CoW OPFS HDD overlay)
 * - `.adf` -> explicit `df0`–`df3` / `disk1`–`disk4` hint or first unoccupied `DF0:`–`DF3:` slot.
 */
export function detectAmigaMediaSlot(
  filename: string,
  occupiedSlots?: ReadonlySet<number>,
): number {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".hdf")) {
    return AMIGA_MEDIA_SLOT.HDF0;
  }
  if (/(?:^|[._-])(?:df3|disk4|d4)(?:[._-]|$)/.test(lower)) return AMIGA_MEDIA_SLOT.DF3;
  if (/(?:^|[._-])(?:df2|disk3|d3)(?:[._-]|$)/.test(lower)) return AMIGA_MEDIA_SLOT.DF2;
  if (/(?:^|[._-])(?:df1|disk2|d2)(?:[._-]|$)/.test(lower)) return AMIGA_MEDIA_SLOT.DF1;
  if (/(?:^|[._-])(?:df0|disk1|d1)(?:[._-]|$)/.test(lower)) return AMIGA_MEDIA_SLOT.DF0;
  const floppySlots = [
    AMIGA_MEDIA_SLOT.DF0,
    AMIGA_MEDIA_SLOT.DF1,
    AMIGA_MEDIA_SLOT.DF2,
    AMIGA_MEDIA_SLOT.DF3,
  ];
  for (const s of floppySlots) {
    if (!occupiedSlots?.has(s)) return s;
  }
  return AMIGA_MEDIA_SLOT.DF0;
}

/**
 * Size-aware media slot router for IBM PC / MS-DOS (`dos`) so `.img` files > 4 MiB route to
 * CoW OPFS IDE HDD C: (`HDD_C`), while standard floppy images (`<= 4 MiB`) route to FDD A:/B:.
 */
export function detectDosMediaSlot(
  filename: string,
  occupiedSlots?: ReadonlySet<number>,
  fileSizeBytes?: number,
): number {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".exe") || lower.endsWith(".com")) {
    return DOS_MEDIA_SLOT.EXEC;
  }
  if (lower.endsWith(".vhd")) {
    return DOS_MEDIA_SLOT.HDD_C;
  }
  if (
    lower.endsWith(".cue") ||
    lower.endsWith(".chd") ||
    lower.endsWith(".iso") ||
    lower.endsWith(".bin")
  ) {
    return DOS_MEDIA_SLOT.CDROM;
  }
  if (lower.endsWith(".img")) {
    if (
      (typeof fileSizeBytes === "number" && fileSizeBytes > DOS_FLOPPY_MAX_BYTES) ||
      /(?:^|[._-])(?:hdd|hd0|hdc|ide|harddisk|drivec)(?:[._-]|$)/.test(lower)
    ) {
      return DOS_MEDIA_SLOT.HDD_C;
    }
  }
  if (lower.endsWith(".img") || lower.endsWith(".ima")) {
    if (occupiedSlots?.has(DOS_MEDIA_SLOT.FDD_A) && !occupiedSlots.has(DOS_MEDIA_SLOT.FDD_B)) {
      return DOS_MEDIA_SLOT.FDD_B;
    }
    return DOS_MEDIA_SLOT.FDD_A;
  }
  return DOS_MEDIA_SLOT.FDD_A;
}

/**
 * Size-aware media slot router for Fujitsu FM Towns (`fmtowns`) distinguishing `<= 2 MiB`
 * floppy `.bin` images (FDD0/FDD1) from larger CD-ROM `.bin` track images (`CDROM`).
 */
export function detectFmTownsMediaSlot(
  filename: string,
  occupiedSlots?: ReadonlySet<number>,
  fileSizeBytes?: number,
): number {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".cmos") || lower.endsWith(".sav")) {
    return FMTOWNS_MEDIA_SLOT.CMOS;
  }
  if (lower.endsWith(".hdi") || lower.endsWith(".hd0")) {
    return FMTOWNS_MEDIA_SLOT.HDD0;
  }
  if (lower.endsWith(".cue") || lower.endsWith(".chd") || lower.endsWith(".iso")) {
    return FMTOWNS_MEDIA_SLOT.CDROM;
  }
  if (lower.endsWith(".bin")) {
    const looksLikeFloppy =
      (typeof fileSizeBytes === "number" &&
        fileSizeBytes > 0 &&
        fileSizeBytes <= FMTOWNS_FLOPPY_BIN_MAX_BYTES) ||
      /(?:^|[._-])(?:fdd|fd0|fd1|floppy|disk[ab01])(?:[._-]|$)/.test(lower);
    if (looksLikeFloppy) {
      if (
        occupiedSlots?.has(FMTOWNS_MEDIA_SLOT.FDD0) &&
        !occupiedSlots.has(FMTOWNS_MEDIA_SLOT.FDD1)
      ) {
        return FMTOWNS_MEDIA_SLOT.FDD1;
      }
      return FMTOWNS_MEDIA_SLOT.FDD0;
    }
    return FMTOWNS_MEDIA_SLOT.CDROM;
  }
  if (lower.endsWith(".d88") || lower.endsWith(".fdi")) {
    if (
      occupiedSlots?.has(FMTOWNS_MEDIA_SLOT.FDD0) &&
      !occupiedSlots.has(FMTOWNS_MEDIA_SLOT.FDD1)
    ) {
      return FMTOWNS_MEDIA_SLOT.FDD1;
    }
    return FMTOWNS_MEDIA_SLOT.FDD0;
  }
  return FMTOWNS_MEDIA_SLOT.CDROM;
}

export function detectMediaSlotForFilename(
  slug: SystemSlug,
  filename: string,
  occupiedSlots?: ReadonlySet<number>,
  fileSizeBytes?: number,
  headerBytes?: Uint8Array,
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
  if (slug === "snes") {
    if (lower.endsWith(".srm") || lower.endsWith(".sav")) {
      return SNES_MEDIA_SLOT.SRAM;
    }
    return SNES_MEDIA_SLOT.CARTRIDGE;
  }
  if (slug === "nds") {
    if (lower.endsWith(".sav") || lower.endsWith(".dsv")) {
      return NDS_MEDIA_SLOT.SAVE_BACKUP;
    }
    return NDS_MEDIA_SLOT.GAME_CARD;
  }
  if (slug === "psp") {
    if (lower.endsWith(".sav") || lower.endsWith(".img") || lower.endsWith(".ms0")) {
      return PSP_MEDIA_SLOT.MEMORY_STICK;
    }
    return PSP_MEDIA_SLOT.UMD_DISC;
  }
  if (slug === "gba") {
    if (
      lower.endsWith(".sav") ||
      lower.endsWith(".srm") ||
      lower.endsWith(".eep") ||
      lower.endsWith(".fla")
    ) {
      return GBA_MEDIA_SLOT.SAVE;
    }
    return GBA_MEDIA_SLOT.CARTRIDGE;
  }
  if (slug === "gb") {
    if (lower.endsWith(".sav") || lower.endsWith(".rtc")) {
      return GB_MEDIA_SLOT.SAVE_RAM;
    }
    return GB_MEDIA_SLOT.CARTRIDGE;
  }
  if (slug === "psx") {
    if (lower.endsWith(".mc1")) {
      return PSX_MEDIA_SLOT.MC1;
    }
    if (
      lower.endsWith(".mcr") ||
      lower.endsWith(".mcd") ||
      lower.endsWith(".mc0") ||
      lower.endsWith(".gme") ||
      lower.endsWith(".mem")
    ) {
      if (/(?:^|[._-])(?:mc1|card2|slot2)(?:[._-]|$)/.test(lower)) {
        return PSX_MEDIA_SLOT.MC1;
      }
      if (occupiedSlots?.has(PSX_MEDIA_SLOT.MC0) && !occupiedSlots.has(PSX_MEDIA_SLOT.MC1)) {
        return PSX_MEDIA_SLOT.MC1;
      }
      return PSX_MEDIA_SLOT.MC0;
    }
    return PSX_MEDIA_SLOT.DISC;
  }
  if (slug === "pce") {
    if (lower.endsWith(".brm") || lower.endsWith(".sav")) {
      return PCE_MEDIA_SLOT.BRAM;
    }
    if (lower.endsWith(".cue") || lower.endsWith(".bin") || lower.endsWith(".chd")) {
      return PCE_MEDIA_SLOT.CDROM_DISC;
    }
    return PCE_MEDIA_SLOT.HUCARD;
  }
  if (slug === "pc88") {
    if (lower.endsWith(".t88") || lower.endsWith(".cmt")) {
      return PC88_MEDIA_SLOT.CASSETTE;
    }
    if (lower.endsWith(".d88") || lower.endsWith(".d77") || lower.endsWith(".dsk")) {
      if (
        occupiedSlots?.has(PC88_MEDIA_SLOT.DRIVE_1) &&
        !occupiedSlots.has(PC88_MEDIA_SLOT.DRIVE_2)
      ) {
        return PC88_MEDIA_SLOT.DRIVE_2;
      }
      return PC88_MEDIA_SLOT.DRIVE_1;
    }
    return PC88_MEDIA_SLOT.DRIVE_1;
  }
  if (slug === "md") {
    if (
      lower.endsWith(".srm") ||
      lower.endsWith(".sav") ||
      lower.endsWith(".eep") ||
      lower.endsWith(".ram")
    ) {
      return MD_MEDIA_SLOT.SAVE;
    }
    return MD_MEDIA_SLOT.CARTRIDGE;
  }
  if (slug === "sms") {
    if (lower.endsWith(".sav") || lower.endsWith(".srm") || lower.endsWith(".eep")) {
      return SMS_MEDIA_SLOT.SAVE;
    }
    return SMS_MEDIA_SLOT.CARTRIDGE;
  }
  if (slug === "x68k") {
    if (lower.endsWith(".hdf") || lower.endsWith(".hds")) {
      return X68K_MEDIA_SLOT.HDD0;
    }
    if (lower.endsWith(".xdf") || lower.endsWith(".dim")) {
      if (
        occupiedSlots?.has(X68K_MEDIA_SLOT.FDD0) &&
        !occupiedSlots.has(X68K_MEDIA_SLOT.FDD1)
      ) {
        return X68K_MEDIA_SLOT.FDD1;
      }
      return X68K_MEDIA_SLOT.FDD0;
    }
    return X68K_MEDIA_SLOT.FDD0;
  }
  if (slug === "pc98") {
    if (lower.endsWith(".hdi") || lower.endsWith(".nhd") || lower.endsWith(".thd")) {
      return PC98_MEDIA_SLOT.HDD0;
    }
    if (lower.endsWith(".cue") || lower.endsWith(".iso") || lower.endsWith(".chd")) {
      return PC98_MEDIA_SLOT.CDROM;
    }
    if (
      lower.endsWith(".fdi") ||
      lower.endsWith(".d88") ||
      lower.endsWith(".d98") ||
      lower.endsWith(".hdm") ||
      lower.endsWith(".nfd") ||
      lower.endsWith(".xdf") ||
      lower.endsWith(".flp")
    ) {
      if (
        occupiedSlots?.has(PC98_MEDIA_SLOT.FDD0) &&
        !occupiedSlots.has(PC98_MEDIA_SLOT.FDD1)
      ) {
        return PC98_MEDIA_SLOT.FDD1;
      }
      return PC98_MEDIA_SLOT.FDD0;
    }
    return PC98_MEDIA_SLOT.FDD0;
  }
  if (slug === "n64") {
    if (
      lower.endsWith(".eep") ||
      lower.endsWith(".sra") ||
      lower.endsWith(".srm") ||
      lower.endsWith(".fla") ||
      lower.endsWith(".sav")
    ) {
      return N64_MEDIA_SLOT.SAVE;
    }
    if (lower.endsWith(".mpk")) {
      if (/(?:^|[._-])(?:p4|pak4|slot4)(?:[._-]|$)/.test(lower)) return N64_MEDIA_SLOT.MEMPAK4;
      if (/(?:^|[._-])(?:p3|pak3|slot3)(?:[._-]|$)/.test(lower)) return N64_MEDIA_SLOT.MEMPAK3;
      if (/(?:^|[._-])(?:p2|pak2|slot2)(?:[._-]|$)/.test(lower)) return N64_MEDIA_SLOT.MEMPAK2;
      const slots = [
        N64_MEDIA_SLOT.MEMPAK1,
        N64_MEDIA_SLOT.MEMPAK2,
        N64_MEDIA_SLOT.MEMPAK3,
        N64_MEDIA_SLOT.MEMPAK4,
      ];
      for (const s of slots) {
        if (!occupiedSlots?.has(s)) return s;
      }
      return N64_MEDIA_SLOT.MEMPAK1;
    }
    return N64_MEDIA_SLOT.CARTRIDGE;
  }
  if (slug === "dc") {
    if (lower.endsWith(".vmu") || lower.endsWith(".vms") || lower.endsWith(".dci")) {
      if (/(?:^|[._-])(?:d1|p4|port4|slot4)(?:[._-]|$)/.test(lower)) return DC_MEDIA_SLOT.VMU_D1;
      if (/(?:^|[._-])(?:c1|p3|port3|slot3)(?:[._-]|$)/.test(lower)) return DC_MEDIA_SLOT.VMU_C1;
      if (/(?:^|[._-])(?:b1|p2|port2|slot2)(?:[._-]|$)/.test(lower)) return DC_MEDIA_SLOT.VMU_B1;
      if (/(?:^|[._-])(?:a1|p1|port1|slot1)(?:[._-]|$)/.test(lower)) return DC_MEDIA_SLOT.VMU_A1;
      const slots = [
        DC_MEDIA_SLOT.VMU_A1,
        DC_MEDIA_SLOT.VMU_B1,
        DC_MEDIA_SLOT.VMU_C1,
        DC_MEDIA_SLOT.VMU_D1,
      ];
      for (const s of slots) {
        if (!occupiedSlots?.has(s)) return s;
      }
      return DC_MEDIA_SLOT.VMU_A1;
    }
    return DC_MEDIA_SLOT.DISC;
  }
  if (slug === "saturn") {
    if (lower.endsWith(".bup") || lower.endsWith(".sav") || lower.endsWith(".srm")) {
      if (/(?:^|[._-])(?:cart|bup-cart|bupcart|ext)(?:[._-]|$)/.test(lower)) {
        return SATURN_MEDIA_SLOT.BUP_CART;
      }
      if (
        occupiedSlots?.has(SATURN_MEDIA_SLOT.BUP_INTERNAL) &&
        !occupiedSlots.has(SATURN_MEDIA_SLOT.BUP_CART) &&
        !lower.includes("int")
      ) {
        return SATURN_MEDIA_SLOT.BUP_CART;
      }
      return SATURN_MEDIA_SLOT.BUP_INTERNAL;
    }
    return SATURN_MEDIA_SLOT.DISC;
  }
  if (slug === "32x") {
    if (
      lower.endsWith(".srm") ||
      lower.endsWith(".sav") ||
      lower.endsWith(".eep") ||
      lower.endsWith(".ram")
    ) {
      return SEGA32X_MEDIA_SLOT.SAVE;
    }
    return SEGA32X_MEDIA_SLOT.CARTRIDGE;
  }
  if (slug === "neogeo") {
    if (
      lower.endsWith(".nv") ||
      lower.endsWith(".nvram") ||
      lower.endsWith(".srm") ||
      lower.includes("nvram")
    ) {
      return NEOGEO_MEDIA_SLOT.NVRAM;
    }
    if (lower.endsWith(".mem") || lower.endsWith(".mcr") || lower.endsWith(".sav")) {
      return NEOGEO_MEDIA_SLOT.MEMCARD;
    }
    return NEOGEO_MEDIA_SLOT.CART;
  }
  if (slug === "cps") {
    if (
      lower.endsWith(".eep") ||
      lower.endsWith(".nv") ||
      lower.endsWith(".nvram") ||
      lower.endsWith(".sav") ||
      lower.endsWith(".srm")
    ) {
      return CPS_MEDIA_SLOT.EEPROM;
    }
    return CPS_MEDIA_SLOT.ROMSET;
  }
  if (slug === "ws") {
    if (
      lower.endsWith(".sav") ||
      lower.endsWith(".srm") ||
      lower.endsWith(".eep") ||
      lower.endsWith(".rtc")
    ) {
      return WS_MEDIA_SLOT.SRAM;
    }
    return WS_MEDIA_SLOT.CART;
  }
  if (slug === "ngp") {
    if (
      lower.endsWith(".ngf") ||
      lower.endsWith(".sav") ||
      lower.endsWith(".fla") ||
      lower.endsWith(".srm")
    ) {
      return NGP_MEDIA_SLOT.FLASH;
    }
    return NGP_MEDIA_SLOT.CART;
  }
  if (slug === "vb") {
    if (lower.endsWith(".sav") || lower.endsWith(".srm")) {
      return VB_MEDIA_SLOT.SRAM;
    }
    return VB_MEDIA_SLOT.CART;
  }
  if (slug === "dos") {
    return detectDosMediaSlot(filename, occupiedSlots, fileSizeBytes);
  }
  if (slug === "fmtowns") {
    return detectFmTownsMediaSlot(filename, occupiedSlots, fileSizeBytes);
  }
  if (slug === "mcd") {
    if (lower.endsWith(".brm") || lower.endsWith(".sav") || lower.endsWith(".srm")) {
      if (/(?:^|[._-])(?:cart|ramcart|bram-cart|bramcart|ext|128k)(?:[._-]|$)/.test(lower)) {
        return MCD_MEDIA_SLOT.BRAM_CART;
      }
      if (
        occupiedSlots?.has(MCD_MEDIA_SLOT.BRAM_INTERNAL) &&
        !occupiedSlots.has(MCD_MEDIA_SLOT.BRAM_CART) &&
        !lower.includes("int")
      ) {
        return MCD_MEDIA_SLOT.BRAM_CART;
      }
      return MCD_MEDIA_SLOT.BRAM_INTERNAL;
    }
    return MCD_MEDIA_SLOT.DISC;
  }
  if (slug === "c64") {
    return detectC64MediaSlot(filename, headerBytes);
  }
  if (slug === "amiga") {
    return detectAmigaMediaSlot(filename, occupiedSlots);
  }
  if (slug === "coleco") {
    return detectColecoMediaSlot(filename);
  }
  if (slug === "atari") {
    return detectAtariMediaSlot(filename, occupiedSlots);
  }
  if (slug === "lynx") {
    return detectLynxMediaSlot(filename);
  }
  return 0;
}

export function nativeFps(desc: SystemDescriptor): number {
  return desc.nativeFpsNum / Math.max(1, desc.nativeFpsDen);
}
