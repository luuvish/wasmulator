// SPDX-License-Identifier: MIT
// Pure UI shell interaction policies (shortcut routing & initial floppy boot vs hot-swap reset)
// kept free of browser/Vite-only imports so Node unit tests exercise them directly.

import {
  AMIGA_MEDIA_SLOT,
  ATARI_HSC_NVRAM_SIZE_BYTES,
  ATARI_MEDIA_SLOT,
  ATARI_SAVEKEY_EEPROM_SIZE_BYTES,
  C64_MEDIA_SLOT,
  COLECO_MEDIA_SLOT,
  CPS_EEPROM_SIZE_BYTES,
  CPS_MEDIA_SLOT,
  DC_MEDIA_SLOT,
  DC_VMU_SIZE_BYTES,
  DEFAULT_AMIGA_RUNTIME_CONFIG,
  DEFAULT_ATARI_RUNTIME_CONFIG,
  DEFAULT_C64_RUNTIME_CONFIG,
  DEFAULT_COLECO_RUNTIME_CONFIG,
  DEFAULT_CPS_RUNTIME_CONFIG,
  DEFAULT_DC_RUNTIME_CONFIG,
  DEFAULT_DC_VIDEO_OPTIONS,
  DEFAULT_DOS_RUNTIME_CONFIG,
  DEFAULT_FMTOWNS_RUNTIME_CONFIG,
  DEFAULT_LYNX_RUNTIME_CONFIG,
  DEFAULT_MCD_RUNTIME_CONFIG,
  DEFAULT_MCD_VIDEO_OPTIONS,
  DEFAULT_NEOGEO_RUNTIME_CONFIG,
  DEFAULT_NGP_RUNTIME_CONFIG,
  DEFAULT_SATURN_RUNTIME_CONFIG,
  DEFAULT_SATURN_VIDEO_OPTIONS,
  DEFAULT_SEGA32X_RUNTIME_CONFIG,
  DEFAULT_SEGA32X_VIDEO_OPTIONS,
  DEFAULT_VB_RUNTIME_CONFIG,
  DEFAULT_WS_RUNTIME_CONFIG,
  DEFAULT_GB_RUNTIME_CONFIG,
  DEFAULT_GBA_RUNTIME_CONFIG,
  DEFAULT_MD_RUNTIME_CONFIG,
  DEFAULT_MD_VIDEO_OPTIONS,
  DEFAULT_MSX_EXPANSION_AUDIO,
  DEFAULT_N64_RUNTIME_CONFIG,
  DEFAULT_N64_VIDEO_OPTIONS,
  DEFAULT_NDS_RUNTIME_CONFIG,
  DEFAULT_PC88_RUNTIME_CONFIG,
  DEFAULT_PC98_RUNTIME_CONFIG,
  DEFAULT_PCE_PAD_CONFIG,
  DEFAULT_PCE_RUNTIME_CONFIG,
  DEFAULT_PCE_VIDEO_OPTIONS,
  DEFAULT_PSP_RUNTIME_CONFIG,
  DEFAULT_PSX_RUNTIME_CONFIG,
  DEFAULT_SMS_RUNTIME_CONFIG,
  DEFAULT_SMS_VIDEO_OPTIONS,
  DEFAULT_SNES_RUNTIME_CONFIG,
  DEFAULT_X68K_RUNTIME_CONFIG,
  DEFAULT_X68K_VIDEO_OPTIONS,
  detectMediaSlotForFilename,
  DOS_MEDIA_SLOT,
  DOS_RAM_MAX_MB,
  DOS_RAM_MIN_MB,
  FMTOWNS_CMOS_SIZE_BYTES,
  FMTOWNS_MEDIA_SLOT,
  FMTOWNS_RAM_MAX_MB,
  FMTOWNS_RAM_MIN_MB,
  GB_FIRMWARE_KEYS,
  GB_MEDIA_SLOT,
  GBA_FIRMWARE_KEYS,
  GBA_MEDIA_SLOT,
  LYNX_MEDIA_SLOT,
  MCD_BRAM_CART_SIZE_BYTES,
  MCD_BRAM_INT_SIZE_BYTES,
  MCD_MEDIA_SLOT,
  MD_MEDIA_SLOT,
  MSX_MEDIA_SLOT,
  N64_MEDIA_SLOT,
  NDS_FIRMWARE_KEYS,
  NDS_MEDIA_SLOT,
  NEOGEO_MEDIA_SLOT,
  NEOGEO_MEMCARD_SIZE_BYTES,
  NEOGEO_MVS_NVRAM_SIZE_BYTES,
  NGP_MEDIA_SLOT,
  PC88_FIRMWARE_KEYS,
  PC88_MEDIA_SLOT,
  PC98_MEDIA_SLOT,
  PCE_FIRMWARE_KEYS,
  PCE_MEDIA_SLOT,
  PSP_FIRMWARE_KEYS,
  PSP_MEDIA_SLOT,
  PSX_FIRMWARE_KEYS,
  PSX_MEDIA_SLOT,
  SATURN_BUP_CART_512K_BYTES,
  SATURN_BUP_INT_SIZE_BYTES,
  SATURN_MEDIA_SLOT,
  SEGA32X_MEDIA_SLOT,
  SMS_FIRMWARE_KEYS,
  SMS_MEDIA_SLOT,
  SNES_DSP_FIRMWARE_KEYS,
  SNES_MEDIA_SLOT,
  VB_MEDIA_SLOT,
  WS_MEDIA_SLOT,
  X68K_FIRMWARE_KEYS,
  X68K_MEDIA_SLOT,
  X68K_RAM_MAX_MB,
  X68K_RAM_MIN_MB,
  type AmigaCowStats,
  type AmigaRuntimeConfig,
  type AtariActiveModel,
  type AtariModel,
  type AtariRuntimeConfig,
  type C64RuntimeConfig,
  type ColecoRuntimeConfig,
  type CpsBoardProfile,
  type CpsPlayers,
  type CpsRegion,
  type CpsRotation,
  type CpsRuntimeConfig,
  type Dc3dScale,
  type DcCableKind,
  type DcMaplePorts,
  type DcMapleSlotKind,
  type DcRegion,
  type DcRuntimeConfig,
  type DcVideoOptions,
  type DisplayDescriptor,
  type DosCowStats,
  type DosMachineProfile,
  type DosRuntimeConfig,
  type FmTownsCowStats,
  type FmTownsMachineProfile,
  type FmTownsRuntimeConfig,
  type FmTownsScanlineMode,
  type GbDmgPaletteColors,
  type GbDmgPalettePreset,
  type GbHardwareProfile,
  type GbRuntimeConfig,
  type GbaRuntimeConfig,
  type LynxRuntimeConfig,
  type McdDeinterlaceMode,
  type McdPadMode,
  type McdRegion,
  type McdRuntimeConfig,
  type McdVideoOptions,
  type MdPadMode,
  type MdRegion,
  type MdRuntimeConfig,
  type MsxExpansionAudioConfig,
  type N643dScale,
  type N64ControllerPaks,
  type N64PakKind,
  type N64RdpMode,
  type N64Region,
  type N64RspMode,
  type N64RuntimeConfig,
  type N64VideoOptions,
  type Nds3dScale,
  type NdsDualScreenLayout,
  type NdsRuntimeConfig,
  type NeoGeoBiosMode,
  type NeoGeoMachineMode,
  type NeoGeoRegion,
  type NeoGeoRuntimeConfig,
  type NgpBiosMode,
  type NgpLanguage,
  type NgpModel,
  type NgpMonoPalette,
  type NgpRuntimeConfig,
  type Pc88BootMode,
  type Pc88MachineProfile,
  type Pc88RuntimeConfig,
  type Pc98CowStats,
  type Pc98MachineProfile,
  type Pc98RuntimeConfig,
  type Pc98SoundBoard,
  type PceHardwareProfile,
  type PceRuntimeConfig,
  type Psp3dScale,
  type PspRuntimeConfig,
  type Psx3dScale,
  type PsxControllerMode,
  type PsxDeinterlaceMode,
  type PsxRegion,
  type PsxRuntimeConfig,
  type Saturn3dScale,
  type SaturnCartSlot,
  type SaturnDeinterlaceMode,
  type SaturnPadMode,
  type SaturnRegion,
  type SaturnRuntimeConfig,
  type SaturnVideoOptions,
  type Sega32xPadMode,
  type Sega32xRegion,
  type Sega32xRuntimeConfig,
  type Sega32xVideoOptions,
  type SmsFmMode,
  type SmsProfile,
  type SmsRuntimeConfig,
  type SnesMousePort,
  type SnesRuntimeConfig,
  type SystemDescriptor,
  type SystemSlug,
  type VbEyeSelect,
  type VbRuntimeConfig,
  type VbStereoMode,
  type WsModel,
  type WsMonoPalette,
  type WsOrientation,
  type WsRuntimeConfig,
  type X68kJoypadMode,
  type X68kMachineProfile,
  type X68kRuntimeConfig,
} from "../abi/types.js";
import {
  cloneGbDmgPalette,
  createCalibrationForSystem,
  describeSecondaryDisplay,
  type CalibrationConfig,
} from "../renderer/calibration.js";
import {
  AMIGA_HLE_KICKSTART_BADGE,
  ATARI_DIRECT_BOOT_BADGE,
  C64_HLE_KERNAL_BADGE,
  COLECO_HLE_OS7_BADGE,
  DC_HLE_BIOS_BADGE,
  DOS_HLE_BIOS_BADGE,
  FMTOWNS_HLE_BIOS_BADGE,
  formatAmigaFirmwareStatus,
  formatAtariFirmwareStatus,
  formatC64FirmwareStatus,
  formatColecoFirmwareStatus,
  formatDcFirmwareStatus,
  formatDosFirmwareStatus,
  formatFmTownsFirmwareStatus,
  formatLynxFirmwareStatus,
  formatMcdFirmwareStatus,
  formatNeoGeoFirmwareStatus,
  formatNgpFirmwareStatus,
  formatPc98FirmwareStatus,
  formatSaturnFirmwareStatus,
  formatSega32xFirmwareStatus,
  formatWsFirmwareStatus,
  LYNX_HLE_BOOT_BADGE,
  MCD_HLE_BIOS_BADGE,
  NEOGEO_HLE_BIOS_BADGE,
  NGP_HLE_BIOS_BADGE,
  PC98_HLE_DEFAULT_BADGE,
  SATURN_HLE_BIOS_BADGE,
  SEGA32X_HLE_BOOT_BADGE,
  WS_DIRECT_BOOT_BADGE,
  type AmigaFirmwareStatusSummary,
  type AtariFirmwareStatusSummary,
  type C64FirmwareStatusSummary,
  type ColecoFirmwareStatusSummary,
  type DcFirmwareStatusSummary,
  type DosFirmwareStatusSummary,
  type FmTownsFirmwareStatusSummary,
  type LynxFirmwareStatusSummary,
  type McdFirmwareStatusSummary,
  type NeoGeoFirmwareStatusSummary,
  type NgpFirmwareStatusSummary,
  type Pc98FirmwareStatusSummary,
  type SaturnFirmwareStatusSummary,
  type Sega32xFirmwareStatusSummary,
  type WsFirmwareStatusSummary,
} from "./firmware-registry.js";
import {
  ATARI_HSC_LOCK_KEY,
  FMTOWNS_CMOS_LOCK_KEY,
  inspectAtariMediaHeader,
  MCD_BRAM_LOCK_KEY,
} from "../storage/opfs-store.js";
import {
  buildDosServerConfigPayload,
  type DosServerConfigPatch,
} from "../worker/dos-control.js";
import {
  buildFmTownsServerConfigPayload,
  type FmTownsServerConfigPatch,
} from "../worker/fmtowns-control.js";
import {
  buildMcdServerConfigPayload,
  type McdServerConfigPatch,
} from "../worker/mcd-control.js";
import {
  buildNgpServerConfigPayload,
  type NgpServerConfigPatch,
} from "../worker/ngp-control.js";
import {
  buildVbServerConfigPayload,
  type VbServerConfigPatch,
} from "../worker/vb-control.js";
import {
  buildWsServerConfigPayload,
  type WsServerConfigPatch,
} from "../worker/ws-control.js";
import {
  buildC64ServerConfigPayload,
  normalizeC64RuntimeConfig,
  type C64ServerConfigPatch,
} from "../worker/c64-control.js";
import {
  buildAmigaServerConfigPayload,
  normalizeAmigaRuntimeConfig,
  type AmigaServerConfigPatch,
} from "../worker/amiga-control.js";
import {
  buildColecoServerConfigPayload,
  normalizeColecoRuntimeConfig,
  type ColecoServerConfigPatch,
} from "../worker/coleco-control.js";
import {
  buildAtariServerConfigPayload,
  normalizeAtariRuntimeConfig,
  type AtariServerConfigPatch,
} from "../worker/atari-control.js";
import {
  buildLynxServerConfigPayload,
  normalizeLynxRuntimeConfig,
  type LynxServerConfigPatch,
} from "../worker/lynx-control.js";

export {
  AMIGA_HLE_KICKSTART_BADGE,
  ATARI_DIRECT_BOOT_BADGE,
  ATARI_HSC_LOCK_KEY,
  buildAmigaServerConfigPayload,
  buildAtariServerConfigPayload,
  buildC64ServerConfigPayload,
  buildColecoServerConfigPayload,
  buildDosServerConfigPayload,
  buildFmTownsServerConfigPayload,
  buildLynxServerConfigPayload,
  buildMcdServerConfigPayload,
  buildNgpServerConfigPayload,
  buildVbServerConfigPayload,
  buildWsServerConfigPayload,
  C64_HLE_KERNAL_BADGE,
  COLECO_HLE_OS7_BADGE,
  DC_HLE_BIOS_BADGE,
  DOS_HLE_BIOS_BADGE,
  FMTOWNS_CMOS_LOCK_KEY,
  FMTOWNS_HLE_BIOS_BADGE,
  LYNX_HLE_BOOT_BADGE,
  MCD_BRAM_LOCK_KEY,
  formatAmigaFirmwareStatus,
  formatAtariFirmwareStatus,
  formatC64FirmwareStatus,
  formatColecoFirmwareStatus,
  formatDcFirmwareStatus,
  formatDosFirmwareStatus,
  formatFmTownsFirmwareStatus,
  formatLynxFirmwareStatus,
  formatMcdFirmwareStatus,
  formatNeoGeoFirmwareStatus,
  formatNgpFirmwareStatus,
  formatPc98FirmwareStatus,
  formatSaturnFirmwareStatus,
  formatSega32xFirmwareStatus,
  formatWsFirmwareStatus,
  MCD_HLE_BIOS_BADGE,
  NEOGEO_HLE_BIOS_BADGE,
  NGP_HLE_BIOS_BADGE,
  PC98_HLE_DEFAULT_BADGE,
  SATURN_HLE_BIOS_BADGE,
  SEGA32X_HLE_BOOT_BADGE,
  WS_DIRECT_BOOT_BADGE,
  type AmigaFirmwareStatusSummary,
  type AmigaServerConfigPatch,
  type AtariFirmwareStatusSummary,
  type AtariServerConfigPatch,
  type C64FirmwareStatusSummary,
  type C64ServerConfigPatch,
  type ColecoFirmwareStatusSummary,
  type ColecoServerConfigPatch,
  type DcFirmwareStatusSummary,
  type DosFirmwareStatusSummary,
  type DosServerConfigPatch,
  type FmTownsFirmwareStatusSummary,
  type FmTownsServerConfigPatch,
  type LynxFirmwareStatusSummary,
  type LynxServerConfigPatch,
  type McdFirmwareStatusSummary,
  type McdServerConfigPatch,
  type NeoGeoFirmwareStatusSummary,
  type NgpFirmwareStatusSummary,
  type NgpServerConfigPatch,
  type Pc98FirmwareStatusSummary,
  type SaturnFirmwareStatusSummary,
  type Sega32xFirmwareStatusSummary,
  type VbServerConfigPatch,
  type WsFirmwareStatusSummary,
  type WsServerConfigPatch,
};

export const MSX_EXPANSION_AUDIO_STORAGE_KEY = "msx-expansion-audio";
export const SNES_CONFIG_STORAGE_KEY = "snes-config";
export const SNES_HLE_DEFAULT_BADGE = "Clean-Room HLE Active (No BIOS/DSP ROM required)";
export const NDS_CONFIG_STORAGE_KEY = "nds-config";
export const NDS_HLE_DEFAULT_BADGE = "Clean-Room HLE BIOS Active";
export const PSP_CONFIG_STORAGE_KEY = "psp-config";
export const PSP_HLE_DEFAULT_BADGE = "Clean-Room HLE OS Kernel Active (Zero Proprietary Keys)";
export const GBA_CONFIG_STORAGE_KEY = "gba-config";
export const GBA_HLE_DEFAULT_BADGE = "Clean-Room HLE BIOS Active";
export const GB_CONFIG_STORAGE_KEY = "gb-config";
export const GB_FAST_BOOT_DEFAULT_BADGE =
  "Clean-Room Instant Fast-Boot Active (No Boot ROM required)";
export const PSX_CONFIG_STORAGE_KEY = "psx-config";
export const PSX_HLE_DEFAULT_BADGE = "Clean-Room HLE BIOS Active (Zero Proprietary BIOS)";
export const PCE_CONFIG_STORAGE_KEY = "pce-config";
export const PCE_HLE_DEFAULT_BADGE =
  "Clean-Room HLE CD Boot Stub Active (No System Card ROM required)";
export const PC88_CONFIG_STORAGE_KEY = "pc88-config";
export const PC88_HLE_DEFAULT_BADGE =
  "Clean-Room HLE N88-BASIC & Disk BIOS Active (Embedded JIS Font)";
export const PC98_CONFIG_STORAGE_KEY = "pc98-config";
export const MD_CONFIG_STORAGE_KEY = "md-config";
export const MD_DIRECT_BOOT_BADGE =
  "Direct Cartridge Boot Active (No BIOS required; TMSS handled cleanly)";
export const SMS_CONFIG_STORAGE_KEY = "sms-config";
export const SMS_DIRECT_BOOT_DEFAULT_BADGE =
  "Direct Cartridge Boot Active (No BIOS required; optional BYO sms-bios / gg-bios)";
export const X68K_CONFIG_STORAGE_KEY = "x68k-config";
export const X68K_HLE_DEFAULT_BADGE =
  "Clean-Room HLE IPL/IOCS + Embedded JIS Font Active (Zero Proprietary ROMs)";
export const N64_CONFIG_STORAGE_KEY = "n64-config";
export const N64_HLE_PIF_BOOT_BADGE =
  "Clean-Room HLE PIF Boot Active (Zero Proprietary PIF ROM / CIC Keys)";

export interface SmsFirmwareStatusSummary {
  readonly mode: "direct-boot" | "byo-partial" | "byo-all";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export interface X68kFirmwareStatusSummary {
  readonly mode: "hle" | "byo-partial" | "byo-all";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function resolveMdRuntimeConfig(
  persisted: Partial<MdRuntimeConfig> | null | undefined,
): MdRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return {
      region: DEFAULT_MD_RUNTIME_CONFIG.region,
      padMode: DEFAULT_MD_RUNTIME_CONFIG.padMode,
      videoOptions: { ...DEFAULT_MD_VIDEO_OPTIONS },
    };
  }
  const region: MdRegion =
    persisted.region === "ntsc-u" || persisted.region === "ntsc-j" || persisted.region === "pal"
      ? persisted.region
      : "auto";
  const padMode: MdPadMode = persisted.padMode === "3button" ? "3button" : "6button";
  const deinterlace = persisted.videoOptions?.deinterlace === "bob" ? "bob" : "weave";
  const compositeBlend =
    typeof persisted.videoOptions?.compositeBlend === "boolean"
      ? persisted.videoOptions.compositeBlend
      : DEFAULT_MD_VIDEO_OPTIONS.compositeBlend;
  const spriteLimit =
    typeof persisted.videoOptions?.spriteLimit === "boolean"
      ? persisted.videoOptions.spriteLimit
      : DEFAULT_MD_VIDEO_OPTIONS.spriteLimit;
  const ym2612Ladder =
    typeof persisted.videoOptions?.ym2612Ladder === "boolean"
      ? persisted.videoOptions.ym2612Ladder
      : DEFAULT_MD_VIDEO_OPTIONS.ym2612Ladder;
  return {
    region,
    padMode,
    videoOptions: {
      deinterlace,
      compositeBlend,
      spriteLimit,
      ym2612Ladder,
    },
  };
}

export function mdBatterySaveFilename(mediaKey: string): string {
  return `${mediaKey}.srm`;
}

export function resolveSmsRuntimeConfig(
  persisted: Partial<SmsRuntimeConfig> | null | undefined,
): SmsRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return {
      profile: DEFAULT_SMS_RUNTIME_CONFIG.profile,
      videoOptions: { ...DEFAULT_SMS_VIDEO_OPTIONS },
    };
  }
  const rawProf = persisted.profile;
  const profile: SmsProfile =
    rawProf === "sms-ntsc" ||
    rawProf === "sms-pal" ||
    rawProf === "sms-japan-fm" ||
    rawProf === "game-gear" ||
    rawProf === "sg1000"
      ? rawProf
      : "auto";
  const rawFm = persisted.videoOptions?.fmSoundUnit;
  const fmSoundUnit: SmsFmMode = rawFm === "on" || rawFm === "off" ? rawFm : "auto";
  const spriteLimit =
    typeof persisted.videoOptions?.spriteLimit === "boolean"
      ? persisted.videoOptions.spriteLimit
      : DEFAULT_SMS_VIDEO_OPTIONS.spriteLimit;
  const ggLcdColorCorrection =
    typeof persisted.videoOptions?.ggLcdColorCorrection === "boolean"
      ? persisted.videoOptions.ggLcdColorCorrection
      : DEFAULT_SMS_VIDEO_OPTIONS.ggLcdColorCorrection;
  return {
    profile,
    videoOptions: {
      fmSoundUnit,
      spriteLimit,
      ggLcdColorCorrection,
    },
  };
}

export function formatSmsFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): SmsFirmwareStatusSummary {
  const loadedKeys = SMS_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length === 0) {
    return {
      mode: "direct-boot",
      badgeText: SMS_DIRECT_BOOT_DEFAULT_BADGE,
      noticeText:
        "Cartridges boot directly with zero proprietary BIOS shipped. Optional local BYO sms-bios and gg-bios images stay strictly in OPFS.",
      loadedKeys,
    };
  }
  if (loadedKeys.length === SMS_FIRMWARE_KEYS.length) {
    return {
      mode: "byo-all",
      badgeText: "BYO SMS & Game Gear BIOS Loaded (2/2)",
      noticeText:
        "Local BYO SMS BIOS and Game Gear BIOS are active in OPFS (strictly local, never uploaded). Clear slots below to return to Direct Cartridge Boot.",
      loadedKeys,
    };
  }
  const activeLabel = loadedKeys[0] === "sms-bios" ? "SMS BIOS" : "Game Gear BIOS";
  return {
    mode: "byo-partial",
    badgeText: `BYO ${activeLabel} Loaded (1/2) · Direct Boot Active for remaining model`,
    noticeText:
      "Optional local BYO BIOS images stay strictly in OPFS. Unpopulated slots boot cartridges directly without requiring a BIOS.",
    loadedKeys,
  };
}

export function smsBatterySaveFilename(mediaKey: string): string {
  return `${mediaKey}.sav`;
}

export function resolveX68kRuntimeConfig(
  persisted: Partial<X68kRuntimeConfig> | null | undefined,
): X68kRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return {
      ...DEFAULT_X68K_RUNTIME_CONFIG,
      videoOptions: { ...DEFAULT_X68K_VIDEO_OPTIONS },
    };
  }
  const profile: X68kMachineProfile =
    persisted.profile === "x68000-ace" || persisted.profile === "x68030"
      ? persisted.profile
      : "x68000-xvi";
  const rawRam = Number(persisted.ramMb);
  const ramMb = Number.isFinite(rawRam)
    ? Math.max(X68K_RAM_MIN_MB, Math.min(X68K_RAM_MAX_MB, Math.round(rawRam)))
    : DEFAULT_X68K_RUNTIME_CONFIG.ramMb;
  const scanlines =
    typeof persisted.scanlines === "boolean"
      ? persisted.scanlines
      : DEFAULT_X68K_RUNTIME_CONFIG.scanlines;
  const rawJoypad = persisted.joypadMode;
  const joypadMode: X68kJoypadMode =
    rawJoypad === "atari-2btn" || rawJoypad === "cyberstick" ? rawJoypad : "6-button";
  const vo = persisted.videoOptions;
  return {
    profile,
    ramMb,
    scanlines,
    joypadMode,
    videoOptions: {
      textEnabled:
        typeof vo?.textEnabled === "boolean"
          ? vo.textEnabled
          : DEFAULT_X68K_VIDEO_OPTIONS.textEnabled,
      gvramEnabled:
        typeof vo?.gvramEnabled === "boolean"
          ? vo.gvramEnabled
          : DEFAULT_X68K_VIDEO_OPTIONS.gvramEnabled,
      spritesEnabled:
        typeof vo?.spritesEnabled === "boolean"
          ? vo.spritesEnabled
          : DEFAULT_X68K_VIDEO_OPTIONS.spritesEnabled,
      bgEnabled:
        typeof vo?.bgEnabled === "boolean"
          ? vo.bgEnabled
          : DEFAULT_X68K_VIDEO_OPTIONS.bgEnabled,
      extendedSpriteLimit:
        typeof vo?.extendedSpriteLimit === "boolean"
          ? vo.extendedSpriteLimit
          : DEFAULT_X68K_VIDEO_OPTIONS.extendedSpriteLimit,
    },
  };
}

export function formatX68kFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): X68kFirmwareStatusSummary {
  const loadedKeys = X68K_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length === 0) {
    return {
      mode: "hle",
      badgeText: X68K_HLE_DEFAULT_BADGE,
      noticeText:
        "Clean-Room HLE IPL ($FF0000+) / TRAP #15 IOCS + embedded permissive JIS Kanji font run out of the box (zero proprietary ROMs shipped). Optional local BYO x68k-ipl (128 KiB), x68k-cgrom (768 KiB), and x68k-scsi (8 KiB) stay strictly in OPFS.",
      loadedKeys,
    };
  }
  if (loadedKeys.length === X68K_FIRMWARE_KEYS.length) {
    return {
      mode: "byo-all",
      badgeText: `BYO X68000 ROMs Loaded (${loadedKeys.length}/${X68K_FIRMWARE_KEYS.length})`,
      noticeText:
        "Local BYO X68000 IPL (128 KiB), CGROM (768 KiB), and SCSI Boot ROM (8 KiB) are active in OPFS (strictly local, never uploaded). Clear slots below to return to Clean-Room HLE IPL/IOCS + Embedded JIS Font.",
      loadedKeys,
    };
  }
  return {
    mode: "byo-partial",
    badgeText: `BYO X68000 ROMs Loaded (${loadedKeys.length}/${X68K_FIRMWARE_KEYS.length}) · Clean-Room HLE Active for remaining slots`,
    noticeText:
      "Optional local BYO X68000 ROMs override HLE cleanly per slot while unpopulated slots stay on Clean-Room HLE IPL/IOCS + Embedded JIS Font.",
    loadedKeys,
  };
}

export function x68kCowOverlayKey(hddFilename: string): string {
  return `x68k-hdd-${hddFilename}.wcov`;
}

export function resolveN64RuntimeConfig(
  persisted: Partial<N64RuntimeConfig> | null | undefined,
): N64RuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return {
      ...DEFAULT_N64_RUNTIME_CONFIG,
      controllerPaks: [...DEFAULT_N64_RUNTIME_CONFIG.controllerPaks] as N64ControllerPaks,
      videoOptions: { ...DEFAULT_N64_VIDEO_OPTIONS },
    };
  }
  const region: N64Region =
    persisted.region === "ntsc" || persisted.region === "pal" ? persisted.region : "auto";
  const rspMode: N64RspMode = persisted.rspMode === "hle" ? "hle" : "lle";
  const expansionPak =
    typeof persisted.expansionPak === "boolean"
      ? persisted.expansionPak
      : DEFAULT_N64_RUNTIME_CONFIG.expansionPak;
  const normPak = (raw: unknown): N64PakKind =>
    raw === "none" || raw === "rumble" ? raw : "mempak";
  const rawPaks = Array.isArray(persisted.controllerPaks)
    ? persisted.controllerPaks
    : DEFAULT_N64_RUNTIME_CONFIG.controllerPaks;
  const controllerPaks: N64ControllerPaks = [
    normPak(rawPaks[0]),
    normPak(rawPaks[1]),
    normPak(rawPaks[2]),
    normPak(rawPaks[3]),
  ];
  const rawScale = persisted.videoOptions?.internalScale;
  const internalScale: N643dScale =
    rawScale === 2 || rawScale === 3 || rawScale === 4 ? rawScale : 1;
  const rdpMode: N64RdpMode =
    persisted.videoOptions?.rdpMode === "hle" ? "hle" : "webgpu-lle";
  return {
    region,
    rspMode,
    expansionPak,
    controllerPaks,
    videoOptions: {
      internalScale,
      rdpMode,
      viAaDivot:
        typeof persisted.videoOptions?.viAaDivot === "boolean"
          ? persisted.videoOptions.viAaDivot
          : DEFAULT_N64_VIDEO_OPTIONS.viAaDivot,
      viGamma:
        typeof persisted.videoOptions?.viGamma === "boolean"
          ? persisted.videoOptions.viGamma
          : DEFAULT_N64_VIDEO_OPTIONS.viGamma,
      widescreen16x9:
        typeof persisted.videoOptions?.widescreen16x9 === "boolean"
          ? persisted.videoOptions.widescreen16x9
          : DEFAULT_N64_VIDEO_OPTIONS.widescreen16x9,
    },
  };
}

export function n64SaveFilename(mediaKey: string): string {
  return `${mediaKey}.sav`;
}

export function n64MempakFilename(portIndex: number): string {
  const clamped = Math.max(0, Math.min(3, Math.trunc(portIndex)));
  return `n64-mempak-p${clamped + 1}.mpk`;
}

/**
 * Locked Local Native Server `set_config` JSON payload keys for Nintendo 64 runtime controls,
 * matching `crates/host/server/src/session.rs::op_set_config`.
 */
export interface N64ServerConfigPatch {
  readonly n64RspMode?: N64RspMode;
  readonly n64RdpMode?: N64RdpMode;
  readonly n64ExpansionPak?: boolean;
  readonly n64Region?: N64Region;
  readonly viAaDivot?: boolean;
  readonly viGamma?: boolean;
  readonly widescreen16x9?: boolean;
  readonly controllerPaks?: [N64PakKind, N64PakKind, N64PakKind, N64PakKind];
  readonly internalScale?: N643dScale;
}

export function buildN64VideoOptionsServerPatch(
  options: N64VideoOptions,
): Record<string, unknown> {
  return {
    n64RdpMode: options.rdpMode,
    internalScale: options.internalScale,
    viAaDivot: Boolean(options.viAaDivot),
    viGamma: Boolean(options.viGamma),
    widescreen16x9: Boolean(options.widescreen16x9),
  };
}

export function buildN64ServerConfigPayload(config: N64RuntimeConfig): Record<string, unknown> {
  return {
    n64RspMode: config.rspMode,
    n64RdpMode: config.videoOptions.rdpMode,
    n64ExpansionPak: Boolean(config.expansionPak),
    n64Region: config.region,
    viAaDivot: Boolean(config.videoOptions.viAaDivot),
    viGamma: Boolean(config.videoOptions.viGamma),
    widescreen16x9: Boolean(config.videoOptions.widescreen16x9),
    controllerPaks: [...config.controllerPaks],
    internalScale: config.videoOptions.internalScale,
  };
}

export const DC_CONFIG_STORAGE_KEY = "dc-config";

export function resolveDcRuntimeConfig(
  persisted: Partial<DcRuntimeConfig> | null | undefined,
): DcRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return {
      ...DEFAULT_DC_RUNTIME_CONFIG,
      maplePorts: [...DEFAULT_DC_RUNTIME_CONFIG.maplePorts] as DcMaplePorts,
      videoOptions: { ...DEFAULT_DC_VIDEO_OPTIONS },
    };
  }
  const region: DcRegion =
    persisted.region === "ntsc-u" || persisted.region === "ntsc-j" || persisted.region === "pal"
      ? persisted.region
      : "auto";
  const cable: DcCableKind =
    persisted.cable === "rgb" || persisted.cable === "composite" ? persisted.cable : "vga";
  const normSlot = (s: unknown): DcMapleSlotKind =>
    s === "vmu-only" || s === "rumble-only" || s === "none" ? s : "vmu-rumble";
  const rawPorts = Array.isArray(persisted.maplePorts) ? persisted.maplePorts : [];
  const maplePorts: DcMaplePorts = [
    normSlot(rawPorts[0]),
    normSlot(rawPorts[1]),
    normSlot(rawPorts[2]),
    normSlot(rawPorts[3]),
  ];
  const rawScale = persisted.videoOptions?.internalScale;
  const internalScale: Dc3dScale =
    rawScale === 2 || rawScale === 3 || rawScale === 4 ? rawScale : 1;
  return {
    region,
    cable,
    maplePorts,
    videoOptions: {
      internalScale,
      oitEnabled:
        typeof persisted.videoOptions?.oitEnabled === "boolean"
          ? persisted.videoOptions.oitEnabled
          : DEFAULT_DC_VIDEO_OPTIONS.oitEnabled,
      modifierVolumes:
        typeof persisted.videoOptions?.modifierVolumes === "boolean"
          ? persisted.videoOptions.modifierVolumes
          : DEFAULT_DC_VIDEO_OPTIONS.modifierVolumes,
      widescreen16x9:
        typeof persisted.videoOptions?.widescreen16x9 === "boolean"
          ? persisted.videoOptions.widescreen16x9
          : DEFAULT_DC_VIDEO_OPTIONS.widescreen16x9,
      showVmuLcd:
        typeof persisted.videoOptions?.showVmuLcd === "boolean"
          ? persisted.videoOptions.showVmuLcd
          : DEFAULT_DC_VIDEO_OPTIONS.showVmuLcd,
    },
  };
}

export function dcVmuFilename(portIndex: number): string {
  const clamped = Math.max(0, Math.min(3, Math.trunc(portIndex)));
  const portLetter = ["a", "b", "c", "d"][clamped] ?? "a";
  return `dc-vmu-${portLetter}1.vmu`;
}

/**
 * Returns true ONLY for Dreamcast (`dc`), where auxiliary `display_id = 1` (`48x32` VMU LCD)
 * renders onto the dedicated VMU bezel canvas rather than stacking onto the primary Local Server
 * canvas (preserving NDS bottom-screen `display_id = 1` stacking on Local Server).
 */
export function shouldRouteServerDisplay1ToVmuCanvas(systemSlug: SystemSlug): boolean {
  return systemSlug === "dc";
}

/**
 * Returns true only for primary display frames (`displayId === 0`) so auxiliary `display_id = 1`
 * Tier-A frames (e.g. `48x32` Dreamcast VMU LCD) never overwrite the `d0` `runtimeModeLabel` HUD badge.
 */
export function shouldUpdateServerHudRuntimeModeForDisplay(displayId: number): boolean {
  return displayId === 0;
}

/**
 * Resolves the OPFS `saves/` key used by `performBatteryFlush` so Dreamcast `VMU_A1` persists
 * consistently to `dc-vmu-a1.vmu` instead of splitting into `${mediaKey}.sav`.
 */
export function resolveBatteryFlushFilename(systemSlug: SystemSlug, mediaKey: string): string {
  if (systemSlug === "snes") return snesBatterySaveFilename(mediaKey);
  if (systemSlug === "gb") return gbBatterySaveFilename(mediaKey);
  if (systemSlug === "pce") return pceBramSaveFilename(mediaKey);
  if (systemSlug === "md") return mdBatterySaveFilename(mediaKey);
  if (systemSlug === "sms") return smsBatterySaveFilename(mediaKey);
  if (systemSlug === "dc") return dcVmuFilename(0);
  if (systemSlug === "saturn") return saturnInternalBupFilename();
  if (systemSlug === "32x") return sega32xBatterySaveFilename(mediaKey);
  if (systemSlug === "neogeo") return neogeoMemcardFilename();
  if (systemSlug === "cps") return cpsEepromFilename(mediaKey);
  if (systemSlug === "ws") return wsSramFilename(mediaKey);
  if (systemSlug === "ngp") return ngpFlashFilename(mediaKey);
  if (systemSlug === "vb") return vbSramFilename(mediaKey);
  if (systemSlug === "fmtowns") return fmtownsCmosFilename();
  if (systemSlug === "mcd") return mcdInternalBramFilename();
  if (systemSlug === "c64") return c64EasyFlashSaveFilename(mediaKey);
  if (systemSlug === "coleco") return colecoSaveFilename(mediaKey);
  if (systemSlug === "atari") return atariHscNvramFilename();
  if (systemSlug === "lynx") return lynxEepromFilename(mediaKey);
  return `${mediaKey}.sav`;
}

/**
 * Returns whether mounting a primary ROM/disc should load a per-game `${mediaKey}.sav` via
 * `loadBattery`. Dreamcast uses global per-port VMU files (`dc-vmu-a1..d1.vmu`), Saturn uses
 * global Backup RAM files (`saturn-bup-int.sav` / `saturn-bup-cart.sav`), Neo Geo uses
 * global Memory Card / MVS NVRAM files (`neogeo-memcard.mem` / `neogeo-mvs-nvram.nv`),
 * FM Towns uses global 8 KiB CMOS RAM (`fmtowns-cmos.sav`), Mega-CD uses global
 * Internal/Cart BRAM files (`mcd-bram-int.brm` / `mcd-bram-cart.brm`), and Atari uses global
 * 4 KiB High Score Cart NVRAM (`atari-hsc.nv`) loaded at boot plus per-game SaveKey EEPROM on Slot 2.
 */
export function shouldLoadPerGameBatteryFileOnMediaMount(systemSlug: SystemSlug): boolean {
  return (
    systemSlug !== "dc" &&
    systemSlug !== "saturn" &&
    systemSlug !== "neogeo" &&
    systemSlug !== "dos" &&
    systemSlug !== "fmtowns" &&
    systemSlug !== "mcd" &&
    systemSlug !== "c64" &&
    systemSlug !== "amiga" &&
    systemSlug !== "atari"
  );
}

export const SATURN_CONFIG_STORAGE_KEY = "wasmulator.saturn.config.v1";
export const SEGA32X_CONFIG_STORAGE_KEY = "wasmulator.32x.config.v1";

export function saturnInternalBupFilename(): string {
  return "saturn-bup-int.sav";
}

export function saturnCartBupFilename(): string {
  return "saturn-bup-cart.sav";
}

const SATURN_BUP_MAGIC_BYTES = new TextEncoder().encode("BackUpRam Format");

/**
 * Returns `true` when a persisted Sega Saturn Backup RAM buffer contains non-empty user save
 * data beyond the standard 64-byte `"BackUpRam Format"` block-0 header (all-zero or freshly
 * formatted blank images return `false`).
 */
export function hasSaturnBackupRamUserData(bytes: Uint8Array | null | undefined): boolean {
  if (!bytes || bytes.byteLength === 0) return false;
  let anyNonZero = false;
  for (let i = 0; i < bytes.byteLength; i++) {
    if (bytes[i] !== 0) {
      anyNonZero = true;
      break;
    }
  }
  if (!anyNonZero) return false;

  // Check whether bytes 0..min(64, len) match the repeated 16-byte "BackUpRam Format" header
  // (zero-padded if shorter) and every byte after offset 64 is zero.
  const hdrLen = Math.min(64, bytes.byteLength);
  let matchesStandardBlankHeader = hdrLen >= SATURN_BUP_MAGIC_BYTES.length;
  if (matchesStandardBlankHeader) {
    for (let i = 0; i < hdrLen; i++) {
      const expected = SATURN_BUP_MAGIC_BYTES[i % SATURN_BUP_MAGIC_BYTES.length]!;
      if (bytes[i] !== expected && bytes[i] !== 0) {
        matchesStandardBlankHeader = false;
        break;
      }
    }
  }
  if (!matchesStandardBlankHeader) {
    return true;
  }
  for (let i = 64; i < bytes.byteLength; i++) {
    if (bytes[i] !== 0) return true;
  }
  return false;
}

/**
 * Determines whether persisted OPFS `saturn-bup-cart.sav` bytes should be auto-mounted into
 * `SATURN_MEDIA_SLOT.BUP_CART` (slot 2) at Saturn boot.
 * Only mounts when `cartSlot` is explicitly `"bup-512k"` or `"bup-4m"` so `cartSlot="auto"`
 * (and RAM/ROM/None slots) are NEVER hijacked away from 1/4 MiB Extended RAM Cart titles!
 */
export function shouldAutoMountSaturnCartBackupRam(
  cartSlot: SaturnCartSlot,
  persistedBytes: Uint8Array | null | undefined,
): boolean {
  if (!persistedBytes || persistedBytes.byteLength === 0) return false;
  return cartSlot === "bup-512k" || cartSlot === "bup-4m";
}

/**
 * Determines whether a flushed `SATURN_MEDIA_SLOT.BUP_CART` buffer should be persisted to OPFS
 * `saturn-bup-cart.sav`: skips writing blank/formatted buffers when the user is not explicitly
 * on a Backup Memory Cart slot.
 */
export function shouldPersistSaturnCartBackupRam(
  cartSlot: SaturnCartSlot,
  bytes: Uint8Array | null | undefined,
): boolean {
  if (!bytes || bytes.byteLength === 0) return false;
  if (cartSlot === "bup-512k" || cartSlot === "bup-4m") return true;
  return hasSaturnBackupRamUserData(bytes);
}

export function sega32xBatterySaveFilename(mediaKey: string): string {
  return `${mediaKey}.srm`;
}

export interface InitialSaturnBupSlotEntry {
  readonly slotId: number;
  readonly name: string;
  readonly sizeBytes: number;
  readonly writable: true;
  readonly dirty: false;
  readonly opfsKey: string;
}

/**
 * Builds the initial Sega Saturn Internal (32 KiB) & Cart Backup RAM slot entries
 * (`saturn-bup-int.sav` / `saturn-bup-cart.sav`) so first-boot writes flush to OPFS cleanly.
 */
export function createInitialSaturnBupSlotEntries(
  persistedSizes?: ReadonlyMap<number, number>,
): InitialSaturnBupSlotEntry[] {
  return [
    {
      slotId: SATURN_MEDIA_SLOT.BUP_INTERNAL,
      name: saturnInternalBupFilename(),
      sizeBytes: persistedSizes?.get(SATURN_MEDIA_SLOT.BUP_INTERNAL) ?? SATURN_BUP_INT_SIZE_BYTES,
      writable: true,
      dirty: false,
      opfsKey: saturnInternalBupFilename(),
    },
    {
      slotId: SATURN_MEDIA_SLOT.BUP_CART,
      name: saturnCartBupFilename(),
      sizeBytes: persistedSizes?.get(SATURN_MEDIA_SLOT.BUP_CART) ?? SATURN_BUP_CART_512K_BYTES,
      writable: true,
      dirty: false,
      opfsKey: saturnCartBupFilename(),
    },
  ];
}

export function resolveSaturnRuntimeConfig(
  persisted: Partial<SaturnRuntimeConfig> | null | undefined,
): SaturnRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return {
      ...DEFAULT_SATURN_RUNTIME_CONFIG,
      videoOptions: { ...DEFAULT_SATURN_VIDEO_OPTIONS },
    };
  }
  const region: SaturnRegion =
    persisted.region === "ntsc-j" || persisted.region === "ntsc-u" || persisted.region === "pal"
      ? persisted.region
      : "auto";
  const rawCart = persisted.cartSlot;
  const cartSlot: SaturnCartSlot =
    rawCart === "none" ||
    rawCart === "ram-1m" ||
    rawCart === "ram-4m" ||
    rawCart === "bup-512k" ||
    rawCart === "bup-4m" ||
    rawCart === "rom"
      ? rawCart
      : "auto";
  const padMode: SaturnPadMode =
    persisted.padMode === "3d-pad" ? "3d-pad" : "standard-6btn";
  const useWasmJit =
    typeof persisted.useWasmJit === "boolean"
      ? persisted.useWasmJit
      : DEFAULT_SATURN_RUNTIME_CONFIG.useWasmJit;
  const rawScale = persisted.videoOptions?.internalScale;
  const internalScale: Saturn3dScale =
    rawScale === 2 || rawScale === 3 || rawScale === 4 ? rawScale : 1;
  const meshSmoothAlpha =
    typeof persisted.videoOptions?.meshSmoothAlpha === "boolean"
      ? persisted.videoOptions.meshSmoothAlpha
      : DEFAULT_SATURN_VIDEO_OPTIONS.meshSmoothAlpha;
  const deinterlace: SaturnDeinterlaceMode =
    persisted.videoOptions?.deinterlace === "bob" ? "bob" : "weave";
  return {
    region,
    cartSlot,
    padMode,
    useWasmJit,
    videoOptions: {
      internalScale,
      meshSmoothAlpha,
      deinterlace,
    },
  };
}

export interface SaturnServerConfigPatch {
  saturnRegion?: SaturnRegion;
  saturnCartSlot?: SaturnCartSlot;
  saturnPadMode?: SaturnPadMode;
  saturnMeshSmoothAlpha?: boolean;
  saturnDeinterlace?: SaturnDeinterlaceMode;
  useWasmJit?: boolean;
  internalScale?: Saturn3dScale;
}

export function buildSaturnVideoOptionsServerPatch(
  options: SaturnVideoOptions,
): SaturnServerConfigPatch & Record<string, unknown> {
  return {
    saturnMeshSmoothAlpha: Boolean(options.meshSmoothAlpha),
    saturnDeinterlace: options.deinterlace,
    internalScale: options.internalScale,
  };
}

export function buildSaturnServerConfigPayload(
  config: SaturnRuntimeConfig,
): SaturnServerConfigPatch & Record<string, unknown> {
  return {
    saturnRegion: config.region,
    saturnCartSlot: config.cartSlot,
    saturnPadMode: config.padMode,
    saturnMeshSmoothAlpha: Boolean(config.videoOptions.meshSmoothAlpha),
    saturnDeinterlace: config.videoOptions.deinterlace,
    useWasmJit: Boolean(config.useWasmJit),
    internalScale: config.videoOptions.internalScale,
  };
}

export function resolveSega32xRuntimeConfig(
  persisted: Partial<Sega32xRuntimeConfig> | null | undefined,
): Sega32xRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return {
      ...DEFAULT_SEGA32X_RUNTIME_CONFIG,
      videoOptions: { ...DEFAULT_SEGA32X_VIDEO_OPTIONS },
    };
  }
  const region: Sega32xRegion =
    persisted.region === "ntsc-u" || persisted.region === "ntsc-j" || persisted.region === "pal"
      ? persisted.region
      : "auto";
  const padMode: Sega32xPadMode =
    persisted.padMode === "3button" ? "3button" : "6button";
  const useWasmJit =
    typeof persisted.useWasmJit === "boolean"
      ? persisted.useWasmJit
      : DEFAULT_SEGA32X_RUNTIME_CONFIG.useWasmJit;
  const compositeBlend =
    typeof persisted.videoOptions?.compositeBlend === "boolean"
      ? persisted.videoOptions.compositeBlend
      : DEFAULT_SEGA32X_VIDEO_OPTIONS.compositeBlend;
  return {
    region,
    padMode,
    useWasmJit,
    videoOptions: { compositeBlend },
  };
}

export interface Sega32xServerConfigPatch {
  sega32xRegion?: Sega32xRegion;
  sega32xPadMode?: Sega32xPadMode;
  sega32xCompositeBlend?: boolean;
  useWasmJit?: boolean;
}

export function buildSega32xVideoOptionsServerPatch(
  options: Sega32xVideoOptions,
): Sega32xServerConfigPatch & Record<string, unknown> {
  return {
    sega32xCompositeBlend: Boolean(options.compositeBlend),
  };
}

export function buildSega32xServerConfigPayload(
  config: Sega32xRuntimeConfig,
): Sega32xServerConfigPatch & Record<string, unknown> {
  return {
    sega32xRegion: config.region,
    sega32xPadMode: config.padMode,
    sega32xCompositeBlend: Boolean(config.videoOptions.compositeBlend),
    useWasmJit: Boolean(config.useWasmJit),
  };
}

export const NEOGEO_CONFIG_STORAGE_KEY = "wasmulator.neogeo.config.v1";
export const CPS_CONFIG_STORAGE_KEY = "wasmulator.cps.config.v1";
export const CPS_DIRECT_BOOT_BADGE =
  "Direct Arcade ROM Execution Active (Zero BIOS, Zero XOR Keys, Clean-Room HLE QSound)";

export const LEGACY_NEOGEO_NVRAM_FILENAME = "neogeo-mvs-nvram.sav";

export function neogeoMemcardFilename(): string {
  return "neogeo-memcard.mem";
}

export function neogeoNvramFilename(): string {
  return "neogeo-mvs-nvram.nv";
}

/**
 * Reads persisted 64 KiB Neo Geo MVS Backup NVRAM from OPFS `"saves"`, preferring the
 * host-aligned `.nv` key (`neogeo-mvs-nvram.nv`) with seamless fallback to the legacy
 * `neogeo-mvs-nvram.sav` filename so existing OPFS saves never break.
 */
export async function readPersistedNeoGeoNvram(
  store: { readBytes(bucket: "saves", key: string): Promise<Uint8Array | null> },
): Promise<Uint8Array | null> {
  return (
    (await store.readBytes("saves", neogeoNvramFilename())) ??
    (await store.readBytes("saves", LEGACY_NEOGEO_NVRAM_FILENAME))
  );
}

/** Formats an 8-bit hardware DIP switch value as uppercase hex (`0x00`..`0xFF`). */
export function formatDipSwitchHex(value: number): string {
  const byte = Math.max(0, Math.min(255, Math.trunc(Number(value) || 0))) & 0xff;
  return `0x${byte.toString(16).toUpperCase().padStart(2, "0")}`;
}

/**
 * Parses an 8-bit DIP switch user input accepting hex (`0x55`, `$55`, `FF`), decimal (`0`..`255`),
 * or numeric values, clamping cleanly to `0..255` and returning `fallback & 0xFF` on invalid text.
 */
export function parseDipSwitchByte(raw: string | number, fallback: number): number {
  const fb = Math.max(0, Math.min(255, Math.trunc(Number(fallback) || 0))) & 0xff;
  if (typeof raw === "number") {
    return Number.isFinite(raw) ? Math.max(0, Math.min(255, Math.trunc(raw))) : fb;
  }
  const trimmed = String(raw ?? "").trim();
  if (!trimmed) return fb;
  let parsed: number;
  if (/^0[xX][0-9a-fA-F]+$/.test(trimmed)) {
    parsed = Number.parseInt(trimmed.slice(2), 16);
  } else if (/^\$[0-9a-fA-F]+$/.test(trimmed)) {
    parsed = Number.parseInt(trimmed.slice(1), 16);
  } else if (/^[0-9a-fA-F]{1,2}$/.test(trimmed) && /[a-fA-F]/.test(trimmed)) {
    parsed = Number.parseInt(trimmed, 16);
  } else if (/^[+-]?\d+$/.test(trimmed)) {
    parsed = Number.parseInt(trimmed, 10);
  } else {
    return fb;
  }
  if (!Number.isFinite(parsed)) return fb;
  return Math.max(0, Math.min(255, Math.trunc(parsed)));
}

export function cpsEepromFilename(mediaKey: string): string {
  return `${mediaKey}.eep`;
}

export interface InitialNeoGeoSaveSlotEntry {
  readonly slotId: number;
  readonly name: string;
  readonly sizeBytes: number;
  readonly writable: true;
  readonly dirty: false;
  readonly opfsKey: string;
}

export function createInitialNeoGeoSaveSlotEntries(
  persistedSizes?: ReadonlyMap<number, number>,
): InitialNeoGeoSaveSlotEntry[] {
  return [
    {
      slotId: NEOGEO_MEDIA_SLOT.MEMCARD,
      name: neogeoMemcardFilename(),
      sizeBytes: persistedSizes?.get(NEOGEO_MEDIA_SLOT.MEMCARD) ?? NEOGEO_MEMCARD_SIZE_BYTES,
      writable: true,
      dirty: false,
      opfsKey: neogeoMemcardFilename(),
    },
    {
      slotId: NEOGEO_MEDIA_SLOT.NVRAM,
      name: neogeoNvramFilename(),
      sizeBytes: persistedSizes?.get(NEOGEO_MEDIA_SLOT.NVRAM) ?? NEOGEO_MVS_NVRAM_SIZE_BYTES,
      writable: true,
      dirty: false,
      opfsKey: neogeoNvramFilename(),
    },
  ];
}

export function createInitialCpsEepromSlotEntry(
  mediaKey: string,
  persistedSize?: number,
): InitialNeoGeoSaveSlotEntry {
  const filename = cpsEepromFilename(mediaKey);
  return {
    slotId: CPS_MEDIA_SLOT.EEPROM,
    name: filename,
    sizeBytes: persistedSize ?? CPS_EEPROM_SIZE_BYTES,
    writable: true,
    dirty: false,
    opfsKey: filename,
  };
}

export function resolveNeoGeoRuntimeConfig(
  persisted: Partial<NeoGeoRuntimeConfig> | null | undefined,
): NeoGeoRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return { ...DEFAULT_NEOGEO_RUNTIME_CONFIG };
  }
  const machineMode: NeoGeoMachineMode = persisted.machineMode === "mvs" ? "mvs" : "aes";
  const region: NeoGeoRegion =
    persisted.region === "jp" || persisted.region === "eu" ? persisted.region : "us";
  const cropOverscan =
    typeof persisted.cropOverscan === "boolean"
      ? persisted.cropOverscan
      : DEFAULT_NEOGEO_RUNTIME_CONFIG.cropOverscan;
  const spriteLimit =
    typeof persisted.spriteLimit === "boolean"
      ? persisted.spriteLimit
      : DEFAULT_NEOGEO_RUNTIME_CONFIG.spriteLimit;
  const biosMode: NeoGeoBiosMode =
    persisted.biosMode === "hle" || persisted.biosMode === "bios" ? persisted.biosMode : "auto";
  const rawDip = Number(persisted.dipSwitches);
  const dipSwitches = Number.isFinite(rawDip)
    ? Math.max(0, Math.min(255, Math.trunc(rawDip)))
    : DEFAULT_NEOGEO_RUNTIME_CONFIG.dipSwitches;
  return {
    machineMode,
    region,
    cropOverscan,
    spriteLimit,
    biosMode,
    dipSwitches,
  };
}

export interface NeoGeoServerConfigPatch {
  neogeoMachineMode?: NeoGeoMachineMode;
  neogeoRegion?: NeoGeoRegion;
  neogeoCropOverscan?: boolean;
  neogeoSpriteLimit?: boolean;
  neogeoBiosMode?: NeoGeoBiosMode;
  neogeoDipSwitches?: number;
}

export function buildNeoGeoServerConfigPayload(
  config: NeoGeoRuntimeConfig,
): NeoGeoServerConfigPatch & Record<string, unknown> {
  return {
    neogeoMachineMode: config.machineMode,
    neogeoRegion: config.region,
    neogeoCropOverscan: Boolean(config.cropOverscan),
    neogeoSpriteLimit: Boolean(config.spriteLimit),
    neogeoBiosMode: config.biosMode,
    neogeoDipSwitches: config.dipSwitches & 0xff,
  };
}

export function resolveCpsRuntimeConfig(
  persisted: Partial<CpsRuntimeConfig> | null | undefined,
): CpsRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return { ...DEFAULT_CPS_RUNTIME_CONFIG };
  }
  const board: CpsBoardProfile =
    persisted.board === "cps1" ||
    persisted.board === "cps1-qsound" ||
    persisted.board === "cps2"
      ? persisted.board
      : "auto";
  const rotation: CpsRotation =
    persisted.rotation === "tate-cw" || persisted.rotation === "tate-ccw"
      ? persisted.rotation
      : "normal";
  const tateRotateControls =
    typeof persisted.tateRotateControls === "boolean"
      ? persisted.tateRotateControls
      : DEFAULT_CPS_RUNTIME_CONFIG.tateRotateControls;
  const players: CpsPlayers = persisted.players === 4 ? 4 : 2;
  const region: CpsRegion =
    persisted.region === "jp" || persisted.region === "eu" ? persisted.region : "us";
  const qsoundEcho =
    typeof persisted.qsoundEcho === "boolean"
      ? persisted.qsoundEcho
      : DEFAULT_CPS_RUNTIME_CONFIG.qsoundEcho;
  const normDip = (raw: unknown, fallback: number): number => {
    const n = Number(raw);
    return Number.isFinite(n) ? Math.max(0, Math.min(255, Math.trunc(n))) : fallback;
  };
  return {
    board,
    rotation,
    tateRotateControls,
    players,
    region,
    qsoundEcho,
    dipA: normDip(persisted.dipA, DEFAULT_CPS_RUNTIME_CONFIG.dipA),
    dipB: normDip(persisted.dipB, DEFAULT_CPS_RUNTIME_CONFIG.dipB),
    dipC: normDip(persisted.dipC, DEFAULT_CPS_RUNTIME_CONFIG.dipC),
  };
}

export interface CpsServerConfigPatch {
  cpsBoard?: CpsBoardProfile;
  cpsRotation?: CpsRotation;
  cpsTateRotateControls?: boolean;
  cpsPlayers?: CpsPlayers;
  cpsRegion?: CpsRegion;
  cpsQsoundEcho?: boolean;
  cpsDipA?: number;
  cpsDipB?: number;
  cpsDipC?: number;
}

export function buildCpsServerConfigPayload(
  config: CpsRuntimeConfig,
): CpsServerConfigPatch & Record<string, unknown> {
  return {
    cpsBoard: config.board,
    cpsRotation: config.rotation,
    cpsTateRotateControls: Boolean(config.tateRotateControls),
    cpsPlayers: config.players,
    cpsRegion: config.region,
    cpsQsoundEcho: Boolean(config.qsoundEcho),
    cpsDipA: config.dipA & 0xff,
    cpsDipB: config.dipB & 0xff,
    cpsDipC: config.dipC & 0xff,
  };
}

export const WS_CONFIG_STORAGE_KEY = "wasmulator.ws.config.v1";
export const NGP_CONFIG_STORAGE_KEY = "wasmulator.ngp.config.v1";
export const VB_CONFIG_STORAGE_KEY = "wasmulator.vb.config.v1";
export const DOS_CONFIG_STORAGE_KEY = "wasmulator.dos.config.v1";
export const FMTOWNS_CONFIG_STORAGE_KEY = "wasmulator.fmtowns.config.v1";
export const MCD_CONFIG_STORAGE_KEY = "wasmulator.mcd.config.v1";
export const C64_CONFIG_STORAGE_KEY = "wasmulator.c64.config.v1";
export const AMIGA_CONFIG_STORAGE_KEY = "wasmulator.amiga.config.v1";
export const COLECO_CONFIG_STORAGE_KEY = "wasmulator.coleco.config.v1";
export const ATARI_CONFIG_STORAGE_KEY = "wasmulator.atari.config.v1";
export const LYNX_CONFIG_STORAGE_KEY = "wasmulator.lynx.config.v1";
export const VB_DIRECT_BOOT_BADGE =
  "Direct Cartridge Boot Active (No BIOS Required)";

export function colecoSaveFilename(mediaKey: string): string {
  return `${mediaKey}.eep`;
}

export function atariHscNvramFilename(): string {
  return "atari-hsc.nv";
}

export function atariSaveKeyEepromFilename(mediaKey: string): string {
  return `${mediaKey}.eep`;
}

export function lynxEepromFilename(mediaKey: string): string {
  return `${mediaKey}.eep`;
}

export function createInitialAtariHscSlotEntry(
  persistedSize?: number,
): InitialSaturnBupSlotEntry {
  return {
    slotId: ATARI_MEDIA_SLOT.HSC_NVRAM,
    name: atariHscNvramFilename(),
    sizeBytes: persistedSize ?? ATARI_HSC_NVRAM_SIZE_BYTES,
    writable: true,
    dirty: false,
    opfsKey: atariHscNvramFilename(),
  };
}

export function createInitialAtariSaveKeySlotEntry(
  mediaKey: string,
  persistedSize?: number,
): InitialSaturnBupSlotEntry {
  const filename = atariSaveKeyEepromFilename(mediaKey);
  return {
    slotId: ATARI_MEDIA_SLOT.SAVEKEY_EEPROM,
    name: filename,
    sizeBytes: persistedSize ?? ATARI_SAVEKEY_EEPROM_SIZE_BYTES,
    writable: true,
    dirty: false,
    opfsKey: filename,
  };
}

export function resolveColecoRuntimeConfig(
  persisted: Partial<ColecoRuntimeConfig> | null | undefined,
): ColecoRuntimeConfig {
  return normalizeColecoRuntimeConfig(persisted ?? DEFAULT_COLECO_RUNTIME_CONFIG);
}

export function resolveAtariRuntimeConfig(
  persisted: Partial<AtariRuntimeConfig> | null | undefined,
): AtariRuntimeConfig {
  return normalizeAtariRuntimeConfig(persisted ?? DEFAULT_ATARI_RUNTIME_CONFIG);
}

export function resolveLynxRuntimeConfig(
  persisted: Partial<LynxRuntimeConfig> | null | undefined,
): LynxRuntimeConfig {
  return normalizeLynxRuntimeConfig(persisted ?? DEFAULT_LYNX_RUNTIME_CONFIG);
}

export function c64EasyFlashSaveFilename(mediaKey: string): string {
  return `${mediaKey}.ef`;
}

/**
 * Returns `true` when engaging Pointer Lock on Commodore 64 should auto-enable `c64Config.mouse1351`
 * so relative pointer motion and buttons work immediately instead of being silently dropped.
 */
export function shouldAutoEnableC64Mouse1351OnPointerLock(
  systemSlug: SystemSlug,
  lock: boolean,
  c64Config: Pick<C64RuntimeConfig, "mouse1351">,
): boolean {
  return systemSlug === "c64" && lock && !c64Config.mouse1351;
}

/**
 * Resolves the mounted media slot ID for a Local Native Server library boot (`op_load_system`),
 * preferring the server-reported `mountedSlotId` when present and falling back to headerless
 * filename slot routing instead of hardcoding slot `0`.
 */
export function resolveServerLibraryMountedSlotId(
  systemSlug: SystemSlug,
  filename: string,
  serverMountedSlotId?: number,
): number {
  if (
    typeof serverMountedSlotId === "number" &&
    Number.isInteger(serverMountedSlotId) &&
    serverMountedSlotId >= 0
  ) {
    return serverMountedSlotId;
  }
  return detectMediaSlotForFilename(systemSlug, filename);
}

/**
 * Returns whether mounting a writable media slot should acquire an independent OPFS tab lock
 * separate from the primary session lock (`currentMediaKey`). CoW HDD slots manage dedicated
 * overlay locks via `CowOverlayPersistenceStore`, and C64 EasyFlash shares the primary session
 * lock (`currentMediaKey`) to avoid acquiring dual tab locks for the same cartridge.
 */
export function shouldAcquireSeparateSlotLock(
  slug: SystemSlug,
  slotId: number,
  opfsKey: string,
  currentMediaKey: string,
): boolean {
  if (opfsKey === currentMediaKey) return false;
  if (
    (slug === "x68k" && slotId === X68K_MEDIA_SLOT.HDD0) ||
    (slug === "pc98" && slotId === PC98_MEDIA_SLOT.HDD0) ||
    (slug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C) ||
    (slug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0) ||
    (slug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0) ||
    (slug === "c64" && slotId === C64_MEDIA_SLOT.EASYFLASH)
  ) {
    return false;
  }
  return true;
}

export function resolveC64RuntimeConfig(
  persisted: Partial<C64RuntimeConfig> | null | undefined,
): C64RuntimeConfig {
  return normalizeC64RuntimeConfig(persisted ?? DEFAULT_C64_RUNTIME_CONFIG);
}

export function resolveAmigaRuntimeConfig(
  persisted: Partial<AmigaRuntimeConfig> | null | undefined,
): AmigaRuntimeConfig {
  return normalizeAmigaRuntimeConfig(persisted ?? DEFAULT_AMIGA_RUNTIME_CONFIG);
}

export function formatAmigaCowStatsSummary(stats: AmigaCowStats | null | undefined): string {
  if (!stats || !stats.mounted) {
    return "No HDF0: HDD mounted";
  }
  const kb = (stats.totalOverlayBytes / 1024).toFixed(1);
  const baseMb = (stats.baseSizeBytes / (1024 * 1024)).toFixed(1);
  return `${stats.dirtyBlocks} dirty blk · ${kb} KiB overlay (base ${baseMb} MiB)`;
}

export function fmtownsCmosFilename(): string {
  return "fmtowns-cmos.sav";
}

export function mcdInternalBramFilename(): string {
  return "mcd-bram-int.brm";
}

export function mcdCartBramFilename(): string {
  return "mcd-bram-cart.brm";
}

export function createInitialFmTownsCmosSlotEntry(
  persistedSize?: number,
): InitialSaturnBupSlotEntry {
  return {
    slotId: FMTOWNS_MEDIA_SLOT.CMOS,
    name: fmtownsCmosFilename(),
    sizeBytes: persistedSize ?? FMTOWNS_CMOS_SIZE_BYTES,
    writable: true,
    dirty: false,
    opfsKey: fmtownsCmosFilename(),
  };
}

export function createInitialMcdBramSlotEntries(
  persistedSizes?: ReadonlyMap<number, number>,
): InitialSaturnBupSlotEntry[] {
  return [
    {
      slotId: MCD_MEDIA_SLOT.BRAM_INTERNAL,
      name: mcdInternalBramFilename(),
      sizeBytes: persistedSizes?.get(MCD_MEDIA_SLOT.BRAM_INTERNAL) ?? MCD_BRAM_INT_SIZE_BYTES,
      writable: true,
      dirty: false,
      opfsKey: mcdInternalBramFilename(),
    },
    {
      slotId: MCD_MEDIA_SLOT.BRAM_CART,
      name: mcdCartBramFilename(),
      sizeBytes: persistedSizes?.get(MCD_MEDIA_SLOT.BRAM_CART) ?? MCD_BRAM_CART_SIZE_BYTES,
      writable: true,
      dirty: false,
      opfsKey: mcdCartBramFilename(),
    },
  ];
}

export function resolveDosRuntimeConfig(
  persisted: Partial<DosRuntimeConfig> | null | undefined,
): DosRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return { ...DEFAULT_DOS_RUNTIME_CONFIG };
  }
  const profile: DosMachineProfile =
    persisted.profile === "pcxt8086" || persisted.profile === "pcat286"
      ? persisted.profile
      : "pc386dx";
  const rawRam = Number(persisted.ramMb);
  const clamped = Number.isFinite(rawRam)
    ? Math.max(DOS_RAM_MIN_MB, Math.min(DOS_RAM_MAX_MB, Math.round(rawRam)))
    : DEFAULT_DOS_RUNTIME_CONFIG.ramMb;
  const ramMb =
    profile === "pcxt8086" ? 1 : profile === "pcat286" ? Math.min(4, clamped) : clamped;
  const cgaComposite =
    typeof persisted.cgaComposite === "boolean"
      ? persisted.cgaComposite
      : DEFAULT_DOS_RUNTIME_CONFIG.cgaComposite;
  const useWasmJit =
    typeof persisted.useWasmJit === "boolean"
      ? persisted.useWasmJit
      : DEFAULT_DOS_RUNTIME_CONFIG.useWasmJit;
  return { profile, ramMb, cgaComposite, useWasmJit };
}

export function formatDosCowStatsSummary(stats: DosCowStats | null | undefined): string {
  if (!stats || !stats.mounted) {
    return "No IDE HDD C: mounted";
  }
  const kb = (stats.totalOverlayBytes / 1024).toFixed(1);
  const baseMb = (stats.baseSizeBytes / (1024 * 1024)).toFixed(1);
  return `${stats.dirtyBlocks} dirty blk · ${kb} KiB overlay (base ${baseMb} MiB)`;
}

export function resolveFmTownsRuntimeConfig(
  persisted: Partial<FmTownsRuntimeConfig> | null | undefined,
): FmTownsRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return { ...DEFAULT_FMTOWNS_RUNTIME_CONFIG };
  }
  const profile: FmTownsMachineProfile =
    persisted.profile === "fmtowns16" || persisted.profile === "fmtowns20"
      ? persisted.profile
      : "fmtowns33";
  const rawRam = Number(persisted.ramMb);
  const clamped = Number.isFinite(rawRam)
    ? Math.max(FMTOWNS_RAM_MIN_MB, Math.min(FMTOWNS_RAM_MAX_MB, Math.round(rawRam)))
    : DEFAULT_FMTOWNS_RUNTIME_CONFIG.ramMb;
  const ramMb =
    profile === "fmtowns16"
      ? Math.min(6, clamped)
      : profile === "fmtowns20"
        ? Math.min(10, clamped)
        : clamped;
  const scanlineMode: FmTownsScanlineMode =
    persisted.scanlineMode === "15khz" || persisted.scanlineMode === "31khz"
      ? persisted.scanlineMode
      : "off";
  const useWasmJit =
    typeof persisted.useWasmJit === "boolean"
      ? persisted.useWasmJit
      : DEFAULT_FMTOWNS_RUNTIME_CONFIG.useWasmJit;
  return { profile, ramMb, scanlineMode, useWasmJit };
}

export function formatFmTownsCowStatsSummary(stats: FmTownsCowStats | null | undefined): string {
  if (!stats || !stats.mounted) {
    return "No SCSI HDD mounted";
  }
  const kb = (stats.totalOverlayBytes / 1024).toFixed(1);
  const baseMb = (stats.baseSizeBytes / (1024 * 1024)).toFixed(1);
  return `${stats.dirtyBlocks} dirty blk · ${kb} KiB overlay (base ${baseMb} MiB)`;
}

export function resolveMcdRuntimeConfig(
  persisted: Partial<McdRuntimeConfig> | null | undefined,
): McdRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return {
      ...DEFAULT_MCD_RUNTIME_CONFIG,
      videoOptions: { ...DEFAULT_MCD_VIDEO_OPTIONS },
    };
  }
  const rawReg = persisted.region as string | undefined;
  const region: McdRegion =
    rawReg === "jp" || rawReg === "ntsc-j"
      ? "jp"
      : rawReg === "us" || rawReg === "ntsc-u"
        ? "us"
        : rawReg === "eu" || rawReg === "pal"
          ? "eu"
          : "auto";
  const padMode: McdPadMode = persisted.padMode === "3button" ? "3button" : "6button";
  const bramCartEnabled =
    typeof persisted.bramCartEnabled === "boolean"
      ? persisted.bramCartEnabled
      : DEFAULT_MCD_RUNTIME_CONFIG.bramCartEnabled;
  const deinterlace: McdDeinterlaceMode =
    persisted.videoOptions?.deinterlace === "bob" ? "bob" : "weave";
  const compositeBlend =
    typeof persisted.videoOptions?.compositeBlend === "boolean"
      ? persisted.videoOptions.compositeBlend
      : DEFAULT_MCD_VIDEO_OPTIONS.compositeBlend;
  const videoOptions: McdVideoOptions = { deinterlace, compositeBlend };
  return { region, padMode, bramCartEnabled, videoOptions };
}

export function wsSramFilename(mediaKey: string): string {
  return `${mediaKey}.sav`;
}

export function ngpFlashFilename(mediaKey: string): string {
  return `${mediaKey}.ngf`;
}

export function vbSramFilename(mediaKey: string): string {
  return `${mediaKey}.sav`;
}

export function resolveWsRuntimeConfig(
  persisted: Partial<WsRuntimeConfig> | null | undefined,
): WsRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return { ...DEFAULT_WS_RUNTIME_CONFIG };
  }
  const model: WsModel =
    persisted.model === "mono" ||
    persisted.model === "color" ||
    persisted.model === "swancrystal"
      ? persisted.model
      : "auto";
  const orientation: WsOrientation =
    persisted.orientation === "horizontal" || persisted.orientation === "vertical"
      ? persisted.orientation
      : "auto";
  const autoRotateControls =
    typeof persisted.autoRotateControls === "boolean"
      ? persisted.autoRotateControls
      : DEFAULT_WS_RUNTIME_CONFIG.autoRotateControls;
  const lcdColorCorrection =
    typeof persisted.lcdColorCorrection === "boolean"
      ? persisted.lcdColorCorrection
      : DEFAULT_WS_RUNTIME_CONFIG.lcdColorCorrection;
  const lcdPersistence =
    typeof persisted.lcdPersistence === "boolean"
      ? persisted.lcdPersistence
      : DEFAULT_WS_RUNTIME_CONFIG.lcdPersistence;
  const monoPalette: WsMonoPalette =
    persisted.monoPalette === "grayscale" || persisted.monoPalette === "amber"
      ? persisted.monoPalette
      : "classic";
  return {
    model,
    orientation,
    autoRotateControls,
    lcdColorCorrection,
    lcdPersistence,
    monoPalette,
  };
}

export function resolveNgpRuntimeConfig(
  persisted: Partial<NgpRuntimeConfig> | null | undefined,
): NgpRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return { ...DEFAULT_NGP_RUNTIME_CONFIG };
  }
  const model: NgpModel =
    persisted.model === "mono" || persisted.model === "color" ? persisted.model : "auto";
  const language: NgpLanguage = persisted.language === "jp" ? "jp" : "en";
  const lcdColorCorrection =
    typeof persisted.lcdColorCorrection === "boolean"
      ? persisted.lcdColorCorrection
      : DEFAULT_NGP_RUNTIME_CONFIG.lcdColorCorrection;
  const monoPalette: NgpMonoPalette =
    persisted.monoPalette === "k1ge-green" ||
    persisted.monoPalette === "k1ge-amber" ||
    persisted.monoPalette === "k1ge-red"
      ? persisted.monoPalette
      : "grayscale";
  const biosMode: NgpBiosMode =
    persisted.biosMode === "hle" || persisted.biosMode === "bios" ? persisted.biosMode : "auto";
  return {
    model,
    language,
    lcdColorCorrection,
    monoPalette,
    biosMode,
  };
}

export function resolveVbRuntimeConfig(
  persisted: Partial<VbRuntimeConfig> | null | undefined,
): VbRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return { ...DEFAULT_VB_RUNTIME_CONFIG };
  }
  const stereoMode: VbStereoMode =
    persisted.stereoMode === "2d-red" ||
    persisted.stereoMode === "2d-grayscale" ||
    persisted.stereoMode === "sbs-3d" ||
    persisted.stereoMode === "anaglyph-red-blue"
      ? persisted.stereoMode
      : "anaglyph-red-cyan";
  const eyeSelect: VbEyeSelect = persisted.eyeSelect === "right" ? "right" : "left";
  const rawGhost = Number(persisted.anaglyphGhosting);
  const anaglyphGhosting = Number.isFinite(rawGhost)
    ? Math.max(0, Math.min(100, Math.round(rawGhost)))
    : DEFAULT_VB_RUNTIME_CONFIG.anaglyphGhosting;
  const rawParallax = Number(persisted.parallaxScale);
  const parallaxScale = Number.isFinite(rawParallax)
    ? Math.max(0, Math.min(200, Math.round(rawParallax)))
    : DEFAULT_VB_RUNTIME_CONFIG.parallaxScale;
  return {
    stereoMode,
    eyeSelect,
    anaglyphGhosting,
    parallaxScale,
  };
}

export interface InitialDcVmuSlotEntry {
  readonly slotId: number;
  readonly name: string;
  readonly sizeBytes: number;
  readonly writable: true;
  readonly dirty: false;
  readonly opfsKey: string;
}

/**
 * Builds the 4 initial Dreamcast VMU slot entries (`VMU_A1..D1` -> `dc-vmu-a1..d1.vmu`)
 * registered at boot so first-boot writes to ports A-D flush to OPFS even before any file exists.
 */
export function createInitialDcVmuSlotEntries(
  persistedSizes?: ReadonlyMap<number, number>,
): InitialDcVmuSlotEntry[] {
  const entries: InitialDcVmuSlotEntry[] = [];
  for (let p = 0; p < 4; p++) {
    const slotId = DC_MEDIA_SLOT.VMU_A1 + p;
    const opfsKey = dcVmuFilename(p);
    entries.push({
      slotId,
      name: opfsKey,
      sizeBytes: persistedSizes?.get(slotId) ?? DC_VMU_SIZE_BYTES,
      writable: true,
      dirty: false,
      opfsKey,
    });
  }
  return entries;
}

/**
 * Locked Local Native Server `set_config` JSON payload keys for Sega Dreamcast runtime controls,
 * matching `crates/host/server/src/session.rs::op_set_config`.
 */
export interface DcServerConfigPatch {
  readonly dcRegion?: DcRegion;
  readonly dcCable?: DcCableKind;
  readonly dcOitEnabled?: boolean;
  readonly dcModifierVolumes?: boolean;
  readonly dcWidescreen16x9?: boolean;
  readonly dcShowVmuLcd?: boolean;
  readonly dcMaplePorts?: DcMaplePorts;
  readonly internalScale?: Dc3dScale;
}

export function buildDcVideoOptionsServerPatch(
  options: DcVideoOptions,
): Record<string, unknown> {
  return {
    dcOitEnabled: Boolean(options.oitEnabled),
    dcModifierVolumes: Boolean(options.modifierVolumes),
    dcWidescreen16x9: Boolean(options.widescreen16x9),
    dcShowVmuLcd: Boolean(options.showVmuLcd),
    internalScale: options.internalScale,
  };
}

export function buildDcServerConfigPayload(config: DcRuntimeConfig): Record<string, unknown> {
  return {
    dcRegion: config.region,
    dcCable: config.cable,
    dcOitEnabled: Boolean(config.videoOptions.oitEnabled),
    dcModifierVolumes: Boolean(config.videoOptions.modifierVolumes),
    dcWidescreen16x9: Boolean(config.videoOptions.widescreen16x9),
    dcShowVmuLcd: Boolean(config.videoOptions.showVmuLcd),
    dcMaplePorts: [...config.maplePorts],
    internalScale: config.videoOptions.internalScale,
  };
}

export interface Pc88FirmwareStatusSummary {
  readonly mode: "hle" | "byo-partial" | "byo-all";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function resolvePc88RuntimeConfig(
  persisted: Partial<Pc88RuntimeConfig> | null | undefined,
): Pc88RuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return { ...DEFAULT_PC88_RUNTIME_CONFIG };
  }
  const profile: Pc88MachineProfile = persisted.profile === "ma" ? "ma" : "mk2sr";
  const mode: Pc88BootMode =
    persisted.mode === "v1h" || persisted.mode === "v1s" || persisted.mode === "n"
      ? persisted.mode
      : "v2";
  const scanlines200 =
    typeof persisted.scanlines200 === "boolean"
      ? persisted.scanlines200
      : DEFAULT_PC88_RUNTIME_CONFIG.scanlines200;
  return { profile, mode, scanlines200 };
}

export function formatPc88FirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
  installedFirmwareSizes?: ReadonlyMap<string, number>,
): Pc88FirmwareStatusSummary {
  const loadedKeys = PC88_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  const hasSplitKanji1Only =
    installedFirmwareKeys.has("pc88-kanji") &&
    !installedFirmwareKeys.has("pc88-kanji2") &&
    installedFirmwareSizes?.get("pc88-kanji") === 131072;
  const kanjiHint = hasSplitKanji1Only
    ? " 128 KiB Kanji Lv1 loaded; Kanji Lv2 uses the embedded JIS font unless you also load a 128 KiB Lv2 ROM into pc88-kanji2 (or a combined 256 KiB Lv1+Lv2 ROM into pc88-kanji)."
    : "";

  if (loadedKeys.length === 0) {
    return {
      mode: "hle",
      badgeText: PC88_HLE_DEFAULT_BADGE,
      noticeText:
        "Clean-Room HLE N88-BASIC / Disk IPL / Sub-CPU Disk BIOS + embedded permissive JIS Kanji font run out of the box (zero proprietary ROMs shipped). Optional local BYO ROMs stay strictly in OPFS (supports split 128 KiB Kanji Lv1 + 128 KiB Lv2 or combined 256 KiB Lv1+Lv2, plus 32 KiB N-mode ROM).",
      loadedKeys,
    };
  }
  if (loadedKeys.length === PC88_FIRMWARE_KEYS.length) {
    return {
      mode: "byo-all",
      badgeText: `BYO PC-8801 ROMs Loaded (${loadedKeys.length}/${PC88_FIRMWARE_KEYS.length})`,
      noticeText:
        "Local BYO PC-8801 N88-BASIC, N-BASIC, Disk BIOS, and Kanji ROMs are active in OPFS (strictly local, never uploaded). Clear slots below to return to Clean-Room HLE.",
      loadedKeys,
    };
  }
  return {
    mode: "byo-partial",
    badgeText: `BYO PC-8801 ROMs Loaded (${loadedKeys.length}/${PC88_FIRMWARE_KEYS.length}) · Clean-Room HLE Active for remaining slots`,
    noticeText: `Optional local BYO PC-8801 ROMs override HLE cleanly per slot while unpopulated slots stay on Clean-Room HLE + embedded JIS font.${kanjiHint}`,
    loadedKeys,
  };
}

/**
 * Formats a compact PC-8801 multi-disk `.d88` selector option label
 * (e.g. `Disk 1: A DISK`, or `Disk 1` when the header name is empty).
 */
export function formatPc88SubDiskOptionLabel(diskIndex: number, rawName?: string): string {
  const num = Math.max(1, (diskIndex | 0) + 1);
  const trimmed = (rawName ?? "").trim();
  return trimmed.length > 0 ? `Disk ${num}: ${trimmed}` : `Disk ${num}`;
}

export function resolvePc98RuntimeConfig(
  persisted: Partial<Pc98RuntimeConfig> | null | undefined,
): Pc98RuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return { ...DEFAULT_PC98_RUNTIME_CONFIG };
  }
  const profile: Pc98MachineProfile =
    persisted.profile === "pc9801vm" || persisted.profile === "pc9801vx"
      ? persisted.profile
      : "pc9821";
  const soundBoard: Pc98SoundBoard =
    persisted.soundBoard === "26k" ||
    persisted.soundBoard === "86" ||
    persisted.soundBoard === "86-cs4231"
      ? persisted.soundBoard
      : "auto";
  const scanlines24k =
    typeof persisted.scanlines24k === "boolean"
      ? persisted.scanlines24k
      : DEFAULT_PC98_RUNTIME_CONFIG.scanlines24k;
  return { profile, soundBoard, scanlines24k };
}

export function formatPc98SubDiskOptionLabel(diskIndex: number, rawName?: string): string {
  return formatPc88SubDiskOptionLabel(diskIndex, rawName);
}

export function formatPc98CowStatsSummary(stats: Pc98CowStats | null | undefined): string {
  if (!stats || !stats.mounted) {
    return "No HDD mounted";
  }
  const kb = (stats.totalOverlayBytes / 1024).toFixed(1);
  const baseMb = (stats.baseSizeBytes / (1024 * 1024)).toFixed(1);
  return `${stats.dirtyBlocks} dirty blk · ${kb} KiB overlay (base ${baseMb} MiB)`;
}

/**
 * Returns whether the app shell should remain idle behind the empty-media overlay waiting for
 * required media before starting the emulation `rAF` loop.
 *
 * Systems whose media slots are all optional (`required: false`, such as PC-8801 and MSX)
 * boot immediately without media so diskless Clean-Room HLE N88-BASIC / BYO BASIC screens run
 * right away in-browser.
 */
export function isIdleWaitingForMedia(
  coreIsMock: boolean,
  hasMountedMedia: boolean,
  descriptor: Pick<SystemDescriptor, "mediaSlots"> | null | undefined,
): boolean {
  if (coreIsMock || hasMountedMedia) return false;
  return descriptor?.mediaSlots.some((s) => s.required) ?? false;
}

/**
 * Returns whether auto-mounting saved OPFS BYO firmware during system initialization should
 * issue a clean hard reset so BYO ROMs take effect immediately (both diskless and drag-drop).
 */
export function shouldResetAfterOpfsFirmwareAutoMount(
  systemSlug: SystemSlug,
  mountedByoFirmwareCount: number,
): boolean {
  return (
    (systemSlug === "pc88" ||
      systemSlug === "pc98" ||
      systemSlug === "dos" ||
      systemSlug === "fmtowns" ||
      systemSlug === "c64" ||
      systemSlug === "amiga") &&
    mountedByoFirmwareCount > 0
  );
}

/**
 * Human-readable capture release chord hint consistent across Toolbar, Input Mapper, and toasts.
 */
export function getKeyboardCaptureReleaseHint(systemSlug: SystemSlug): string {
  return systemSlug === "pc88" ||
    systemSlug === "pc98" ||
    systemSlug === "dos" ||
    systemSlug === "fmtowns" ||
    systemSlug === "c64" ||
    systemSlug === "amiga"
    ? "Shift+Esc or Ctrl+Shift+K"
    : "Esc";
}

/**
 * Tracks a single-flight system-switch + runtime-init barrier so drag-and-drop media auto-switch
 * always waits for `onReady -> initializeSystemRuntimeState` (including OPFS BYO firmware mount)
 * before mounting media and issuing any initial hard reset.
 */
export class SystemInitBarrier {
  private generation = 0;
  private pendingPromise: Promise<void> = Promise.resolve();
  private resolvePending: (() => void) | null = null;

  get currentGeneration(): number {
    return this.generation;
  }

  get promise(): Promise<void> {
    return this.pendingPromise;
  }

  begin(): number {
    this.resolvePending?.();
    this.resolvePending = null;
    this.generation++;
    this.pendingPromise = new Promise<void>((resolve) => {
      this.resolvePending = resolve;
    });
    return this.generation;
  }

  complete(generation: number): boolean {
    if (generation !== this.generation) {
      return false;
    }
    this.resolvePending?.();
    this.resolvePending = null;
    return true;
  }

  cancelAll(): void {
    this.generation++;
    this.resolvePending?.();
    this.resolvePending = null;
    this.pendingPromise = Promise.resolve();
  }
}

export interface PsxFirmwareStatusSummary {
  readonly mode: "hle" | "byo";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export interface PceFirmwareStatusSummary {
  readonly mode: "hle" | "byo";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function resolvePsxRuntimeConfig(
  persisted: Partial<PsxRuntimeConfig> | null | undefined,
): PsxRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return {
      region: DEFAULT_PSX_RUNTIME_CONFIG.region,
      videoOptions: { ...DEFAULT_PSX_RUNTIME_CONFIG.videoOptions },
      controllerMode: DEFAULT_PSX_RUNTIME_CONFIG.controllerMode,
    };
  }
  const region: PsxRegion =
    persisted.region === "ntsc" || persisted.region === "pal" ? persisted.region : "auto";
  const rawScale = persisted.videoOptions?.resolutionScale;
  const resolutionScale: Psx3dScale =
    rawScale === 2 || rawScale === 3 || rawScale === 4 ? rawScale : 1;
  const pgxpEnabled =
    typeof persisted.videoOptions?.pgxpEnabled === "boolean"
      ? persisted.videoOptions.pgxpEnabled
      : DEFAULT_PSX_RUNTIME_CONFIG.videoOptions.pgxpEnabled;
  const dithering =
    typeof persisted.videoOptions?.dithering === "boolean"
      ? persisted.videoOptions.dithering
      : DEFAULT_PSX_RUNTIME_CONFIG.videoOptions.dithering;
  const trueColor24 =
    typeof persisted.videoOptions?.trueColor24 === "boolean"
      ? persisted.videoOptions.trueColor24
      : DEFAULT_PSX_RUNTIME_CONFIG.videoOptions.trueColor24;
  const deinterlace: PsxDeinterlaceMode =
    persisted.videoOptions?.deinterlace === "bob" ? "bob" : "weave";
  const controllerMode: PsxControllerMode =
    persisted.controllerMode === "digital" ? "digital" : "dualshock";
  return {
    region,
    videoOptions: {
      resolutionScale,
      pgxpEnabled,
      dithering,
      trueColor24,
      deinterlace,
    },
    controllerMode,
  };
}

export function formatPsxFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): PsxFirmwareStatusSummary {
  const loadedKeys = PSX_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length > 0) {
    return {
      mode: "byo",
      badgeText: "BYO PSX BIOS Loaded (512 KiB)",
      noticeText:
        "Local BYO PSX BIOS (512 KiB) is stored strictly in OPFS (never uploaded). Clear psx-bios below to return to Clean-Room HLE BIOS.",
      loadedKeys,
    };
  }
  return {
    mode: "hle",
    badgeText: PSX_HLE_DEFAULT_BADGE,
    noticeText:
      "Clean-Room HLE BIOS implements A0/B0/C0 kernel syscalls, cdrom:, memory card, and PS-X EXE / SYSTEM.CNF boot out of the box (zero proprietary BIOS shipped). Optionally load a local 512 KiB psx-bios image into OPFS.",
    loadedKeys,
  };
}

export function psxMemoryCardFilename(slot: "mc0" | "mc1"): string {
  return `psx-${slot}.mcr`;
}

export interface GbaFirmwareStatusSummary {
  readonly mode: "hle" | "byo";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export interface GbFirmwareStatusSummary {
  readonly mode: "fast-boot" | "byo-partial" | "byo-all";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function resolveGbaRuntimeConfig(
  persisted: Partial<GbaRuntimeConfig> | null | undefined,
): GbaRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return {
      videoOptions: { ...DEFAULT_GBA_RUNTIME_CONFIG.videoOptions },
    };
  }
  const lcdColorCorrection =
    typeof persisted.videoOptions?.lcdColorCorrection === "boolean"
      ? persisted.videoOptions.lcdColorCorrection
      : DEFAULT_GBA_RUNTIME_CONFIG.videoOptions.lcdColorCorrection;
  return {
    videoOptions: { lcdColorCorrection },
  };
}

export function formatGbaFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): GbaFirmwareStatusSummary {
  const loadedKeys = GBA_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length > 0) {
    return {
      mode: "byo",
      badgeText: "BYO GBA BIOS Loaded (16 KiB)",
      noticeText:
        "Local BYO GBA BIOS is stored strictly in OPFS (never uploaded). Clear the slot below to return to Clean-Room HLE BIOS.",
      loadedKeys,
    };
  }
  return {
    mode: "hle",
    badgeText: GBA_HLE_DEFAULT_BADGE,
    noticeText:
      "Clean-Room HLE BIOS executes documented GBA SWIs out of the box (zero proprietary BIOS bytes). Optionally load a local 16 KiB gba-bios image into OPFS for full LLE BIOS parity.",
    loadedKeys,
  };
}

export function gbaBatterySaveFilename(mediaKey: string): string {
  return `${mediaKey}.sav`;
}

function isValidRgbTriple(raw: unknown): raw is [number, number, number] {
  return (
    Array.isArray(raw) &&
    raw.length === 3 &&
    raw.every((v) => typeof v === "number" && Number.isFinite(v))
  );
}

/**
 * Resolves persisted GB / GBC runtime configuration (Auto/DMG/CGB hardware profile,
 * DMG 4-shade palette preset & custom 4-color RGB, CGB LCD color-correction toggle,
 * and optional LCD dot-grid post shader) safely with clean defaults.
 */
export function resolveGbRuntimeConfig(
  persisted: Partial<GbRuntimeConfig> | null | undefined,
): GbRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return {
      ...DEFAULT_GB_RUNTIME_CONFIG,
      customDmgPalette: cloneGbDmgPalette(DEFAULT_GB_RUNTIME_CONFIG.customDmgPalette),
    };
  }
  const hardwareProfile: GbHardwareProfile =
    persisted.hardwareProfile === "dmg" || persisted.hardwareProfile === "cgb"
      ? persisted.hardwareProfile
      : "auto";
  const dmgPalettePreset: GbDmgPalettePreset =
    persisted.dmgPalettePreset === "pocket-gray" || persisted.dmgPalettePreset === "custom"
      ? persisted.dmgPalettePreset
      : "classic-olive";
  let customDmgPalette: GbDmgPaletteColors = cloneGbDmgPalette(
    DEFAULT_GB_RUNTIME_CONFIG.customDmgPalette,
  );
  if (
    Array.isArray(persisted.customDmgPalette) &&
    persisted.customDmgPalette.length === 4 &&
    persisted.customDmgPalette.every(isValidRgbTriple)
  ) {
    customDmgPalette = cloneGbDmgPalette(persisted.customDmgPalette as GbDmgPaletteColors);
  }
  const cgbLcdColorCorrection =
    typeof persisted.cgbLcdColorCorrection === "boolean"
      ? persisted.cgbLcdColorCorrection
      : DEFAULT_GB_RUNTIME_CONFIG.cgbLcdColorCorrection;
  const lcdDotGridShader =
    typeof persisted.lcdDotGridShader === "boolean"
      ? persisted.lcdDotGridShader
      : DEFAULT_GB_RUNTIME_CONFIG.lcdDotGridShader;

  return {
    hardwareProfile,
    dmgPalettePreset,
    customDmgPalette,
    cgbLcdColorCorrection,
    lcdDotGridShader,
  };
}

/**
 * Formats the GB / GBC Boot ROM status badge from locally installed OPFS firmware keys.
 */
export function formatGbFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): GbFirmwareStatusSummary {
  const loadedKeys = GB_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length === 0) {
    return {
      mode: "fast-boot",
      badgeText: GB_FAST_BOOT_DEFAULT_BADGE,
      noticeText:
        "Clean-Room Instant Fast-Boot initializes exact post-boot DMG/CGB register, HRAM, and VRAM state out of the box (zero proprietary boot ROMs shipped). Optional local BYO gb-boot (256 B) and gbc-boot (2304 B) stay strictly in OPFS.",
      loadedKeys,
    };
  }
  if (loadedKeys.length === GB_FIRMWARE_KEYS.length) {
    return {
      mode: "byo-all",
      badgeText: "BYO DMG & CGB Boot ROMs Loaded (2/2)",
      noticeText:
        "Local BYO DMG (256 B) & CGB (2304 B) boot ROMs are active in OPFS (strictly local, never uploaded). Clear slots below to return to Clean-Room Instant Fast-Boot.",
      loadedKeys,
    };
  }
  const activeLabel = loadedKeys[0] === "gb-boot" ? "DMG Boot ROM (256 B)" : "CGB Boot ROM (2304 B)";
  return {
    mode: "byo-partial",
    badgeText: `BYO ${activeLabel} Loaded (1/2) · Instant Fast-Boot Active for remaining model`,
    noticeText:
      "Optional local BYO boot ROMs stay strictly in OPFS. Unpopulated slots use Clean-Room Instant Fast-Boot automatically.",
    loadedKeys,
  };
}

export function gbBatterySaveFilename(mediaKey: string): string {
  return `${mediaKey}.sav`;
}

export function gbRtcSaveFilename(mediaKey: string): string {
  return `${mediaKey}.rtc`;
}

/**
 * Resolves persisted PC Engine / SuperGrafx / CD-ROM² runtime configuration safely with clean defaults.
 */
export function resolvePceRuntimeConfig(
  persisted: Partial<PceRuntimeConfig> | null | undefined,
): PceRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return {
      hardwareProfile: DEFAULT_PCE_RUNTIME_CONFIG.hardwareProfile,
      videoOptions: { ...DEFAULT_PCE_VIDEO_OPTIONS },
      padConfig: { ...DEFAULT_PCE_PAD_CONFIG },
    };
  }
  const rawProf = persisted.hardwareProfile;
  const hardwareProfile: PceHardwareProfile =
    rawProf === "pce" ||
    rawProf === "supergrafx" ||
    rawProf === "cdrom2" ||
    rawProf === "super-cdrom2" ||
    rawProf === "arcade-card"
      ? rawProf
      : "auto";
  const colorSpace =
    persisted.videoOptions?.colorSpace === "composite" ? "composite" : "rgb";
  const spriteLimit =
    typeof persisted.videoOptions?.spriteLimit === "boolean"
      ? persisted.videoOptions.spriteLimit
      : DEFAULT_PCE_VIDEO_OPTIONS.spriteLimit;
  const padMode =
    persisted.padConfig?.mode === "6-button" ? "6-button" : "2-button";
  const turboI =
    typeof persisted.padConfig?.turboI === "boolean"
      ? persisted.padConfig.turboI
      : DEFAULT_PCE_PAD_CONFIG.turboI;
  const turboII =
    typeof persisted.padConfig?.turboII === "boolean"
      ? persisted.padConfig.turboII
      : DEFAULT_PCE_PAD_CONFIG.turboII;
  return {
    hardwareProfile,
    videoOptions: { colorSpace, spriteLimit },
    padConfig: { mode: padMode, turboI, turboII },
  };
}

/**
 * Formats the PCE CD-ROM² System Card status badge from locally installed OPFS firmware keys.
 */
export function formatPceFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): PceFirmwareStatusSummary {
  const loadedKeys = PCE_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length > 0) {
    return {
      mode: "byo",
      badgeText: "BYO System Card Loaded (pce-syscard)",
      noticeText:
        "Local BYO System Card ROM is stored strictly in OPFS (never uploaded). Clear the slot below to return to the Clean-Room HLE CD boot stub.",
      loadedKeys,
    };
  }
  return {
    mode: "hle",
    badgeText: PCE_HLE_DEFAULT_BADGE,
    noticeText:
      "HuCards boot directly with zero BIOS. CD-ROM² homebrew boots via Clean-Room HLE CD boot stub (zero proprietary ROMs shipped). Optionally load a local BYO System Card (pce-syscard) into OPFS for full CD-ROM² / Super CD-ROM² / Arcade Card support.",
    loadedKeys,
  };
}

export function pceBramSaveFilename(mediaKey: string): string {
  return `${mediaKey}.brm`;
}

export interface PspFirmwareStatusSummary {
  readonly mode: "hle" | "byo-font";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function resolvePspRuntimeConfig(
  persisted: Partial<PspRuntimeConfig> | null | undefined,
): PspRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return { ...DEFAULT_PSP_RUNTIME_CONFIG };
  }
  const rawScale = persisted.internal3dScale;
  const internal3dScale: Psp3dScale =
    rawScale === 2 || rawScale === 3 || rawScale === 4 ? rawScale : 1;
  const lcdColorCorrection =
    typeof persisted.lcdColorCorrection === "boolean"
      ? persisted.lcdColorCorrection
      : DEFAULT_PSP_RUNTIME_CONFIG.lcdColorCorrection;
  const analogDeadzone =
    typeof persisted.analogDeadzone === "number" && Number.isFinite(persisted.analogDeadzone)
      ? Math.max(0, Math.min(0.45, persisted.analogDeadzone))
      : DEFAULT_PSP_RUNTIME_CONFIG.analogDeadzone;
  const analogCircularityClamp =
    typeof persisted.analogCircularityClamp === "boolean"
      ? persisted.analogCircularityClamp
      : DEFAULT_PSP_RUNTIME_CONFIG.analogCircularityClamp;
  return {
    internal3dScale,
    lcdColorCorrection,
    analogDeadzone,
    analogCircularityClamp,
  };
}

export function pspBatterySaveFilename(mediaKey: string): string {
  return `${mediaKey}.sav`;
}

export function formatPspFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): PspFirmwareStatusSummary {
  const loadedKeys = PSP_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length > 0) {
    return {
      mode: "byo-font",
      badgeText: "Clean-Room HLE OS Kernel + Local BYO Font Loaded",
      noticeText:
        "Unencrypted ELF, PRX, EBOOT.PBP, and user-decrypted UMD ISO/CSO images run via Clean-Room HLE (zero Kirk keys shipped). Local BYO font is stored strictly in OPFS.",
      loadedKeys,
    };
  }
  return {
    mode: "hle",
    badgeText: PSP_HLE_DEFAULT_BADGE,
    noticeText:
      "Clean-Room HLE OS Kernel (`sce*`) boots unencrypted homebrew ELF/PRX/PBP & user-decrypted UMD ISO/CSO with open fallback fonts (zero proprietary firmware or Kirk keys).",
    loadedKeys,
  };
}

export interface SnesDspFirmwareStatusSummary {
  readonly mode: "hle" | "lle-partial" | "lle-all";
  readonly badgeText: string;
  readonly loadedDspKeys: readonly string[];
}

export interface NdsFirmwareStatusSummary {
  readonly mode: "hle" | "byo-partial" | "byo-all";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function resolveNdsRuntimeConfig(
  persisted: Partial<NdsRuntimeConfig> | null | undefined,
): NdsRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return { ...DEFAULT_NDS_RUNTIME_CONFIG };
  }
  const rawScale = persisted.internal3dScale;
  const internal3dScale: Nds3dScale =
    rawScale === 2 || rawScale === 3 || rawScale === 4 ? rawScale : 1;
  const dualScreenLayout: NdsDualScreenLayout =
    persisted.dualScreenLayout === "side-by-side" || persisted.dualScreenLayout === "hybrid"
      ? persisted.dualScreenLayout
      : "stacked";
  const hingeGapPx =
    typeof persisted.hingeGapPx === "number" && Number.isFinite(persisted.hingeGapPx)
      ? Math.max(0, Math.min(96, Math.round(persisted.hingeGapPx)))
      : DEFAULT_NDS_RUNTIME_CONFIG.hingeGapPx;
  const lcdColorCorrection =
    typeof persisted.lcdColorCorrection === "boolean"
      ? persisted.lcdColorCorrection
      : DEFAULT_NDS_RUNTIME_CONFIG.lcdColorCorrection;
  const lidClosed = Boolean(persisted.lidClosed);
  return {
    internal3dScale,
    dualScreenLayout,
    hingeGapPx,
    lcdColorCorrection,
    lidClosed,
  };
}

export function formatNdsFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): NdsFirmwareStatusSummary {
  const loadedKeys = NDS_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length === 0) {
    return {
      mode: "hle",
      badgeText: NDS_HLE_DEFAULT_BADGE,
      noticeText:
        "Clean-Room HLE BIOS runs homebrew & decrypted ROMs out of the box (zero proprietary Blowfish keys shipped). Encrypted Secure Area ROMs require local BYO ARM7/ARM9 BIOS & Firmware.",
      loadedKeys,
    };
  }
  if (loadedKeys.length === NDS_FIRMWARE_KEYS.length) {
    return {
      mode: "byo-all",
      badgeText: "BYO ARM7/ARM9 BIOS & Firmware Loaded (3/3)",
      noticeText:
        "Local BYO BIOS & Firmware are active in OPFS (strictly local, never uploaded). Clear slots below to return to Clean-Room HLE BIOS.",
      loadedKeys,
    };
  }
  return {
    mode: "byo-partial",
    badgeText: `BYO Firmware Partial (${loadedKeys.length}/3) · Clean-Room HLE BIOS Active for remaining slots`,
    noticeText:
      "Provide nds-bios7 (16 KiB), nds-bios9 (4 KiB), and nds-firmware (256 KiB) for encrypted Secure Area ROMs; missing slots fall back to Clean-Room HLE.",
    loadedKeys,
  };
}

export interface SecondaryDisplayUiPolicy {
  readonly hasSecondaryDisplay: boolean;
  readonly displayId: number;
  readonly width: number;
  readonly height: number;
  readonly touchCapable: boolean;
  readonly role: "none" | "touch-screen" | "auxiliary-lcd";
  readonly showDualLayoutControls: boolean;
  readonly showHingeGapControl: boolean;
  readonly enableTouchProjection: boolean;
  readonly sectionTitle: string;
  readonly hintText: string;
}

/**
 * Derives UI presentation controls for a secondary display (`display_id = 1`) strictly from
 * `SystemDescriptor.displays`, supporting both touch-capable dual screens (NDS `256x192`) and
 * non-touch auxiliary LCD panels (e.g. Dreamcast VMU `48x32` with `touchCapable === false`).
 */
export function resolveSecondaryDisplayUiPolicy(
  displays: readonly DisplayDescriptor[],
): SecondaryDisplayUiPolicy {
  const meta = describeSecondaryDisplay(displays);
  if (!meta) {
    return {
      hasSecondaryDisplay: false,
      displayId: 1,
      width: 0,
      height: 0,
      touchCapable: false,
      role: "none",
      showDualLayoutControls: false,
      showHingeGapControl: false,
      enableTouchProjection: false,
      sectionTitle: "",
      hintText: "",
    };
  }
  if (meta.touchCapable) {
    return {
      hasSecondaryDisplay: true,
      displayId: meta.displayId,
      width: meta.width,
      height: meta.height,
      touchCapable: true,
      role: "touch-screen",
      showDualLayoutControls: true,
      showHingeGapControl: true,
      enableTouchProjection: true,
      sectionTitle: `Dual-Screen Touch Display (${meta.width}×${meta.height})`,
      hintText: `Touch clicks/drags map accurately onto Display ${meta.displayId} (${meta.width}×${meta.height}) across all layouts & hinge gaps.`,
    };
  }
  return {
    hasSecondaryDisplay: true,
    displayId: meta.displayId,
    width: meta.width,
    height: meta.height,
    touchCapable: false,
    role: "auxiliary-lcd",
    showDualLayoutControls: true,
    showHingeGapControl: false,
    enableTouchProjection: false,
    sectionTitle: `Secondary Auxiliary LCD (${meta.width}×${meta.height})`,
    hintText: `Non-touch auxiliary LCD panel (Display ${meta.displayId} · ${meta.width}×${meta.height}); rendered cleanly alongside Display 0 without touch capture.`,
  };
}

export function ndsBatterySaveFilename(mediaKey: string): string {
  return `${mediaKey}.sav`;
}

/**
 * Resolves persisted SNES runtime configuration (region, Pseudo-HiRes/Bob-Weave video options,
 * and SNES Mouse port routing) safely with clean defaults.
 */
export function resolveSnesRuntimeConfig(
  persisted: Partial<SnesRuntimeConfig> | null | undefined,
): SnesRuntimeConfig {
  if (!persisted || typeof persisted !== "object") {
    return {
      region: DEFAULT_SNES_RUNTIME_CONFIG.region,
      videoOptions: { ...DEFAULT_SNES_RUNTIME_CONFIG.videoOptions },
      mousePort: DEFAULT_SNES_RUNTIME_CONFIG.mousePort,
    };
  }
  const region = persisted.region === "pal" ? "pal" : "ntsc";
  const pseudoHiresBlend =
    typeof persisted.videoOptions?.pseudoHiresBlend === "boolean"
      ? persisted.videoOptions.pseudoHiresBlend
      : DEFAULT_SNES_RUNTIME_CONFIG.videoOptions.pseudoHiresBlend;
  const deinterlace =
    persisted.videoOptions?.deinterlace === "bob"
      ? "bob"
      : persisted.videoOptions?.deinterlace === "weave"
        ? "weave"
        : DEFAULT_SNES_RUNTIME_CONFIG.videoOptions.deinterlace;
  const rawPort = persisted.mousePort;
  const mousePort: SnesMousePort = rawPort === 0 || rawPort === 1 ? rawPort : -1;
  return {
    region,
    videoOptions: { pseudoHiresBlend, deinterlace },
    mousePort,
  };
}

/**
 * Computes the SNES DSP firmware status badge text from the set of locally installed OPFS firmware keys.
 */
export function formatSnesDspFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): SnesDspFirmwareStatusSummary {
  const loadedDspKeys = SNES_DSP_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedDspKeys.length === 0) {
    return {
      mode: "hle",
      badgeText: SNES_HLE_DEFAULT_BADGE,
      loadedDspKeys,
    };
  }
  if (loadedDspKeys.length === SNES_DSP_FIRMWARE_KEYS.length) {
    return {
      mode: "lle-all",
      badgeText: `BYO DSP LLE Active (${loadedDspKeys.length}/5 uPD77C25 ROMs loaded)`,
      loadedDspKeys,
    };
  }
  return {
    mode: "lle-partial",
    badgeText: `BYO LLE Loaded (${loadedDspKeys.length}/5) · Clean-Room HLE active for remaining DSPs`,
    loadedDspKeys,
  };
}

export function snesBatterySaveFilename(mediaKey: string): string {
  return `${mediaKey}.srm`;
}

/**
 * Resolves the effective MSX expansion audio configuration from persisted OPFS settings
 * and whether an OPL4 PCM wavebank is loaded.
 *
 * Defaults to `{ msxAudio: false, moonsound: false }`, automatically enabling
 * `moonsound: true` when `opl4_wavebank` firmware is loaded and no explicit user toggle
 * has been saved yet.
 */
export function resolveMsxExpansionAudioConfig(
  persisted: Partial<MsxExpansionAudioConfig> | null | undefined,
  opl4WavebankLoaded: boolean,
): MsxExpansionAudioConfig {
  if (persisted && typeof persisted === "object") {
    return {
      msxAudio: Boolean(persisted.msxAudio),
      moonsound: Boolean(persisted.moonsound),
    };
  }
  return {
    msxAudio: DEFAULT_MSX_EXPANSION_AUDIO.msxAudio,
    moonsound: opl4WavebankLoaded || DEFAULT_MSX_EXPANSION_AUDIO.moonsound,
  };
}

export type GlobalShortcutAction =
  | "toggle-pause"
  | "quick-save"
  | "quick-load"
  | "rewind"
  | "fast-forward"
  | "c64-joy-swap"
  | "lynx-rotate-tate";

/**
 * Resolves a host global emulator shortcut key (`keydown`).
 *
 * - On systems with a KeyboardMatrix (e.g. MSX / PC-8801 / C64 / Amiga), `Space` is NEVER hijacked
 *   for Pause because Space is a primary action/start key; `KeyP` pauses/resumes while Capture is OFF.
 * - On PC-8801/PC-98/DOS/FM Towns/C64/Amiga, `F5` is a hardware/gameplay key and NEVER triggers
 *   Quick-Save Slot 1 simultaneously; `F6` triggers Quick-Save Slot 1 instead.
 * - On Commodore 64, `Alt+J` triggers instant Joystick Port 1/2 Swap (`"c64-joy-swap"`).
 * - On Atari Lynx, `Alt+R` cycles TATE orientation (`normal` -> `left-90` -> `right-90`, `"lynx-rotate-tate"`).
 */
export function resolveGlobalShortcut(
  code: string,
  hasKeyboardMatrix: boolean,
  keyboardCaptured: boolean,
  systemSlug?: SystemSlug,
  altKey = false,
): GlobalShortcutAction | null {
  if (systemSlug === "c64" && altKey && code === "KeyJ") {
    return "c64-joy-swap";
  }
  if (systemSlug === "lynx" && altKey && code === "KeyR") {
    return "lynx-rotate-tate";
  }
  if (keyboardCaptured) return null;
  if (hasKeyboardMatrix) {
    if (code === "KeyP") return "toggle-pause";
  } else if (code === "Space") {
    return "toggle-pause";
  }
  const usesF6QuickSave =
    systemSlug === "pc88" ||
    systemSlug === "pc98" ||
    systemSlug === "dos" ||
    systemSlug === "fmtowns" ||
    systemSlug === "c64" ||
    systemSlug === "amiga";
  if (code === "F5") {
    return usesF6QuickSave ? null : "quick-save";
  }
  if (code === "F6" && usesF6QuickSave) {
    return "quick-save";
  }
  if (code === "F7") return "quick-load";
  if (code === "Backspace") return "rewind";
  if (code === "Tab") return "fast-forward";
  return null;
}

/**
 * Determines whether mounting media into `slotId` should automatically hard-reset the machine.
 *
 * On MSX, inserting a disk into an empty Floppy A slot with no cartridge mounted is an initial
 * floppy boot and triggers a hard reset so the `.dsk` boots immediately. Replacing an already
 * mounted floppy (`Swap`) or mounting Floppy B stays a pure hot-swap with NO reset.
 */
/**
 * Determines whether mounting media into `slotId` establishes the active primary media session
 * (`currentFile`, `currentMediaKey` for Pin-to-OPFS, SaveState slots, and per-game OPFS Locks).
 *
 * Slot 0 is always the primary media slot even if a system descriptor marks it hot-swappable
 * (e.g. PSP UMD / optical disc swap), whereas hot-swappable auxiliary slots (e.g. MSX Floppy
 * A/B, Cassette) leave the primary media key untouched.
 */
export function shouldUpdatePrimaryMediaSession(
  slotId: number,
  isHotSwappable: boolean,
): boolean {
  return slotId === 0 || !isHotSwappable;
}

/**
 * Determines whether mounting a host `File` in `slotId` should populate `currentFile` so
 * **Pin to OPFS Library** stays enabled (primary media slots plus hot-swappable optical discs
 * such as PCE CD-ROM² and PC-9821 IDE CD-ROM).
 */
export function shouldAllowPinningMediaFile(
  systemSlug: SystemSlug,
  slotId: number,
  isHotSwappable: boolean,
): boolean {
  if (shouldUpdatePrimaryMediaSession(slotId, isHotSwappable)) {
    return true;
  }
  if (systemSlug === "pce" && slotId === PCE_MEDIA_SLOT.CDROM_DISC) {
    return true;
  }
  if (systemSlug === "pc98" && slotId === PC98_MEDIA_SLOT.CDROM) {
    return true;
  }
  if (systemSlug === "dos" && slotId === DOS_MEDIA_SLOT.CDROM) {
    return true;
  }
  if (systemSlug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.CDROM) {
    return true;
  }
  if (systemSlug === "mcd" && slotId === MCD_MEDIA_SLOT.DISC) {
    return true;
  }
  if (systemSlug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0) {
    return true;
  }
  return false;
}

export function shouldHardResetOnMediaMount(
  systemSlug: SystemSlug,
  slotId: number,
  occupiedSlotsBeforeMount: ReadonlySet<number>,
): boolean {
  if (systemSlug === "c64") {
    if (
      slotId === C64_MEDIA_SLOT.CARTRIDGE ||
      slotId === C64_MEDIA_SLOT.PRG ||
      slotId === C64_MEDIA_SLOT.EASYFLASH
    ) {
      return true;
    }
    if (slotId === C64_MEDIA_SLOT.DISK8) {
      return (
        !occupiedSlotsBeforeMount.has(C64_MEDIA_SLOT.DISK8) &&
        !occupiedSlotsBeforeMount.has(C64_MEDIA_SLOT.CARTRIDGE) &&
        !occupiedSlotsBeforeMount.has(C64_MEDIA_SLOT.PRG) &&
        !occupiedSlotsBeforeMount.has(C64_MEDIA_SLOT.EASYFLASH)
      );
    }
    if (slotId === C64_MEDIA_SLOT.TAPE) {
      return occupiedSlotsBeforeMount.size === 0;
    }
    return false;
  }
  if (systemSlug === "amiga") {
    if (slotId === AMIGA_MEDIA_SLOT.HDF0) {
      return true;
    }
    return (
      slotId === AMIGA_MEDIA_SLOT.DF0 &&
      !occupiedSlotsBeforeMount.has(AMIGA_MEDIA_SLOT.DF0) &&
      !occupiedSlotsBeforeMount.has(AMIGA_MEDIA_SLOT.HDF0)
    );
  }
  if (systemSlug === "pc88") {
    return (
      slotId === PC88_MEDIA_SLOT.DRIVE_1 &&
      !occupiedSlotsBeforeMount.has(PC88_MEDIA_SLOT.DRIVE_1)
    );
  }
  if (systemSlug === "x68k") {
    if (slotId === X68K_MEDIA_SLOT.HDD0) {
      return true;
    }
    return (
      slotId === X68K_MEDIA_SLOT.FDD0 &&
      !occupiedSlotsBeforeMount.has(X68K_MEDIA_SLOT.FDD0) &&
      !occupiedSlotsBeforeMount.has(X68K_MEDIA_SLOT.HDD0)
    );
  }
  if (systemSlug === "pc98") {
    if (slotId === PC98_MEDIA_SLOT.HDD0) {
      return true;
    }
    return (
      slotId === PC98_MEDIA_SLOT.FDD0 &&
      !occupiedSlotsBeforeMount.has(PC98_MEDIA_SLOT.FDD0) &&
      !occupiedSlotsBeforeMount.has(PC98_MEDIA_SLOT.HDD0)
    );
  }
  if (systemSlug === "dos") {
    if (slotId === DOS_MEDIA_SLOT.HDD_C || slotId === DOS_MEDIA_SLOT.EXEC) {
      return true;
    }
    return (
      slotId === DOS_MEDIA_SLOT.FDD_A &&
      !occupiedSlotsBeforeMount.has(DOS_MEDIA_SLOT.FDD_A) &&
      !occupiedSlotsBeforeMount.has(DOS_MEDIA_SLOT.HDD_C)
    );
  }
  if (systemSlug === "fmtowns") {
    if (slotId === FMTOWNS_MEDIA_SLOT.HDD0) {
      return true;
    }
    if (
      slotId === FMTOWNS_MEDIA_SLOT.CDROM &&
      !occupiedSlotsBeforeMount.has(FMTOWNS_MEDIA_SLOT.CDROM)
    ) {
      return true;
    }
    return (
      slotId === FMTOWNS_MEDIA_SLOT.FDD0 &&
      !occupiedSlotsBeforeMount.has(FMTOWNS_MEDIA_SLOT.FDD0) &&
      !occupiedSlotsBeforeMount.has(FMTOWNS_MEDIA_SLOT.CDROM) &&
      !occupiedSlotsBeforeMount.has(FMTOWNS_MEDIA_SLOT.HDD0)
    );
  }
  if (systemSlug !== "msx") return false;
  if (slotId !== MSX_MEDIA_SLOT.FLOPPY_A) return false;
  if (occupiedSlotsBeforeMount.has(MSX_MEDIA_SLOT.FLOPPY_A)) return false;
  if (
    occupiedSlotsBeforeMount.has(MSX_MEDIA_SLOT.CART_A) ||
    occupiedSlotsBeforeMount.has(MSX_MEDIA_SLOT.CART_B)
  ) {
    return false;
  }
  return true;
}

function hasAsciiAt(bytes: Uint8Array, offset: number, ascii: string): boolean {
  if (offset < 0 || offset + ascii.length > bytes.byteLength) return false;
  for (let i = 0; i < ascii.length; i++) {
    if (bytes[offset + i] !== ascii.charCodeAt(i)) return false;
  }
  return true;
}

/**
 * Determines whether a dropped/selected optical image (`.cue`, `.bin`, `.chd`) should stay on
 * the currently selected system rather than auto-switching to `"psx"`.
 *
 * When `"pce"` is active, shared CD-ROM² optical extensions stay on `"pce"` unless header bytes
 * explicitly identify a PSX-only image (`PS-X EXE` executable or PSX ISO9660 PVD / `CD-XA001`).
 */
export function shouldKeepActiveSystemForSharedOpticalMedia(
  activeSlug: SystemSlug,
  detectedSlug: SystemSlug | null,
  filename: string,
  headerBytes?: Uint8Array,
): boolean {
  const lower = filename.toLowerCase();
  // When NEC PC-98 is already active, keep .d88 floppy images (default-owned by pc88)
  // and non-PSX/non-PSP optical images (.cue/.iso/.chd) on pc98 cleanly.
  if (activeSlug === "pc98") {
    if (lower.endsWith(".d88") && detectedSlug === "pc88") {
      return true;
    }
    if (lower.endsWith(".xdf") && detectedSlug === "x68k") {
      return true;
    }
    if (
      (detectedSlug === "psx" || detectedSlug === "psp") &&
      (lower.endsWith(".cue") || lower.endsWith(".iso") || lower.endsWith(".chd"))
    ) {
      if (headerBytes && headerBytes.byteLength >= 8) {
        if (
          hasAsciiAt(headerBytes, 0, "PS-X EXE") ||
          hasAsciiAt(headerBytes, 0, "CISO") ||
          hasAsciiAt(headerBytes, 0, "~PSP")
        ) {
          return false;
        }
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
        const pvdOffsets = [0x8000, 16 * 2352 + 24, 16 * 2352 + 16];
        for (const off of pvdOffsets) {
          if (
            off + 40 <= headerBytes.byteLength &&
            headerBytes[off] === 0x01 &&
            hasAsciiAt(headerBytes, off + 1, "CD001") &&
            (hasAsciiAt(headerBytes, off + 8, psxSysId) ||
              hasAsciiAt(headerBytes, off + 8, "PSP GAME") ||
              hasAsciiAt(headerBytes, off + 0x400, "CD-XA001"))
          ) {
            return false;
          }
        }
      }
      return true;
    }
    return false;
  }
  if (activeSlug === "dos") {
    if (
      (detectedSlug === "psx" || detectedSlug === "psp") &&
      (lower.endsWith(".cue") ||
        lower.endsWith(".bin") ||
        lower.endsWith(".chd") ||
        lower.endsWith(".iso"))
    ) {
      if (headerBytes && headerBytes.byteLength >= 8) {
        if (
          hasAsciiAt(headerBytes, 0, "PS-X EXE") ||
          hasAsciiAt(headerBytes, 0, "CISO") ||
          hasAsciiAt(headerBytes, 0, "~PSP")
        ) {
          return false;
        }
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
        const pvdOffsets = [0x8000, 16 * 2352 + 24, 16 * 2352 + 16];
        for (const off of pvdOffsets) {
          if (
            off + 40 <= headerBytes.byteLength &&
            headerBytes[off] === 0x01 &&
            hasAsciiAt(headerBytes, off + 1, "CD001") &&
            (hasAsciiAt(headerBytes, off + 8, psxSysId) ||
              hasAsciiAt(headerBytes, off + 8, "PSP GAME") ||
              hasAsciiAt(headerBytes, off + 0x400, "CD-XA001"))
          ) {
            return false;
          }
        }
      }
      return true;
    }
    return false;
  }
  if (activeSlug === "fmtowns") {
    if (
      (detectedSlug === "pc88" && lower.endsWith(".d88")) ||
      (detectedSlug === "pc98" && (lower.endsWith(".fdi") || lower.endsWith(".hdi")))
    ) {
      return true;
    }
    if (
      (detectedSlug === "psx" || detectedSlug === "psp") &&
      (lower.endsWith(".cue") ||
        lower.endsWith(".bin") ||
        lower.endsWith(".chd") ||
        lower.endsWith(".iso"))
    ) {
      if (headerBytes && headerBytes.byteLength >= 8) {
        if (
          hasAsciiAt(headerBytes, 0, "PS-X EXE") ||
          hasAsciiAt(headerBytes, 0, "CISO") ||
          hasAsciiAt(headerBytes, 0, "~PSP")
        ) {
          return false;
        }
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
        const pvdOffsets = [0x8000, 16 * 2352 + 24, 16 * 2352 + 16];
        for (const off of pvdOffsets) {
          if (
            off + 40 <= headerBytes.byteLength &&
            headerBytes[off] === 0x01 &&
            hasAsciiAt(headerBytes, off + 1, "CD001") &&
            (hasAsciiAt(headerBytes, off + 8, psxSysId) ||
              hasAsciiAt(headerBytes, off + 8, "PSP GAME") ||
              hasAsciiAt(headerBytes, off + 0x400, "CD-XA001"))
          ) {
            return false;
          }
        }
      }
      return true;
    }
    return false;
  }
  if (activeSlug === "mcd") {
    if (
      (detectedSlug === "psx" || detectedSlug === "psp") &&
      (lower.endsWith(".cue") ||
        lower.endsWith(".bin") ||
        lower.endsWith(".chd") ||
        lower.endsWith(".iso") ||
        lower.endsWith(".m3u"))
    ) {
      if (headerBytes && headerBytes.byteLength >= 8) {
        if (
          hasAsciiAt(headerBytes, 0, "PS-X EXE") ||
          hasAsciiAt(headerBytes, 0, "CISO") ||
          hasAsciiAt(headerBytes, 0, "~PSP")
        ) {
          return false;
        }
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
        const pvdOffsets = [0x8000, 16 * 2352 + 24, 16 * 2352 + 16];
        for (const off of pvdOffsets) {
          if (
            off + 40 <= headerBytes.byteLength &&
            headerBytes[off] === 0x01 &&
            hasAsciiAt(headerBytes, off + 1, "CD001") &&
            (hasAsciiAt(headerBytes, off + 8, psxSysId) ||
              hasAsciiAt(headerBytes, off + 8, "PSP GAME") ||
              hasAsciiAt(headerBytes, off + 0x400, "CD-XA001"))
          ) {
            return false;
          }
        }
      }
      return true;
    }
    return false;
  }
  if (activeSlug === "saturn") {
    if (
      (detectedSlug === "psx" || detectedSlug === "psp") &&
      (lower.endsWith(".cue") ||
        lower.endsWith(".chd") ||
        lower.endsWith(".iso") ||
        lower.endsWith(".bin") ||
        lower.endsWith(".m3u"))
    ) {
      if (headerBytes && headerBytes.byteLength >= 8) {
        if (
          hasAsciiAt(headerBytes, 0, "PS-X EXE") ||
          hasAsciiAt(headerBytes, 0, "CISO") ||
          hasAsciiAt(headerBytes, 0, "~PSP")
        ) {
          return false;
        }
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
        const pvdOffsets = [0x8000, 16 * 2352 + 24, 16 * 2352 + 16];
        for (const off of pvdOffsets) {
          if (
            off + 40 <= headerBytes.byteLength &&
            headerBytes[off] === 0x01 &&
            hasAsciiAt(headerBytes, off + 1, "CD001") &&
            (hasAsciiAt(headerBytes, off + 8, psxSysId) ||
              hasAsciiAt(headerBytes, off + 8, "PSP GAME") ||
              hasAsciiAt(headerBytes, off + 0x400, "CD-XA001"))
          ) {
            return false;
          }
        }
      }
      return true;
    }
    return false;
  }
  if (activeSlug === "dc") {
    if (
      (detectedSlug === "psx" || detectedSlug === "psp") &&
      (lower.endsWith(".chd") || lower.endsWith(".bin") || lower.endsWith(".elf"))
    ) {
      if (headerBytes && headerBytes.byteLength >= 8) {
        if (
          hasAsciiAt(headerBytes, 0, "PS-X EXE") ||
          hasAsciiAt(headerBytes, 0, "CISO") ||
          hasAsciiAt(headerBytes, 0, "~PSP")
        ) {
          return false;
        }
        // MIPS ELF (e_machine = 8) belongs to PSP, not Dreamcast SH-4
        if (
          headerBytes.byteLength >= 20 &&
          headerBytes[0] === 0x7f &&
          headerBytes[1] === 0x45 &&
          headerBytes[2] === 0x4c &&
          headerBytes[3] === 0x46 &&
          headerBytes[18] === 0x08 &&
          headerBytes[19] === 0x00
        ) {
          return false;
        }
      }
      return true;
    }
    return false;
  }
  if (activeSlug === "neogeo" || activeSlug === "cps") {
    // Keep shared unencrypted .rom / .bin arcade ROM drops on the active Neo Geo / CPS system
    // rather than auto-switching away to MSX (.rom) or PSX (.bin without PSX header).
    if (detectedSlug === "msx" && lower.endsWith(".rom")) {
      return true;
    }
    if (detectedSlug === "psx" && lower.endsWith(".bin")) {
      if (headerBytes && headerBytes.byteLength >= 8 && hasAsciiAt(headerBytes, 0, "PS-X EXE")) {
        return false;
      }
      return true;
    }
    return false;
  }
  if (activeSlug === "ws") {
    // Keep shared .rom / .bin WonderSwan cartridge drops on active ws (sys-ws accepts
    // .ws/.wsc/.bin/.rom on Slot 0) rather than auto-switching away to MSX (.rom) or PSX (.bin),
    // unless an explicit PS-X EXE magic header is present.
    if (detectedSlug === "msx" && lower.endsWith(".rom")) {
      return true;
    }
    if (detectedSlug === "psx" && lower.endsWith(".bin")) {
      if (headerBytes && headerBytes.byteLength >= 8 && hasAsciiAt(headerBytes, 0, "PS-X EXE")) {
        return false;
      }
      return true;
    }
    return false;
  }
  if (activeSlug === "vb") {
    // Keep shared .bin Virtual Boy ROM drops on vb unless an explicit PS-X EXE magic is present.
    if (detectedSlug === "psx" && lower.endsWith(".bin")) {
      if (headerBytes && headerBytes.byteLength >= 8 && hasAsciiAt(headerBytes, 0, "PS-X EXE")) {
        return false;
      }
      return true;
    }
    return false;
  }
  if (activeSlug === "coleco" || activeSlug === "lynx") {
    // Keep shared .rom / .bin cartridge drops on active ColecoVision or Atari Lynx rather than
    // auto-switching away to MSX (.rom) or PSX (.bin), unless explicit PS-X EXE magic is present.
    if (detectedSlug === "msx" && lower.endsWith(".rom")) {
      return true;
    }
    if (detectedSlug === "psx" && lower.endsWith(".bin")) {
      if (headerBytes && headerBytes.byteLength >= 8 && hasAsciiAt(headerBytes, 0, "PS-X EXE")) {
        return false;
      }
      return true;
    }
    return false;
  }
  if (activeSlug === "atari") {
    // Keep shared headerless .bin Atari 2600 / 7800 ROM drops on active atari unless explicit
    // PS-X EXE magic is present.
    if (detectedSlug === "psx" && lower.endsWith(".bin")) {
      if (headerBytes && headerBytes.byteLength >= 8 && hasAsciiAt(headerBytes, 0, "PS-X EXE")) {
        return false;
      }
      return true;
    }
    return false;
  }
  if (activeSlug === "amiga") {
    // Keep unformatted/headerless .hdf hard disk drops on active Amiga unless an explicit
    // Sharp X68000 SASI/SCSI header ("X68SCSI1") is detected.
    if (detectedSlug === "x68k" && lower.endsWith(".hdf")) {
      if (headerBytes && headerBytes.byteLength >= 8 && hasAsciiAt(headerBytes, 0, "X68SCSI1")) {
        return false;
      }
      return true;
    }
    return false;
  }
  if (activeSlug !== "pce" || detectedSlug !== "psx") return false;
  if (!lower.endsWith(".cue") && !lower.endsWith(".bin") && !lower.endsWith(".chd")) {
    return false;
  }
  if (headerBytes && headerBytes.byteLength >= 8) {
    if (hasAsciiAt(headerBytes, 0, "PS-X EXE")) {
      return false;
    }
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
    const pvdOffsets = [0x8000, 16 * 2352 + 24, 16 * 2352 + 16];
    for (const off of pvdOffsets) {
      if (
        off + 40 <= headerBytes.byteLength &&
        headerBytes[off] === 0x01 &&
        hasAsciiAt(headerBytes, off + 1, "CD001") &&
        (hasAsciiAt(headerBytes, off + 8, psxSysId) || hasAsciiAt(headerBytes, off + 0x400, "CD-XA001"))
      ) {
        return false;
      }
    }
  }
  return true;
}

export interface SystemCalibrationRuntimeInputs {
  readonly snesConfig: SnesRuntimeConfig;
  readonly ndsConfig: NdsRuntimeConfig;
  readonly pspConfig: PspRuntimeConfig;
  readonly gbConfig: GbRuntimeConfig;
  readonly psxConfig: PsxRuntimeConfig;
  readonly mdConfig: MdRuntimeConfig;
  readonly n64Config: N64RuntimeConfig;
  readonly dcConfig: DcRuntimeConfig;
  readonly saturnConfig: SaturnRuntimeConfig;
  readonly cpsConfig: CpsRuntimeConfig;
  readonly mcdConfig?: McdRuntimeConfig;
  readonly amigaConfig?: AmigaRuntimeConfig;
}

/**
 * Resolves the authoritative per-system `CalibrationConfig` used by both Pure WASM and
 * Local Native Server modes on system switch and server library boot.
 */
export function resolveSystemCalibrationConfig(
  slug: SystemSlug,
  savedSysCal: Partial<CalibrationConfig> | null | undefined,
  configs: SystemCalibrationRuntimeInputs,
): CalibrationConfig {
  let calibration: CalibrationConfig = savedSysCal
    ? { ...createCalibrationForSystem(slug), ...savedSysCal }
    : createCalibrationForSystem(slug);
  if (slug === "snes") {
    calibration = {
      ...calibration,
      pseudoHiresBlend: configs.snesConfig.videoOptions.pseudoHiresBlend,
      deinterlace: configs.snesConfig.videoOptions.deinterlace,
    };
  } else if (slug === "nds") {
    calibration = {
      ...calibration,
      dualScreenLayout: configs.ndsConfig.dualScreenLayout,
      hingeGapPx: configs.ndsConfig.hingeGapPx,
      lcdColorCorrection: configs.ndsConfig.lcdColorCorrection,
      scale3d: configs.ndsConfig.internal3dScale,
    };
  } else if (slug === "psp") {
    calibration = {
      ...calibration,
      lcdColorCorrection: configs.pspConfig.lcdColorCorrection,
      scale3d: configs.pspConfig.internal3dScale,
    };
  } else if (slug === "gba") {
    // GBA reflective LCD color correction executes natively inside the 2D PPU via set_video_options
    calibration = {
      ...calibration,
      lcdColorCorrection: false,
    };
  } else if (slug === "gb") {
    calibration = {
      ...calibration,
      lcdColorCorrection: configs.gbConfig.cgbLcdColorCorrection,
    };
  } else if (slug === "psx") {
    calibration = {
      ...calibration,
      scale3d: configs.psxConfig.videoOptions.resolutionScale,
      deinterlace: configs.psxConfig.videoOptions.deinterlace,
    };
  } else if (slug === "md") {
    calibration = {
      ...calibration,
      deinterlace: configs.mdConfig.videoOptions.deinterlace,
    };
  } else if (slug === "n64") {
    calibration = {
      ...calibration,
      scale3d: configs.n64Config.videoOptions.internalScale,
      viAaDivot: configs.n64Config.videoOptions.viAaDivot,
      viGamma: configs.n64Config.videoOptions.viGamma,
      widescreen16x9: configs.n64Config.videoOptions.widescreen16x9,
      parMode: configs.n64Config.videoOptions.widescreen16x9 ? "16:9" : "4:3",
    };
  } else if (slug === "dc") {
    calibration = {
      ...calibration,
      scale3d: configs.dcConfig.videoOptions.internalScale,
      widescreen16x9: configs.dcConfig.videoOptions.widescreen16x9,
      parMode: configs.dcConfig.videoOptions.widescreen16x9 ? "16:9" : "4:3",
    };
  } else if (slug === "saturn") {
    calibration = {
      ...calibration,
      scale3d: configs.saturnConfig.videoOptions.internalScale,
      deinterlace: configs.saturnConfig.videoOptions.deinterlace,
    };
  } else if (slug === "cps") {
    calibration = {
      ...calibration,
      tateRotation: configs.cpsConfig.rotation,
      parMode: configs.cpsConfig.rotation === "normal" ? "4:3" : "3:4",
    };
  } else if (slug === "mcd") {
    calibration = {
      ...calibration,
      deinterlace:
        configs.mcdConfig?.videoOptions.deinterlace ?? DEFAULT_MCD_VIDEO_OPTIONS.deinterlace,
      lcdColorCorrection: false,
      widescreen16x9: undefined,
      tateRotation: undefined,
    };
  } else if (slug === "dos" || slug === "fmtowns" || slug === "c64" || slug === "coleco" || slug === "atari") {
    calibration = {
      ...calibration,
      lcdColorCorrection: false,
      widescreen16x9: undefined,
      tateRotation: undefined,
    };
  } else if (slug === "amiga") {
    calibration = {
      ...calibration,
      deinterlace:
        configs.amigaConfig?.deinterlace ?? DEFAULT_AMIGA_RUNTIME_CONFIG.deinterlace,
      lcdColorCorrection: false,
      widescreen16x9: undefined,
      tateRotation: undefined,
    };
  } else if (slug === "ws" || slug === "ngp" || slug === "vb" || slug === "lynx") {
    // WonderSwan Color, Neo Geo Pocket Color, Virtual Boy & Atari Lynx handle color/grid/stereo
    // output natively inside their 2D cores; keep shader uLcdGamma disabled and clear any leaked
    // widescreen/TATE flags so 1:1 PAR (including 102x160 Lynx TATE & 144x224 WS TATE) is preserved.
    calibration = {
      ...calibration,
      lcdColorCorrection: false,
      widescreen16x9: undefined,
      tateRotation: undefined,
    };
  }
  return { ...calibration, systemSlug: slug };
}

export interface BatteryFlushSlotPassFlags {
  readonly flushedNeoGeoMemcard?: boolean;
  readonly flushedDcVmuA1?: boolean;
  readonly flushedSaturnBupInt?: boolean;
  readonly flushedFmTownsCmos?: boolean;
  readonly flushedMcdBramInt?: boolean;
  readonly flushedC64EasyFlash?: boolean;
  readonly flushedAtariHsc?: boolean;
}

/**
 * Returns whether `slotId` should also be flushed via `flushSingleFloppySlot` during
 * `performBatteryFlush`. Dedicated cartridge battery/Flash save slots (including WS/NGP/VB
 * Slot 1 and already-flushed C64 EasyFlash Slot 4) are persisted via `flushBattery` into
 * OPFS `"saves"` and must NEVER be double-flushed or duplicated under mismatched keys.
 */
export function shouldFlushMediaSlotInBatteryPass(
  slug: SystemSlug,
  slotId: number,
  flags: BatteryFlushSlotPassFlags = {},
): boolean {
  return (
    !(slug === "snes" && slotId === SNES_MEDIA_SLOT.SRAM) &&
    !(slug === "nds" && slotId === NDS_MEDIA_SLOT.SAVE_BACKUP) &&
    !(slug === "psp" && slotId === PSP_MEDIA_SLOT.MEMORY_STICK) &&
    !(slug === "gba" && slotId === GBA_MEDIA_SLOT.SAVE) &&
    !(slug === "gb" && slotId === GB_MEDIA_SLOT.SAVE_RAM) &&
    !(slug === "pce" && slotId === PCE_MEDIA_SLOT.BRAM) &&
    !(slug === "md" && slotId === MD_MEDIA_SLOT.SAVE) &&
    !(slug === "32x" && slotId === SEGA32X_MEDIA_SLOT.SAVE) &&
    !(slug === "sms" && slotId === SMS_MEDIA_SLOT.SAVE) &&
    !(slug === "n64" && slotId === N64_MEDIA_SLOT.SAVE) &&
    !(slug === "cps" && slotId === CPS_MEDIA_SLOT.EEPROM) &&
    !(slug === "ws" && slotId === WS_MEDIA_SLOT.SRAM) &&
    !(slug === "ngp" && slotId === NGP_MEDIA_SLOT.FLASH) &&
    !(slug === "vb" && slotId === VB_MEDIA_SLOT.SRAM) &&
    !(slug === "coleco" && slotId === COLECO_MEDIA_SLOT.SAVE) &&
    !(slug === "lynx" && slotId === LYNX_MEDIA_SLOT.EEPROM) &&
    !(
      slug === "atari" &&
      Boolean(flags.flushedAtariHsc) &&
      slotId === ATARI_MEDIA_SLOT.HSC_NVRAM
    ) &&
    !(slug === "neogeo" && Boolean(flags.flushedNeoGeoMemcard) && slotId === NEOGEO_MEDIA_SLOT.MEMCARD) &&
    !(slug === "dc" && Boolean(flags.flushedDcVmuA1) && slotId === DC_MEDIA_SLOT.VMU_A1) &&
    !(
      slug === "saturn" &&
      Boolean(flags.flushedSaturnBupInt) &&
      slotId === SATURN_MEDIA_SLOT.BUP_INTERNAL
    ) &&
    !(
      slug === "fmtowns" &&
      Boolean(flags.flushedFmTownsCmos) &&
      slotId === FMTOWNS_MEDIA_SLOT.CMOS
    ) &&
    !(
      slug === "mcd" &&
      Boolean(flags.flushedMcdBramInt) &&
      slotId === MCD_MEDIA_SLOT.BRAM_INTERNAL
    ) &&
    !(
      slug === "c64" &&
      Boolean(flags.flushedC64EasyFlash) &&
      slotId === C64_MEDIA_SLOT.EASYFLASH
    ) &&
    !(slug === "x68k" && slotId === X68K_MEDIA_SLOT.HDD0) &&
    !(slug === "pc98" && slotId === PC98_MEDIA_SLOT.HDD0) &&
    !(slug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C) &&
    !(slug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0) &&
    !(slug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0)
  );
}

/**
 * Returns `true` when `flushSingleFloppySlot` must write `slotId` to the OPFS `"saves"`
 * namespace rather than `"floppies"`.
 */
export function isDedicatedSaveNamespaceMediaSlot(slug: SystemSlug, slotId: number): boolean {
  return (
    (slug === "psx" && (slotId === PSX_MEDIA_SLOT.MC0 || slotId === PSX_MEDIA_SLOT.MC1)) ||
    (slug === "n64" &&
      slotId >= N64_MEDIA_SLOT.MEMPAK1 &&
      slotId <= N64_MEDIA_SLOT.MEMPAK4) ||
    (slug === "dc" &&
      slotId >= DC_MEDIA_SLOT.VMU_A1 &&
      slotId <= DC_MEDIA_SLOT.VMU_D1) ||
    (slug === "saturn" &&
      (slotId === SATURN_MEDIA_SLOT.BUP_INTERNAL || slotId === SATURN_MEDIA_SLOT.BUP_CART)) ||
    (slug === "neogeo" &&
      (slotId === NEOGEO_MEDIA_SLOT.MEMCARD || slotId === NEOGEO_MEDIA_SLOT.NVRAM)) ||
    (slug === "cps" && slotId === CPS_MEDIA_SLOT.EEPROM) ||
    (slug === "ws" && slotId === WS_MEDIA_SLOT.SRAM) ||
    (slug === "ngp" && slotId === NGP_MEDIA_SLOT.FLASH) ||
    (slug === "vb" && slotId === VB_MEDIA_SLOT.SRAM) ||
    (slug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.CMOS) ||
    (slug === "mcd" &&
      (slotId === MCD_MEDIA_SLOT.BRAM_INTERNAL || slotId === MCD_MEDIA_SLOT.BRAM_CART)) ||
    (slug === "c64" && slotId === C64_MEDIA_SLOT.EASYFLASH) ||
    (slug === "coleco" && slotId === COLECO_MEDIA_SLOT.SAVE) ||
    (slug === "atari" &&
      (slotId === ATARI_MEDIA_SLOT.HSC_NVRAM || slotId === ATARI_MEDIA_SLOT.SAVEKEY_EEPROM)) ||
    (slug === "lynx" && slotId === LYNX_MEDIA_SLOT.EEPROM)
  );
}

/**
 * Determines whether the active system still has primary playable media mounted (as opposed to
 * only a secondary battery/SRAM/Flash/Memory Card save slot).
 */
export function hasPrimaryMountedMedia(
  slug: SystemSlug,
  mountedSlots: ReadonlyMap<number, unknown> | ReadonlySet<number>,
): boolean {
  switch (slug) {
    case "snes":
      return mountedSlots.has(SNES_MEDIA_SLOT.CARTRIDGE);
    case "nds":
      return mountedSlots.has(NDS_MEDIA_SLOT.GAME_CARD);
    case "psp":
      return mountedSlots.has(PSP_MEDIA_SLOT.UMD_DISC);
    case "gba":
      return mountedSlots.has(GBA_MEDIA_SLOT.CARTRIDGE);
    case "gb":
      return mountedSlots.has(GB_MEDIA_SLOT.CARTRIDGE);
    case "pce":
      return (
        mountedSlots.has(PCE_MEDIA_SLOT.HUCARD) || mountedSlots.has(PCE_MEDIA_SLOT.CDROM_DISC)
      );
    case "md":
      return mountedSlots.has(MD_MEDIA_SLOT.CARTRIDGE);
    case "32x":
      return mountedSlots.has(SEGA32X_MEDIA_SLOT.CARTRIDGE);
    case "sms":
      return mountedSlots.has(SMS_MEDIA_SLOT.CARTRIDGE);
    case "n64":
      return mountedSlots.has(N64_MEDIA_SLOT.CARTRIDGE);
    case "neogeo":
      return mountedSlots.has(NEOGEO_MEDIA_SLOT.CART);
    case "cps":
      return mountedSlots.has(CPS_MEDIA_SLOT.ROMSET);
    case "ws":
      return mountedSlots.has(WS_MEDIA_SLOT.CART);
    case "ngp":
      return mountedSlots.has(NGP_MEDIA_SLOT.CART);
    case "vb":
      return mountedSlots.has(VB_MEDIA_SLOT.CART);
    case "mcd":
      return mountedSlots.has(MCD_MEDIA_SLOT.DISC);
    case "fmtowns":
      return (
        mountedSlots.has(FMTOWNS_MEDIA_SLOT.CDROM) ||
        mountedSlots.has(FMTOWNS_MEDIA_SLOT.FDD0) ||
        mountedSlots.has(FMTOWNS_MEDIA_SLOT.FDD1) ||
        mountedSlots.has(FMTOWNS_MEDIA_SLOT.HDD0)
      );
    case "dos":
      return (
        mountedSlots.has(DOS_MEDIA_SLOT.FDD_A) ||
        mountedSlots.has(DOS_MEDIA_SLOT.FDD_B) ||
        mountedSlots.has(DOS_MEDIA_SLOT.HDD_C) ||
        mountedSlots.has(DOS_MEDIA_SLOT.CDROM) ||
        mountedSlots.has(DOS_MEDIA_SLOT.EXEC)
      );
    case "c64":
      return (
        mountedSlots.has(C64_MEDIA_SLOT.CARTRIDGE) ||
        mountedSlots.has(C64_MEDIA_SLOT.DISK8) ||
        mountedSlots.has(C64_MEDIA_SLOT.TAPE) ||
        mountedSlots.has(C64_MEDIA_SLOT.PRG) ||
        mountedSlots.has(C64_MEDIA_SLOT.EASYFLASH)
      );
    case "amiga":
      return (
        mountedSlots.has(AMIGA_MEDIA_SLOT.DF0) ||
        mountedSlots.has(AMIGA_MEDIA_SLOT.DF1) ||
        mountedSlots.has(AMIGA_MEDIA_SLOT.DF2) ||
        mountedSlots.has(AMIGA_MEDIA_SLOT.DF3) ||
        mountedSlots.has(AMIGA_MEDIA_SLOT.HDF0)
      );
    case "coleco":
      return mountedSlots.has(COLECO_MEDIA_SLOT.CARTRIDGE);
    case "atari":
      return mountedSlots.has(ATARI_MEDIA_SLOT.CARTRIDGE);
    case "lynx":
      return mountedSlots.has(LYNX_MEDIA_SLOT.CART);
    default:
      return mountedSlots.size > 0;
  }
}

/**
 * Mounts BYO firmware on Local Native Server first and persists to OPFS only on acceptance,
 * deleting any stale/rejected OPFS entry if the server rejects the image.
 */
export async function mountServerFirmwareWithOpfsCleanup(params: {
  readonly slug: SystemSlug;
  readonly key: string;
  readonly bytes: Uint8Array;
  readonly mountFirmware: (key: string, bytes: Uint8Array) => Promise<unknown>;
  readonly writeFirmware: (slug: SystemSlug, key: string, bytes: Uint8Array) => Promise<unknown>;
  readonly deleteFirmware: (slug: SystemSlug, key: string) => Promise<unknown>;
}): Promise<{ readonly ok: true } | { readonly ok: false; readonly error: string }> {
  try {
    await params.mountFirmware(params.key, params.bytes);
  } catch (err) {
    await params.deleteFirmware(params.slug, params.key);
    return {
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    };
  }
  await params.writeFirmware(params.slug, params.key, params.bytes);
  return { ok: true };
}

/**
 * Returns the dedicated global multi-tab `BroadcastChannel` OPFS lock key for systems whose
 * battery-backed CMOS/BRAM files are shared across all titles (`mcd-bram`, `fmtowns-cmos`),
 * or `null` for systems whose battery saves are scoped per media key.
 */
export function getGlobalSystemSaveLockKey(slug: SystemSlug): string | null {
  if (slug === "mcd") return MCD_BRAM_LOCK_KEY;
  if (slug === "fmtowns") return FMTOWNS_CMOS_LOCK_KEY;
  if (slug === "atari") return ATARI_HSC_LOCK_KEY;
  return null;
}

/**
 * Resolves the optical disc media slot ID used when routing UI disc-swap actions through
 * `LocalServerCore.mountDragFile`.
 */
export function resolveLocalServerDiscSwapSlot(
  slug: "dos" | "fmtowns" | "mcd" | "saturn",
): number {
  switch (slug) {
    case "dos":
      return DOS_MEDIA_SLOT.CDROM;
    case "fmtowns":
      return FMTOWNS_MEDIA_SLOT.CDROM;
    case "mcd":
      return MCD_MEDIA_SLOT.DISC;
    case "saturn":
      return SATURN_MEDIA_SLOT.DISC;
  }
}

/**
 * Returns dependent per-game save slots that should be cleared from UI slot metadata when the
 * primary cartridge/disc slot (`slotId`) is ejected. Shared console NVRAM (such as Atari 7800
 * `HSC_NVRAM`, Saturn internal BUP, or MCD internal BRAM) is intentionally preserved.
 */
export function getDependentMediaSlotsOnPrimaryEject(
  slug: SystemSlug,
  slotId: number,
  remainingMountedSlots?: ReadonlySet<number> | ReadonlyMap<number, unknown>,
): readonly number[] {
  switch (slug) {
    case "snes":
      return slotId === SNES_MEDIA_SLOT.CARTRIDGE ? [SNES_MEDIA_SLOT.SRAM] : [];
    case "nds":
      return slotId === NDS_MEDIA_SLOT.GAME_CARD ? [NDS_MEDIA_SLOT.SAVE_BACKUP] : [];
    case "psp":
      return slotId === PSP_MEDIA_SLOT.UMD_DISC ? [PSP_MEDIA_SLOT.MEMORY_STICK] : [];
    case "gba":
      return slotId === GBA_MEDIA_SLOT.CARTRIDGE ? [GBA_MEDIA_SLOT.SAVE] : [];
    case "gb":
      return slotId === GB_MEDIA_SLOT.CARTRIDGE ? [GB_MEDIA_SLOT.SAVE_RAM] : [];
    case "md":
      return slotId === MD_MEDIA_SLOT.CARTRIDGE ? [MD_MEDIA_SLOT.SAVE] : [];
    case "32x":
      return slotId === SEGA32X_MEDIA_SLOT.CARTRIDGE ? [SEGA32X_MEDIA_SLOT.SAVE] : [];
    case "sms":
      return slotId === SMS_MEDIA_SLOT.CARTRIDGE ? [SMS_MEDIA_SLOT.SAVE] : [];
    case "n64":
      return slotId === N64_MEDIA_SLOT.CARTRIDGE ? [N64_MEDIA_SLOT.SAVE] : [];
    case "cps":
      return slotId === CPS_MEDIA_SLOT.ROMSET ? [CPS_MEDIA_SLOT.EEPROM] : [];
    case "ws":
      return slotId === WS_MEDIA_SLOT.CART ? [WS_MEDIA_SLOT.SRAM] : [];
    case "ngp":
      return slotId === NGP_MEDIA_SLOT.CART ? [NGP_MEDIA_SLOT.FLASH] : [];
    case "vb":
      return slotId === VB_MEDIA_SLOT.CART ? [VB_MEDIA_SLOT.SRAM] : [];
    case "coleco":
      return slotId === COLECO_MEDIA_SLOT.CARTRIDGE ? [COLECO_MEDIA_SLOT.SAVE] : [];
    case "atari":
      return slotId === ATARI_MEDIA_SLOT.CARTRIDGE ? [ATARI_MEDIA_SLOT.SAVEKEY_EEPROM] : [];
    case "lynx":
      return slotId === LYNX_MEDIA_SLOT.CART ? [LYNX_MEDIA_SLOT.EEPROM] : [];
    case "pce": {
      if (
        remainingMountedSlots &&
        !remainingMountedSlots.has(PCE_MEDIA_SLOT.HUCARD) &&
        !remainingMountedSlots.has(PCE_MEDIA_SLOT.CDROM_DISC)
      ) {
        return [PCE_MEDIA_SLOT.BRAM];
      }
      return [];
    }
    default:
      return [];
  }
}

/**
 * Resolves the active Atari console hardware model (`"atari2600"` vs `"atari7800"`) for UI
 * layout and Local Server parity from explicit config, server report, cartridge header bytes,
 * or filename/descriptor hints.
 */
export function resolveAtariActiveModelFromMedia(
  configuredModel: AtariModel,
  filename?: string,
  headerBytes?: Uint8Array,
  serverReportedModel?: AtariActiveModel | null,
  displayName?: string,
): AtariActiveModel {
  if (configuredModel === "atari2600" || configuredModel === "atari7800") {
    return configuredModel;
  }
  if (serverReportedModel === "atari2600" || serverReportedModel === "atari7800") {
    return serverReportedModel;
  }
  if (filename && headerBytes && headerBytes.byteLength > 0) {
    return inspectAtariMediaHeader(filename, headerBytes).detectedModel;
  }
  if (filename && filename.toLowerCase().endsWith(".a78")) {
    return "atari7800";
  }
  if (displayName && displayName.includes("7800")) {
    return "atari7800";
  }
  return "atari2600";
}

/**
 * Strips browser-only keys (such as `useWasmJit`) from Local Native Server `set_config`
 * payloads so connecting from a browser session never disables native Cranelift JIT.
 */
export function sanitizeLocalServerConfigPatch(
  patch: Record<string, unknown>,
): Record<string, unknown> {
  const sanitized: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(patch)) {
    if (key === "useWasmJit") continue;
    sanitized[key] = value;
  }
  return sanitized;
}
