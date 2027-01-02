// SPDX-License-Identifier: MIT
// Built-in clean-room interactive test-pattern mock core adapter (used until per-system .wasm is placed in public/wasm/).

import {
  applyCgbLcdColorCorrectionRgb,
  applyGgLcdColorCorrectionRgb,
  applyPceCompositeColorSpaceRgb,
  cloneGbDmgPalette,
  compositeVbStereoPixel,
  generateNtscYiqPalette,
  ggCram12ToRgb888,
  mdCram9ToRgb888,
  pceVceGrb333ToRgb888,
  resolveAmigaNativeFps,
  resolveAtariDisplayDimensions,
  resolveAtariNativeFps,
  resolveC64DisplayDimensions,
  resolveC64NativeFps,
  resolveColecoDisplayDimensions,
  resolveColecoNativeFps,
  resolveCpsDisplayDimensions,
  resolveGbDmgPalette,
  resolveLynxDisplayDimensions,
  resolveMcdNativeFps,
  resolveNeoGeoNativeFps,
  resolveNgpMonoPaletteRgb,
  resolveSaturnNativeFps,
  resolveSega32xNativeFps,
  resolveVbDisplayDimensions,
  resolveWsDisplayDimensions,
  resolveWsMonoPaletteRgb,
  smsCram6ToRgb888,
} from "../renderer/calibration.js";
import {
  createBlankPsxMemoryCard,
  createDefaultGbMbc3Rtc,
  createFormattedAtariHscNvram,
  createFormattedAtariSaveKeyEeprom,
  createFormattedColecoEeprom,
  createFormattedCpsEeprom,
  createFormattedFmTownsCmos,
  createFormattedLynxEeprom,
  createFormattedMcdBram,
  createFormattedNeoGeoMemcard,
  createFormattedNeoGeoNvram,
  createFormattedNgpFlashSave,
  createFormattedPceBram,
  createFormattedSaturnBackupRam,
  createFormattedVbSram,
  createFormattedWsSram,
  inspectAmigaMediaHeader,
  inspectAtariMediaHeader,
  inspectC64MediaHeader,
  inspectColecoMediaHeader,
  inspectCpsMediaHeader,
  inspectDosMediaHeader,
  inspectFmTownsMediaHeader,
  inspectLynxMediaHeader,
  inspectGbCartridgeHeader,
  inspectMcdMediaHeader,
  inspectMdMediaHeader,
  inspectNeoGeoMediaHeader,
  inspectNgpCartridgeHeader,
  inspectSega32xMediaHeader,
  inspectSmsMediaHeader,
  inspectVbCartridgeHeader,
  inspectWsCartridgeHeader,
  normalizePceBramBytes,
  packGbBatteryAndRtc,
  PC98_COW_BLOCK_SIZE,
  unpackGbBatteryAndRtc,
  validateAmigaFirmwareBytes,
  validateAtariFirmwareBytes,
  validateC64FirmwareBytes,
  validateColecoFirmwareBytes,
  validateDcFirmwareBytes,
  validateDosFirmwareBytes,
  validateFmTownsFirmwareBytes,
  validateLynxFirmwareBytes,
  validateGbBootRomBytes,
  validateMcdFirmwareBytes,
  validateNeoGeoFirmwareBytes,
  validateNgpFirmwareBytes,
  validatePc88FirmwareBytes,
  validatePc98FirmwareBytes,
  validatePceSysCardBytes,
  validatePsxBiosBytes,
  validateSaturnFirmwareBytes,
  validateSega32xFirmwareBytes,
  validateSmsFirmwareBytes,
  validateWsFirmwareBytes,
  validateX68kFirmwareBytes,
} from "../storage/opfs-store.js";
import { MemoryBlockDevice } from "../storage/block-storage.js";
import {
  CowBlockDevice,
  decodeWcovOverlay,
  encodeWcovOverlay,
  WCOV_ENTRY_HEADER_BYTES,
  WCOV_HEADER_BYTES,
} from "../storage/cow-overlay.js";
import {
  CAPTURE_RTT_FLAG,
  createDefaultDcPvr2FogTable,
  createDefaultDcPvr2Slot0,
  createDefaultN64RdpSlot0,
  createDefaultNds3dSlot0,
  createDefaultNds3dSlot1,
  createDefaultPspGuSlot0,
  createDefaultPsx3dSlot0,
  createDefaultSaturnVdp1Slot0,
  DC_BLEND_FACTOR,
  DC_DEPTH_FUNC,
  DC_FOG_MODE,
  DC_LIST_TYPE,
  DC_MV_TAG,
  DC_PVR2_VERTEX_STRIDE_BYTES,
  DC_TEX_ENV_MODE,
  DC_TEX_FLAG,
  GpuCommandStreamBuilder,
  GpuIndexFormat,
  GpuPrimitiveTopology,
  N64_PIPELINE_FLAG,
  N64_RDP_CMD,
  N64_RDP_LLE_SLOT,
  N64_RDP_TMEM_BYTES,
  N64_RDP_TMEM_SLOT,
  N64_RDP_VERTEX_STRIDE_BYTES,
  N64_RDP1_FLAG,
  N64_TEX_FLAG,
  NDS_3D_VERTEX_STRIDE_BYTES,
  NDS_DISP3DCNT_BIT,
  NDS_TEX_FLAG,
  packDcPvr2BindFlags,
  packDcPvr2DisplayCtrl,
  packDcPvr2FogTable,
  packDcPvr2UniformSlot0,
  packN64Rdp1Payload,
  packN64RdpUniformSlot0,
  packN64ViCtrl,
  packNds3dUniformSlot0,
  packNds3dUniformSlot1,
  packNds3dVertexAttr,
  packPspGuUniformSlot0,
  packPspGuVertexAttr,
  packPsx3dUniformSlot0,
  packPsx3dVertexAttr,
  packSaturnVdp1BindFlags,
  packSaturnVdp1UniformSlot0,
  PSP_ALPHA_FUNC,
  PSP_GU_BASE_HEIGHT,
  PSP_GU_BASE_WIDTH,
  PSP_GU_FLAG_BIT,
  PSP_GU_VERTEX_STRIDE_BYTES,
  PSP_TEX_FLAG,
  PSP_TEX_FUNC,
  PSX_3D_BASE_HEIGHT,
  PSX_3D_BASE_WIDTH,
  PSX_3D_FLAG_BIT,
  PSX_3D_MAX_HEIGHT,
  PSX_3D_MAX_WIDTH,
  PSX_3D_VERTEX_STRIDE_BYTES,
  PSX_BLEND_MODE,
  PSX_TEX_DEPTH,
  PSX_TEX_FLAG,
  SATURN_BLEND_MODE,
  SATURN_MESH_FLAG,
  SATURN_PASS_KIND,
  SATURN_TEX_MODE,
  SATURN_UNIFORM_FLAG,
  SATURN_VDP1_VERTEX_STRIDE_BYTES,
} from "../renderer/gpu-command-decoder.js";
import { ShaderPipelineId } from "../renderer/types.js";
import {
  DcCodeBreakerDecoder,
  McdCheatDecoder,
  N64GameSharkDecoder,
  PsxGameSharkDecoder,
  SaturnActionReplayDecoder,
} from "./cheats.js";
import {
  ATARI_BUTTON_BITS,
  ATARI_SYSTEM_FLAGS,
  AXIS_INDEX,
  COLECO_BUTTON_BITS,
  CPS_BUTTON_BITS,
  createEmptyInputFrame,
  LYNX_BUTTON_BITS,
  MIC_FLAG,
  NEOGEO_BUTTON_BITS,
  NGP_BUTTON_BITS,
  PAD_BIT,
  POINTER_FLAG,
  unpackInputFrame,
  VB_BUTTON_BITS,
  WS_BUTTON_BITS,
} from "./input-frame.js";
import { rotateCpsDpadBits } from "../worker/cps-control.js";
import { resolveLynxEffectiveOrientation, rotateLynxInputBits } from "../worker/lynx-control.js";
import { resolveWsEffectiveVertical, rotateWsInputBits } from "../worker/ws-control.js";
import { decodeWmlt, encodeWmlt } from "./rewind-and-containers.js";
import {
  AMIGA_DISPLAY_HEIGHT,
  AMIGA_DISPLAY_MAX_HEIGHT,
  AMIGA_DISPLAY_MAX_WIDTH,
  AMIGA_DISPLAY_NTSC_HEIGHT,
  AMIGA_DISPLAY_WIDTH,
  AMIGA_FIRMWARE_SIZES,
  AMIGA_MEDIA_SLOT,
  AMIGA_PAL_FPS,
  ATARI_2600_DISPLAY_WIDTH,
  ATARI_2600_NTSC_HEIGHT,
  ATARI_DISPLAY_MAX_HEIGHT,
  ATARI_DISPLAY_MAX_WIDTH,
  ATARI_HSC_NVRAM_SIZE_BYTES,
  ATARI_MEDIA_SLOT,
  ATARI_NTSC_FPS,
  ATARI_SAVEKEY_EEPROM_SIZE_BYTES,
  C64_DISPLAY_HEIGHT,
  C64_DISPLAY_MAX_HEIGHT,
  C64_DISPLAY_MAX_WIDTH,
  C64_DISPLAY_WIDTH,
  C64_FIRMWARE_SIZES,
  C64_MEDIA_SLOT,
  C64_PAL_FPS,
  COLECO_BIOS_SIZE_BYTES,
  COLECO_DISPLAY_HEIGHT,
  COLECO_DISPLAY_MAX_HEIGHT,
  COLECO_DISPLAY_MAX_WIDTH,
  COLECO_DISPLAY_WIDTH,
  COLECO_EEPROM_DEFAULT_SIZE_BYTES,
  COLECO_MEDIA_SLOT,
  COLECO_NTSC_FPS,
  CPS_DISPLAY_HEIGHT,
  CPS_DISPLAY_MAX_HEIGHT,
  CPS_DISPLAY_MAX_WIDTH,
  CPS_DISPLAY_WIDTH,
  CPS_EEPROM_SIZE_BYTES,
  CPS_FPS,
  CPS_MEDIA_SLOT,
  createZeroRumbleState,
  DC_BIOS_SIZE_BYTES,
  DC_DISPLAY_HEIGHT,
  DC_DISPLAY_WIDTH,
  DC_FLASH_SIZE_BYTES,
  DC_MEDIA_SLOT,
  DC_NTSC_FPS,
  DC_PAL_FPS,
  DC_VGA_FPS,
  DC_VMU_LCD_HEIGHT,
  DC_VMU_LCD_WIDTH,
  DC_VMU_SIZE_BYTES,
  DEFAULT_AMIGA_A1200_CONFIG,
  DEFAULT_AMIGA_A500_CONFIG,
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
  DEFAULT_GBA_VIDEO_OPTIONS,
  DEFAULT_MCD_RUNTIME_CONFIG,
  DEFAULT_MCD_VIDEO_OPTIONS,
  DEFAULT_MD_VIDEO_OPTIONS,
  DEFAULT_MSX_EXPANSION_AUDIO,
  DEFAULT_N64_RUNTIME_CONFIG,
  DEFAULT_N64_VIDEO_OPTIONS,
  DEFAULT_NEOGEO_RUNTIME_CONFIG,
  DEFAULT_NGP_RUNTIME_CONFIG,
  DEFAULT_PC88_RUNTIME_CONFIG,
  DEFAULT_PC98_RUNTIME_CONFIG,
  DEFAULT_PCE_PAD_CONFIG,
  DEFAULT_PCE_VIDEO_OPTIONS,
  DEFAULT_PSX_VIDEO_OPTIONS,
  DEFAULT_SATURN_RUNTIME_CONFIG,
  DEFAULT_SATURN_VIDEO_OPTIONS,
  DEFAULT_SEGA32X_RUNTIME_CONFIG,
  DEFAULT_SEGA32X_VIDEO_OPTIONS,
  DEFAULT_SMS_VIDEO_OPTIONS,
  DEFAULT_SNES_VIDEO_OPTIONS,
  DEFAULT_VB_RUNTIME_CONFIG,
  DEFAULT_WS_RUNTIME_CONFIG,
  DEFAULT_X68K_RUNTIME_CONFIG,
  DEFAULT_X68K_VIDEO_OPTIONS,
  DOS_DISPLAY_HEIGHT,
  DOS_DISPLAY_MAX_HEIGHT,
  DOS_DISPLAY_MAX_WIDTH,
  DOS_DISPLAY_WIDTH,
  DOS_FIRMWARE_SIZES,
  DOS_FPS_60,
  DOS_FPS_VGA_70,
  DOS_MEDIA_SLOT,
  DOS_RAM_MAX_MB,
  DOS_RAM_MIN_MB,
  FMTOWNS_CMOS_SIZE_BYTES,
  FMTOWNS_DISPLAY_HEIGHT,
  FMTOWNS_DISPLAY_MAX_HEIGHT,
  FMTOWNS_DISPLAY_MAX_WIDTH,
  FMTOWNS_DISPLAY_WIDTH,
  FMTOWNS_FIRMWARE_SIZES,
  FMTOWNS_FPS_NTSC,
  FMTOWNS_MEDIA_SLOT,
  FMTOWNS_RAM_MAX_MB,
  FMTOWNS_RAM_MIN_MB,
  GB_BOOT_ROM_SIZE_BYTES,
  GB_DISPLAY_HEIGHT,
  GB_DISPLAY_WIDTH,
  GB_DMG_PALETTE_CLASSIC_OLIVE,
  GB_FPS,
  GB_MBC3_RTC_BYTES,
  GB_MEDIA_SLOT,
  GBA_FPS,
  GBA_MEDIA_SLOT,
  GBC_BOOT_ROM_SIZE_BYTES,
  GG_DISPLAY_HEIGHT,
  GG_DISPLAY_WIDTH,
  LYNX_BOOT_ROM_SIZE_BYTES,
  LYNX_DISPLAY_HEIGHT,
  LYNX_DISPLAY_MAX_HEIGHT,
  LYNX_DISPLAY_MAX_WIDTH,
  LYNX_DISPLAY_WIDTH,
  LYNX_EEPROM_DEFAULT_SIZE_BYTES,
  LYNX_FPS,
  LYNX_MEDIA_SLOT,
  MCD_BIOS_SIZE_BYTES,
  MCD_BRAM_CART_SIZE_BYTES,
  MCD_BRAM_INT_SIZE_BYTES,
  MCD_DISPLAY_HEIGHT,
  MCD_DISPLAY_MAX_HEIGHT,
  MCD_DISPLAY_MAX_WIDTH,
  MCD_DISPLAY_WIDTH,
  MCD_MEDIA_SLOT,
  MCD_NTSC_FPS,
  MCD_PAL_FPS,
  MD_DISPLAY_HEIGHT,
  MD_DISPLAY_MAX_HEIGHT,
  MD_DISPLAY_MAX_WIDTH,
  MD_DISPLAY_WIDTH,
  MD_MEDIA_SLOT,
  MD_NTSC_FPS,
  MD_PAL_FPS,
  MSX_MEDIA_SLOT,
  N64_DISPLAY_BASE_HEIGHT,
  N64_DISPLAY_BASE_WIDTH,
  N64_DISPLAY_MAX_HEIGHT,
  N64_DISPLAY_MAX_WIDTH,
  N64_MEDIA_SLOT,
  N64_MEMPAK_SIZE_BYTES,
  N64_NTSC_FPS,
  N64_PAL_FPS,
  NDS_FPS,
  NDS_MEDIA_SLOT,
  PC88_DISPLAY_HEIGHT,
  PC88_DISPLAY_WIDTH,
  PC88_FPS_15KHZ,
  PC88_FPS_24KHZ,
  PC88_MEDIA_SLOT,
  PC98_DISPLAY_HEIGHT_24K,
  PC98_DISPLAY_HEIGHT_31K,
  PC98_DISPLAY_MAX_HEIGHT,
  PC98_DISPLAY_MAX_WIDTH,
  PC98_DISPLAY_WIDTH,
  PC98_FIRMWARE_SIZES,
  PC98_FPS_24KHZ,
  PC98_FPS_31KHZ,
  PC98_MEDIA_SLOT,
  PCE_DISPLAY_MAX_HEIGHT,
  PCE_DISPLAY_MAX_WIDTH,
  PCE_FPS,
  PCE_MEDIA_SLOT,
  PCE_SYSCARD_EXPECTED_SIZE_BYTES,
  PSP_FPS,
  PSP_MEDIA_SLOT,
  PSX_BIOS_SIZE_BYTES,
  PSX_MEDIA_SLOT,
  PSX_NTSC_FPS,
  PSX_PAL_FPS,
  SATURN_BIOS_SIZE_BYTES,
  SATURN_BUP_CART_4M_BYTES,
  SATURN_BUP_CART_512K_BYTES,
  SATURN_BUP_INT_SIZE_BYTES,
  SATURN_DISPLAY_HEIGHT,
  SATURN_DISPLAY_MAX_HEIGHT,
  SATURN_DISPLAY_MAX_WIDTH,
  SATURN_DISPLAY_WIDTH,
  SATURN_MEDIA_SLOT,
  SATURN_NTSC_FPS,
  NEOGEO_AES_FPS,
  NEOGEO_BIOS_SIZE_BYTES,
  NEOGEO_DISPLAY_CROPPED_WIDTH,
  NEOGEO_DISPLAY_HEIGHT,
  NEOGEO_DISPLAY_WIDTH,
  NEOGEO_MEDIA_SLOT,
  NEOGEO_MEMCARD_SIZE_BYTES,
  NEOGEO_MVS_NVRAM_SIZE_BYTES,
  NGP_BIOS_SIZE_BYTES,
  NGP_DISPLAY_HEIGHT,
  NGP_DISPLAY_WIDTH,
  NGP_FPS,
  NGP_MEDIA_SLOT,
  SEGA32X_BOOT_G_SIZE_BYTES,
  SEGA32X_BOOT_M_SIZE_BYTES,
  SEGA32X_BOOT_S_SIZE_BYTES,
  SEGA32X_DISPLAY_HEIGHT,
  SEGA32X_DISPLAY_WIDTH,
  SEGA32X_MEDIA_SLOT,
  SEGA32X_NTSC_FPS,
  SEGA32X_PAL_FPS,
  SMS_DISPLAY_HEIGHT,
  SMS_DISPLAY_MAX_HEIGHT,
  SMS_DISPLAY_MAX_WIDTH,
  SMS_DISPLAY_WIDTH,
  SMS_MEDIA_SLOT,
  SMS_NTSC_FPS,
  SMS_PAL_FPS,
  SNES_MEDIA_SLOT,
  SNES_NTSC_FPS,
  SNES_PAL_FPS,
  SystemId,
  systemIdFromSlug,
  VB_DISPLAY_HEIGHT,
  VB_DISPLAY_MAX_HEIGHT,
  VB_DISPLAY_MAX_WIDTH,
  VB_DISPLAY_WIDTH,
  VB_FPS,
  VB_MEDIA_SLOT,
  VB_SRAM_DEFAULT_SIZE_BYTES,
  WS_BOOT_COLOR_SIZE_BYTES,
  WS_DISPLAY_HEIGHT,
  WS_DISPLAY_MAX_HEIGHT,
  WS_DISPLAY_MAX_WIDTH,
  WS_DISPLAY_WIDTH,
  WS_FPS,
  WS_MEDIA_SLOT,
  WS_SRAM_DEFAULT_SIZE_BYTES,
  X68K_CGROM_SIZE_BYTES,
  X68K_DISPLAY_MAX_HEIGHT,
  X68K_DISPLAY_MAX_WIDTH,
  X68K_FPS_15KHZ,
  X68K_FPS_31KHZ,
  X68K_IPL_ROM_SIZE_BYTES,
  X68K_MEDIA_SLOT,
  X68K_RAM_MAX_MB,
  X68K_RAM_MIN_MB,
  X68K_SCSI_ROM_SIZE_BYTES,
  type AmigaAudioFilterMode,
  type AmigaChipRamKb,
  type AmigaCowStats,
  type AmigaDeinterlaceMode,
  type AmigaFastRamMb,
  type AmigaModel,
  type AmigaRegion,
  type AmigaRuntimeConfig,
  type AmigaSlowRamKb,
  type AtariActiveModel,
  type AtariControllerMode,
  type AtariModel,
  type AtariPokeyMode,
  type AtariRegion,
  type AtariRuntimeConfig,
  type C64Region,
  type C64RuntimeConfig,
  type C64SidModel,
  type CassetteStatus,
  type CheatEntry,
  type ColecoBiosMode,
  type ColecoControllerMode,
  type ColecoRegion,
  type ColecoRuntimeConfig,
  type CoreInstance,
  type CpsBoardProfile,
  type CpsPlayers,
  type CpsRegion,
  type CpsRotation,
  type CpsRuntimeConfig,
  type DcCableKind,
  type DcMaplePorts,
  type DcMapleSlotKind,
  type DcRegion,
  type DcRuntimeConfig,
  type DcVideoOptions,
  type DosCowStats,
  type DosJitStats,
  type DosMachineProfile,
  type DosRuntimeConfig,
  type FmTownsCowStats,
  type FmTownsJitStats,
  type FmTownsMachineProfile,
  type FmTownsRuntimeConfig,
  type FmTownsScanlineMode,
  type FrameStats,
  type GbCartridgeHeaderInfo,
  type GbDmgPaletteColors,
  type GbDmgPalettePreset,
  type GbHardwareProfile,
  type GbMbc3RtcState,
  type GbaVideoOptions,
  type InterlaceField,
  type LynxBiosMode,
  type LynxEffectiveOrientation,
  type LynxModel,
  type LynxOrientation,
  type LynxRuntimeConfig,
  type McdPadMode,
  type McdRegion,
  type McdRuntimeConfig,
  type McdVideoOptions,
  type MdPadMode,
  type MdRegion,
  type MdVideoOptions,
  type MsxExpansionAudioConfig,
  type MsxMachineProfile,
  type MsxProfileConfig,
  type MsxRegion,
  type N64ControllerPaks,
  type N64PakKind,
  type N64RdpMode,
  type N64Region,
  type Saturn3dScale,
  type SaturnCartSlot,
  type SaturnPadMode,
  type SaturnRegion,
  type SaturnRuntimeConfig,
  type SaturnVideoOptions,
  type Sega32xPadMode,
  type Sega32xRegion,
  type Sega32xRuntimeConfig,
  type Sega32xVideoOptions,
  type N64RspMode,
  type N64RuntimeConfig,
  type N64VideoOptions,
  type Nds3dScale,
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
  type Pc88DiskSlotInfo,
  type Pc88MachineProfile,
  type Pc88RuntimeConfig,
  type Pc98CowStats,
  type Pc98DiskSlotInfo,
  type Pc98HostMediaReadFn,
  type Pc98JitStats,
  type Pc98MachineProfile,
  type Pc98RuntimeConfig,
  type Pc98SoundBoard,
  type PceHardwareProfile,
  type PcePadConfig,
  type PceVideoOptions,
  type Psp3dScale,
  type PspUtilityDialogRequest,
  type PspUtilityDialogResponse,
  type PsxControllerMode,
  type PsxRegion,
  type PsxVideoOptions,
  type ResetKind,
  type RumbleState,
  type SmsProfile,
  type SmsVideoOptions,
  type SnesMousePort,
  type SnesRegion,
  type SnesVideoOptions,
  type SystemDescriptor,
  type SystemSlug,
  type VbEyeSelect,
  type VbRuntimeConfig,
  type VbStereoMode,
  type VideoSurfaceView,
  type WsModel,
  type WsMonoPalette,
  type WsOrientation,
  type WsRuntimeConfig,
  type X68kCowOverlayStats,
  type X68kMachineProfile,
  type X68kRuntimeConfig,
  type X68kVideoOptions,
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

export function pc88ProfileDisplayName(profile: Pc88MachineProfile): string {
  return profile === "ma" ? "PC-8801MA" : "PC-8801mkII SR";
}

export function pc98ProfileDisplayName(profile: Pc98MachineProfile): string {
  switch (profile) {
    case "pc9801vm":
      return "NEC PC-9801VM";
    case "pc9801vx":
      return "NEC PC-9801VX";
    case "pc9821":
    default:
      return "NEC PC-9821";
  }
}

export function smsProfileDisplayName(profile: SmsProfile): string {
  switch (profile) {
    case "sms-ntsc":
      return "SMS (NTSC)";
    case "sms-pal":
      return "SMS (PAL)";
    case "sms-japan-fm":
      return "SMS (Japan FM)";
    case "game-gear":
      return "Game Gear";
    case "sg1000":
      return "SG-1000";
    case "auto":
    default:
      return "SMS / Game Gear";
  }
}

export function x68kProfileDisplayName(profile: X68kMachineProfile): string {
  switch (profile) {
    case "x68000-ace":
      return "X68000 Ace";
    case "x68030":
      return "X68030";
    case "x68000-xvi":
    default:
      return "X68000 XVI";
  }
}

export function dosProfileDisplayName(profile: DosMachineProfile): string {
  switch (profile) {
    case "pcxt8086":
      return "IBM PC/XT (8086)";
    case "pcat286":
      return "IBM PC/AT (286)";
    case "pc386dx":
    default:
      return "IBM PC 386DX (MS-DOS)";
  }
}

export function fmtownsProfileDisplayName(profile: FmTownsMachineProfile): string {
  switch (profile) {
    case "fmtowns16":
      return "FM Towns (16 MHz 386DX)";
    case "fmtowns20":
      return "FM Towns II (20 MHz 386DX)";
    case "fmtowns33":
    default:
      return "FM Towns II (33 MHz 386DX)";
  }
}

export function c64ProfileDisplayName(region: C64Region, sidModel: C64SidModel): string {
  const regLabel = region === "ntsc" ? "NTSC 6567R8" : "PAL 6569";
  return `Commodore 64 (${regLabel} · SID ${sidModel})`;
}

export function amigaProfileDisplayName(model: AmigaModel): string {
  return model === "a1200"
    ? "Commodore Amiga 1200 (AGA · 68020)"
    : "Commodore Amiga 500 (OCS/ECS · 68000)";
}

export function colecoProfileDisplayName(region: ColecoRegion, sgm: boolean): string {
  const regLabel = region === "pal" ? "PAL" : "NTSC";
  return sgm
    ? `ColecoVision (${regLabel} · SGM 32K+AY)`
    : `ColecoVision (${regLabel})`;
}

export function atariProfileDisplayName(
  model: AtariActiveModel,
  region: AtariRegion,
): string {
  const regLabel = region === "pal" ? "PAL" : "NTSC";
  return model === "atari7800"
    ? `Atari 7800 ProSystem (${regLabel})`
    : `Atari 2600 VCS (${regLabel})`;
}

export function lynxProfileDisplayName(model: LynxModel): string {
  return model === "lynx1"
    ? "Atari Lynx I (Mono)"
    : "Atari Lynx II (Stereo)";
}

/** Standard 24-byte ASCII signature for PC-8801 `.t88` tape container images. */
export const PC88_T88_HEADER_PREFIX = "PC-8801 Tape Image(T88)";

/**
 * Clean-room parser for single or concatenated multi-disk `.d88` / `.d77` container headers:
 * extracts each sub-disk's 17-byte NUL-terminated ASCII name by walking `disk_size` (`u32 LE` at
 * offset `0x1C`) through the archive. Falls back to `[""]` for non-D88 raw `.dsk` images.
 */
export function parsePc88D88DiskNames(bytes: Uint8Array): string[] {
  if (bytes.byteLength === 0) return [];
  if (bytes.byteLength < 0x20) return [""];
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const names: string[] = [];
  let offset = 0;

  while (offset + 0x20 <= bytes.byteLength) {
    const diskSize = view.getUint32(offset + 0x1c, true);
    if (diskSize < 0x20 || offset + diskSize > bytes.byteLength) {
      break;
    }
    let name = "";
    for (let i = 0; i < 17; i++) {
      const ch = bytes[offset + i]!;
      if (ch === 0) break;
      if (ch >= 0x20 && ch <= 0x7e) {
        name += String.fromCharCode(ch);
      }
    }
    names.push(name.trim());
    offset += diskSize;
    if (names.length >= 64) break;
  }

  if (names.length > 0 && offset === bytes.byteLength) {
    return names;
  }
  return [""];
}

/**
 * Clean-room PC-8801 `.t88` / `.cmt` tape block indexer:
 * - `.t88`: validates 24-byte header and records every `0x0101` Data chunk offset
 * - `.cmt`: locates standard 10-byte `0xD3` BASIC header blocks (or splits raw byte streams cleanly)
 */
export function parsePc88TapeBlockOffsets(bytes: Uint8Array): number[] {
  if (bytes.byteLength === 0) return [];
  let isT88 = bytes.byteLength >= 24;
  if (isT88) {
    for (let i = 0; i < PC88_T88_HEADER_PREFIX.length; i++) {
      if (bytes[i] !== PC88_T88_HEADER_PREFIX.charCodeAt(i)) {
        isT88 = false;
        break;
      }
    }
  }
  if (isT88) {
    const offsets: number[] = [];
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let pos = 24;
    while (pos + 4 <= bytes.byteLength) {
      const tag = view.getUint16(pos, true);
      const len = view.getUint16(pos + 2, true);
      if (tag === 0x0000) break;
      if (tag === 0x0101) {
        offsets.push(pos);
      }
      pos += 4 + len;
    }
    return offsets.length > 0 ? offsets : [0];
  }

  // Raw .cmt tape stream: look for 10x 0xD3 BASIC header markers
  const cmtOffsets: number[] = [];
  for (let i = 0; i + 10 <= bytes.byteLength; i++) {
    let allD3 = true;
    for (let j = 0; j < 10; j++) {
      if (bytes[i + j] !== 0xd3) {
        allD3 = false;
        break;
      }
    }
    if (allD3) {
      cmtOffsets.push(i);
      i += 9;
    }
  }
  if (cmtOffsets.length > 0) {
    return cmtOffsets;
  }
  return [0];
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
        nativeFpsNum: NDS_FPS.num,
        nativeFpsDen: NDS_FPS.den,
        displays: [
          {
            id: 0,
            maxWidth: 256,
            maxHeight: 192,
            parNum: 1,
            parDen: 1,
            aspectNum: 4,
            aspectDen: 3,
            touchCapable: false,
          },
          {
            id: 1,
            maxWidth: 256,
            maxHeight: 192,
            parNum: 1,
            parDen: 1,
            aspectNum: 4,
            aspectDen: 3,
            touchCapable: true,
          },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "Handheld Pad",
            device: {
              kind: "gamepad",
              buttons: [
                "UP",
                "DOWN",
                "LEFT",
                "RIGHT",
                "B",
                "A",
                "Y",
                "X",
                "L",
                "R",
                "SELECT",
                "START",
                "LID",
              ],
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
          {
            slotId: NDS_MEDIA_SLOT.GAME_CARD,
            label: "Game Card",
            extensions: [".nds", ".srl", ".ids"],
            writable: false,
            required: true,
            hotSwappable: false,
          },
          {
            slotId: NDS_MEDIA_SLOT.SAVE_BACKUP,
            label: "Save Backup",
            extensions: [".sav", ".dsv"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "nds-bios7",
            label: "ARM7 BIOS (Optional BYO)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 16384,
            category: "bios",
          },
          {
            slotId: 1,
            key: "nds-bios9",
            label: "ARM9 BIOS (Optional BYO)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 4096,
            category: "bios",
          },
          {
            slotId: 2,
            key: "nds-firmware",
            label: "NDS Firmware (Optional BYO)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 262144,
            category: "bios",
          },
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
        nativeFpsNum: PSP_FPS.num,
        nativeFpsDen: PSP_FPS.den,
        displays: [
          {
            id: 0,
            maxWidth: PSP_GU_BASE_WIDTH,
            maxHeight: PSP_GU_BASE_HEIGHT,
            parNum: 1,
            parDen: 1,
            aspectNum: 16,
            aspectDen: 9,
            touchCapable: false,
          },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "Handheld Controls",
            device: {
              kind: "gamepad",
              buttons: [
                "UP",
                "DOWN",
                "LEFT",
                "RIGHT",
                "N",
                "S",
                "E",
                "W",
                "L",
                "R",
                "SELECT",
                "START",
                "HOME",
                "HOLD",
              ],
              axes: ["ANALOG_X", "ANALOG_Y"],
            },
          },
        ],
        mediaSlots: [
          {
            slotId: PSP_MEDIA_SLOT.UMD_DISC,
            label: "UMD Disc / Homebrew",
            extensions: [".iso", ".cso", ".pbp", ".elf", ".prx"],
            writable: false,
            required: true,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "psp-font",
            label: "Optional BYO Font (Open Fallback Active)",
            required: false,
            hleAvailable: true,
            category: "extension",
          },
        ],
        supportsGpu3d: true,
        supportsSaveState: true,
        defaultRewindStride: 8,
      };
    case "gba":
      return {
        id: SystemId.Gba,
        slug: "gba",
        displayName: "GBA",
        nativeFpsNum: GBA_FPS.num,
        nativeFpsDen: GBA_FPS.den,
        displays: [
          {
            id: 0,
            maxWidth: 240,
            maxHeight: 160,
            parNum: 1,
            parDen: 1,
            aspectNum: 3,
            aspectDen: 2,
            touchCapable: false,
          },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "Handheld Pad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "L", "R", "SELECT", "START"],
              axes: [],
            },
          },
        ],
        mediaSlots: [
          {
            slotId: GBA_MEDIA_SLOT.CARTRIDGE,
            label: "Cartridge",
            extensions: [".gba"],
            writable: false,
            required: true,
            hotSwappable: false,
          },
          {
            slotId: GBA_MEDIA_SLOT.SAVE,
            label: "Save Backup (SRAM / EEPROM / Flash / RTC)",
            extensions: [".sav", ".srm"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "gba-bios",
            label: "GBA BIOS (Optional BYO)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 16384,
            category: "bios",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    case "gb":
      return {
        id: SystemId.Gb,
        slug: "gb",
        displayName: "GB / GBC",
        nativeFpsNum: GB_FPS.num,
        nativeFpsDen: GB_FPS.den,
        displays: [
          {
            id: 0,
            label: "LCD",
            maxWidth: GB_DISPLAY_WIDTH,
            maxHeight: GB_DISPLAY_HEIGHT,
            parNum: 1,
            parDen: 1,
            aspectNum: 10,
            aspectDen: 9,
            touchCapable: false,
          },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "Handheld Pad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "B", "A", "SELECT", "START"],
              axes: [],
            },
          },
        ],
        mediaSlots: [
          {
            slotId: GB_MEDIA_SLOT.CARTRIDGE,
            label: "Cartridge",
            extensions: [".gb", ".gbc"],
            writable: false,
            required: true,
            hotSwappable: false,
          },
          {
            slotId: GB_MEDIA_SLOT.SAVE_RAM,
            label: "Battery RAM / RTC Save",
            extensions: [".sav", ".rtc"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "gb-boot",
            label: "DMG Boot ROM (Optional BYO · 256 B)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: GB_BOOT_ROM_SIZE_BYTES,
            category: "bios",
          },
          {
            slotId: 1,
            key: "gbc-boot",
            label: "CGB Boot ROM (Optional BYO · 2304 B)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: GBC_BOOT_ROM_SIZE_BYTES,
            category: "bios",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    case "psx":
      return {
        id: SystemId.Psx,
        slug: "psx",
        displayName: "PSX",
        nativeFpsNum: PSX_NTSC_FPS.num,
        nativeFpsDen: PSX_NTSC_FPS.den,
        displays: [
          {
            id: 0,
            label: "CRT Display",
            maxWidth: PSX_3D_MAX_WIDTH,
            maxHeight: PSX_3D_MAX_HEIGHT,
            parNum: 1,
            parDen: 1,
            aspectNum: 4,
            aspectDen: 3,
            touchCapable: false,
          },
        ],
        inputPorts: [0, 1, 2, 3].map((portId) => ({
          portId,
          label: `Player ${portId + 1} DualShock`,
          device: {
            kind: "gamepad" as const,
            buttons: [
              "UP",
              "DOWN",
              "LEFT",
              "RIGHT",
              "N",
              "S",
              "E",
              "W",
              "L1",
              "R1",
              "L2",
              "R2",
              "L3",
              "R3",
              "SELECT",
              "START",
            ],
            axes: ["LX", "LY", "RX", "RY"],
          },
        })),
        mediaSlots: [
          {
            slotId: PSX_MEDIA_SLOT.DISC,
            label: "CD-ROM Disc / PS-X EXE",
            extensions: [".cue", ".chd", ".iso", ".bin", ".psexe", ".psx", ".m3u"],
            writable: false,
            required: true,
            hotSwappable: true,
          },
          {
            slotId: PSX_MEDIA_SLOT.MC0,
            label: "Memory Card 1 (mc0 · 128 KiB)",
            extensions: [".mcr", ".mcd", ".mc0"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: PSX_MEDIA_SLOT.MC1,
            label: "Memory Card 2 (mc1 · 128 KiB)",
            extensions: [".mcr", ".mcd", ".mc1"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "psx-bios",
            label: "PSX BIOS (Optional BYO · 512 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: PSX_BIOS_SIZE_BYTES,
            category: "bios",
          },
        ],
        supportsGpu3d: true,
        supportsSaveState: true,
        defaultRewindStride: 6,
      };
    case "pce": {
      const pceButtons = [
        "UP",
        "DOWN",
        "LEFT",
        "RIGHT",
        "II",
        "I",
        "III",
        "IV",
        "V",
        "VI",
        "SELECT",
        "RUN",
      ];
      return {
        id: SystemId.Pce,
        slug: "pce",
        displayName: "PCE / TG-16",
        nativeFpsNum: PCE_FPS.num,
        nativeFpsDen: PCE_FPS.den,
        displays: [
          {
            id: 0,
            label: "VCE Output",
            maxWidth: PCE_DISPLAY_MAX_WIDTH,
            maxHeight: PCE_DISPLAY_MAX_HEIGHT,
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
            label: "Player 1 Pad",
            device: { kind: "gamepad", buttons: pceButtons, axes: [] },
          },
          {
            portId: 1,
            label: "Player 2 Pad",
            device: { kind: "gamepad", buttons: pceButtons, axes: [] },
          },
          {
            portId: 2,
            label: "Player 3 Pad (Multitap)",
            device: { kind: "gamepad", buttons: pceButtons, axes: [] },
          },
          {
            portId: 3,
            label: "Player 4 Pad (Multitap)",
            device: { kind: "gamepad", buttons: pceButtons, axes: [] },
          },
        ],
        mediaSlots: [
          {
            slotId: PCE_MEDIA_SLOT.HUCARD,
            label: "HuCard",
            extensions: [".pce", ".sgx"],
            writable: false,
            required: false,
            hotSwappable: false,
          },
          {
            slotId: PCE_MEDIA_SLOT.CDROM_DISC,
            label: "CD-ROM² Disc",
            extensions: [".cue", ".bin", ".chd"],
            writable: false,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: PCE_MEDIA_SLOT.BRAM,
            label: "Backup RAM (BRAM · 2 KiB)",
            extensions: [".brm", ".sav"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "pce-syscard",
            label: "System Card ROM (Optional BYO · CD-ROM²)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: PCE_SYSCARD_EXPECTED_SIZE_BYTES,
            category: "bios",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    }
    case "pc88":
      return {
        id: SystemId.Pc88,
        slug: "pc88",
        displayName: "PC-8801mkII SR",
        nativeFpsNum: PC88_FPS_24KHZ.num,
        nativeFpsDen: PC88_FPS_24KHZ.den,
        displays: [
          {
            id: 0,
            label: "CRT Display",
            maxWidth: PC88_DISPLAY_WIDTH,
            maxHeight: PC88_DISPLAY_HEIGHT,
            parNum: 5,
            parDen: 6,
            aspectNum: 4,
            aspectDen: 3,
            touchCapable: false,
          },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "OPN Joypad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "A", "B"],
              axes: [],
            },
          },
          {
            portId: 1,
            label: "PC-8801 Keyboard",
            device: {
              kind: "keyboard-matrix",
              rows: 12,
              cols: 8,
              layouts: ["intl", "jis"],
            },
          },
          {
            portId: 2,
            label: "PC-8801 Bus Mouse",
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
            slotId: PC88_MEDIA_SLOT.DRIVE_1,
            label: "Floppy Drive 1",
            extensions: [".d88", ".d77", ".dsk"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: PC88_MEDIA_SLOT.DRIVE_2,
            label: "Floppy Drive 2",
            extensions: [".d88", ".d77", ".dsk"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: PC88_MEDIA_SLOT.CASSETTE,
            label: "Cassette Tape",
            extensions: [".t88", ".cmt"],
            writable: false,
            required: false,
            hotSwappable: true,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "pc88-n88",
            label: "N88-BASIC Main ROM (32 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 32768,
            category: "bios",
          },
          {
            slotId: 1,
            key: "pc88-n88-0",
            label: "N88-BASIC Ext ROM 0 (8 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 8192,
            category: "bios",
          },
          {
            slotId: 2,
            key: "pc88-n88-1",
            label: "N88-BASIC Ext ROM 1 (8 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 8192,
            category: "bios",
          },
          {
            slotId: 3,
            key: "pc88-n88-2",
            label: "N88-BASIC Ext ROM 2 (8 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 8192,
            category: "bios",
          },
          {
            slotId: 4,
            key: "pc88-n88-3",
            label: "N88-BASIC Ext ROM 3 (8 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 8192,
            category: "bios",
          },
          {
            slotId: 5,
            key: "pc88-n80",
            label: "N-BASIC ROM (32 KiB · N-Mode)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 32768,
            category: "bios",
          },
          {
            slotId: 6,
            key: "pc88-disk",
            label: "Sub-CPU Disk BIOS ROM (2 KiB or 8 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 2048,
            category: "bios",
          },
          {
            slotId: 7,
            key: "pc88-kanji",
            label: "Kanji ROM Lv1 (128 KiB) or Combined Lv1+Lv2 (256 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 131072,
            category: "extension",
          },
          {
            slotId: 8,
            key: "pc88-kanji2",
            label: "Kanji ROM Lv2 (128 KiB · Split from Lv1)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: 131072,
            category: "extension",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    case "md": {
      const mdButtons = [
        "UP",
        "DOWN",
        "LEFT",
        "RIGHT",
        "A",
        "B",
        "C",
        "X",
        "Y",
        "Z",
        "START",
        "MODE",
      ];
      return {
        id: SystemId.Md,
        slug: "md",
        displayName: "Mega Drive",
        nativeFpsNum: MD_NTSC_FPS.num,
        nativeFpsDen: MD_NTSC_FPS.den,
        displays: [
          {
            id: 0,
            label: "VDP Output",
            maxWidth: MD_DISPLAY_MAX_WIDTH,
            maxHeight: MD_DISPLAY_MAX_HEIGHT,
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
            label: "Player 1 6-Button Pad",
            device: { kind: "gamepad", buttons: mdButtons, axes: [] },
          },
          {
            portId: 1,
            label: "Player 2 6-Button Pad",
            device: { kind: "gamepad", buttons: mdButtons, axes: [] },
          },
          {
            portId: 2,
            label: "Player 3 6-Button Pad (Multitap)",
            device: { kind: "gamepad", buttons: mdButtons, axes: [] },
          },
          {
            portId: 3,
            label: "Player 4 6-Button Pad (Multitap)",
            device: { kind: "gamepad", buttons: mdButtons, axes: [] },
          },
        ],
        mediaSlots: [
          {
            slotId: MD_MEDIA_SLOT.CARTRIDGE,
            label: "Cartridge",
            extensions: [".md", ".gen", ".smd"],
            writable: false,
            required: true,
            hotSwappable: false,
          },
          {
            slotId: MD_MEDIA_SLOT.SAVE,
            label: "Battery Save (SRAM / EEPROM)",
            extensions: [".srm", ".sav", ".eep"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    }
    case "sms":
      return {
        id: SystemId.Sms,
        slug: "sms",
        displayName: "SMS / Game Gear",
        nativeFpsNum: SMS_NTSC_FPS.num,
        nativeFpsDen: SMS_NTSC_FPS.den,
        displays: [
          {
            id: 0,
            label: "VDP Output",
            maxWidth: SMS_DISPLAY_MAX_WIDTH,
            maxHeight: SMS_DISPLAY_MAX_HEIGHT,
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
            label: "Player 1 Pad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "1", "2", "PAUSE"],
              axes: [],
            },
          },
          {
            portId: 1,
            label: "Player 2 Pad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "1", "2"],
              axes: [],
            },
          },
        ],
        mediaSlots: [
          {
            slotId: SMS_MEDIA_SLOT.CARTRIDGE,
            label: "Cartridge",
            extensions: [".sms", ".gg", ".sg"],
            writable: false,
            required: true,
            hotSwappable: false,
          },
          {
            slotId: SMS_MEDIA_SLOT.SAVE,
            label: "Battery Save (SRAM / EEPROM)",
            extensions: [".sav", ".srm", ".eep"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "sms-bios",
            label: "SMS BIOS (Optional BYO)",
            required: false,
            hleAvailable: true,
            category: "bios",
          },
          {
            slotId: 1,
            key: "gg-bios",
            label: "Game Gear BIOS (Optional BYO)",
            required: false,
            hleAvailable: true,
            category: "bios",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    case "pc98":
      return {
        id: SystemId.Pc98,
        slug: "pc98",
        displayName: "NEC PC-9801 / PC-9821",
        nativeFpsNum: PC98_FPS_24KHZ.num,
        nativeFpsDen: PC98_FPS_24KHZ.den,
        displays: [
          {
            id: 0,
            label: "CRT",
            maxWidth: PC98_DISPLAY_MAX_WIDTH,
            maxHeight: PC98_DISPLAY_MAX_HEIGHT,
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
            label: "PC-98 Keyboard",
            device: {
              kind: "keyboard-matrix",
              rows: 16,
              cols: 8,
              layouts: ["intl", "jis"],
            },
          },
          {
            portId: 1,
            label: "PC-98 Bus Mouse",
            device: {
              kind: "pointer",
              displayId: 0,
              relative: true,
              buttons: 2,
            },
          },
          {
            portId: 2,
            label: "Player 1 OPN Joypad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "A", "B"],
              axes: [],
            },
          },
          {
            portId: 3,
            label: "Player 2 OPN Joypad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "A", "B"],
              axes: [],
            },
          },
        ],
        mediaSlots: [
          {
            slotId: PC98_MEDIA_SLOT.FDD0,
            label: "Floppy Drive 1 (FDD0)",
            extensions: [".fdi", ".d88", ".d98", ".hdm", ".nfd", ".xdf", ".flp"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: PC98_MEDIA_SLOT.FDD1,
            label: "Floppy Drive 2 (FDD1)",
            extensions: [".fdi", ".d88", ".d98", ".hdm", ".nfd", ".xdf", ".flp"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: PC98_MEDIA_SLOT.HDD0,
            label: "Hard Disk 1 (HDD0 SASI/IDE)",
            extensions: [".hdi", ".nhd", ".thd"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
          {
            slotId: PC98_MEDIA_SLOT.CDROM,
            label: "CD-ROM Drive (PC-9821 IDE)",
            extensions: [".cue", ".iso", ".chd"],
            writable: false,
            required: false,
            hotSwappable: true,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "pc98-bios",
            label: "PC-98 System BIOS ROM (96 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: PC98_FIRMWARE_SIZES.BIOS,
            category: "bios",
          },
          {
            slotId: 1,
            key: "pc98-font",
            label: "PC-98 JIS Kanji Font ROM (256 KiB / 288 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: PC98_FIRMWARE_SIZES.FONT_288K,
            category: "extension",
          },
          {
            slotId: 2,
            key: "pc98-sound",
            label: "PC-9801-26K / 86 Sound BIOS ROM (16 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: PC98_FIRMWARE_SIZES.SOUND,
            category: "bios",
          },
          {
            slotId: 3,
            key: "pc98-itf",
            label: "PC-98 ITF Boot ROM (32 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: PC98_FIRMWARE_SIZES.ITF,
            category: "bios",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 4,
      };
    case "n64":
      return {
        id: SystemId.N64,
        slug: "n64",
        displayName: "Nintendo 64",
        nativeFpsNum: N64_NTSC_FPS.num,
        nativeFpsDen: N64_NTSC_FPS.den,
        displays: [
          {
            id: 0,
            label: "VI Display",
            maxWidth: N64_DISPLAY_MAX_WIDTH,
            maxHeight: N64_DISPLAY_MAX_HEIGHT,
            parNum: 1,
            parDen: 1,
            aspectNum: 4,
            aspectDen: 3,
            touchCapable: false,
          },
        ],
        inputPorts: [0, 1, 2, 3].map((portId) => ({
          portId,
          label: `Player ${portId + 1} N64 Pad`,
          device: {
            kind: "gamepad" as const,
            buttons: [
              "UP",
              "DOWN",
              "LEFT",
              "RIGHT",
              "A",
              "B",
              "Z",
              "L",
              "R",
              "START",
              "C_UP",
              "C_DOWN",
              "C_LEFT",
              "C_RIGHT",
            ],
            axes: ["LX", "LY"],
          },
        })),
        mediaSlots: [
          {
            slotId: N64_MEDIA_SLOT.CARTRIDGE,
            label: "Cartridge (.z64/.n64/.v64)",
            extensions: [".z64", ".n64", ".v64"],
            writable: false,
            required: true,
            hotSwappable: false,
          },
          {
            slotId: N64_MEDIA_SLOT.SAVE,
            label: "Cartridge Save (EEPROM / SRAM / FlashRAM)",
            extensions: [".eep", ".sra", ".fla", ".sav"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
          {
            slotId: N64_MEDIA_SLOT.MEMPAK1,
            label: "Controller Pak P1 (32 KiB)",
            extensions: [".mpk"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: N64_MEDIA_SLOT.MEMPAK2,
            label: "Controller Pak P2 (32 KiB)",
            extensions: [".mpk"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: N64_MEDIA_SLOT.MEMPAK3,
            label: "Controller Pak P3 (32 KiB)",
            extensions: [".mpk"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: N64_MEDIA_SLOT.MEMPAK4,
            label: "Controller Pak P4 (32 KiB)",
            extensions: [".mpk"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
        ],
        firmwareSlots: [],
        supportsGpu3d: true,
        supportsSaveState: true,
        defaultRewindStride: 6,
      };
    case "dc":
      return {
        id: SystemId.Dc,
        slug: "dc",
        displayName: "Sega Dreamcast (DC)",
        nativeFpsNum: DC_VGA_FPS.num,
        nativeFpsDen: DC_VGA_FPS.den,
        displays: [
          {
            id: 0,
            label: "PVR2 Video Output",
            maxWidth: DC_DISPLAY_WIDTH,
            maxHeight: DC_DISPLAY_HEIGHT,
            parNum: 1,
            parDen: 1,
            aspectNum: 4,
            aspectDen: 3,
            touchCapable: false,
          },
          {
            id: 1,
            label: "VMU LCD (48x32)",
            maxWidth: DC_VMU_LCD_WIDTH,
            maxHeight: DC_VMU_LCD_HEIGHT,
            parNum: 1,
            parDen: 1,
            aspectNum: 3,
            aspectDen: 2,
            touchCapable: false,
          },
        ],
        inputPorts: [0, 1, 2, 3].map((portId) => ({
          portId,
          label: `Player ${portId + 1} Maple Pad`,
          device: {
            kind: "gamepad" as const,
            buttons: [
              "UP",
              "DOWN",
              "LEFT",
              "RIGHT",
              "A",
              "B",
              "X",
              "Y",
              "L",
              "R",
              "START",
            ],
            axes: ["LX", "LY", "LT", "RT"],
          },
        })),
        mediaSlots: [
          {
            slotId: DC_MEDIA_SLOT.DISC,
            label: "GD-ROM Disc / SH-4 ELF",
            extensions: [".gdi", ".chd", ".cdi", ".elf", ".bin"],
            writable: false,
            required: true,
            hotSwappable: true,
          },
          {
            slotId: DC_MEDIA_SLOT.VMU_A1,
            label: "VMU Port A1 (128 KiB)",
            extensions: [".vmu", ".vms", ".dci", ".bin"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: DC_MEDIA_SLOT.VMU_B1,
            label: "VMU Port B1 (128 KiB)",
            extensions: [".vmu", ".vms", ".dci", ".bin"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: DC_MEDIA_SLOT.VMU_C1,
            label: "VMU Port C1 (128 KiB)",
            extensions: [".vmu", ".vms", ".dci", ".bin"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: DC_MEDIA_SLOT.VMU_D1,
            label: "VMU Port D1 (128 KiB)",
            extensions: [".vmu", ".vms", ".dci", ".bin"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "dc-bios",
            label: "Dreamcast BIOS (Optional BYO · 2 MiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: DC_BIOS_SIZE_BYTES,
            category: "bios",
          },
          {
            slotId: 1,
            key: "dc-flash",
            label: "Dreamcast Flash (Optional BYO · 128 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: DC_FLASH_SIZE_BYTES,
            category: "bios",
          },
        ],
        supportsGpu3d: true,
        supportsSaveState: true,
        defaultRewindStride: 8,
      };
    case "saturn": {
      const saturnButtons = [
        "UP",
        "DOWN",
        "LEFT",
        "RIGHT",
        "A",
        "B",
        "C",
        "X",
        "Y",
        "Z",
        "L",
        "R",
        "START",
      ];
      return {
        id: SystemId.Saturn,
        slug: "saturn",
        displayName: "Sega Saturn",
        nativeFpsNum: SATURN_NTSC_FPS.num,
        nativeFpsDen: SATURN_NTSC_FPS.den,
        displays: [
          {
            id: 0,
            label: "VDP1 / VDP2 Output",
            maxWidth: SATURN_DISPLAY_MAX_WIDTH,
            maxHeight: SATURN_DISPLAY_MAX_HEIGHT,
            parNum: 1,
            parDen: 1,
            aspectNum: 4,
            aspectDen: 3,
            touchCapable: false,
          },
        ],
        inputPorts: [0, 1].map((portId) => ({
          portId,
          label: `Player ${portId + 1} Saturn Pad`,
          device: {
            kind: "gamepad" as const,
            buttons: saturnButtons,
            axes: ["LX", "LY", "LT", "RT"],
          },
        })),
        mediaSlots: [
          {
            slotId: SATURN_MEDIA_SLOT.DISC,
            label: "CD-ROM Disc (.cue/.chd/.iso)",
            extensions: [".cue", ".chd", ".iso", ".bin", ".m3u"],
            writable: false,
            required: true,
            hotSwappable: true,
          },
          {
            slotId: SATURN_MEDIA_SLOT.BUP_INTERNAL,
            label: "Internal Backup RAM (32 KiB)",
            extensions: [".bup", ".sav"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
          {
            slotId: SATURN_MEDIA_SLOT.BUP_CART,
            label: "Cartridge Backup RAM (512 KiB / 4 MiB)",
            extensions: [".bup", ".sav"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "saturn-bios",
            label: "Sega Saturn BIOS (Optional BYO · 512 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: SATURN_BIOS_SIZE_BYTES,
            category: "bios",
          },
        ],
        supportsGpu3d: true,
        supportsSaveState: true,
        defaultRewindStride: 8,
      };
    }
    case "32x": {
      const s32xButtons = [
        "UP",
        "DOWN",
        "LEFT",
        "RIGHT",
        "A",
        "B",
        "C",
        "X",
        "Y",
        "Z",
        "START",
        "MODE",
      ];
      return {
        id: SystemId.Sega32x,
        slug: "32x",
        displayName: "Sega 32X",
        nativeFpsNum: SEGA32X_NTSC_FPS.num,
        nativeFpsDen: SEGA32X_NTSC_FPS.den,
        displays: [
          {
            id: 0,
            label: "32X SuperVDP + MD VDP",
            maxWidth: SEGA32X_DISPLAY_WIDTH,
            maxHeight: SEGA32X_DISPLAY_HEIGHT,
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
            label: "Player 1 6-Button Pad",
            device: { kind: "gamepad", buttons: s32xButtons, axes: [] },
          },
          {
            portId: 1,
            label: "Player 2 6-Button Pad",
            device: { kind: "gamepad", buttons: s32xButtons, axes: [] },
          },
          {
            portId: 2,
            label: "Player 3 6-Button Pad (Multitap)",
            device: { kind: "gamepad", buttons: s32xButtons, axes: [] },
          },
          {
            portId: 3,
            label: "Player 4 6-Button Pad (Multitap)",
            device: { kind: "gamepad", buttons: s32xButtons, axes: [] },
          },
        ],
        mediaSlots: [
          {
            slotId: SEGA32X_MEDIA_SLOT.CARTRIDGE,
            label: "32X Cartridge (.32x)",
            extensions: [".32x", ".md", ".gen", ".bin"],
            writable: false,
            required: true,
            hotSwappable: false,
          },
          {
            slotId: SEGA32X_MEDIA_SLOT.SAVE,
            label: "Battery Save (SRAM / EEPROM)",
            extensions: [".srm", ".sav", ".eep", ".ram"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "32x-g",
            label: "32X 68k Boot ROM (Optional BYO · 256 B)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: SEGA32X_BOOT_G_SIZE_BYTES,
            category: "bios",
          },
          {
            slotId: 1,
            key: "32x-m",
            label: "32X Master SH-2 Boot ROM (Optional BYO · 2 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: SEGA32X_BOOT_M_SIZE_BYTES,
            category: "bios",
          },
          {
            slotId: 2,
            key: "32x-s",
            label: "32X Slave SH-2 Boot ROM (Optional BYO · 1 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: SEGA32X_BOOT_S_SIZE_BYTES,
            category: "bios",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 2,
      };
    }
    case "neogeo": {
      const neoP1Buttons = [
        "UP",
        "DOWN",
        "LEFT",
        "RIGHT",
        "A",
        "B",
        "C",
        "D",
        "START",
        "SELECT",
        "COIN",
        "SERVICE",
        "TEST",
      ];
      const neoP2Buttons = [
        "UP",
        "DOWN",
        "LEFT",
        "RIGHT",
        "A",
        "B",
        "C",
        "D",
        "START",
        "SELECT",
        "COIN",
      ];
      return {
        id: SystemId.NeoGeo,
        slug: "neogeo",
        displayName: "SNK Neo Geo (AES / MVS)",
        nativeFpsNum: NEOGEO_AES_FPS.num,
        nativeFpsDen: NEOGEO_AES_FPS.den,
        displays: [
          {
            id: 0,
            label: "LSPC2 Display",
            maxWidth: NEOGEO_DISPLAY_WIDTH,
            maxHeight: NEOGEO_DISPLAY_HEIGHT,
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
            label: "Player 1 Arcade Stick",
            device: { kind: "gamepad", buttons: neoP1Buttons, axes: [] },
          },
          {
            portId: 1,
            label: "Player 2 Arcade Stick",
            device: { kind: "gamepad", buttons: neoP2Buttons, axes: [] },
          },
        ],
        mediaSlots: [
          {
            slotId: NEOGEO_MEDIA_SLOT.CART,
            label: "Neo Geo Cartridge (.neo / .zip / P-C-S-M-V)",
            extensions: [".neo", ".zip", ".bin", ".rom"],
            writable: false,
            required: true,
            hotSwappable: false,
          },
          {
            slotId: NEOGEO_MEDIA_SLOT.MEMCARD,
            label: "AES Memory Card (2 KiB)",
            extensions: [".mem", ".mcr", ".sav"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
          {
            slotId: NEOGEO_MEDIA_SLOT.NVRAM,
            label: "MVS Backup NVRAM (64 KiB)",
            extensions: [".nv", ".nvram", ".sav", ".srm"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "neogeo-bios",
            label: "Neo Geo System BIOS ROM (128 KiB, optional BYO)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: NEOGEO_BIOS_SIZE_BYTES,
            category: "bios",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    }
    case "cps": {
      const cpsP1Buttons = [
        "UP",
        "DOWN",
        "LEFT",
        "RIGHT",
        "LP",
        "MP",
        "HP",
        "LK",
        "MK",
        "HK",
        "START",
        "COIN",
        "SERVICE",
        "TEST",
      ];
      const cpsOtherButtons = [
        "UP",
        "DOWN",
        "LEFT",
        "RIGHT",
        "LP",
        "MP",
        "HP",
        "LK",
        "MK",
        "HK",
        "START",
        "COIN",
      ];
      return {
        id: SystemId.Cps,
        slug: "cps",
        displayName: "Capcom CPS-1 / CPS-2",
        nativeFpsNum: CPS_FPS.num,
        nativeFpsDen: CPS_FPS.den,
        displays: [
          {
            id: 0,
            label: "CPS PPU Display",
            maxWidth: CPS_DISPLAY_MAX_WIDTH,
            maxHeight: CPS_DISPLAY_MAX_HEIGHT,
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
            label: "Player 1 Arcade Stick (6-Btn)",
            device: { kind: "gamepad", buttons: cpsP1Buttons, axes: [] },
          },
          {
            portId: 1,
            label: "Player 2 Arcade Stick (6-Btn)",
            device: { kind: "gamepad", buttons: cpsOtherButtons, axes: [] },
          },
          {
            portId: 2,
            label: "Player 3 Arcade Stick (4P)",
            device: { kind: "gamepad", buttons: cpsOtherButtons, axes: [] },
          },
          {
            portId: 3,
            label: "Player 4 Arcade Stick (4P)",
            device: { kind: "gamepad", buttons: cpsOtherButtons, axes: [] },
          },
        ],
        mediaSlots: [
          {
            slotId: CPS_MEDIA_SLOT.ROMSET,
            label: "CPS-1 / CPS-2 ROM Set (.cps / .zip)",
            extensions: [".cps", ".cps1", ".cps2", ".zip", ".bin", ".rom"],
            writable: false,
            required: true,
            hotSwappable: false,
          },
          {
            slotId: CPS_MEDIA_SLOT.EEPROM,
            label: "93C46 EEPROM / Board NVRAM",
            extensions: [".eep", ".nv", ".sav", ".srm"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    }
    case "ws": {
      return {
        id: SystemId.Ws,
        slug: "ws",
        displayName: "Bandai WonderSwan / Color",
        nativeFpsNum: WS_FPS.num,
        nativeFpsDen: WS_FPS.den,
        displays: [
          {
            id: 0,
            label: "WonderSwan LCD",
            maxWidth: WS_DISPLAY_MAX_WIDTH,
            maxHeight: WS_DISPLAY_MAX_HEIGHT,
            parNum: 1,
            parDen: 1,
            aspectNum: 14,
            aspectDen: 9,
            touchCapable: false,
          },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "WonderSwan Dual-D-Pad Controls",
            device: {
              kind: "gamepad",
              buttons: ["X1", "X2", "X3", "X4", "Y1", "Y2", "Y3", "Y4", "A", "B", "START"],
              axes: [],
            },
          },
        ],
        mediaSlots: [
          {
            slotId: WS_MEDIA_SLOT.CART,
            label: "Cartridge (.ws / .wsc)",
            extensions: [".ws", ".wsc", ".bin", ".rom"],
            writable: false,
            required: true,
            hotSwappable: false,
          },
          {
            slotId: WS_MEDIA_SLOT.SRAM,
            label: "Save RAM / EEPROM / RTC",
            extensions: [".sav", ".srm", ".eep", ".rtc"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "ws-boot",
            label: "WonderSwan Boot ROM (4 KiB Mono / 8 KiB Color, optional BYO)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: WS_BOOT_COLOR_SIZE_BYTES,
            category: "bios",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    }
    case "ngp": {
      return {
        id: SystemId.Ngp,
        slug: "ngp",
        displayName: "SNK Neo Geo Pocket / Color",
        nativeFpsNum: NGP_FPS.num,
        nativeFpsDen: NGP_FPS.den,
        displays: [
          {
            id: 0,
            label: "K1GE / K2GE LCD",
            maxWidth: NGP_DISPLAY_WIDTH,
            maxHeight: NGP_DISPLAY_HEIGHT,
            parNum: 1,
            parDen: 1,
            aspectNum: 20,
            aspectDen: 19,
            touchCapable: false,
          },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "NGP Thumbstick Controls",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "OPTION"],
              axes: [],
            },
          },
        ],
        mediaSlots: [
          {
            slotId: NGP_MEDIA_SLOT.CART,
            label: "Cartridge (.ngp / .ngc / .npc)",
            extensions: [".ngp", ".ngc", ".npc"],
            writable: false,
            required: true,
            hotSwappable: false,
          },
          {
            slotId: NGP_MEDIA_SLOT.FLASH,
            label: "Flash Save (.ngf / .sav / .fla)",
            extensions: [".ngf", ".sav", ".fla"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "ngp-bios",
            label: "Neo Geo Pocket BIOS ROM (64 KiB, optional BYO)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: NGP_BIOS_SIZE_BYTES,
            category: "bios",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    }
    case "vb": {
      return {
        id: SystemId.Vb,
        slug: "vb",
        displayName: "Nintendo Virtual Boy",
        nativeFpsNum: VB_FPS.num,
        nativeFpsDen: VB_FPS.den,
        displays: [
          {
            id: 0,
            label: "VIP Stereoscopic Display",
            maxWidth: VB_DISPLAY_MAX_WIDTH,
            maxHeight: VB_DISPLAY_MAX_HEIGHT,
            parNum: 1,
            parDen: 1,
            aspectNum: 12,
            aspectDen: 7,
            touchCapable: false,
          },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "Virtual Boy Dual-D-Pad",
            device: {
              kind: "gamepad",
              buttons: [
                "L_UP",
                "L_DOWN",
                "L_LEFT",
                "L_RIGHT",
                "R_UP",
                "R_DOWN",
                "R_LEFT",
                "R_RIGHT",
                "A",
                "B",
                "L",
                "R",
                "START",
                "SELECT",
              ],
              axes: [],
            },
          },
        ],
        mediaSlots: [
          {
            slotId: VB_MEDIA_SLOT.CART,
            label: "Cartridge (.vb / .vboy / .bin)",
            extensions: [".vb", ".vboy", ".bin"],
            writable: false,
            required: true,
            hotSwappable: false,
          },
          {
            slotId: VB_MEDIA_SLOT.SRAM,
            label: "Battery SRAM (.sav / .srm)",
            extensions: [".sav", ".srm"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    }
    case "x68k":
      return {
        id: SystemId.X68k,
        slug: "x68k",
        displayName: "X68000 XVI",
        nativeFpsNum: X68K_FPS_31KHZ.num,
        nativeFpsDen: X68K_FPS_31KHZ.den,
        displays: [
          {
            id: 0,
            label: "CRTC Display",
            maxWidth: X68K_DISPLAY_MAX_WIDTH,
            maxHeight: X68K_DISPLAY_MAX_HEIGHT,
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
            label: "Player 1 Joypad",
            device: {
              kind: "gamepad",
              buttons: [
                "UP",
                "DOWN",
                "LEFT",
                "RIGHT",
                "A",
                "B",
                "X",
                "Y",
                "L",
                "R",
                "SELECT",
                "START",
                "MODE",
              ],
              axes: ["STICK_X", "STICK_Y", "THROTTLE_X", "THROTTLE_Y"],
            },
          },
          {
            portId: 1,
            label: "Player 2 Joypad",
            device: {
              kind: "gamepad",
              buttons: [
                "UP",
                "DOWN",
                "LEFT",
                "RIGHT",
                "A",
                "B",
                "X",
                "Y",
                "L",
                "R",
                "SELECT",
                "START",
                "MODE",
              ],
              axes: ["STICK_X", "STICK_Y"],
            },
          },
          {
            portId: 2,
            label: "X68000 Keyboard",
            device: {
              kind: "keyboard-matrix",
              rows: 15,
              cols: 8,
              layouts: ["intl", "jis"],
            },
          },
          {
            portId: 3,
            label: "X68000 Bus Mouse",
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
            slotId: X68K_MEDIA_SLOT.FDD0,
            label: "Floppy Drive 0 (FDD0)",
            extensions: [".xdf", ".dim"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: X68K_MEDIA_SLOT.FDD1,
            label: "Floppy Drive 1 (FDD1)",
            extensions: [".xdf", ".dim"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: X68K_MEDIA_SLOT.HDD0,
            label: "SASI/SCSI HDD (CoW Overlay)",
            extensions: [".hdf", ".hds"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "x68k-ipl",
            label: "IPL BIOS ROM (Optional BYO · 128 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: X68K_IPL_ROM_SIZE_BYTES,
            category: "bios",
          },
          {
            slotId: 1,
            key: "x68k-cgrom",
            label: "CGROM JIS Kanji Font (Optional BYO · 768 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: X68K_CGROM_SIZE_BYTES,
            category: "extension",
          },
          {
            slotId: 2,
            key: "x68k-scsi",
            label: "SCSI Boot ROM (Optional BYO · 8 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: X68K_SCSI_ROM_SIZE_BYTES,
            category: "bios",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 4,
      };
    case "dos":
      return {
        id: SystemId.Dos,
        slug: "dos",
        displayName: "IBM PC 386DX (MS-DOS)",
        nativeFpsNum: DOS_FPS_VGA_70.num,
        nativeFpsDen: DOS_FPS_VGA_70.den,
        displays: [
          {
            id: 0,
            label: "VGA / EGA / CGA",
            maxWidth: DOS_DISPLAY_MAX_WIDTH,
            maxHeight: DOS_DISPLAY_MAX_HEIGHT,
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
            label: "PC Keyboard (128-Key)",
            device: {
              kind: "keyboard-matrix",
              rows: 16,
              cols: 8,
              layouts: ["intl", "jis"],
            },
          },
          {
            portId: 1,
            label: "PS/2 / Serial Mouse",
            device: {
              kind: "pointer",
              displayId: 0,
              relative: true,
              buttons: 3,
            },
          },
          {
            portId: 2,
            label: "Player 1 Gameport Joystick",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "X", "Y", "START"],
              axes: ["LX", "LY"],
            },
          },
          {
            portId: 3,
            label: "Player 2 Gameport Joystick",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "A", "B"],
              axes: ["LX", "LY"],
            },
          },
        ],
        mediaSlots: [
          {
            slotId: DOS_MEDIA_SLOT.FDD_A,
            label: "Floppy Drive A: (FDD0)",
            extensions: [".img", ".ima"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: DOS_MEDIA_SLOT.FDD_B,
            label: "Floppy Drive B: (FDD1)",
            extensions: [".img", ".ima"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: DOS_MEDIA_SLOT.HDD_C,
            label: "IDE Hard Disk C: (CoW WCOV)",
            extensions: [".img", ".vhd"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
          {
            slotId: DOS_MEDIA_SLOT.CDROM,
            label: "IDE CD-ROM Drive D:",
            extensions: [".cue", ".bin", ".chd", ".iso"],
            writable: false,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: DOS_MEDIA_SLOT.EXEC,
            label: "Direct Executable (.exe / .com)",
            extensions: [".exe", ".com"],
            writable: false,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "dos-bios",
            label: "PC System BIOS ROM (Optional BYO · 64/128 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: DOS_FIRMWARE_SIZES.BIOS_64K,
            category: "bios",
          },
          {
            slotId: 1,
            key: "dos-vgabios",
            label: "VGA Option ROM (Optional BYO · 32/64 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: DOS_FIRMWARE_SIZES.VGABIOS_32K,
            category: "bios",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 6,
      };
    case "fmtowns": {
      const townsButtons = [
        "UP",
        "DOWN",
        "LEFT",
        "RIGHT",
        "A",
        "B",
        "C",
        "X",
        "Y",
        "Z",
        "SELECT",
        "RUN",
      ];
      return {
        id: SystemId.FmTowns,
        slug: "fmtowns",
        displayName: "FM Towns II (33 MHz 386DX)",
        nativeFpsNum: FMTOWNS_FPS_NTSC.num,
        nativeFpsDen: FMTOWNS_FPS_NTSC.den,
        displays: [
          {
            id: 0,
            label: "FM Towns CRTC",
            maxWidth: FMTOWNS_DISPLAY_MAX_WIDTH,
            maxHeight: FMTOWNS_DISPLAY_MAX_HEIGHT,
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
            label: "FM Towns Keyboard",
            device: {
              kind: "keyboard-matrix",
              rows: 16,
              cols: 8,
              layouts: ["intl", "jis"],
            },
          },
          {
            portId: 1,
            label: "FM Towns Bus Mouse",
            device: {
              kind: "pointer",
              displayId: 0,
              relative: true,
              buttons: 2,
            },
          },
          {
            portId: 2,
            label: "Player 1 Towns Pad (6-Btn)",
            device: { kind: "gamepad", buttons: townsButtons, axes: [] },
          },
          {
            portId: 3,
            label: "Player 2 Towns Pad (6-Btn)",
            device: { kind: "gamepad", buttons: townsButtons, axes: [] },
          },
        ],
        mediaSlots: [
          {
            slotId: FMTOWNS_MEDIA_SLOT.CDROM,
            label: "CD-ROM Drive (Boot)",
            extensions: [".cue", ".bin", ".chd", ".iso"],
            writable: false,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: FMTOWNS_MEDIA_SLOT.FDD0,
            label: "Floppy Drive 0 (FDD0)",
            extensions: [".bin", ".d88", ".fdi"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: FMTOWNS_MEDIA_SLOT.FDD1,
            label: "Floppy Drive 1 (FDD1)",
            extensions: [".bin", ".d88", ".fdi"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: FMTOWNS_MEDIA_SLOT.HDD0,
            label: "SCSI Hard Disk (CoW WCOV)",
            extensions: [".hdi", ".hd0"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
          {
            slotId: FMTOWNS_MEDIA_SLOT.CMOS,
            label: "CMOS RAM Save (8 KiB)",
            extensions: [".cmos", ".sav"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "fmtowns-sys",
            label: "FMT_SYS.ROM System BIOS (Optional BYO · 256 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: FMTOWNS_FIRMWARE_SIZES.SYS,
            category: "bios",
          },
          {
            slotId: 1,
            key: "fmtowns-dos",
            label: "FMT_DOS.ROM Towns OS ROM (Optional BYO · 512 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: FMTOWNS_FIRMWARE_SIZES.DOS,
            category: "bios",
          },
          {
            slotId: 2,
            key: "fmtowns-f20",
            label: "FMT_F20.ROM 20-dot Font (Optional BYO · 512 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: FMTOWNS_FIRMWARE_SIZES.F20,
            category: "extension",
          },
          {
            slotId: 3,
            key: "fmtowns-fnt",
            label: "FMT_FNT.ROM 16-dot Font (Optional BYO · 256 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: FMTOWNS_FIRMWARE_SIZES.FNT,
            category: "extension",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 6,
      };
    }
    case "mcd": {
      const mcdButtons = [
        "UP",
        "DOWN",
        "LEFT",
        "RIGHT",
        "A",
        "B",
        "C",
        "X",
        "Y",
        "Z",
        "START",
        "MODE",
      ];
      return {
        id: SystemId.Mcd,
        slug: "mcd",
        displayName: "Sega Mega-CD / Sega CD",
        nativeFpsNum: MCD_NTSC_FPS.num,
        nativeFpsDen: MCD_NTSC_FPS.den,
        displays: [
          {
            id: 0,
            label: "MD VDP + ASIC Output",
            maxWidth: MCD_DISPLAY_MAX_WIDTH,
            maxHeight: MCD_DISPLAY_MAX_HEIGHT,
            parNum: 1,
            parDen: 1,
            aspectNum: 4,
            aspectDen: 3,
            touchCapable: false,
          },
        ],
        inputPorts: [0, 1, 2, 3].map((portId) => ({
          portId,
          label: `Player ${portId + 1} 6-Button Pad`,
          device: { kind: "gamepad" as const, buttons: mcdButtons, axes: [] },
        })),
        mediaSlots: [
          {
            slotId: MCD_MEDIA_SLOT.DISC,
            label: "Mega-CD Disc (.cue/.chd/.iso)",
            extensions: [".cue", ".bin", ".chd", ".iso", ".m3u"],
            writable: false,
            required: true,
            hotSwappable: true,
          },
          {
            slotId: MCD_MEDIA_SLOT.BRAM_INTERNAL,
            label: "Internal Backup RAM (8 KiB)",
            extensions: [".brm", ".sav", ".srm"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
          {
            slotId: MCD_MEDIA_SLOT.BRAM_CART,
            label: "Backup RAM Cartridge (128 KiB)",
            extensions: [".brm", ".sav", ".srm"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "mcd-bios-jp",
            label: "Mega-CD BIOS (Japan · Optional BYO · 128 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: MCD_BIOS_SIZE_BYTES,
            category: "bios",
          },
          {
            slotId: 1,
            key: "mcd-bios-us",
            label: "Sega CD BIOS (USA · Optional BYO · 128 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: MCD_BIOS_SIZE_BYTES,
            category: "bios",
          },
          {
            slotId: 2,
            key: "mcd-bios-eu",
            label: "Mega-CD BIOS (Europe · Optional BYO · 128 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: MCD_BIOS_SIZE_BYTES,
            category: "bios",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 2,
      };
    }
    case "c64": {
      const c64JoyButtons = ["UP", "DOWN", "LEFT", "RIGHT", "A", "B"];
      return {
        id: SystemId.C64,
        slug: "c64",
        displayName: c64ProfileDisplayName(
          DEFAULT_C64_RUNTIME_CONFIG.region,
          DEFAULT_C64_RUNTIME_CONFIG.sidModel,
        ),
        nativeFpsNum: C64_PAL_FPS.num,
        nativeFpsDen: C64_PAL_FPS.den,
        displays: [
          {
            id: 0,
            label: "VIC-II (6569 / 6567R8)",
            maxWidth: C64_DISPLAY_MAX_WIDTH,
            maxHeight: C64_DISPLAY_MAX_HEIGHT,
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
            label: "Joystick Port 2 (Primary)",
            device: { kind: "gamepad", buttons: c64JoyButtons, axes: [] },
          },
          {
            portId: 1,
            label: "Joystick Port 1 (Secondary)",
            device: { kind: "gamepad", buttons: c64JoyButtons, axes: [] },
          },
          {
            portId: 2,
            label: "C64 Keyboard (8×8 + RESTORE)",
            device: {
              kind: "keyboard-matrix",
              rows: 8,
              cols: 8,
              layouts: ["intl", "jis"],
            },
          },
          {
            portId: 3,
            label: "Commodore 1351 Proportional Mouse",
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
            slotId: C64_MEDIA_SLOT.CARTRIDGE,
            label: "Cartridge (.crt)",
            extensions: [".crt"],
            writable: false,
            required: false,
            hotSwappable: false,
          },
          {
            slotId: C64_MEDIA_SLOT.DISK8,
            label: "1541 Disk Drive #8 (.d64/.g64)",
            extensions: [".d64", ".g64"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: C64_MEDIA_SLOT.TAPE,
            label: "Datasette Tape (.t64/.tap)",
            extensions: [".t64", ".tap"],
            writable: false,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: C64_MEDIA_SLOT.PRG,
            label: "Instant Program (.prg)",
            extensions: [".prg"],
            writable: false,
            required: false,
            hotSwappable: false,
          },
          {
            slotId: C64_MEDIA_SLOT.EASYFLASH,
            label: "EasyFlash Cartridge (Writable OPFS)",
            extensions: [".crt", ".ef", ".sav"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "c64-kernal",
            label: "C64 Kernal ROM (Optional BYO · 8 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: C64_FIRMWARE_SIZES.KERNAL,
            category: "bios",
          },
          {
            slotId: 1,
            key: "c64-basic",
            label: "C64 BASIC v2 ROM (Optional BYO · 8 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: C64_FIRMWARE_SIZES.BASIC,
            category: "bios",
          },
          {
            slotId: 2,
            key: "c64-chargen",
            label: "C64 Character Generator ROM (Optional BYO · 4 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: C64_FIRMWARE_SIZES.CHARGEN,
            category: "extension",
          },
          {
            slotId: 3,
            key: "c64-1541",
            label: "Commodore 1541 Drive ROM (Optional BYO · 16 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: C64_FIRMWARE_SIZES.DRIVE_1541,
            category: "bios",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    }
    case "amiga": {
      const amigaButtons = [
        "UP",
        "DOWN",
        "LEFT",
        "RIGHT",
        "A",
        "B",
        "X",
        "Y",
        "L",
        "R",
        "START",
      ];
      return {
        id: SystemId.Amiga,
        slug: "amiga",
        displayName: amigaProfileDisplayName(DEFAULT_AMIGA_RUNTIME_CONFIG.model),
        nativeFpsNum: AMIGA_PAL_FPS.num,
        nativeFpsDen: AMIGA_PAL_FPS.den,
        displays: [
          {
            id: 0,
            label: "Denise / Lisa (OCS / ECS / AGA)",
            maxWidth: AMIGA_DISPLAY_MAX_WIDTH,
            maxHeight: AMIGA_DISPLAY_MAX_HEIGHT,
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
            label: "Port 1 Joystick / CD32 7-Button Pad",
            device: { kind: "gamepad", buttons: amigaButtons, axes: [] },
          },
          {
            portId: 1,
            label: "Port 0 / Player 2 Joystick",
            device: { kind: "gamepad", buttons: amigaButtons, axes: [] },
          },
          {
            portId: 2,
            label: "Amiga CIAA Keyboard",
            device: {
              kind: "keyboard-matrix",
              rows: 13,
              cols: 8,
              layouts: ["intl", "jis"],
            },
          },
          {
            portId: 3,
            label: "Amiga 3-Button Quadrature Bus Mouse (Port 0)",
            device: {
              kind: "pointer",
              displayId: 0,
              relative: true,
              buttons: 3,
            },
          },
        ],
        mediaSlots: [
          {
            slotId: AMIGA_MEDIA_SLOT.DF0,
            label: "Floppy Drive DF0: (.adf)",
            extensions: [".adf"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: AMIGA_MEDIA_SLOT.DF1,
            label: "Floppy Drive DF1: (.adf)",
            extensions: [".adf"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: AMIGA_MEDIA_SLOT.DF2,
            label: "Floppy Drive DF2: (.adf)",
            extensions: [".adf"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: AMIGA_MEDIA_SLOT.DF3,
            label: "Floppy Drive DF3: (.adf)",
            extensions: [".adf"],
            writable: true,
            required: false,
            hotSwappable: true,
          },
          {
            slotId: AMIGA_MEDIA_SLOT.HDF0,
            label: "Hard Disk HDF0: (.hdf CoW WCOV)",
            extensions: [".hdf"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "amiga-kickstart",
            label: "Amiga Kickstart ROM (Optional BYO · 256/512 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: AMIGA_FIRMWARE_SIZES.KICKSTART_512K,
            category: "bios",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    }
    case "coleco": {
      const colecoButtons = [
        "UP",
        "DOWN",
        "LEFT",
        "RIGHT",
        "FIRE_L",
        "FIRE_R",
        "FIRE_PURPLE",
        "FIRE_BLUE",
        "KEY_0",
        "KEY_1",
        "KEY_2",
        "KEY_3",
        "KEY_4",
        "KEY_5",
        "KEY_6",
        "KEY_7",
        "KEY_8",
        "KEY_9",
        "KEY_STAR",
        "KEY_HASH",
      ];
      return {
        id: SystemId.Coleco,
        slug: "coleco",
        displayName: colecoProfileDisplayName(
          DEFAULT_COLECO_RUNTIME_CONFIG.region,
          DEFAULT_COLECO_RUNTIME_CONFIG.sgm,
        ),
        nativeFpsNum: COLECO_NTSC_FPS.num,
        nativeFpsDen: COLECO_NTSC_FPS.den,
        displays: [
          {
            id: 0,
            label: "TMS9918A VDP",
            maxWidth: COLECO_DISPLAY_MAX_WIDTH,
            maxHeight: COLECO_DISPLAY_MAX_HEIGHT,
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
            label: "Controller Port 1 (Joystick + 12-Key Keypad)",
            device: { kind: "gamepad", buttons: colecoButtons, axes: [] },
          },
          {
            portId: 1,
            label: "Controller Port 2 (Joystick + 12-Key Keypad)",
            device: { kind: "gamepad", buttons: colecoButtons, axes: [] },
          },
          {
            portId: 2,
            label: "Roller / Spinner Relative Pointer",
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
            slotId: COLECO_MEDIA_SLOT.CARTRIDGE,
            label: "Cartridge (.col/.rom/.bin)",
            extensions: [".col", ".rom", ".bin"],
            writable: false,
            required: false,
            hotSwappable: false,
          },
          {
            slotId: COLECO_MEDIA_SLOT.SAVE,
            label: "Cartridge EEPROM / SRAM (.sav/.eep/.srm)",
            extensions: [".sav", ".eep", ".srm"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "coleco-bios",
            label: "ColecoVision OS7 BIOS ROM (Optional BYO · 8 KiB)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: COLECO_BIOS_SIZE_BYTES,
            category: "bios",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    }
    case "atari": {
      const atariP1Buttons = ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "SELECT", "START"];
      const atariP2Buttons = ["UP", "DOWN", "LEFT", "RIGHT", "A", "B"];
      return {
        id: SystemId.Atari,
        slug: "atari",
        displayName: atariProfileDisplayName("atari2600", DEFAULT_ATARI_RUNTIME_CONFIG.region),
        nativeFpsNum: ATARI_NTSC_FPS.num,
        nativeFpsDen: ATARI_NTSC_FPS.den,
        displays: [
          {
            id: 0,
            label: "TIA (2600) / MARIA (7800)",
            maxWidth: ATARI_DISPLAY_MAX_WIDTH,
            maxHeight: ATARI_DISPLAY_MAX_HEIGHT,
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
            label: "Player 1 Joystick / ProLine / Paddles 0–1",
            device: { kind: "gamepad", buttons: atariP1Buttons, axes: ["LX", "LY"] },
          },
          {
            portId: 1,
            label: "Player 2 Joystick / ProLine / Paddles 2–3",
            device: { kind: "gamepad", buttons: atariP2Buttons, axes: ["LX", "LY"] },
          },
          {
            portId: 2,
            label: "Analog Paddle Pointer (P0/P1)",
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
            slotId: ATARI_MEDIA_SLOT.CARTRIDGE,
            label: "Cartridge (.a26/.a78/.bin)",
            extensions: [".a26", ".a78", ".bin"],
            writable: false,
            required: false,
            hotSwappable: false,
          },
          {
            slotId: ATARI_MEDIA_SLOT.HSC_NVRAM,
            label: "7800 High Score Cart NVRAM (4 KiB · .hsc/.nv/.sav)",
            extensions: [".hsc", ".nv", ".nvram", ".sav"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
          {
            slotId: ATARI_MEDIA_SLOT.SAVEKEY_EEPROM,
            label: "SaveKey / AtariVox I²C EEPROM (32 KiB · .eep/.sav)",
            extensions: [".eep", ".sav"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "a7800-bios",
            label: "Atari 7800 Boot BIOS ROM (Optional BYO · 4 KiB NTSC / 16 KiB PAL)",
            required: false,
            hleAvailable: true,
            category: "bios",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    }
    case "lynx": {
      const lynxButtons = ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "OPT1", "OPT2", "PAUSE"];
      return {
        id: SystemId.Lynx,
        slug: "lynx",
        displayName: lynxProfileDisplayName(DEFAULT_LYNX_RUNTIME_CONFIG.model),
        nativeFpsNum: LYNX_FPS.num,
        nativeFpsDen: LYNX_FPS.den,
        displays: [
          {
            id: 0,
            label: "Mikey 12-Bit TATE LCD",
            maxWidth: LYNX_DISPLAY_MAX_WIDTH,
            maxHeight: LYNX_DISPLAY_MAX_HEIGHT,
            parNum: 1,
            parDen: 1,
            aspectNum: 80,
            aspectDen: 51,
            touchCapable: false,
          },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "Atari Lynx Controls (D-Pad, A/B, OPT1/2, Pause)",
            device: { kind: "gamepad", buttons: lynxButtons, axes: [] },
          },
        ],
        mediaSlots: [
          {
            slotId: LYNX_MEDIA_SLOT.CART,
            label: "Lynx Cartridge / Homebrew (.lnx/.lyx/.o/.bin/.rom)",
            extensions: [".lnx", ".lyx", ".o", ".bin", ".rom"],
            writable: false,
            required: false,
            hotSwappable: false,
          },
          {
            slotId: LYNX_MEDIA_SLOT.EEPROM,
            label: "Serial 93Cxx EEPROM Save (.eep/.sav)",
            extensions: [".eep", ".sav"],
            writable: true,
            required: false,
            hotSwappable: false,
          },
        ],
        firmwareSlots: [
          {
            slotId: 0,
            key: "lynx-boot",
            label: "Atari Lynx Boot ROM (Optional BYO · 512 B)",
            required: false,
            hleAvailable: true,
            expectedSizeBytes: LYNX_BOOT_ROM_SIZE_BYTES,
            category: "bios",
          },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    }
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
  private readonly secondaryWidth: number;
  private readonly secondaryHeight: number;
  private readonly rgbaSecondary: Uint8Array | null;
  private readonly gpuCmdBuilder: GpuCommandStreamBuilder | null;
  private readonly ndsTex16x16: Uint8Array;
  private nds3dScale: Nds3dScale = 1;
  private psp3dScale: Psp3dScale = 1;
  private pspAnalogX = 0;
  private pspAnalogY = 0;
  private pspHoldActive = false;
  private pendingPspUtilityDialog: PspUtilityDialogRequest | null = null;
  private lastPspUtilityResponse: PspUtilityDialogResponse | null = null;
  private touchX = 128;
  private touchY = 96;
  private touchActive = false;
  private lastMicLevel = 0;
  private lastMicFlags = 0;
  private lidClosed = false;
  private readonly wram = new Uint8Array(MOCK_WRAM_SIZE);
  private readonly amigaFastRam = new Uint8Array(MOCK_WRAM_SIZE);
  private readonly amigaSlowRam = new Uint8Array(MOCK_WRAM_SIZE);
  private readonly batteryRam = new Uint8Array(MOCK_BATTERY_RAM_SIZE);
  private pceBram = createFormattedPceBram();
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
  private p3X = 64;
  private p3Y = 160;
  private p4X = 192;
  private p4Y = 160;
  private mouseX = 128;
  private mouseY = 106;
  private mouseButtons = 0;
  private mediaFingerprint = new Uint8Array(32);
  private mediaColorSeed = 0;
  private activeCheats: readonly CheatEntry[] = [];
  private readonly decodedInput = createEmptyInputFrame();
  private rumbleState: RumbleState = createZeroRumbleState();

  private readonly mediaSlots = new Map<number, MockMediaSlotState>();
  private readonly firmwareSlots = new Map<string, Uint8Array>();
  private msxProfile: MsxProfileConfig = { profile: "msx2plus", region: "ntsc" };
  private msxExpansionAudio: MsxExpansionAudioConfig = { ...DEFAULT_MSX_EXPANSION_AUDIO };
  private snesRegion: SnesRegion = "ntsc";
  private snesVideoOptions: SnesVideoOptions = { ...DEFAULT_SNES_VIDEO_OPTIONS };
  private snesMousePort: SnesMousePort = -1;
  private gbaVideoOptions: GbaVideoOptions = { ...DEFAULT_GBA_VIDEO_OPTIONS };
  private gbProfile: GbHardwareProfile = "auto";
  private gbDmgPalettePreset: GbDmgPalettePreset = "classic-olive";
  private gbCustomDmgPalette: GbDmgPaletteColors = cloneGbDmgPalette(GB_DMG_PALETTE_CLASSIC_OLIVE);
  private gbColorCorrection = true;
  private gbCartHeader: GbCartridgeHeaderInfo | null = null;
  private gbRtcState: GbMbc3RtcState | null = null;
  private gbMbc5RumbleActive = false;
  private psxRegion: PsxRegion = "auto";
  private psxVideoOptions: PsxVideoOptions = { ...DEFAULT_PSX_VIDEO_OPTIONS };
  private psxControllerMode: PsxControllerMode = "dualshock";
  private n64Config: N64RuntimeConfig = {
    ...DEFAULT_N64_RUNTIME_CONFIG,
    controllerPaks: [...DEFAULT_N64_RUNTIME_CONFIG.controllerPaks] as N64ControllerPaks,
    videoOptions: { ...DEFAULT_N64_VIDEO_OPTIONS },
  };
  private n64AnalogX = 0;
  private n64AnalogY = 0;
  private readonly n64TmemSnapshot = new Uint8Array(N64_RDP_TMEM_BYTES);
  private dcConfig: DcRuntimeConfig = {
    ...DEFAULT_DC_RUNTIME_CONFIG,
    maplePorts: [...DEFAULT_DC_RUNTIME_CONFIG.maplePorts] as DcMaplePorts,
    videoOptions: { ...DEFAULT_DC_VIDEO_OPTIONS },
  };
  private dcAnalogX = 0;
  private dcAnalogY = 0;
  private dcTriggerL = 0;
  private dcTriggerR = 0;
  private dcDiscSwapCount = 0;
  private readonly dcGdiTracks = new Map<string, Uint8Array>();
  private dcGdiManifestText: string | null = null;
  private readonly dcFogTable = createDefaultDcPvr2FogTable();
  private saturnConfig: SaturnRuntimeConfig = {
    ...DEFAULT_SATURN_RUNTIME_CONFIG,
    videoOptions: { ...DEFAULT_SATURN_VIDEO_OPTIONS },
  };
  private saturnAnalogX = 0;
  private saturnAnalogY = 0;
  private saturnTriggerL = 0;
  private saturnTriggerR = 0;
  private saturnDiscSwapCount = 0;
  private readonly saturnCueTracks = new Map<string, Uint8Array>();
  private saturnCueManifestText: string | null = null;
  private sega32xConfig: Sega32xRuntimeConfig = {
    ...DEFAULT_SEGA32X_RUNTIME_CONFIG,
    videoOptions: { ...DEFAULT_SEGA32X_VIDEO_OPTIONS },
  };
  private sega32xLastEffectiveButtons: [number, number, number, number] = [0, 0, 0, 0];
  private neogeoConfig: NeoGeoRuntimeConfig = { ...DEFAULT_NEOGEO_RUNTIME_CONFIG };
  private neogeoLastButtons: [number, number] = [0, 0];
  private cpsConfig: CpsRuntimeConfig = { ...DEFAULT_CPS_RUNTIME_CONFIG };
  private cpsLastEffectiveButtons: [number, number, number, number] = [0, 0, 0, 0];
  private wsConfig: WsRuntimeConfig = { ...DEFAULT_WS_RUNTIME_CONFIG };
  private wsCartHeaderVertical = false;
  private wsCartColorSupported = true;
  private wsLastEffectiveButtons = 0;
  private ngpConfig: NgpRuntimeConfig = { ...DEFAULT_NGP_RUNTIME_CONFIG };
  private ngpCartColorSupported = true;
  private ngpLastButtons = 0;
  private vbConfig: VbRuntimeConfig = { ...DEFAULT_VB_RUNTIME_CONFIG };
  private vbLastButtons = 0;
  private dosConfig: DosRuntimeConfig = { ...DEFAULT_DOS_RUNTIME_CONFIG };
  private dosHddMounted = false;
  private dosHddBaseSize = 0;
  private dosHddBaseBytes: Uint8Array | null = null;
  private readonly dosCowBlocks = new Map<number, Uint8Array>();
  private dosCowDirty = false;
  private dosDiscSwapCount = 0;
  private readonly dosCueTracks = new Map<string, Uint8Array>();
  private dosCueManifestText: string | null = null;
  private dosAnalogX = 0;
  private dosAnalogY = 0;
  private fmtownsConfig: FmTownsRuntimeConfig = { ...DEFAULT_FMTOWNS_RUNTIME_CONFIG };
  private fmtownsHddMounted = false;
  private fmtownsHddBaseSize = 0;
  private fmtownsHddBaseBytes: Uint8Array | null = null;
  private readonly fmtownsCowBlocks = new Map<number, Uint8Array>();
  private fmtownsCowDirty = false;
  private fmtownsDiscSwapCount = 0;
  private readonly fmtownsCueTracks = new Map<string, Uint8Array>();
  private fmtownsCueManifestText: string | null = null;
  private mcdConfig: McdRuntimeConfig = {
    ...DEFAULT_MCD_RUNTIME_CONFIG,
    videoOptions: { ...DEFAULT_MCD_VIDEO_OPTIONS },
  };
  private mcdLastEffectiveButtons: [number, number, number, number] = [0, 0, 0, 0];
  private mcdDiscSwapCount = 0;
  private readonly mcdCueTracks = new Map<string, Uint8Array>();
  private mcdCueManifestText: string | null = null;
  private c64Config: C64RuntimeConfig = { ...DEFAULT_C64_RUNTIME_CONFIG };
  private amigaConfig: AmigaRuntimeConfig = { ...DEFAULT_AMIGA_RUNTIME_CONFIG };
  private amigaHddMounted = false;
  private amigaHddBaseSize = 0;
  private amigaHddBaseBytes: Uint8Array | null = null;
  private readonly amigaCowBlocks = new Map<number, Uint8Array>();
  private amigaCowDirty = false;
  private colecoConfig: ColecoRuntimeConfig = { ...DEFAULT_COLECO_RUNTIME_CONFIG };
  private colecoLastButtons: [number, number] = [0, 0];
  private atariConfig: AtariRuntimeConfig = { ...DEFAULT_ATARI_RUNTIME_CONFIG };
  private atariDetectedModel: AtariActiveModel = "atari2600";
  private atariLastSystemFlags = 0;
  private atariPaddleX = [0, 0, 0, 0];
  private lynxConfig: LynxRuntimeConfig = { ...DEFAULT_LYNX_RUNTIME_CONFIG };
  private lynxCartHeaderOrientation: LynxEffectiveOrientation = "normal";
  private lynxLastEffectiveButtons = 0;
  private pc88Config: Pc88RuntimeConfig = { ...DEFAULT_PC88_RUNTIME_CONFIG };
  private readonly pc88DiskSlots = new Map<number, { diskNames: string[]; currentDisk: number }>();
  private pc98Config: Pc98RuntimeConfig = { ...DEFAULT_PC98_RUNTIME_CONFIG };
  private readonly pc98DiskSlots = new Map<number, { diskNames: string[]; currentDisk: number }>();
  private pc98HddMounted = false;
  private pc98HddBaseSize = 0;
  private pc98HddBaseBytes: Uint8Array | null = null;
  private pc98HddHostReadFn: Pc98HostMediaReadFn | null = null;
  private readonly pc98CowBlocks = new Map<number, Uint8Array>();
  private pc98CowDirty = false;
  private x68kConfig: X68kRuntimeConfig = {
    ...DEFAULT_X68K_RUNTIME_CONFIG,
    videoOptions: { ...DEFAULT_X68K_VIDEO_OPTIONS },
  };
  private x68kCowDevice: CowBlockDevice | null = null;
  private x68kStickX = 0;
  private x68kStickY = 0;
  private psxDiscSwapCount = 0;
  private psxLeftAnalogX = 0;
  private psxLeftAnalogY = 0;
  private psxRightAnalogX = 0;
  private psxRightAnalogY = 0;
  private pceProfile: PceHardwareProfile = "auto";
  private pceVideoOptions: PceVideoOptions = { ...DEFAULT_PCE_VIDEO_OPTIONS };
  private pcePadConfig: PcePadConfig = { ...DEFAULT_PCE_PAD_CONFIG };
  private pceLastEffectiveButtons: [number, number, number, number] = [0, 0, 0, 0];
  private mdRegion: MdRegion = "auto";
  private mdPadMode: MdPadMode = "6button";
  private mdVideoOptions: MdVideoOptions = { ...DEFAULT_MD_VIDEO_OPTIONS };
  private mdLastEffectiveButtons: [number, number, number, number] = [0, 0, 0, 0];
  private smsProfile: SmsProfile = "auto";
  private smsAutoDetectedProfile: Exclude<SmsProfile, "auto"> = "sms-ntsc";
  private smsVideoOptions: SmsVideoOptions = { ...DEFAULT_SMS_VIDEO_OPTIONS };
  readonly handlesNativeSmsColorCorrection = true;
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
    } else if (slug === "psx") {
      this.width = PSX_3D_BASE_WIDTH;
      this.height = PSX_3D_BASE_HEIGHT;
      this.mediaSlots.set(PSX_MEDIA_SLOT.MC0, {
        name: "psx-mc0.mcr",
        bytes: createBlankPsxMemoryCard(),
        writable: true,
        dirty: false,
      });
      this.mediaSlots.set(PSX_MEDIA_SLOT.MC1, {
        name: "psx-mc1.mcr",
        bytes: createBlankPsxMemoryCard(),
        writable: true,
        dirty: false,
      });
    } else if (slug === "pce") {
      this.width = 256;
      this.height = 240;
    } else if (slug === "md") {
      this.width = MD_DISPLAY_WIDTH;
      this.height = MD_DISPLAY_HEIGHT;
    } else if (slug === "sms") {
      this.width = SMS_DISPLAY_WIDTH;
      this.height = SMS_DISPLAY_HEIGHT;
    } else if (slug === "pc98") {
      this.width = PC98_DISPLAY_WIDTH;
      this.height = PC98_DISPLAY_HEIGHT_24K;
    } else if (slug === "x68k") {
      this.width = 512;
      this.height = 512;
    } else if (slug === "n64") {
      this.width = N64_DISPLAY_BASE_WIDTH;
      this.height = N64_DISPLAY_BASE_HEIGHT;
      for (let p = 0; p < 4; p++) {
        this.mediaSlots.set(N64_MEDIA_SLOT.MEMPAK1 + p, {
          name: `n64-mempak-p${p + 1}.mpk`,
          bytes: new Uint8Array(N64_MEMPAK_SIZE_BYTES),
          writable: true,
          dirty: false,
        });
      }
      // Populate a deterministic RGBA16 checker pattern in lower TMEM for Compute LLE testing
      for (let i = 0; i < 512; i++) {
        const checker = ((i >> 2) + (i >> 5)) & 1;
        const rgba16 = checker ? 0xf83f : 0x07c1;
        this.n64TmemSnapshot[i * 2] = (rgba16 >>> 8) & 0xff;
        this.n64TmemSnapshot[i * 2 + 1] = rgba16 & 0xff;
      }
    } else if (slug === "dc") {
      this.width = DC_DISPLAY_WIDTH;
      this.height = DC_DISPLAY_HEIGHT;
      const vmuLabels = ["a1", "b1", "c1", "d1"] as const;
      for (let p = 0; p < 4; p++) {
        this.mediaSlots.set(DC_MEDIA_SLOT.VMU_A1 + p, {
          name: `dc-vmu-${vmuLabels[p]!}.vmu`,
          bytes: new Uint8Array(DC_VMU_SIZE_BYTES),
          writable: true,
          dirty: false,
        });
      }
    } else if (slug === "saturn") {
      this.width = SATURN_DISPLAY_WIDTH;
      this.height = SATURN_DISPLAY_HEIGHT;
      this.mediaSlots.set(SATURN_MEDIA_SLOT.BUP_INTERNAL, {
        name: "saturn-bup-int.sav",
        bytes: createFormattedSaturnBackupRam(SATURN_BUP_INT_SIZE_BYTES),
        writable: true,
        dirty: false,
      });
      this.mediaSlots.set(SATURN_MEDIA_SLOT.BUP_CART, {
        name: "saturn-bup-cart.sav",
        bytes: createFormattedSaturnBackupRam(SATURN_BUP_CART_512K_BYTES),
        writable: true,
        dirty: false,
      });
    } else if (slug === "32x") {
      this.width = SEGA32X_DISPLAY_WIDTH;
      this.height = SEGA32X_DISPLAY_HEIGHT;
    } else if (slug === "neogeo") {
      this.width = NEOGEO_DISPLAY_WIDTH;
      this.height = NEOGEO_DISPLAY_HEIGHT;
      this.mediaSlots.set(NEOGEO_MEDIA_SLOT.MEMCARD, {
        name: "neogeo-memcard.mem",
        bytes: createFormattedNeoGeoMemcard(NEOGEO_MEMCARD_SIZE_BYTES),
        writable: true,
        dirty: false,
      });
      this.mediaSlots.set(NEOGEO_MEDIA_SLOT.NVRAM, {
        name: "neogeo-mvs-nvram.nv",
        bytes: createFormattedNeoGeoNvram(NEOGEO_MVS_NVRAM_SIZE_BYTES),
        writable: true,
        dirty: false,
      });
    } else if (slug === "cps") {
      this.width = CPS_DISPLAY_WIDTH;
      this.height = CPS_DISPLAY_HEIGHT;
      this.mediaSlots.set(CPS_MEDIA_SLOT.EEPROM, {
        name: "cps-eeprom.eep",
        bytes: createFormattedCpsEeprom(CPS_EEPROM_SIZE_BYTES),
        writable: true,
        dirty: false,
      });
    } else if (slug === "ws") {
      this.width = WS_DISPLAY_WIDTH;
      this.height = WS_DISPLAY_HEIGHT;
      this.mediaSlots.set(WS_MEDIA_SLOT.SRAM, {
        name: "ws-save.sav",
        bytes: createFormattedWsSram(WS_SRAM_DEFAULT_SIZE_BYTES),
        writable: true,
        dirty: false,
      });
    } else if (slug === "ngp") {
      this.width = NGP_DISPLAY_WIDTH;
      this.height = NGP_DISPLAY_HEIGHT;
      this.mediaSlots.set(NGP_MEDIA_SLOT.FLASH, {
        name: "ngp-save.ngf",
        bytes: createFormattedNgpFlashSave(64),
        writable: true,
        dirty: false,
      });
    } else if (slug === "vb") {
      this.width = VB_DISPLAY_WIDTH;
      this.height = VB_DISPLAY_HEIGHT;
      this.mediaSlots.set(VB_MEDIA_SLOT.SRAM, {
        name: "vb-save.sav",
        bytes: createFormattedVbSram(VB_SRAM_DEFAULT_SIZE_BYTES),
        writable: true,
        dirty: false,
      });
    } else if (slug === "dos") {
      this.width = DOS_DISPLAY_WIDTH;
      this.height = DOS_DISPLAY_HEIGHT;
    } else if (slug === "fmtowns") {
      this.width = FMTOWNS_DISPLAY_WIDTH;
      this.height = FMTOWNS_DISPLAY_HEIGHT;
      this.mediaSlots.set(FMTOWNS_MEDIA_SLOT.CMOS, {
        name: "fmtowns-cmos.sav",
        bytes: createFormattedFmTownsCmos(),
        writable: true,
        dirty: false,
      });
    } else if (slug === "mcd") {
      this.width = MCD_DISPLAY_WIDTH;
      this.height = MCD_DISPLAY_HEIGHT;
      this.mediaSlots.set(MCD_MEDIA_SLOT.BRAM_INTERNAL, {
        name: "mcd-bram-int.brm",
        bytes: createFormattedMcdBram(MCD_BRAM_INT_SIZE_BYTES),
        writable: true,
        dirty: false,
      });
      this.mediaSlots.set(MCD_MEDIA_SLOT.BRAM_CART, {
        name: "mcd-bram-cart.brm",
        bytes: createFormattedMcdBram(MCD_BRAM_CART_SIZE_BYTES),
        writable: true,
        dirty: false,
      });
    } else if (slug === "c64") {
      this.width = C64_DISPLAY_WIDTH;
      this.height = C64_DISPLAY_HEIGHT;
    } else if (slug === "amiga") {
      this.width = AMIGA_DISPLAY_WIDTH;
      this.height = AMIGA_DISPLAY_HEIGHT;
    } else if (slug === "coleco") {
      this.width = COLECO_DISPLAY_WIDTH;
      this.height = COLECO_DISPLAY_HEIGHT;
      this.mediaSlots.set(COLECO_MEDIA_SLOT.SAVE, {
        name: "coleco-save.eep",
        bytes: createFormattedColecoEeprom(COLECO_EEPROM_DEFAULT_SIZE_BYTES),
        writable: true,
        dirty: false,
      });
    } else if (slug === "atari") {
      this.width = ATARI_2600_DISPLAY_WIDTH;
      this.height = ATARI_2600_NTSC_HEIGHT;
      this.mediaSlots.set(ATARI_MEDIA_SLOT.HSC_NVRAM, {
        name: "atari-hsc.nv",
        bytes: createFormattedAtariHscNvram(ATARI_HSC_NVRAM_SIZE_BYTES),
        writable: true,
        dirty: false,
      });
      this.mediaSlots.set(ATARI_MEDIA_SLOT.SAVEKEY_EEPROM, {
        name: "atari-savekey.eep",
        bytes: createFormattedAtariSaveKeyEeprom(ATARI_SAVEKEY_EEPROM_SIZE_BYTES),
        writable: true,
        dirty: false,
      });
    } else if (slug === "lynx") {
      this.width = LYNX_DISPLAY_WIDTH;
      this.height = LYNX_DISPLAY_HEIGHT;
      this.mediaSlots.set(LYNX_MEDIA_SLOT.EEPROM, {
        name: "lynx-save.eep",
        bytes: createFormattedLynxEeprom(LYNX_EEPROM_DEFAULT_SIZE_BYTES),
        writable: true,
        dirty: false,
      });
    } else {
      this.width = primary.maxWidth;
      this.height = primary.maxHeight;
    }
    this.rgba = new Uint8Array(this.maxWidth * this.maxHeight * 4);
    const secondary = this.descriptor.displays[1];
    this.secondaryWidth = secondary?.maxWidth ?? 0;
    this.secondaryHeight = secondary?.maxHeight ?? 0;
    this.rgbaSecondary =
      secondary && this.secondaryWidth > 0 && this.secondaryHeight > 0
        ? new Uint8Array(this.secondaryWidth * this.secondaryHeight * 4)
        : null;
    this.gpuCmdBuilder = this.descriptor.supportsGpu3d ? new GpuCommandStreamBuilder(4096) : null;
    this.ndsTex16x16 = new Uint8Array(16 * 16 * 4);
    for (let ty = 0; ty < 16; ty++) {
      for (let tx = 0; tx < 16; tx++) {
        const off = (ty * 16 + tx) * 4;
        const checker = ((tx >> 2) + (ty >> 2)) & 1;
        this.ndsTex16x16[off] = checker ? 235 : 52;
        this.ndsTex16x16[off + 1] = checker ? 245 : 158;
        this.ndsTex16x16[off + 2] = checker ? 255 : 240;
        this.ndsTex16x16[off + 3] = 255;
      }
    }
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
    this.rumbleState = createZeroRumbleState();
    this.gbMbc5RumbleActive = false;
    this.p1X = Math.floor(this.width * 0.35);
    this.p1Y = Math.floor(this.height * 0.5);
    this.p2X = Math.floor(this.width * 0.65);
    this.p2Y = Math.floor(this.height * 0.5);
    this.p3X = Math.floor(this.width * 0.25);
    this.p3Y = Math.floor(this.height * 0.7);
    this.p4X = Math.floor(this.width * 0.75);
    this.p4Y = Math.floor(this.height * 0.7);
    this.mouseX = Math.floor(this.width * 0.5);
    this.mouseY = Math.floor(this.height * 0.5);
    this.mouseButtons = 0;
    this.phase = 0;
    if (kind === "hard") {
      this.wram.fill(0);
      this.amigaFastRam.fill(0);
      this.amigaSlowRam.fill(0);
    }
    this.syncWramFromState();
  }

  mountMedia(
    slotId: number,
    name: string,
    bytes: Uint8Array,
    totalSize?: number,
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
    } else if (this.descriptor.slug === "pc88" && slotId === PC88_MEDIA_SLOT.CASSETTE) {
      this.cassetteBlocks = parsePc88TapeBlockOffsets(copy);
      this.cassetteBlockIndex = 0;
      this.cassetteMotorOn = false;
    } else if (
      this.descriptor.slug === "pc88" &&
      (slotId === PC88_MEDIA_SLOT.DRIVE_1 || slotId === PC88_MEDIA_SLOT.DRIVE_2)
    ) {
      const diskNames = parsePc88D88DiskNames(copy);
      this.pc88DiskSlots.set(slotId, { diskNames, currentDisk: 0 });
    } else if (
      this.descriptor.slug === "pc98" &&
      (slotId === PC98_MEDIA_SLOT.FDD0 || slotId === PC98_MEDIA_SLOT.FDD1)
    ) {
      const diskNames = parsePc88D88DiskNames(copy);
      this.pc98DiskSlots.set(slotId, { diskNames, currentDisk: 0 });
    } else if (this.descriptor.slug === "pc98" && slotId === PC98_MEDIA_SLOT.HDD0) {
      this.pc98HddMounted = true;
      this.pc98HddBaseSize = totalSize ?? copy.byteLength;
      this.pc98HddBaseBytes = copy;
      this.pc98HddHostReadFn = null;
      this.pc98CowBlocks.clear();
      this.pc98CowDirty = false;
    } else if (this.descriptor.slug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C) {
      this.dosHddMounted = true;
      this.dosHddBaseSize = totalSize ?? copy.byteLength;
      this.dosHddBaseBytes = copy;
      this.dosCowBlocks.clear();
      this.dosCowDirty = false;
      void inspectDosMediaHeader(name, copy);
    } else if (this.descriptor.slug === "dos") {
      void inspectDosMediaHeader(name, copy);
    } else if (this.descriptor.slug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0) {
      this.fmtownsHddMounted = true;
      this.fmtownsHddBaseSize = totalSize ?? copy.byteLength;
      this.fmtownsHddBaseBytes = copy;
      this.fmtownsCowBlocks.clear();
      this.fmtownsCowDirty = false;
      void inspectFmTownsMediaHeader(name, copy);
    } else if (this.descriptor.slug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.CMOS) {
      const padded = createFormattedFmTownsCmos();
      padded.set(copy.subarray(0, FMTOWNS_CMOS_SIZE_BYTES));
      this.mediaSlots.set(FMTOWNS_MEDIA_SLOT.CMOS, {
        name,
        bytes: padded,
        writable: true,
        dirty: false,
      });
      this.batteryDirty = false;
      return;
    } else if (this.descriptor.slug === "fmtowns") {
      void inspectFmTownsMediaHeader(name, copy);
    } else if (
      this.descriptor.slug === "mcd" &&
      (slotId === MCD_MEDIA_SLOT.BRAM_INTERNAL || slotId === MCD_MEDIA_SLOT.BRAM_CART)
    ) {
      const defaultSize =
        slotId === MCD_MEDIA_SLOT.BRAM_INTERNAL
          ? MCD_BRAM_INT_SIZE_BYTES
          : MCD_BRAM_CART_SIZE_BYTES;
      const padded = createFormattedMcdBram(defaultSize);
      padded.set(copy.subarray(0, defaultSize));
      this.mediaSlots.set(slotId, {
        name,
        bytes: padded,
        writable: true,
        dirty: false,
      });
      this.batteryDirty = false;
      return;
    } else if (this.descriptor.slug === "mcd" && slotId === MCD_MEDIA_SLOT.DISC) {
      const info = inspectMcdMediaHeader(name, copy);
      if (this.mcdConfig.region === "auto" && info.regionHint === "eu") {
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: MCD_PAL_FPS.num,
          nativeFpsDen: MCD_PAL_FPS.den,
        };
      }
    } else if (this.descriptor.slug === "c64" && slotId === C64_MEDIA_SLOT.TAPE) {
      this.cassetteBlocks = copy.byteLength > 0 ? [0] : [];
      this.cassetteBlockIndex = 0;
      this.cassetteMotorOn = false;
      void inspectC64MediaHeader(name, copy);
    } else if (this.descriptor.slug === "c64") {
      void inspectC64MediaHeader(name, copy);
    } else if (this.descriptor.slug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0) {
      this.amigaHddMounted = true;
      this.amigaHddBaseSize = totalSize ?? copy.byteLength;
      this.amigaHddBaseBytes = copy;
      this.amigaCowBlocks.clear();
      this.amigaCowDirty = false;
      void inspectAmigaMediaHeader(name, copy, this.amigaHddBaseSize);
    } else if (this.descriptor.slug === "amiga") {
      void inspectAmigaMediaHeader(name, copy, totalSize ?? copy.byteLength);
    } else if (this.descriptor.slug === "coleco" && slotId === COLECO_MEDIA_SLOT.CARTRIDGE) {
      void inspectColecoMediaHeader(name, copy);
    } else if (this.descriptor.slug === "atari" && slotId === ATARI_MEDIA_SLOT.CARTRIDGE) {
      const info = inspectAtariMediaHeader(name, copy);
      this.atariDetectedModel = info.detectedModel;
      const activeModel = this.getAtariActiveModel();
      const dims = resolveAtariDisplayDimensions(
        activeModel,
        this.atariConfig.region,
        activeModel === "atari7800",
      );
      this.width = dims.width;
      this.height = dims.height;
      this.descriptor = {
        ...this.descriptor,
        displayName: atariProfileDisplayName(activeModel, this.atariConfig.region),
      };
    } else if (this.descriptor.slug === "atari" && slotId === ATARI_MEDIA_SLOT.HSC_NVRAM) {
      const padded = createFormattedAtariHscNvram(ATARI_HSC_NVRAM_SIZE_BYTES);
      padded.set(copy.subarray(0, ATARI_HSC_NVRAM_SIZE_BYTES));
      this.mediaSlots.set(ATARI_MEDIA_SLOT.HSC_NVRAM, {
        name,
        bytes: padded,
        writable: true,
        dirty: false,
      });
      this.batteryDirty = false;
      return;
    } else if (this.descriptor.slug === "atari" && slotId === ATARI_MEDIA_SLOT.SAVEKEY_EEPROM) {
      const padded = createFormattedAtariSaveKeyEeprom(ATARI_SAVEKEY_EEPROM_SIZE_BYTES);
      padded.set(copy.subarray(0, ATARI_SAVEKEY_EEPROM_SIZE_BYTES));
      this.mediaSlots.set(ATARI_MEDIA_SLOT.SAVEKEY_EEPROM, {
        name,
        bytes: padded,
        writable: true,
        dirty: false,
      });
      this.batteryDirty = false;
      return;
    } else if (this.descriptor.slug === "lynx" && slotId === LYNX_MEDIA_SLOT.CART) {
      const info = inspectLynxMediaHeader(name, copy);
      this.lynxCartHeaderOrientation = info.headerOrientation;
      const dims = resolveLynxDisplayDimensions(
        this.lynxConfig.orientation,
        this.lynxCartHeaderOrientation,
      );
      this.width = dims.width;
      this.height = dims.height;
    }

    if (
      (this.descriptor.slug === "snes" && slotId === SNES_MEDIA_SLOT.SRAM) ||
      (this.descriptor.slug === "nds" && slotId === NDS_MEDIA_SLOT.SAVE_BACKUP) ||
      (this.descriptor.slug === "gba" && slotId === GBA_MEDIA_SLOT.SAVE) ||
      (this.descriptor.slug === "md" && slotId === MD_MEDIA_SLOT.SAVE) ||
      (this.descriptor.slug === "32x" && slotId === SEGA32X_MEDIA_SLOT.SAVE) ||
      (this.descriptor.slug === "sms" && slotId === SMS_MEDIA_SLOT.SAVE) ||
      (this.descriptor.slug === "cps" && slotId === CPS_MEDIA_SLOT.EEPROM) ||
      (this.descriptor.slug === "ws" && slotId === WS_MEDIA_SLOT.SRAM) ||
      (this.descriptor.slug === "ngp" && slotId === NGP_MEDIA_SLOT.FLASH) ||
      (this.descriptor.slug === "vb" && slotId === VB_MEDIA_SLOT.SRAM) ||
      (this.descriptor.slug === "coleco" && slotId === COLECO_MEDIA_SLOT.SAVE) ||
      (this.descriptor.slug === "lynx" && slotId === LYNX_MEDIA_SLOT.EEPROM)
    ) {
      this.batteryRam.fill(0);
      this.batteryRam.set(copy.subarray(0, this.batteryRam.length));
      if (this.descriptor.slug === "cps") {
        this.mediaSlots.set(CPS_MEDIA_SLOT.EEPROM, {
          name,
          bytes: copy.byteLength > 0 ? copy : createFormattedCpsEeprom(CPS_EEPROM_SIZE_BYTES),
          writable: true,
          dirty: false,
        });
      } else if (this.descriptor.slug === "ws") {
        this.mediaSlots.set(WS_MEDIA_SLOT.SRAM, {
          name,
          bytes: copy.byteLength > 0 ? copy : createFormattedWsSram(WS_SRAM_DEFAULT_SIZE_BYTES),
          writable: true,
          dirty: false,
        });
      } else if (this.descriptor.slug === "ngp") {
        this.mediaSlots.set(NGP_MEDIA_SLOT.FLASH, {
          name,
          bytes: copy.byteLength > 0 ? copy : createFormattedNgpFlashSave(64),
          writable: true,
          dirty: false,
        });
      } else if (this.descriptor.slug === "vb") {
        this.mediaSlots.set(VB_MEDIA_SLOT.SRAM, {
          name,
          bytes: copy.byteLength > 0 ? copy : createFormattedVbSram(VB_SRAM_DEFAULT_SIZE_BYTES),
          writable: true,
          dirty: false,
        });
      } else if (this.descriptor.slug === "coleco") {
        this.mediaSlots.set(COLECO_MEDIA_SLOT.SAVE, {
          name,
          bytes:
            copy.byteLength > 0
              ? copy
              : createFormattedColecoEeprom(COLECO_EEPROM_DEFAULT_SIZE_BYTES),
          writable: true,
          dirty: false,
        });
      } else if (this.descriptor.slug === "lynx") {
        this.mediaSlots.set(LYNX_MEDIA_SLOT.EEPROM, {
          name,
          bytes:
            copy.byteLength > 0 ? copy : createFormattedLynxEeprom(LYNX_EEPROM_DEFAULT_SIZE_BYTES),
          writable: true,
          dirty: false,
        });
      }
      this.batteryDirty = false;
      return;
    }

    if (
      this.descriptor.slug === "neogeo" &&
      (slotId === NEOGEO_MEDIA_SLOT.MEMCARD || slotId === NEOGEO_MEDIA_SLOT.NVRAM)
    ) {
      const defaultBuf =
        slotId === NEOGEO_MEDIA_SLOT.MEMCARD
          ? createFormattedNeoGeoMemcard(NEOGEO_MEMCARD_SIZE_BYTES)
          : createFormattedNeoGeoNvram(NEOGEO_MVS_NVRAM_SIZE_BYTES);
      this.mediaSlots.set(slotId, {
        name,
        bytes: copy.byteLength > 0 ? copy : defaultBuf,
        writable: true,
        dirty: false,
      });
      this.batteryDirty = false;
      return;
    }

    if (this.descriptor.slug === "neogeo" && slotId === NEOGEO_MEDIA_SLOT.CART) {
      void inspectNeoGeoMediaHeader(name, copy);
    }

    if (this.descriptor.slug === "cps" && slotId === CPS_MEDIA_SLOT.ROMSET) {
      const info = inspectCpsMediaHeader(name, copy);
      if (this.cpsConfig.board === "auto" && info.suggestedBoard !== "auto") {
        this.cpsConfig = { ...this.cpsConfig, board: info.suggestedBoard };
      }
    }

    if (this.descriptor.slug === "ws" && slotId === WS_MEDIA_SLOT.CART) {
      const info = inspectWsCartridgeHeader(name, copy);
      this.wsCartHeaderVertical = info.isVertical;
      this.wsCartColorSupported = info.colorSupported;
      const dims = resolveWsDisplayDimensions(this.wsConfig.orientation, this.wsCartHeaderVertical);
      this.width = dims.width;
      this.height = dims.height;
    }

    if (this.descriptor.slug === "ngp" && slotId === NGP_MEDIA_SLOT.CART) {
      const info = inspectNgpCartridgeHeader(name, copy);
      this.ngpCartColorSupported = info.colorSupported;
    }

    if (this.descriptor.slug === "vb" && slotId === VB_MEDIA_SLOT.CART) {
      void inspectVbCartridgeHeader(name, copy);
    }

    if (this.descriptor.slug === "pce" && slotId === PCE_MEDIA_SLOT.BRAM) {
      this.pceBram = normalizePceBramBytes(copy);
      this.mediaSlots.set(slotId, {
        name,
        bytes: new Uint8Array(this.pceBram),
        writable: true,
        dirty: false,
      });
      this.batteryDirty = false;
      return;
    }

    if (this.descriptor.slug === "gb" && slotId === GB_MEDIA_SLOT.SAVE_RAM) {
      const expectedSramLen =
        copy.byteLength === GB_MBC3_RTC_BYTES
          ? 0
          : this.gbCartHeader && this.gbCartHeader.ramSizeBytes > 0
            ? Math.min(this.batteryRam.length, this.gbCartHeader.ramSizeBytes)
            : this.batteryRam.length;
      const unpacked = unpackGbBatteryAndRtc(copy, expectedSramLen);
      if (unpacked.sram.byteLength > 0) {
        this.batteryRam.fill(0);
        this.batteryRam.set(unpacked.sram.subarray(0, this.batteryRam.length));
      }
      if (unpacked.rtc) {
        this.gbRtcState = unpacked.rtc;
      }
      this.batteryDirty = false;
      return;
    }

    if (this.descriptor.slug === "gb" && slotId === GB_MEDIA_SLOT.CARTRIDGE) {
      this.gbCartHeader = inspectGbCartridgeHeader(copy);
      this.gbRtcState = this.gbCartHeader.hasRtc ? createDefaultGbMbc3Rtc() : null;
      this.gbMbc5RumbleActive = false;
    }

    if (this.descriptor.slug === "md" && slotId === MD_MEDIA_SLOT.CARTRIDGE) {
      const info = inspectMdMediaHeader(name, copy);
      if (this.mdRegion === "auto" && info.regionHint === "pal") {
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: MD_PAL_FPS.num,
          nativeFpsDen: MD_PAL_FPS.den,
        };
      }
    }

    if (this.descriptor.slug === "32x" && slotId === SEGA32X_MEDIA_SLOT.CARTRIDGE) {
      const info = inspectSega32xMediaHeader(name, copy);
      if (this.sega32xConfig.region === "auto" && info.regionHint === "pal") {
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: SEGA32X_PAL_FPS.num,
          nativeFpsDen: SEGA32X_PAL_FPS.den,
        };
      }
    }

    if (
      this.descriptor.slug === "saturn" &&
      (slotId === SATURN_MEDIA_SLOT.BUP_INTERNAL || slotId === SATURN_MEDIA_SLOT.BUP_CART)
    ) {
      const defaultSize =
        slotId === SATURN_MEDIA_SLOT.BUP_INTERNAL
          ? SATURN_BUP_INT_SIZE_BYTES
          : this.saturnConfig.cartSlot === "bup-4m"
            ? SATURN_BUP_CART_4M_BYTES
            : SATURN_BUP_CART_512K_BYTES;
      this.mediaSlots.set(slotId, {
        name,
        bytes: copy.byteLength > 0 ? copy : createFormattedSaturnBackupRam(defaultSize),
        writable: true,
        dirty: false,
      });
      return;
    }

    if (this.descriptor.slug === "sms" && slotId === SMS_MEDIA_SLOT.CARTRIDGE) {
      const info = inspectSmsMediaHeader(name, copy);
      this.smsAutoDetectedProfile = info.suggestedProfile;
      if (this.smsProfile === "auto") {
        this.applyEffectiveSmsGeometryAndTiming();
      }
    }

    if (
      this.descriptor.slug === "psx" &&
      (slotId === PSX_MEDIA_SLOT.MC0 || slotId === PSX_MEDIA_SLOT.MC1)
    ) {
      this.mediaSlots.set(slotId, {
        name,
        bytes: copy.byteLength > 0 ? copy : createBlankPsxMemoryCard(),
        writable: true,
        dirty: false,
      });
      return;
    }

    if (this.descriptor.slug === "x68k" && slotId === X68K_MEDIA_SLOT.HDD0) {
      const effectiveSize = Math.max(copy.byteLength, totalSize ?? 0);
      const baseDevice =
        copy.byteLength === effectiveSize && copy.byteLength > 0
          ? new MemoryBlockDevice(name, copy, false)
          : null;
      this.x68kCowDevice = new CowBlockDevice(name, baseDevice, effectiveSize);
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
      if (
        this.descriptor.slug !== "pc88" &&
        this.descriptor.slug !== "pc98" &&
        this.descriptor.slug !== "x68k" &&
        this.descriptor.slug !== "dos" &&
        this.descriptor.slug !== "fmtowns" &&
        this.descriptor.slug !== "c64" &&
        this.descriptor.slug !== "amiga"
      ) {
        this.reset("hard");
      } else if (
        (this.descriptor.slug === "pc98" && slotId === PC98_MEDIA_SLOT.HDD0) ||
        (this.descriptor.slug === "dos" &&
          (slotId === DOS_MEDIA_SLOT.HDD_C || slotId === DOS_MEDIA_SLOT.EXEC)) ||
        (this.descriptor.slug === "fmtowns" &&
          (slotId === FMTOWNS_MEDIA_SLOT.CDROM || slotId === FMTOWNS_MEDIA_SLOT.HDD0)) ||
        (this.descriptor.slug === "c64" &&
          (slotId === C64_MEDIA_SLOT.CARTRIDGE ||
            slotId === C64_MEDIA_SLOT.PRG ||
            slotId === C64_MEDIA_SLOT.EASYFLASH)) ||
        (this.descriptor.slug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0)
      ) {
        this.reset("hard");
      }
    }
  }

  ejectMedia(slotId: number): void {
    const slotDesc = this.descriptor.mediaSlots.find((s) => s.slotId === slotId);
    this.mediaSlots.delete(slotId);
    if (
      (this.descriptor.slug === "msx" && slotId === MSX_MEDIA_SLOT.CASSETTE) ||
      (this.descriptor.slug === "pc88" && slotId === PC88_MEDIA_SLOT.CASSETTE) ||
      (this.descriptor.slug === "c64" && slotId === C64_MEDIA_SLOT.TAPE)
    ) {
      this.cassetteBlocks = [];
      this.cassetteBlockIndex = 0;
      this.cassetteMotorOn = false;
    }
    if (
      this.descriptor.slug === "pc88" &&
      (slotId === PC88_MEDIA_SLOT.DRIVE_1 || slotId === PC88_MEDIA_SLOT.DRIVE_2)
    ) {
      this.pc88DiskSlots.delete(slotId);
    }
    if (
      this.descriptor.slug === "pc98" &&
      (slotId === PC98_MEDIA_SLOT.FDD0 || slotId === PC98_MEDIA_SLOT.FDD1)
    ) {
      this.pc98DiskSlots.delete(slotId);
    }
    if (this.descriptor.slug === "pc98" && slotId === PC98_MEDIA_SLOT.HDD0) {
      this.pc98HddMounted = false;
      this.pc98HddBaseSize = 0;
      this.pc98HddBaseBytes = null;
      this.pc98HddHostReadFn = null;
      this.pc98CowBlocks.clear();
      this.pc98CowDirty = false;
    }
    if (this.descriptor.slug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C) {
      this.dosHddMounted = false;
      this.dosHddBaseSize = 0;
      this.dosHddBaseBytes = null;
      this.dosCowBlocks.clear();
      this.dosCowDirty = false;
    }
    if (this.descriptor.slug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0) {
      this.fmtownsHddMounted = false;
      this.fmtownsHddBaseSize = 0;
      this.fmtownsHddBaseBytes = null;
      this.fmtownsCowBlocks.clear();
      this.fmtownsCowDirty = false;
    }
    if (this.descriptor.slug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0) {
      this.amigaHddMounted = false;
      this.amigaHddBaseSize = 0;
      this.amigaHddBaseBytes = null;
      this.amigaCowBlocks.clear();
      this.amigaCowDirty = false;
    }
    if (this.descriptor.slug === "pce" && slotId === PCE_MEDIA_SLOT.BRAM) {
      this.pceBram = createFormattedPceBram();
      this.batteryDirty = false;
      return;
    }
    if (
      (this.descriptor.slug === "snes" && slotId === SNES_MEDIA_SLOT.SRAM) ||
      (this.descriptor.slug === "nds" && slotId === NDS_MEDIA_SLOT.SAVE_BACKUP) ||
      (this.descriptor.slug === "gba" && slotId === GBA_MEDIA_SLOT.SAVE) ||
      (this.descriptor.slug === "gb" && slotId === GB_MEDIA_SLOT.SAVE_RAM) ||
      (this.descriptor.slug === "md" && slotId === MD_MEDIA_SLOT.SAVE) ||
      (this.descriptor.slug === "32x" && slotId === SEGA32X_MEDIA_SLOT.SAVE) ||
      (this.descriptor.slug === "sms" && slotId === SMS_MEDIA_SLOT.SAVE) ||
      (this.descriptor.slug === "cps" && slotId === CPS_MEDIA_SLOT.EEPROM) ||
      (this.descriptor.slug === "ws" && slotId === WS_MEDIA_SLOT.SRAM) ||
      (this.descriptor.slug === "ngp" && slotId === NGP_MEDIA_SLOT.FLASH) ||
      (this.descriptor.slug === "vb" && slotId === VB_MEDIA_SLOT.SRAM) ||
      (this.descriptor.slug === "coleco" && slotId === COLECO_MEDIA_SLOT.SAVE) ||
      (this.descriptor.slug === "lynx" && slotId === LYNX_MEDIA_SLOT.EEPROM)
    ) {
      this.batteryRam.fill(0);
      if (this.descriptor.slug === "gb") {
        this.gbRtcState = this.gbCartHeader?.hasRtc ? createDefaultGbMbc3Rtc() : null;
      }
      this.batteryDirty = false;
      return;
    }
    if (this.descriptor.slug === "atari" && slotId === ATARI_MEDIA_SLOT.CARTRIDGE) {
      this.atariDetectedModel = "atari2600";
      const activeModel = this.getAtariActiveModel();
      const dims = resolveAtariDisplayDimensions(
        activeModel,
        this.atariConfig.region,
        activeModel === "atari7800",
      );
      this.width = dims.width;
      this.height = dims.height;
      this.descriptor = {
        ...this.descriptor,
        displayName: atariProfileDisplayName(activeModel, this.atariConfig.region),
      };
    }
    if (this.descriptor.slug === "lynx" && slotId === LYNX_MEDIA_SLOT.CART) {
      this.lynxCartHeaderOrientation = "normal";
      const dims = resolveLynxDisplayDimensions(
        this.lynxConfig.orientation,
        this.lynxCartHeaderOrientation,
      );
      this.width = dims.width;
      this.height = dims.height;
    }
    if (this.descriptor.slug === "gb" && slotId === GB_MEDIA_SLOT.CARTRIDGE) {
      this.gbCartHeader = null;
      this.gbRtcState = null;
      this.gbMbc5RumbleActive = false;
    }
    if (this.descriptor.slug === "x68k" && slotId === X68K_MEDIA_SLOT.HDD0) {
      this.x68kCowDevice?.close();
      this.x68kCowDevice = null;
    }
    if (
      (slotId === 0 &&
        this.descriptor.slug !== "pc88" &&
        this.descriptor.slug !== "pc98" &&
        this.descriptor.slug !== "x68k" &&
        this.descriptor.slug !== "dos" &&
        this.descriptor.slug !== "fmtowns" &&
        this.descriptor.slug !== "amiga") ||
      !slotDesc?.hotSwappable
    ) {
      this.mediaFingerprint.fill(0);
      this.mediaColorSeed = 0;
      this.reset("hard");
    }
  }

  mountFirmware(slotKey: string, bytes: Uint8Array): void {
    if (this.descriptor.slug === "gb") {
      const check = validateGbBootRomBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid GB firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "psx") {
      const check = validatePsxBiosBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid PSX firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "pce") {
      const check = validatePceSysCardBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid PCE firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "pc88") {
      const check = validatePc88FirmwareBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid PC-8801 firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "sms") {
      const check = validateSmsFirmwareBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid SMS/GG firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "pc98") {
      const check = validatePc98FirmwareBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid PC-98 firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "x68k") {
      const check = validateX68kFirmwareBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid X68000 firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "dc") {
      const check = validateDcFirmwareBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid Dreamcast firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "saturn") {
      const check = validateSaturnFirmwareBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid Saturn firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "32x") {
      const check = validateSega32xFirmwareBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid Sega 32X firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "neogeo") {
      const check = validateNeoGeoFirmwareBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid Neo Geo firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "ws") {
      const check = validateWsFirmwareBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid WonderSwan firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "ngp") {
      const check = validateNgpFirmwareBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid Neo Geo Pocket firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "dos") {
      const check = validateDosFirmwareBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid MS-DOS firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "fmtowns") {
      const check = validateFmTownsFirmwareBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid FM Towns firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "mcd") {
      const check = validateMcdFirmwareBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid Mega-CD firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "c64") {
      const check = validateC64FirmwareBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid Commodore 64 firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "amiga") {
      const check = validateAmigaFirmwareBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid Amiga firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "coleco") {
      const check = validateColecoFirmwareBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid ColecoVision firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "atari") {
      const check = validateAtariFirmwareBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid Atari firmware '${slotKey}'`);
      }
    } else if (this.descriptor.slug === "lynx") {
      const check = validateLynxFirmwareBytes(slotKey, bytes);
      if (!check.ok) {
        throw new Error(check.error ?? `Invalid Atari Lynx firmware '${slotKey}'`);
      }
    }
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

  setNds3dScale(scale: Nds3dScale): void {
    this.nds3dScale = (Math.max(1, Math.min(4, scale | 0)) as Nds3dScale);
  }

  getNds3dScale(): Nds3dScale {
    return this.nds3dScale;
  }

  setPsp3dScale(scale: Psp3dScale): void {
    this.psp3dScale = (Math.max(1, Math.min(4, scale | 0)) as Psp3dScale);
  }

  getPsp3dScale(): Psp3dScale {
    return this.psp3dScale;
  }

  setGbaVideoOptions(options: GbaVideoOptions): void {
    this.gbaVideoOptions = {
      lcdColorCorrection: Boolean(options.lcdColorCorrection),
    };
  }

  setVideoOptions(lcdColorCorrection: boolean): void {
    this.setGbaVideoOptions({ lcdColorCorrection });
  }

  getGbaVideoOptions(): GbaVideoOptions {
    return this.gbaVideoOptions;
  }

  requestPspUtilityDialog(request: PspUtilityDialogRequest): void {
    this.pendingPspUtilityDialog = request;
  }

  pollPspUtilityDialog(): PspUtilityDialogRequest | null {
    const req = this.pendingPspUtilityDialog;
    this.pendingPspUtilityDialog = null;
    return req;
  }

  respondPspUtilityDialog(response: PspUtilityDialogResponse): void {
    this.lastPspUtilityResponse = response;
  }

  getLastPspUtilityResponse(): PspUtilityDialogResponse | null {
    return this.lastPspUtilityResponse;
  }

  readonly handlesNativeGbColorCorrection = true;

  setGbProfile(profile: GbHardwareProfile): void {
    this.gbProfile = profile === "dmg" || profile === "cgb" ? profile : "auto";
  }

  getGbProfile(): GbHardwareProfile {
    return this.gbProfile;
  }

  getEffectiveGbHardwareMode(): "dmg" | "cgb" {
    if (this.gbProfile === "dmg") return "dmg";
    if (this.gbProfile === "cgb") return "cgb";
    return this.gbCartHeader?.cgbSupported ? "cgb" : "dmg";
  }

  setGbDmgPalette(preset: GbDmgPalettePreset, customColors?: GbDmgPaletteColors): void {
    this.gbDmgPalettePreset =
      preset === "pocket-gray" || preset === "custom" ? preset : "classic-olive";
    if (customColors) {
      this.gbCustomDmgPalette = cloneGbDmgPalette(customColors);
    }
  }

  getGbDmgPalette(): { readonly preset: GbDmgPalettePreset; readonly colors: GbDmgPaletteColors } {
    return {
      preset: this.gbDmgPalettePreset,
      colors: resolveGbDmgPalette(this.gbDmgPalettePreset, this.gbCustomDmgPalette),
    };
  }

  setGbColorCorrection(enabled: boolean): void {
    this.gbColorCorrection = Boolean(enabled);
  }

  getGbColorCorrection(): boolean {
    return this.gbColorCorrection;
  }

  getGbCartridgeHeader(): GbCartridgeHeaderInfo | null {
    return this.gbCartHeader;
  }

  getGbRtcState(): GbMbc3RtcState | null {
    return this.gbRtcState ? { ...this.gbRtcState } : null;
  }

  setGbRtcState(rtc: GbMbc3RtcState | null): void {
    this.gbRtcState = rtc ? { ...rtc } : null;
    this.batteryDirty = true;
  }

  setGbMbc5RumbleMotor(active: boolean): void {
    this.gbMbc5RumbleActive = Boolean(active);
    this.rumbleState[0] = this.gbMbc5RumbleActive ? [200, 160] : [0, 0];
  }

  setPsxRegion(region: PsxRegion): void {
    this.psxRegion = region === "ntsc" || region === "pal" ? region : "auto";
    if (this.descriptor.slug === "psx") {
      const fps = this.psxRegion === "pal" ? PSX_PAL_FPS : PSX_NTSC_FPS;
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
  }

  getPsxRegion(): PsxRegion {
    return this.psxRegion;
  }

  setPsxVideoOptions(options: PsxVideoOptions): void {
    const rawScale = options.resolutionScale;
    const resolutionScale: 1 | 2 | 3 | 4 =
      rawScale === 2 || rawScale === 3 || rawScale === 4 ? rawScale : 1;
    this.psxVideoOptions = {
      resolutionScale,
      pgxpEnabled: Boolean(options.pgxpEnabled),
      dithering: Boolean(options.dithering),
      trueColor24: Boolean(options.trueColor24),
      deinterlace: options.deinterlace === "bob" ? "bob" : "weave",
    };
  }

  getPsxVideoOptions(): PsxVideoOptions {
    return { ...this.psxVideoOptions };
  }

  setPsxControllerMode(mode: PsxControllerMode): void {
    this.psxControllerMode = mode === "digital" ? "digital" : "dualshock";
  }

  getPsxControllerMode(): PsxControllerMode {
    return this.psxControllerMode;
  }

  setN64Region(region: N64Region): void {
    const norm: N64Region = region === "ntsc" || region === "pal" ? region : "auto";
    this.n64Config = { ...this.n64Config, region: norm };
    if (this.descriptor.slug === "n64") {
      const fps = norm === "pal" ? N64_PAL_FPS : N64_NTSC_FPS;
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
  }

  getN64Region(): N64Region {
    return this.n64Config.region;
  }

  setN64RspMode(mode: N64RspMode): void {
    this.n64Config = { ...this.n64Config, rspMode: mode === "hle" ? "hle" : "lle" };
  }

  setN64RdpMode(mode: N64RdpMode): void {
    this.n64Config = {
      ...this.n64Config,
      videoOptions: {
        ...this.n64Config.videoOptions,
        rdpMode: mode === "hle" ? "hle" : "webgpu-lle",
      },
    };
  }

  setN64ExpansionPak(enabled: boolean): void {
    const norm = Boolean(enabled);
    this.n64Config = { ...this.n64Config, expansionPak: norm };
    if (this.descriptor.slug === "n64") {
      this.descriptor = {
        ...this.descriptor,
        defaultRewindStride: norm ? 8 : 6,
      };
    }
  }

  setN64VideoOptions(options: N64VideoOptions): void {
    const rawScale = options.internalScale;
    const internalScale: 1 | 2 | 3 | 4 =
      rawScale === 2 || rawScale === 3 || rawScale === 4 ? rawScale : 1;
    this.n64Config = {
      ...this.n64Config,
      videoOptions: {
        internalScale,
        rdpMode: options.rdpMode === "hle" ? "hle" : "webgpu-lle",
        viAaDivot: Boolean(options.viAaDivot),
        viGamma: Boolean(options.viGamma),
        widescreen16x9: Boolean(options.widescreen16x9),
      },
    };
  }

  setN64ControllerPak(port: number, pak: N64PakKind): void {
    if (port < 0 || port > 3) return;
    const norm: N64PakKind = pak === "mempak" || pak === "rumble" ? pak : "none";
    const nextPaks: N64ControllerPaks = [...this.n64Config.controllerPaks];
    nextPaks[port] = norm;
    this.n64Config = { ...this.n64Config, controllerPaks: nextPaks };
  }

  setN64Config(config: N64RuntimeConfig): void {
    this.setN64Region(config.region);
    this.setN64RspMode(config.rspMode);
    this.setN64ExpansionPak(config.expansionPak);
    this.setN64VideoOptions(config.videoOptions);
    for (let p = 0; p < 4; p++) {
      this.setN64ControllerPak(p, config.controllerPaks[p] ?? "none");
    }
  }

  getN64Config(): N64RuntimeConfig {
    return {
      region: this.n64Config.region,
      rspMode: this.n64Config.rspMode,
      expansionPak: this.n64Config.expansionPak,
      controllerPaks: [...this.n64Config.controllerPaks] as N64ControllerPaks,
      videoOptions: { ...this.n64Config.videoOptions },
    };
  }

  private refreshDcNativeFps(): void {
    if (this.descriptor.slug !== "dc") return;
    const fps =
      this.dcConfig.cable === "vga"
        ? DC_VGA_FPS
        : this.dcConfig.region === "pal"
          ? DC_PAL_FPS
          : DC_NTSC_FPS;
    this.descriptor = {
      ...this.descriptor,
      nativeFpsNum: fps.num,
      nativeFpsDen: fps.den,
    };
  }

  setDcRegion(region: DcRegion): void {
    const norm: DcRegion =
      region === "ntsc-u" || region === "ntsc-j" || region === "pal" ? region : "auto";
    this.dcConfig = { ...this.dcConfig, region: norm };
    this.refreshDcNativeFps();
  }

  getDcRegion(): DcRegion {
    return this.dcConfig.region;
  }

  setDcCable(cable: DcCableKind): void {
    const norm: DcCableKind =
      cable === "rgb" || cable === "composite" ? cable : "vga";
    this.dcConfig = { ...this.dcConfig, cable: norm };
    this.refreshDcNativeFps();
  }

  setDcVideoOptions(options: DcVideoOptions): void {
    const rawScale = options.internalScale;
    const internalScale: 1 | 2 | 3 | 4 =
      rawScale === 2 || rawScale === 3 || rawScale === 4 ? rawScale : 1;
    this.dcConfig = {
      ...this.dcConfig,
      videoOptions: {
        internalScale,
        oitEnabled: Boolean(options.oitEnabled),
        modifierVolumes: Boolean(options.modifierVolumes),
        widescreen16x9: Boolean(options.widescreen16x9),
        showVmuLcd: Boolean(options.showVmuLcd),
      },
    };
  }

  setDcMaplePort(port: number, kind: DcMapleSlotKind): void {
    if (port < 0 || port > 3) return;
    const norm: DcMapleSlotKind =
      kind === "vmu-only" || kind === "rumble-only" || kind === "none"
        ? kind
        : "vmu-rumble";
    const nextPorts: DcMaplePorts = [...this.dcConfig.maplePorts];
    nextPorts[port] = norm;
    this.dcConfig = { ...this.dcConfig, maplePorts: nextPorts };
  }

  setDcConfig(config: DcRuntimeConfig): void {
    this.setDcRegion(config.region);
    this.setDcCable(config.cable);
    this.setDcVideoOptions(config.videoOptions);
    for (let p = 0; p < 4; p++) {
      this.setDcMaplePort(p, config.maplePorts[p] ?? "vmu-rumble");
    }
  }

  getDcConfig(): DcRuntimeConfig {
    return {
      region: this.dcConfig.region,
      cable: this.dcConfig.cable,
      maplePorts: [...this.dcConfig.maplePorts] as DcMaplePorts,
      videoOptions: { ...this.dcConfig.videoOptions },
    };
  }

  swapDcDisc(name: string, bytes: Uint8Array, _totalSize?: number): void {
    this.dcDiscSwapCount++;
    const copy = new Uint8Array(bytes);
    this.mediaSlots.set(DC_MEDIA_SLOT.DISC, {
      name,
      bytes: copy,
      writable: false,
      dirty: false,
    });
    // Hot-swap updates fingerprint/seed WITHOUT resetting CPU/RAM state
    let hash = 0x811c9dc5 ^ this.dcDiscSwapCount;
    for (let i = 0; i < name.length; i++) {
      hash = Math.imul(hash ^ name.charCodeAt(i), 0x01000193) >>> 0;
    }
    const sampleLimit = Math.min(copy.byteLength, 4096);
    for (let i = 0; i < sampleLimit; i++) {
      hash = Math.imul(hash ^ copy[i]!, 0x01000193) >>> 0;
      this.mediaFingerprint[i & 31] = (this.mediaFingerprint[i & 31]! ^ copy[i]!) & 0xff;
    }
    this.mediaColorSeed = hash & 0x3f;
  }

  getDcDiscSwapCount(): number {
    return this.dcDiscSwapCount;
  }

  mountDcGdiTrack(name: string, bytes: Uint8Array): boolean {
    if (this.descriptor.slug !== "dc") return false;
    this.dcGdiTracks.set(name, new Uint8Array(bytes));
    return true;
  }

  loadDcGdiManifest(gdiText: string): boolean {
    if (this.descriptor.slug !== "dc") return false;
    this.dcGdiManifestText = gdiText;
    const encoded = new TextEncoder().encode(gdiText);
    let totalBytes = encoded.byteLength;
    for (const track of this.dcGdiTracks.values()) {
      totalBytes += track.byteLength;
    }
    this.mediaSlots.set(DC_MEDIA_SLOT.DISC, {
      name: "disc.gdi",
      bytes: encoded,
      writable: false,
      dirty: false,
    });
    let hash = 0x811c9dc5 ^ this.dcGdiTracks.size ^ totalBytes;
    for (let i = 0; i < Math.min(encoded.byteLength, 4096); i++) {
      hash = Math.imul(hash ^ encoded[i]!, 0x01000193) >>> 0;
      this.mediaFingerprint[i & 31] = (this.mediaFingerprint[i & 31]! ^ encoded[i]!) & 0xff;
    }
    this.mediaColorSeed = hash & 0x3f;
    return true;
  }

  getDcGdiState(): { readonly manifest: string | null; readonly trackNames: string[] } {
    return {
      manifest: this.dcGdiManifestText,
      trackNames: Array.from(this.dcGdiTracks.keys()),
    };
  }

  setSaturnRegion(region: SaturnRegion): void {
    const norm: SaturnRegion =
      region === "ntsc-j" || region === "ntsc-u" || region === "pal" ? region : "auto";
    this.saturnConfig = { ...this.saturnConfig, region: norm };
    if (this.descriptor.slug === "saturn") {
      const fps = resolveSaturnNativeFps(norm);
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
  }

  getSaturnRegion(): SaturnRegion {
    return this.saturnConfig.region;
  }

  setSaturnCartSlot(cartSlot: SaturnCartSlot): void {
    const norm: SaturnCartSlot =
      cartSlot === "none" ||
      cartSlot === "ram-1m" ||
      cartSlot === "ram-4m" ||
      cartSlot === "bup-512k" ||
      cartSlot === "bup-4m" ||
      cartSlot === "rom"
        ? cartSlot
        : "auto";
    this.saturnConfig = { ...this.saturnConfig, cartSlot: norm };
    if (this.descriptor.slug === "saturn") {
      const nextStride =
        norm === "ram-4m"
          ? 10
          : norm === "none" || norm === "bup-512k" || norm === "bup-4m" || norm === "rom"
            ? 6
            : 8;
      this.descriptor = {
        ...this.descriptor,
        defaultRewindStride: nextStride,
      };
    }
  }

  setSaturnPadMode(padMode: SaturnPadMode): void {
    this.saturnConfig = {
      ...this.saturnConfig,
      padMode: padMode === "3d-pad" ? "3d-pad" : "standard-6btn",
    };
  }

  setSaturnUseWasmJit(enabled: boolean): void {
    this.saturnConfig = {
      ...this.saturnConfig,
      useWasmJit: Boolean(enabled),
    };
  }

  setSaturnVideoOptions(options: SaturnVideoOptions): void {
    const rawScale = options.internalScale;
    const internalScale: Saturn3dScale =
      rawScale === 2 || rawScale === 3 || rawScale === 4 ? rawScale : 1;
    this.saturnConfig = {
      ...this.saturnConfig,
      videoOptions: {
        internalScale,
        meshSmoothAlpha: Boolean(options.meshSmoothAlpha),
        deinterlace: options.deinterlace === "bob" ? "bob" : "weave",
      },
    };
  }

  setSaturnConfig(config: SaturnRuntimeConfig): void {
    this.setSaturnRegion(config.region);
    this.setSaturnCartSlot(config.cartSlot);
    this.setSaturnPadMode(config.padMode);
    this.setSaturnUseWasmJit(config.useWasmJit);
    this.setSaturnVideoOptions(config.videoOptions);
  }

  getSaturnConfig(): SaturnRuntimeConfig {
    return {
      region: this.saturnConfig.region,
      cartSlot: this.saturnConfig.cartSlot,
      padMode: this.saturnConfig.padMode,
      useWasmJit: this.saturnConfig.useWasmJit,
      videoOptions: { ...this.saturnConfig.videoOptions },
    };
  }

  swapSaturnDisc(name: string, bytes: Uint8Array, _totalSize?: number): void {
    this.saturnDiscSwapCount++;
    const copy = new Uint8Array(bytes);
    this.mediaSlots.set(SATURN_MEDIA_SLOT.DISC, {
      name,
      bytes: copy,
      writable: false,
      dirty: false,
    });
    // Hot-swap updates fingerprint/seed WITHOUT resetting CPU/RAM state
    let hash = 0x811c9dc5 ^ this.saturnDiscSwapCount;
    for (let i = 0; i < name.length; i++) {
      hash = Math.imul(hash ^ name.charCodeAt(i), 0x01000193) >>> 0;
    }
    const sampleLimit = Math.min(copy.byteLength, 4096);
    for (let i = 0; i < sampleLimit; i++) {
      hash = Math.imul(hash ^ copy[i]!, 0x01000193) >>> 0;
      this.mediaFingerprint[i & 31] = (this.mediaFingerprint[i & 31]! ^ copy[i]!) & 0xff;
    }
    this.mediaColorSeed = hash & 0x3f;
  }

  getSaturnDiscSwapCount(): number {
    return this.saturnDiscSwapCount;
  }

  mountSaturnCueTrack(name: string, bytes: Uint8Array): boolean {
    if (this.descriptor.slug !== "saturn") return false;
    this.saturnCueTracks.set(name, new Uint8Array(bytes));
    return true;
  }

  loadSaturnCueManifest(cueText: string): boolean {
    if (this.descriptor.slug !== "saturn") return false;
    this.saturnCueManifestText = cueText;
    const encoded = new TextEncoder().encode(cueText);
    let totalBytes = encoded.byteLength;
    for (const track of this.saturnCueTracks.values()) {
      totalBytes += track.byteLength;
    }
    this.mediaSlots.set(SATURN_MEDIA_SLOT.DISC, {
      name: "disc.cue",
      bytes: encoded,
      writable: false,
      dirty: false,
    });
    let hash = 0x811c9dc5 ^ this.saturnCueTracks.size ^ totalBytes;
    for (let i = 0; i < Math.min(encoded.byteLength, 4096); i++) {
      hash = Math.imul(hash ^ encoded[i]!, 0x01000193) >>> 0;
      this.mediaFingerprint[i & 31] = (this.mediaFingerprint[i & 31]! ^ encoded[i]!) & 0xff;
    }
    this.mediaColorSeed = hash & 0x3f;
    return true;
  }

  getSaturnCueState(): { readonly manifest: string | null; readonly trackNames: string[] } {
    return {
      manifest: this.saturnCueManifestText,
      trackNames: Array.from(this.saturnCueTracks.keys()),
    };
  }

  setSega32xRegion(region: Sega32xRegion): void {
    const norm: Sega32xRegion =
      region === "ntsc-u" || region === "ntsc-j" || region === "pal" ? region : "auto";
    this.sega32xConfig = { ...this.sega32xConfig, region: norm };
    if (this.descriptor.slug === "32x") {
      const fps = resolveSega32xNativeFps(norm);
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
  }

  getSega32xRegion(): Sega32xRegion {
    return this.sega32xConfig.region;
  }

  setSega32xPadMode(mode: Sega32xPadMode): void {
    this.sega32xConfig = {
      ...this.sega32xConfig,
      padMode: mode === "3button" ? "3button" : "6button",
    };
  }

  getSega32xPadMode(): Sega32xPadMode {
    return this.sega32xConfig.padMode;
  }

  setSega32xUseWasmJit(enabled: boolean): void {
    this.sega32xConfig = {
      ...this.sega32xConfig,
      useWasmJit: Boolean(enabled),
    };
  }

  setSega32xVideoOptions(options: Sega32xVideoOptions): void {
    this.sega32xConfig = {
      ...this.sega32xConfig,
      videoOptions: {
        compositeBlend: Boolean(options.compositeBlend),
      },
    };
  }

  getSega32xVideoOptions(): Sega32xVideoOptions {
    return { ...this.sega32xConfig.videoOptions };
  }

  setSega32xConfig(config: Sega32xRuntimeConfig): void {
    this.setSega32xRegion(config.region);
    this.setSega32xPadMode(config.padMode);
    this.setSega32xUseWasmJit(config.useWasmJit);
    this.setSega32xVideoOptions(config.videoOptions);
  }

  getSega32xConfig(): Sega32xRuntimeConfig {
    return {
      region: this.sega32xConfig.region,
      padMode: this.sega32xConfig.padMode,
      useWasmJit: this.sega32xConfig.useWasmJit,
      videoOptions: { ...this.sega32xConfig.videoOptions },
    };
  }

  getSega32xLastEffectiveButtons(port = 0): number {
    return this.sega32xLastEffectiveButtons[port & 3] ?? 0;
  }

  setNeoGeoMachineMode(machineMode: NeoGeoMachineMode): void {
    const norm: NeoGeoMachineMode = machineMode === "mvs" ? "mvs" : "aes";
    this.neogeoConfig = { ...this.neogeoConfig, machineMode: norm };
    if (this.descriptor.slug === "neogeo") {
      const fps = resolveNeoGeoNativeFps(norm);
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
  }

  setNeoGeoRegion(region: NeoGeoRegion): void {
    const norm: NeoGeoRegion = region === "jp" || region === "eu" ? region : "us";
    this.neogeoConfig = { ...this.neogeoConfig, region: norm };
  }

  setNeoGeoVideoOptions(cropOverscan: boolean, spriteLimit: boolean): void {
    const crop = Boolean(cropOverscan);
    const limit = Boolean(spriteLimit);
    this.neogeoConfig = { ...this.neogeoConfig, cropOverscan: crop, spriteLimit: limit };
    if (this.descriptor.slug === "neogeo") {
      this.width = crop ? NEOGEO_DISPLAY_CROPPED_WIDTH : NEOGEO_DISPLAY_WIDTH;
      this.height = NEOGEO_DISPLAY_HEIGHT;
      this.p1X = this.p1X % this.width;
      this.p2X = this.p2X % this.width;
      this.renderCurrentSurface(this.neogeoLastButtons[0], this.neogeoLastButtons[1]);
    }
  }

  setNeoGeoBiosMode(biosMode: NeoGeoBiosMode): void {
    const norm: NeoGeoBiosMode =
      biosMode === "hle" || biosMode === "bios" ? biosMode : "auto";
    this.neogeoConfig = { ...this.neogeoConfig, biosMode: norm };
  }

  setNeoGeoDipSwitches(dipSwitches: number): void {
    const norm = Math.max(0, Math.min(255, Math.trunc(Number(dipSwitches) || 0)));
    this.neogeoConfig = { ...this.neogeoConfig, dipSwitches: norm };
  }

  setNeoGeoConfig(config: NeoGeoRuntimeConfig): void {
    this.setNeoGeoMachineMode(config.machineMode);
    this.setNeoGeoRegion(config.region);
    this.setNeoGeoVideoOptions(config.cropOverscan, config.spriteLimit);
    this.setNeoGeoBiosMode(config.biosMode);
    this.setNeoGeoDipSwitches(config.dipSwitches);
  }

  getNeoGeoConfig(): NeoGeoRuntimeConfig {
    return { ...this.neogeoConfig };
  }

  getNeoGeoLastButtons(port = 0): number {
    return this.neogeoLastButtons[port & 1] ?? 0;
  }

  setCpsBoard(board: CpsBoardProfile): void {
    const norm: CpsBoardProfile =
      board === "cps1" || board === "cps1-qsound" || board === "cps2" ? board : "auto";
    this.cpsConfig = { ...this.cpsConfig, board: norm };
  }

  setCpsRotation(rotation: CpsRotation, tateRotateControls?: boolean): void {
    const normRot: CpsRotation =
      rotation === "tate-cw" || rotation === "tate-ccw" ? rotation : "normal";
    const normCtrl =
      typeof tateRotateControls === "boolean"
        ? tateRotateControls
        : this.cpsConfig.tateRotateControls;
    this.cpsConfig = {
      ...this.cpsConfig,
      rotation: normRot,
      tateRotateControls: normCtrl,
    };
    if (this.descriptor.slug === "cps") {
      const dims = resolveCpsDisplayDimensions(normRot);
      this.width = dims.width;
      this.height = dims.height;
      this.p1X = this.p1X % this.width;
      this.p1Y = this.p1Y % this.height;
      this.p2X = this.p2X % this.width;
      this.p2Y = this.p2Y % this.height;
      this.p3X = this.p3X % this.width;
      this.p3Y = this.p3Y % this.height;
      this.p4X = this.p4X % this.width;
      this.p4Y = this.p4Y % this.height;
      this.renderCurrentSurface(this.cpsLastEffectiveButtons[0], this.cpsLastEffectiveButtons[1]);
    }
  }

  setCpsPlayers(players: CpsPlayers): void {
    const norm: CpsPlayers = Number(players) === 4 ? 4 : 2;
    this.cpsConfig = { ...this.cpsConfig, players: norm };
  }

  setCpsRegion(region: CpsRegion): void {
    const norm: CpsRegion = region === "jp" || region === "eu" ? region : "us";
    this.cpsConfig = { ...this.cpsConfig, region: norm };
  }

  setCpsQsoundEcho(enabled: boolean): void {
    this.cpsConfig = { ...this.cpsConfig, qsoundEcho: Boolean(enabled) };
  }

  setCpsDips(dipA: number, dipB: number, dipC: number): void {
    const a = Math.max(0, Math.min(255, Math.trunc(Number(dipA) || 0)));
    const b = Math.max(0, Math.min(255, Math.trunc(Number(dipB) || 0)));
    const c = Math.max(0, Math.min(255, Math.trunc(Number(dipC) || 0)));
    this.cpsConfig = { ...this.cpsConfig, dipA: a, dipB: b, dipC: c };
  }

  setCpsConfig(config: CpsRuntimeConfig): void {
    this.setCpsBoard(config.board);
    this.setCpsRotation(config.rotation, config.tateRotateControls);
    this.setCpsPlayers(config.players);
    this.setCpsRegion(config.region);
    this.setCpsQsoundEcho(config.qsoundEcho);
    this.setCpsDips(config.dipA, config.dipB, config.dipC);
  }

  getCpsConfig(): CpsRuntimeConfig {
    return { ...this.cpsConfig };
  }

  getCpsLastEffectiveButtons(port = 0): number {
    return this.cpsLastEffectiveButtons[port & 3] ?? 0;
  }

  setWsModel(model: WsModel): void {
    const norm: WsModel =
      model === "mono" || model === "color" || model === "swancrystal" ? model : "auto";
    this.wsConfig = { ...this.wsConfig, model: norm };
    if (this.descriptor.slug === "ws") {
      this.renderCurrentSurface(this.wsLastEffectiveButtons, 0);
    }
  }

  setWsOrientation(orientation: WsOrientation, autoRotateControls?: boolean): void {
    const normOri: WsOrientation =
      orientation === "horizontal" || orientation === "vertical" ? orientation : "auto";
    const normRot =
      typeof autoRotateControls === "boolean"
        ? autoRotateControls
        : this.wsConfig.autoRotateControls;
    this.wsConfig = {
      ...this.wsConfig,
      orientation: normOri,
      autoRotateControls: normRot,
    };
    if (this.descriptor.slug === "ws") {
      const dims = resolveWsDisplayDimensions(normOri, this.wsCartHeaderVertical);
      this.width = dims.width;
      this.height = dims.height;
      this.p1X = this.p1X % this.width;
      this.p1Y = this.p1Y % this.height;
      this.p2X = this.p2X % this.width;
      this.p2Y = this.p2Y % this.height;
      this.renderCurrentSurface(this.wsLastEffectiveButtons, 0);
    }
  }

  setWsVideoOptions(lcdColorCorrection: boolean, lcdPersistence: boolean): void {
    this.wsConfig = {
      ...this.wsConfig,
      lcdColorCorrection: Boolean(lcdColorCorrection),
      lcdPersistence: Boolean(lcdPersistence),
    };
    if (this.descriptor.slug === "ws") {
      this.renderCurrentSurface(this.wsLastEffectiveButtons, 0);
    }
  }

  setWsMonoPalette(monoPalette: WsMonoPalette): void {
    const norm: WsMonoPalette =
      monoPalette === "grayscale" || monoPalette === "amber" ? monoPalette : "classic";
    this.wsConfig = { ...this.wsConfig, monoPalette: norm };
    if (this.descriptor.slug === "ws") {
      this.renderCurrentSurface(this.wsLastEffectiveButtons, 0);
    }
  }

  setWsConfig(config: WsRuntimeConfig): void {
    this.setWsModel(config.model);
    this.setWsOrientation(config.orientation, config.autoRotateControls);
    this.setWsVideoOptions(config.lcdColorCorrection, config.lcdPersistence);
    this.setWsMonoPalette(config.monoPalette);
  }

  getWsConfig(): WsRuntimeConfig {
    return { ...this.wsConfig };
  }

  getWsLastEffectiveButtons(): number {
    return this.wsLastEffectiveButtons;
  }

  setNgpModel(model: NgpModel): void {
    const norm: NgpModel = model === "mono" || model === "color" ? model : "auto";
    this.ngpConfig = { ...this.ngpConfig, model: norm };
    if (this.descriptor.slug === "ngp") {
      this.renderCurrentSurface(this.ngpLastButtons, 0);
    }
  }

  setNgpLanguage(language: NgpLanguage): void {
    const norm: NgpLanguage = language === "jp" ? "jp" : "en";
    this.ngpConfig = { ...this.ngpConfig, language: norm };
    if (this.descriptor.slug === "ngp") {
      this.renderCurrentSurface(this.ngpLastButtons, 0);
    }
  }

  setNgpVideoOptions(lcdColorCorrection: boolean, monoPalette: NgpMonoPalette): void {
    const pal: NgpMonoPalette =
      monoPalette === "k1ge-green" ||
      monoPalette === "k1ge-amber" ||
      monoPalette === "k1ge-red"
        ? monoPalette
        : "grayscale";
    this.ngpConfig = {
      ...this.ngpConfig,
      lcdColorCorrection: Boolean(lcdColorCorrection),
      monoPalette: pal,
    };
    if (this.descriptor.slug === "ngp") {
      this.renderCurrentSurface(this.ngpLastButtons, 0);
    }
  }

  setNgpBiosMode(biosMode: NgpBiosMode): void {
    const norm: NgpBiosMode = biosMode === "hle" || biosMode === "bios" ? biosMode : "auto";
    this.ngpConfig = { ...this.ngpConfig, biosMode: norm };
  }

  setNgpConfig(config: NgpRuntimeConfig): void {
    this.setNgpModel(config.model);
    this.setNgpLanguage(config.language);
    this.setNgpVideoOptions(config.lcdColorCorrection, config.monoPalette);
    this.setNgpBiosMode(config.biosMode);
  }

  getNgpConfig(): NgpRuntimeConfig {
    return { ...this.ngpConfig };
  }

  getNgpLastButtons(): number {
    return this.ngpLastButtons;
  }

  setVbStereoMode(stereoMode: VbStereoMode): void {
    const norm: VbStereoMode =
      stereoMode === "2d-red" ||
      stereoMode === "2d-grayscale" ||
      stereoMode === "sbs-3d" ||
      stereoMode === "anaglyph-red-blue"
        ? stereoMode
        : "anaglyph-red-cyan";
    this.vbConfig = { ...this.vbConfig, stereoMode: norm };
    if (this.descriptor.slug === "vb") {
      const dims = resolveVbDisplayDimensions(norm);
      this.width = dims.width;
      this.height = dims.height;
      this.p1X = this.p1X % VB_DISPLAY_WIDTH;
      this.p1Y = this.p1Y % this.height;
      this.p2X = this.p2X % VB_DISPLAY_WIDTH;
      this.p2Y = this.p2Y % this.height;
      this.renderCurrentSurface(this.vbLastButtons, 0);
    }
  }

  setVbEyeSelect(eyeSelect: VbEyeSelect): void {
    const norm: VbEyeSelect = eyeSelect === "right" ? "right" : "left";
    this.vbConfig = { ...this.vbConfig, eyeSelect: norm };
    if (this.descriptor.slug === "vb") {
      this.renderCurrentSurface(this.vbLastButtons, 0);
    }
  }

  setVbAnaglyphGhosting(ghosting: number): void {
    const norm = Math.max(0, Math.min(100, Math.round(Number(ghosting) || 0)));
    this.vbConfig = { ...this.vbConfig, anaglyphGhosting: norm };
    if (this.descriptor.slug === "vb") {
      this.renderCurrentSurface(this.vbLastButtons, 0);
    }
  }

  setVbParallaxScale(scale: number): void {
    const raw = Number(scale);
    const norm = Number.isFinite(raw) ? Math.max(0, Math.min(200, Math.round(raw))) : 100;
    this.vbConfig = { ...this.vbConfig, parallaxScale: norm };
    if (this.descriptor.slug === "vb") {
      this.renderCurrentSurface(this.vbLastButtons, 0);
    }
  }

  setVbConfig(config: VbRuntimeConfig): void {
    this.setVbStereoMode(config.stereoMode);
    this.setVbEyeSelect(config.eyeSelect);
    this.setVbAnaglyphGhosting(config.anaglyphGhosting);
    this.setVbParallaxScale(config.parallaxScale);
  }

  getVbConfig(): VbRuntimeConfig {
    return { ...this.vbConfig };
  }

  getVbLastButtons(): number {
    return this.vbLastButtons;
  }

  setDosProfile(profile: DosMachineProfile, ramMb?: number): void {
    const normProfile: DosMachineProfile =
      profile === "pcxt8086" || profile === "pcat286" ? profile : "pc386dx";
    const rawRam = ramMb ?? this.dosConfig.ramMb;
    const clamped = Number.isFinite(rawRam)
      ? Math.max(DOS_RAM_MIN_MB, Math.min(DOS_RAM_MAX_MB, Math.round(rawRam)))
      : DEFAULT_DOS_RUNTIME_CONFIG.ramMb;
    const normRam =
      normProfile === "pcxt8086"
        ? 1
        : normProfile === "pcat286"
          ? Math.min(4, clamped)
          : clamped;
    this.dosConfig = { ...this.dosConfig, profile: normProfile, ramMb: normRam };
    if (this.descriptor.slug === "dos") {
      const fps = normProfile === "pcxt8086" ? DOS_FPS_60 : DOS_FPS_VGA_70;
      const nextStride = normRam >= 32 ? 8 : normRam >= 16 ? 6 : normRam >= 4 ? 5 : 4;
      this.width = DOS_DISPLAY_WIDTH;
      this.height = normProfile === "pcxt8086" ? 200 : DOS_DISPLAY_HEIGHT;
      this.descriptor = {
        ...this.descriptor,
        displayName: dosProfileDisplayName(normProfile),
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
        defaultRewindStride: nextStride,
      };
      this.renderDosScreen(0, 0);
    }
  }

  setDosVideoOptions(cgaComposite: boolean): void {
    this.dosConfig = { ...this.dosConfig, cgaComposite: Boolean(cgaComposite) };
    if (this.descriptor.slug === "dos") {
      this.renderDosScreen(0, 0);
    }
  }

  setDosUseWasmJit(enabled: boolean): void {
    this.dosConfig = { ...this.dosConfig, useWasmJit: Boolean(enabled) };
  }

  setDosConfig(config: DosRuntimeConfig): void {
    this.setDosProfile(config.profile, config.ramMb);
    this.setDosVideoOptions(config.cgaComposite);
    this.setDosUseWasmJit(config.useWasmJit);
  }

  getDosConfig(): DosRuntimeConfig {
    return { ...this.dosConfig };
  }

  getDosCowStats(): DosCowStats | null {
    if (this.descriptor.slug !== "dos") return null;
    const dirtyBlocks = this.dosCowBlocks.size;
    let payloadBytes = 0;
    for (const block of this.dosCowBlocks.values()) {
      payloadBytes += WCOV_ENTRY_HEADER_BYTES + block.byteLength;
    }
    return {
      mounted: this.dosHddMounted,
      dirtyBlocks,
      totalOverlayBytes: dirtyBlocks > 0 ? WCOV_HEADER_BYTES + payloadBytes : 0,
      baseSizeBytes: this.dosHddBaseSize,
    };
  }

  getDosJitStats(): DosJitStats | null {
    if (this.descriptor.slug !== "dos") return null;
    const enabled = this.dosConfig.useWasmJit;
    return {
      enabled,
      blocksCompiled: enabled ? Math.min(512, 8 + (this.frameIndex >> 2)) : 0,
      blocksExecuted: enabled ? this.frameIndex * 64 : 0,
      smcInvalidations: 0,
      bailouts: 0,
    };
  }

  readDosHddByte(offset: number): number {
    if (!this.dosHddMounted || offset < 0 || offset >= this.dosHddBaseSize) return 0;
    const blockIdx = Math.floor(offset / PC98_COW_BLOCK_SIZE);
    const inBlock = offset % PC98_COW_BLOCK_SIZE;
    const cowBlock = this.dosCowBlocks.get(blockIdx);
    if (cowBlock) return cowBlock[inBlock] ?? 0;
    if (this.dosHddBaseBytes && offset < this.dosHddBaseBytes.byteLength) {
      return this.dosHddBaseBytes[offset] ?? 0;
    }
    return 0;
  }

  swapDosDisc(name: string, bytes: Uint8Array, _totalSize?: number): void {
    this.dosDiscSwapCount++;
    const copy = new Uint8Array(bytes);
    this.mediaSlots.set(DOS_MEDIA_SLOT.CDROM, {
      name,
      bytes: copy,
      writable: false,
      dirty: false,
    });
    let hash = 0x811c9dc5 ^ this.dosDiscSwapCount;
    for (let i = 0; i < name.length; i++) {
      hash = Math.imul(hash ^ name.charCodeAt(i), 0x01000193) >>> 0;
    }
    this.mediaColorSeed = hash & 0x3f;
  }

  swapDosHostDisc(name: string, _handle: number, totalSize: number): boolean {
    this.swapDosDisc(name, new Uint8Array(0), totalSize);
    return true;
  }

  getDosDiscSwapCount(): number {
    return this.dosDiscSwapCount;
  }

  mountDosCueTrack(name: string, bytes: Uint8Array): boolean {
    if (this.descriptor.slug !== "dos") return false;
    this.dosCueTracks.set(name, new Uint8Array(bytes));
    return true;
  }

  loadDosCueManifest(cueText: string): boolean {
    if (this.descriptor.slug !== "dos") return false;
    this.dosCueManifestText = cueText;
    const encoded = new TextEncoder().encode(cueText);
    this.mediaSlots.set(DOS_MEDIA_SLOT.CDROM, {
      name: "disc.cue",
      bytes: encoded,
      writable: false,
      dirty: false,
    });
    return true;
  }

  swapDosCueManifest(cueText: string): boolean {
    if (this.descriptor.slug !== "dos") return false;
    this.dosDiscSwapCount++;
    return this.loadDosCueManifest(cueText);
  }

  getDosCueState(): { readonly manifest: string | null; readonly trackNames: string[] } {
    return {
      manifest: this.dosCueManifestText,
      trackNames: Array.from(this.dosCueTracks.keys()),
    };
  }

  setFmTownsProfile(profile: FmTownsMachineProfile, ramMb?: number): void {
    const normProfile: FmTownsMachineProfile =
      profile === "fmtowns16" || profile === "fmtowns20" ? profile : "fmtowns33";
    const rawRam = ramMb ?? this.fmtownsConfig.ramMb;
    const clamped = Number.isFinite(rawRam)
      ? Math.max(FMTOWNS_RAM_MIN_MB, Math.min(FMTOWNS_RAM_MAX_MB, Math.round(rawRam)))
      : DEFAULT_FMTOWNS_RUNTIME_CONFIG.ramMb;
    const normRam =
      normProfile === "fmtowns16"
        ? Math.min(6, clamped)
        : normProfile === "fmtowns20"
          ? Math.min(10, clamped)
          : clamped;
    this.fmtownsConfig = { ...this.fmtownsConfig, profile: normProfile, ramMb: normRam };
    if (this.descriptor.slug === "fmtowns") {
      const nextStride = normRam >= 16 ? 8 : normRam >= 8 ? 6 : normRam >= 4 ? 5 : 4;
      this.descriptor = {
        ...this.descriptor,
        displayName: fmtownsProfileDisplayName(normProfile),
        defaultRewindStride: nextStride,
      };
      this.renderFmTownsScreen(0, 0);
    }
  }

  setFmTownsVideoOptions(scanlineMode: FmTownsScanlineMode): void {
    const norm: FmTownsScanlineMode =
      scanlineMode === "15khz" || scanlineMode === "31khz" ? scanlineMode : "off";
    this.fmtownsConfig = { ...this.fmtownsConfig, scanlineMode: norm };
    if (this.descriptor.slug === "fmtowns") {
      this.renderFmTownsScreen(0, 0);
    }
  }

  setFmTownsUseWasmJit(enabled: boolean): void {
    this.fmtownsConfig = { ...this.fmtownsConfig, useWasmJit: Boolean(enabled) };
  }

  setFmTownsConfig(config: FmTownsRuntimeConfig): void {
    this.setFmTownsProfile(config.profile, config.ramMb);
    this.setFmTownsVideoOptions(config.scanlineMode);
    this.setFmTownsUseWasmJit(config.useWasmJit);
  }

  getFmTownsConfig(): FmTownsRuntimeConfig {
    return { ...this.fmtownsConfig };
  }

  getFmTownsCowStats(): FmTownsCowStats | null {
    if (this.descriptor.slug !== "fmtowns") return null;
    const dirtyBlocks = this.fmtownsCowBlocks.size;
    let payloadBytes = 0;
    for (const block of this.fmtownsCowBlocks.values()) {
      payloadBytes += WCOV_ENTRY_HEADER_BYTES + block.byteLength;
    }
    return {
      mounted: this.fmtownsHddMounted,
      dirtyBlocks,
      totalOverlayBytes: dirtyBlocks > 0 ? WCOV_HEADER_BYTES + payloadBytes : 0,
      baseSizeBytes: this.fmtownsHddBaseSize,
    };
  }

  getFmTownsJitStats(): FmTownsJitStats | null {
    if (this.descriptor.slug !== "fmtowns") return null;
    const enabled = this.fmtownsConfig.useWasmJit;
    return {
      enabled,
      blocksCompiled: enabled ? Math.min(512, 8 + (this.frameIndex >> 2)) : 0,
      blocksExecuted: enabled ? this.frameIndex * 64 : 0,
      smcInvalidations: 0,
      bailouts: 0,
    };
  }

  readFmTownsHddByte(offset: number): number {
    if (!this.fmtownsHddMounted || offset < 0 || offset >= this.fmtownsHddBaseSize) return 0;
    const blockIdx = Math.floor(offset / PC98_COW_BLOCK_SIZE);
    const inBlock = offset % PC98_COW_BLOCK_SIZE;
    const cowBlock = this.fmtownsCowBlocks.get(blockIdx);
    if (cowBlock) return cowBlock[inBlock] ?? 0;
    if (this.fmtownsHddBaseBytes && offset < this.fmtownsHddBaseBytes.byteLength) {
      return this.fmtownsHddBaseBytes[offset] ?? 0;
    }
    return 0;
  }

  swapFmTownsDisc(name: string, bytes: Uint8Array, _totalSize?: number): void {
    this.fmtownsDiscSwapCount++;
    const copy = new Uint8Array(bytes);
    this.mediaSlots.set(FMTOWNS_MEDIA_SLOT.CDROM, {
      name,
      bytes: copy,
      writable: false,
      dirty: false,
    });
    let hash = 0x811c9dc5 ^ this.fmtownsDiscSwapCount;
    for (let i = 0; i < name.length; i++) {
      hash = Math.imul(hash ^ name.charCodeAt(i), 0x01000193) >>> 0;
    }
    this.mediaColorSeed = hash & 0x3f;
  }

  swapFmTownsHostDisc(name: string, _handle: number, totalSize: number): boolean {
    this.swapFmTownsDisc(name, new Uint8Array(0), totalSize);
    return true;
  }

  getFmTownsDiscSwapCount(): number {
    return this.fmtownsDiscSwapCount;
  }

  mountFmTownsCueTrack(name: string, bytes: Uint8Array): boolean {
    if (this.descriptor.slug !== "fmtowns") return false;
    this.fmtownsCueTracks.set(name, new Uint8Array(bytes));
    return true;
  }

  loadFmTownsCueManifest(cueText: string): boolean {
    if (this.descriptor.slug !== "fmtowns") return false;
    this.fmtownsCueManifestText = cueText;
    const encoded = new TextEncoder().encode(cueText);
    this.mediaSlots.set(FMTOWNS_MEDIA_SLOT.CDROM, {
      name: "disc.cue",
      bytes: encoded,
      writable: false,
      dirty: false,
    });
    return true;
  }

  swapFmTownsCueManifest(cueText: string): boolean {
    if (this.descriptor.slug !== "fmtowns") return false;
    this.fmtownsDiscSwapCount++;
    return this.loadFmTownsCueManifest(cueText);
  }

  getFmTownsCueState(): { readonly manifest: string | null; readonly trackNames: string[] } {
    return {
      manifest: this.fmtownsCueManifestText,
      trackNames: Array.from(this.fmtownsCueTracks.keys()),
    };
  }

  setMcdRegion(region: McdRegion): void {
    const norm: McdRegion =
      region === "jp" || region === "us" || region === "eu" ? region : "auto";
    this.mcdConfig = { ...this.mcdConfig, region: norm };
    if (this.descriptor.slug === "mcd") {
      const fps = resolveMcdNativeFps(norm);
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
  }

  getMcdRegion(): McdRegion {
    return this.mcdConfig.region;
  }

  setMcdPadMode(mode: McdPadMode): void {
    this.mcdConfig = {
      ...this.mcdConfig,
      padMode: mode === "3button" ? "3button" : "6button",
    };
  }

  setMcdVideoOptions(options: McdVideoOptions): void {
    this.mcdConfig = {
      ...this.mcdConfig,
      videoOptions: {
        deinterlace: options.deinterlace === "bob" ? "bob" : "weave",
        compositeBlend: Boolean(options.compositeBlend),
      },
    };
  }

  setMcdBramCartEnabled(enabled: boolean): void {
    const norm = Boolean(enabled);
    this.mcdConfig = { ...this.mcdConfig, bramCartEnabled: norm };
    if (this.descriptor.slug === "mcd") {
      this.descriptor = {
        ...this.descriptor,
        defaultRewindStride: norm ? 2 : 1,
      };
    }
  }

  setMcdConfig(config: McdRuntimeConfig): void {
    this.setMcdRegion(config.region);
    this.setMcdPadMode(config.padMode);
    this.setMcdVideoOptions(config.videoOptions);
    this.setMcdBramCartEnabled(config.bramCartEnabled);
  }

  getMcdConfig(): McdRuntimeConfig {
    return {
      region: this.mcdConfig.region,
      padMode: this.mcdConfig.padMode,
      bramCartEnabled: this.mcdConfig.bramCartEnabled,
      videoOptions: { ...this.mcdConfig.videoOptions },
    };
  }

  getMcdLastEffectiveButtons(port = 0): number {
    return this.mcdLastEffectiveButtons[port & 3] ?? 0;
  }

  swapMcdDisc(name: string, bytes: Uint8Array, _totalSize?: number): void {
    this.mcdDiscSwapCount++;
    const copy = new Uint8Array(bytes);
    this.mediaSlots.set(MCD_MEDIA_SLOT.DISC, {
      name,
      bytes: copy,
      writable: false,
      dirty: false,
    });
    let hash = 0x811c9dc5 ^ this.mcdDiscSwapCount;
    for (let i = 0; i < name.length; i++) {
      hash = Math.imul(hash ^ name.charCodeAt(i), 0x01000193) >>> 0;
    }
    this.mediaColorSeed = hash & 0x3f;
  }

  swapMcdHostDisc(name: string, _handle: number, totalSize: number): boolean {
    this.swapMcdDisc(name, new Uint8Array(0), totalSize);
    return true;
  }

  getMcdDiscSwapCount(): number {
    return this.mcdDiscSwapCount;
  }

  mountMcdCueTrack(name: string, bytes: Uint8Array): boolean {
    if (this.descriptor.slug !== "mcd") return false;
    this.mcdCueTracks.set(name, new Uint8Array(bytes));
    return true;
  }

  loadMcdCueManifest(cueText: string): boolean {
    if (this.descriptor.slug !== "mcd") return false;
    this.mcdCueManifestText = cueText;
    const encoded = new TextEncoder().encode(cueText);
    this.mediaSlots.set(MCD_MEDIA_SLOT.DISC, {
      name: "disc.cue",
      bytes: encoded,
      writable: false,
      dirty: false,
    });
    return true;
  }

  swapMcdCueManifest(cueText: string): boolean {
    if (this.descriptor.slug !== "mcd") return false;
    this.mcdDiscSwapCount++;
    return this.loadMcdCueManifest(cueText);
  }

  getMcdCueState(): { readonly manifest: string | null; readonly trackNames: string[] } {
    return {
      manifest: this.mcdCueManifestText,
      trackNames: Array.from(this.mcdCueTracks.keys()),
    };
  }

  setC64Region(region: C64Region): void {
    const norm: C64Region = region === "ntsc" ? "ntsc" : "pal";
    this.c64Config = { ...this.c64Config, region: norm };
    if (this.descriptor.slug === "c64") {
      const fps = resolveC64NativeFps(norm);
      const dims = resolveC64DisplayDimensions(norm, this.c64Config.showBorders);
      this.width = Math.min(this.maxWidth, dims.width);
      this.height = Math.min(this.maxHeight, dims.height);
      this.descriptor = {
        ...this.descriptor,
        displayName: c64ProfileDisplayName(norm, this.c64Config.sidModel),
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
  }

  setC64Sid(sidModel: C64SidModel, digiBoost: boolean): void {
    const normSid: C64SidModel = sidModel === "8580" ? "8580" : "6581";
    this.c64Config = { ...this.c64Config, sidModel: normSid, digiBoost: Boolean(digiBoost) };
    if (this.descriptor.slug === "c64") {
      this.descriptor = {
        ...this.descriptor,
        displayName: c64ProfileDisplayName(this.c64Config.region, normSid),
      };
    }
  }

  setC64VideoOptions(showBorders: boolean): void {
    const norm = Boolean(showBorders);
    this.c64Config = { ...this.c64Config, showBorders: norm };
    if (this.descriptor.slug === "c64") {
      const dims = resolveC64DisplayDimensions(this.c64Config.region, norm);
      this.width = Math.min(this.maxWidth, dims.width);
      this.height = Math.min(this.maxHeight, dims.height);
    }
  }

  setC64JoySwap(joySwap: boolean): void {
    this.c64Config = { ...this.c64Config, joySwap: Boolean(joySwap) };
  }

  setC64Mouse1351(enabled: boolean): void {
    this.c64Config = { ...this.c64Config, mouse1351: Boolean(enabled) };
  }

  setC64TrueDrive1541(enabled: boolean): void {
    this.c64Config = { ...this.c64Config, trueDrive1541: Boolean(enabled) };
  }

  setC64Config(config: C64RuntimeConfig): void {
    this.setC64Region(config.region);
    this.setC64Sid(config.sidModel, config.digiBoost);
    this.setC64VideoOptions(config.showBorders);
    this.setC64JoySwap(config.joySwap);
    this.setC64Mouse1351(config.mouse1351);
    this.setC64TrueDrive1541(config.trueDrive1541);
  }

  getC64Config(): C64RuntimeConfig {
    return { ...this.c64Config };
  }

  setAmigaModel(
    model: AmigaModel,
    chipRamKb?: AmigaChipRamKb,
    slowRamKb?: AmigaSlowRamKb,
    fastRamMb?: AmigaFastRamMb,
  ): void {
    const normModel: AmigaModel = model === "a1200" ? "a1200" : "a500";
    const defaults =
      normModel === "a1200" ? DEFAULT_AMIGA_A1200_CONFIG : DEFAULT_AMIGA_A500_CONFIG;
    const normChip: AmigaChipRamKb =
      normModel === "a1200"
        ? 2048
        : chipRamKb === 512 || chipRamKb === 1024 || chipRamKb === 2048
          ? chipRamKb
          : defaults.chipRamKb;
    const normSlow: AmigaSlowRamKb =
      normModel === "a1200"
        ? 0
        : slowRamKb === 0 || slowRamKb === 512
          ? slowRamKb
          : defaults.slowRamKb;
    const normFast: AmigaFastRamMb =
      fastRamMb === 0 || fastRamMb === 2 || fastRamMb === 4 || fastRamMb === 8
        ? fastRamMb
        : defaults.fastRamMb;
    this.amigaConfig = {
      ...this.amigaConfig,
      model: normModel,
      chipRamKb: normChip,
      slowRamKb: normSlow,
      fastRamMb: normFast,
    };
    if (this.descriptor.slug === "amiga") {
      const totalMb = (normChip + normSlow) / 1024 + normFast;
      const stride =
        normModel === "a1200"
          ? totalMb >= 8
            ? 6
            : totalMb >= 4
              ? 5
              : 4
          : totalMb >= 6
            ? 4
            : totalMb >= 3
              ? 3
              : totalMb > 1
                ? 2
                : 1;
      this.descriptor = {
        ...this.descriptor,
        displayName: amigaProfileDisplayName(normModel),
        defaultRewindStride: stride,
      };
    }
  }

  setAmigaRegion(region: AmigaRegion): void {
    const norm: AmigaRegion = region === "ntsc" ? "ntsc" : "pal";
    this.amigaConfig = { ...this.amigaConfig, region: norm };
    if (this.descriptor.slug === "amiga") {
      const fps = resolveAmigaNativeFps(norm);
      this.width = AMIGA_DISPLAY_WIDTH;
      this.height = norm === "ntsc" ? AMIGA_DISPLAY_NTSC_HEIGHT : AMIGA_DISPLAY_HEIGHT;
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
  }

  setAmigaVideoOptions(deinterlace: AmigaDeinterlaceMode): void {
    this.amigaConfig = {
      ...this.amigaConfig,
      deinterlace: deinterlace === "bob" ? "bob" : "weave",
    };
  }

  setAmigaAudioOptions(audioFilter: AmigaAudioFilterMode, stereoSeparation: number): void {
    const normFilter: AmigaAudioFilterMode =
      audioFilter === "on" || audioFilter === "off" ? audioFilter : "auto";
    const normSep = Number.isFinite(stereoSeparation)
      ? Math.max(0, Math.min(100, Math.round(stereoSeparation)))
      : DEFAULT_AMIGA_RUNTIME_CONFIG.stereoSeparation;
    this.amigaConfig = {
      ...this.amigaConfig,
      audioFilter: normFilter,
      stereoSeparation: normSep,
    };
  }

  setAmigaFloppyTurbo(enabled: boolean): void {
    this.amigaConfig = { ...this.amigaConfig, floppyTurbo: Boolean(enabled) };
  }

  setAmigaCd32Pad(enabled: boolean): void {
    this.amigaConfig = { ...this.amigaConfig, cd32Pad: Boolean(enabled) };
  }

  setAmigaConfig(config: AmigaRuntimeConfig): void {
    this.setAmigaModel(config.model, config.chipRamKb, config.slowRamKb, config.fastRamMb);
    this.setAmigaRegion(config.region);
    this.setAmigaVideoOptions(config.deinterlace);
    this.setAmigaAudioOptions(config.audioFilter, config.stereoSeparation);
    this.setAmigaFloppyTurbo(config.floppyTurbo);
    this.setAmigaCd32Pad(config.cd32Pad);
  }

  getAmigaConfig(): AmigaRuntimeConfig {
    return { ...this.amigaConfig };
  }

  getAmigaCowStats(): AmigaCowStats | null {
    if (this.descriptor.slug !== "amiga") return null;
    const dirtyBlocks = this.amigaCowBlocks.size;
    let payloadBytes = 0;
    for (const block of this.amigaCowBlocks.values()) {
      payloadBytes += WCOV_ENTRY_HEADER_BYTES + block.byteLength;
    }
    return {
      mounted: this.amigaHddMounted,
      dirtyBlocks,
      totalOverlayBytes: dirtyBlocks > 0 ? WCOV_HEADER_BYTES + payloadBytes : 0,
      baseSizeBytes: this.amigaHddBaseSize,
    };
  }

  setColecoRegion(region: ColecoRegion): void {
    const norm: ColecoRegion = region === "pal" ? "pal" : "ntsc";
    this.colecoConfig = { ...this.colecoConfig, region: norm };
    if (this.descriptor.slug === "coleco") {
      const fps = resolveColecoNativeFps(norm);
      this.descriptor = {
        ...this.descriptor,
        displayName: colecoProfileDisplayName(norm, this.colecoConfig.sgm),
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
  }

  setColecoSgm(enabled: boolean): void {
    const norm = Boolean(enabled);
    this.colecoConfig = { ...this.colecoConfig, sgm: norm };
    if (this.descriptor.slug === "coleco") {
      this.descriptor = {
        ...this.descriptor,
        displayName: colecoProfileDisplayName(this.colecoConfig.region, norm),
      };
    }
  }

  setColecoVideoOptions(spriteLimit: boolean, overscanBorder: boolean): void {
    const normSprite = Boolean(spriteLimit);
    const normOverscan = Boolean(overscanBorder);
    this.colecoConfig = {
      ...this.colecoConfig,
      spriteLimit: normSprite,
      overscanBorder: normOverscan,
    };
    if (this.descriptor.slug === "coleco") {
      const dims = resolveColecoDisplayDimensions(normOverscan);
      this.width = dims.width;
      this.height = dims.height;
    }
  }

  setColecoBiosMode(biosMode: ColecoBiosMode): void {
    const norm: ColecoBiosMode =
      biosMode === "hle" || biosMode === "bios" ? biosMode : "auto";
    this.colecoConfig = { ...this.colecoConfig, biosMode: norm };
  }

  setColecoController(controller: ColecoControllerMode): void {
    const norm: ColecoControllerMode =
      controller === "super-action" || controller === "roller" ? controller : "standard";
    this.colecoConfig = { ...this.colecoConfig, controller: norm };
  }

  setColecoConfig(config: ColecoRuntimeConfig): void {
    this.setColecoRegion(config.region);
    this.setColecoSgm(config.sgm);
    this.setColecoVideoOptions(config.spriteLimit, config.overscanBorder);
    this.setColecoBiosMode(config.biosMode);
    this.setColecoController(config.controller);
  }

  getColecoConfig(): ColecoRuntimeConfig {
    return { ...this.colecoConfig };
  }

  getAtariActiveModel(): AtariActiveModel {
    if (this.atariConfig.model === "atari2600" || this.atariConfig.model === "atari7800") {
      return this.atariConfig.model;
    }
    return this.atariDetectedModel;
  }

  setAtariModel(model: AtariModel): void {
    const norm: AtariModel =
      model === "atari2600" || model === "atari7800" ? model : "auto";
    this.atariConfig = { ...this.atariConfig, model: norm };
    if (this.descriptor.slug === "atari") {
      const active = this.getAtariActiveModel();
      const dims = resolveAtariDisplayDimensions(
        active,
        this.atariConfig.region,
        active === "atari7800",
      );
      this.width = dims.width;
      this.height = dims.height;
      this.descriptor = {
        ...this.descriptor,
        displayName: atariProfileDisplayName(active, this.atariConfig.region),
      };
    }
  }

  setAtariRegion(region: AtariRegion): void {
    const norm: AtariRegion = region === "pal" ? "pal" : "ntsc";
    this.atariConfig = { ...this.atariConfig, region: norm };
    if (this.descriptor.slug === "atari") {
      const active = this.getAtariActiveModel();
      const fps = resolveAtariNativeFps(norm);
      const dims = resolveAtariDisplayDimensions(active, norm, active === "atari7800");
      this.width = dims.width;
      this.height = dims.height;
      this.descriptor = {
        ...this.descriptor,
        displayName: atariProfileDisplayName(active, norm),
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
  }

  setAtariVideoOptions(phosphorBlend: boolean, artifactColors: boolean): void {
    this.atariConfig = {
      ...this.atariConfig,
      phosphorBlend: Boolean(phosphorBlend),
      artifactColors: Boolean(artifactColors),
    };
  }

  setAtariController(controller: AtariControllerMode): void {
    const norm: AtariControllerMode =
      controller === "paddle" || controller === "proline" ? controller : "joystick";
    this.atariConfig = { ...this.atariConfig, controller: norm };
  }

  setAtariPokey(pokey: AtariPokeyMode): void {
    const norm: AtariPokeyMode =
      pokey === "off" || pokey === "4000" || pokey === "0450" ? pokey : "auto";
    this.atariConfig = { ...this.atariConfig, pokey: norm };
  }

  setAtariHscEnabled(enabled: boolean): void {
    this.atariConfig = { ...this.atariConfig, hscEnabled: Boolean(enabled) };
  }

  setAtariConfig(config: AtariRuntimeConfig): void {
    this.setAtariModel(config.model);
    this.setAtariRegion(config.region);
    this.setAtariVideoOptions(config.phosphorBlend, config.artifactColors);
    this.setAtariController(config.controller);
    this.setAtariPokey(config.pokey);
    this.setAtariHscEnabled(config.hscEnabled);
  }

  getAtariConfig(): AtariRuntimeConfig {
    return { ...this.atariConfig };
  }

  setLynxModel(model: LynxModel): void {
    const norm: LynxModel = model === "lynx1" ? "lynx1" : "lynx2";
    this.lynxConfig = { ...this.lynxConfig, model: norm };
    if (this.descriptor.slug === "lynx") {
      this.descriptor = {
        ...this.descriptor,
        displayName: lynxProfileDisplayName(norm),
      };
    }
  }

  setLynxOrientation(orientation: LynxOrientation, autoRotateControls?: boolean): void {
    const normOri: LynxOrientation =
      orientation === "normal" || orientation === "left-90" || orientation === "right-90"
        ? orientation
        : "auto";
    const normAuto =
      typeof autoRotateControls === "boolean"
        ? autoRotateControls
        : this.lynxConfig.autoRotateControls;
    this.lynxConfig = {
      ...this.lynxConfig,
      orientation: normOri,
      autoRotateControls: normAuto,
    };
    if (this.descriptor.slug === "lynx") {
      const dims = resolveLynxDisplayDimensions(normOri, this.lynxCartHeaderOrientation);
      this.width = dims.width;
      this.height = dims.height;
      this.p1X = this.p1X % this.width;
      this.p1Y = this.p1Y % this.height;
      this.renderCurrentSurface(0, 0);
    }
  }

  setLynxVideoOptions(lcdColorCorrection: boolean, lcdGrid: boolean): void {
    this.lynxConfig = {
      ...this.lynxConfig,
      lcdColorCorrection: Boolean(lcdColorCorrection),
      lcdGrid: Boolean(lcdGrid),
    };
  }

  setLynxBiosMode(biosMode: LynxBiosMode): void {
    const norm: LynxBiosMode =
      biosMode === "hle" || biosMode === "bios" ? biosMode : "auto";
    this.lynxConfig = { ...this.lynxConfig, biosMode: norm };
  }

  setLynxConfig(config: LynxRuntimeConfig): void {
    this.setLynxModel(config.model);
    this.setLynxOrientation(config.orientation, config.autoRotateControls);
    this.setLynxVideoOptions(config.lcdColorCorrection, config.lcdGrid);
    this.setLynxBiosMode(config.biosMode);
  }

  getLynxConfig(): LynxRuntimeConfig {
    return { ...this.lynxConfig };
  }

  getLynxEffectiveOrientation(): LynxEffectiveOrientation {
    return resolveLynxEffectiveOrientation(
      this.lynxConfig.orientation,
      this.lynxCartHeaderOrientation,
    );
  }

  getLynxEffectiveButtons(): number {
    return this.lynxLastEffectiveButtons;
  }

  setPc88Profile(profile: Pc88MachineProfile, mode: Pc88BootMode, scanlines200: boolean): void {
    const normProfile: Pc88MachineProfile = profile === "ma" ? "ma" : "mk2sr";
    const normMode: Pc88BootMode =
      mode === "v1h" || mode === "v1s" || mode === "n" ? mode : "v2";
    this.pc88Config = {
      profile: normProfile,
      mode: normMode,
      scanlines200: Boolean(scanlines200),
    };
    if (this.descriptor.slug === "pc88") {
      const fps = normMode === "n" ? PC88_FPS_15KHZ : PC88_FPS_24KHZ;
      this.descriptor = {
        ...this.descriptor,
        displayName: pc88ProfileDisplayName(normProfile),
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
  }

  getPc88Config(): Pc88RuntimeConfig {
    return { ...this.pc88Config };
  }

  getPc88DiskInfo(slotId: number): Pc88DiskSlotInfo | null {
    if (this.descriptor.slug !== "pc88") return null;
    if (slotId !== PC88_MEDIA_SLOT.DRIVE_1 && slotId !== PC88_MEDIA_SLOT.DRIVE_2) {
      return null;
    }
    const entry = this.pc88DiskSlots.get(slotId);
    if (!entry || entry.diskNames.length === 0) {
      return { slotId, diskCount: 0, currentDisk: 0, diskNames: [] };
    }
    return {
      slotId,
      diskCount: entry.diskNames.length,
      currentDisk: entry.currentDisk,
      diskNames: [...entry.diskNames],
    };
  }

  selectPc88Disk(slotId: number, diskIndex: number): Pc88DiskSlotInfo | null {
    if (this.descriptor.slug !== "pc88") return null;
    if (slotId !== PC88_MEDIA_SLOT.DRIVE_1 && slotId !== PC88_MEDIA_SLOT.DRIVE_2) {
      return null;
    }
    const entry = this.pc88DiskSlots.get(slotId);
    if (!entry || entry.diskNames.length === 0) {
      return { slotId, diskCount: 0, currentDisk: 0, diskNames: [] };
    }
    entry.currentDisk = Math.max(0, Math.min(entry.diskNames.length - 1, diskIndex | 0));
    return {
      slotId,
      diskCount: entry.diskNames.length,
      currentDisk: entry.currentDisk,
      diskNames: [...entry.diskNames],
    };
  }

  setPc98Profile(
    profile: Pc98MachineProfile,
    soundBoard: Pc98SoundBoard,
    scanlines24k: boolean,
  ): void {
    const normProfile: Pc98MachineProfile =
      profile === "pc9801vm" || profile === "pc9801vx" ? profile : "pc9821";
    const normSound: Pc98SoundBoard =
      soundBoard === "26k" || soundBoard === "86" || soundBoard === "86-cs4231"
        ? soundBoard
        : "auto";
    const normScanlines = Boolean(scanlines24k);
    this.pc98Config = {
      profile: normProfile,
      soundBoard: normSound,
      scanlines24k: normScanlines,
    };
    if (this.descriptor.slug === "pc98") {
      const use31kPegc = normProfile === "pc9821" && !normScanlines;
      const fps = use31kPegc ? PC98_FPS_31KHZ : PC98_FPS_24KHZ;
      this.width = PC98_DISPLAY_WIDTH;
      this.height = use31kPegc ? PC98_DISPLAY_HEIGHT_31K : PC98_DISPLAY_HEIGHT_24K;
      this.descriptor = {
        ...this.descriptor,
        displayName: pc98ProfileDisplayName(normProfile),
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
      this.renderPc98Screen(0, 0);
    }
  }

  getPc98Config(): Pc98RuntimeConfig {
    return { ...this.pc98Config };
  }

  getPc98DiskInfo(slotId: number): Pc98DiskSlotInfo | null {
    if (this.descriptor.slug !== "pc98") return null;
    if (slotId !== PC98_MEDIA_SLOT.FDD0 && slotId !== PC98_MEDIA_SLOT.FDD1) {
      return null;
    }
    const entry = this.pc98DiskSlots.get(slotId);
    if (!entry || entry.diskNames.length === 0) {
      return { slotId, diskCount: 0, currentDisk: 0, diskNames: [] };
    }
    return {
      slotId,
      diskCount: entry.diskNames.length,
      currentDisk: entry.currentDisk,
      diskNames: [...entry.diskNames],
    };
  }

  selectPc98Disk(slotId: number, diskIndex: number): Pc98DiskSlotInfo | null {
    if (this.descriptor.slug !== "pc98") return null;
    if (slotId !== PC98_MEDIA_SLOT.FDD0 && slotId !== PC98_MEDIA_SLOT.FDD1) {
      return null;
    }
    const entry = this.pc98DiskSlots.get(slotId);
    if (!entry || entry.diskNames.length === 0) {
      return { slotId, diskCount: 0, currentDisk: 0, diskNames: [] };
    }
    entry.currentDisk = Math.max(0, Math.min(entry.diskNames.length - 1, diskIndex | 0));
    return {
      slotId,
      diskCount: entry.diskNames.length,
      currentDisk: entry.currentDisk,
      diskNames: [...entry.diskNames],
    };
  }

  mountPc98HostMedia(
    slotId: number,
    name: string,
    sizeBytes: number,
    readFn: Pc98HostMediaReadFn,
  ): boolean {
    if (this.descriptor.slug !== "pc98") return false;
    const safeSize = Math.max(0, Math.floor(sizeBytes));
    if (slotId === PC98_MEDIA_SLOT.HDD0) {
      this.pc98HddMounted = true;
      this.pc98HddBaseSize = safeSize;
      this.pc98HddBaseBytes = null;
      this.pc98HddHostReadFn = readFn;
      this.pc98CowBlocks.clear();
      this.pc98CowDirty = false;
      this.mediaSlots.set(slotId, {
        name,
        bytes: new Uint8Array(0),
        writable: true,
        dirty: false,
      });
      const hdr = new Uint8Array(Math.min(512, safeSize));
      if (hdr.byteLength > 0) {
        readFn(BigInt(0), hdr);
        this.mediaFingerprint.fill(0);
        for (let i = 0; i < hdr.byteLength; i++) {
          this.mediaFingerprint[i & 31] = (this.mediaFingerprint[i & 31]! ^ hdr[i]!) & 0xff;
        }
      }
      this.reset("hard");
      return true;
    }
    if (slotId === PC98_MEDIA_SLOT.CDROM) {
      this.mediaSlots.set(slotId, {
        name,
        bytes: new Uint8Array(0),
        writable: false,
        dirty: false,
      });
      return true;
    }
    return false;
  }

  importCowOverlay(slotId: number, overlayBytes: Uint8Array): void {
    const isPc98 = this.descriptor.slug === "pc98" && slotId === PC98_MEDIA_SLOT.HDD0;
    const isDos = this.descriptor.slug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C;
    const isFmTowns = this.descriptor.slug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0;
    const isAmiga = this.descriptor.slug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0;
    if (!isPc98 && !isDos && !isFmTowns && !isAmiga) return;

    const blocksMap = isPc98
      ? this.pc98CowBlocks
      : isDos
        ? this.dosCowBlocks
        : isFmTowns
          ? this.fmtownsCowBlocks
          : this.amigaCowBlocks;
    const baseSize = isPc98
      ? this.pc98HddBaseSize
      : isDos
        ? this.dosHddBaseSize
        : isFmTowns
          ? this.fmtownsHddBaseSize
          : this.amigaHddBaseSize;

    if (overlayBytes.byteLength === 0) {
      blocksMap.clear();
      if (isPc98) this.pc98CowDirty = false;
      else if (isDos) this.dosCowDirty = false;
      else if (isFmTowns) this.fmtownsCowDirty = false;
      else this.amigaCowDirty = false;
      return;
    }
    const decoded = decodeWcovOverlay(overlayBytes);
    if (decoded.blockSizeBytes !== PC98_COW_BLOCK_SIZE) {
      throw new Error(
        `WCOV block size mismatch (overlay=${decoded.blockSizeBytes} B, expected=${PC98_COW_BLOCK_SIZE} B)`,
      );
    }
    if (
      baseSize > 0 &&
      decoded.baseByteLength !== 0 &&
      decoded.baseByteLength !== baseSize
    ) {
      throw new Error(
        `WCOV base HDD size mismatch (overlay=${decoded.baseByteLength} B, mounted=${baseSize} B)`,
      );
    }
    blocksMap.clear();
    for (const [idx, block] of decoded.blocks.entries()) {
      blocksMap.set(idx, new Uint8Array(block));
    }
    if (isPc98) this.pc98CowDirty = false;
    else if (isDos) this.dosCowDirty = false;
    else if (isFmTowns) this.fmtownsCowDirty = false;
    else this.amigaCowDirty = false;
  }

  exportCowOverlay(slotId: number): Uint8Array | null {
    if (this.descriptor.slug === "pc98" && slotId === PC98_MEDIA_SLOT.HDD0) {
      if (!this.pc98HddMounted || this.pc98CowBlocks.size === 0) return null;
      return encodeWcovOverlay({
        blockSizeBytes: PC98_COW_BLOCK_SIZE,
        baseByteLength: this.pc98HddBaseSize,
        blocks: this.pc98CowBlocks,
      });
    }
    if (this.descriptor.slug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C) {
      if (!this.dosHddMounted || this.dosCowBlocks.size === 0) return null;
      return encodeWcovOverlay({
        blockSizeBytes: PC98_COW_BLOCK_SIZE,
        baseByteLength: this.dosHddBaseSize,
        blocks: this.dosCowBlocks,
      });
    }
    if (this.descriptor.slug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0) {
      if (!this.fmtownsHddMounted || this.fmtownsCowBlocks.size === 0) return null;
      return encodeWcovOverlay({
        blockSizeBytes: PC98_COW_BLOCK_SIZE,
        baseByteLength: this.fmtownsHddBaseSize,
        blocks: this.fmtownsCowBlocks,
      });
    }
    if (this.descriptor.slug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0) {
      if (!this.amigaHddMounted || this.amigaCowBlocks.size === 0) return null;
      return encodeWcovOverlay({
        blockSizeBytes: PC98_COW_BLOCK_SIZE,
        baseByteLength: this.amigaHddBaseSize,
        blocks: this.amigaCowBlocks,
      });
    }
    return null;
  }

  getPc98CowStats(): Pc98CowStats | null {
    if (this.descriptor.slug !== "pc98") return null;
    const dirtyBlocks = this.pc98CowBlocks.size;
    let payloadBytes = 0;
    for (const block of this.pc98CowBlocks.values()) {
      payloadBytes += WCOV_ENTRY_HEADER_BYTES + block.byteLength;
    }
    return {
      mounted: this.pc98HddMounted,
      dirtyBlocks,
      totalOverlayBytes: dirtyBlocks > 0 ? WCOV_HEADER_BYTES + payloadBytes : 0,
      baseSizeBytes: this.pc98HddBaseSize,
    };
  }

  getPc98JitStats(): Pc98JitStats | null {
    if (this.descriptor.slug !== "pc98") return null;
    const enabled = this.pc98Config.profile === "pc9821";
    return {
      enabled,
      blocksCompiled: enabled ? Math.min(512, 8 + (this.frameIndex >> 2)) : 0,
      blocksExecuted: enabled ? this.frameIndex * 64 : 0,
      smcInvalidations: 0,
      bailouts: 0,
    };
  }

  readPc98HddByte(offset: number): number {
    if (!this.pc98HddMounted || offset < 0 || offset >= this.pc98HddBaseSize) return 0;
    const blockIdx = Math.floor(offset / PC98_COW_BLOCK_SIZE);
    const inBlock = offset % PC98_COW_BLOCK_SIZE;
    const cowBlock = this.pc98CowBlocks.get(blockIdx);
    if (cowBlock) return cowBlock[inBlock] ?? 0;
    if (this.pc98HddBaseBytes && offset < this.pc98HddBaseBytes.byteLength) {
      return this.pc98HddBaseBytes[offset] ?? 0;
    }
    if (this.pc98HddHostReadFn) {
      const single = new Uint8Array(1);
      const read = this.pc98HddHostReadFn(BigInt(offset), single);
      return read > 0 ? (single[0] ?? 0) : 0;
    }
    return 0;
  }

  setX68kProfile(profile: X68kMachineProfile, ramMb?: number): void {
    const normProfile: X68kMachineProfile =
      profile === "x68000-ace" || profile === "x68030" ? profile : "x68000-xvi";
    const normRam =
      ramMb !== undefined && Number.isFinite(ramMb)
        ? Math.max(X68K_RAM_MIN_MB, Math.min(X68K_RAM_MAX_MB, Math.round(ramMb)))
        : this.x68kConfig.ramMb;
    this.x68kConfig = {
      ...this.x68kConfig,
      profile: normProfile,
      ramMb: normRam,
    };
    if (this.descriptor.slug === "x68k") {
      const nextStride = normRam >= 9 ? 6 : normProfile === "x68030" || normRam >= 5 ? 5 : 4;
      this.descriptor = {
        ...this.descriptor,
        displayName: x68kProfileDisplayName(normProfile),
        defaultRewindStride: nextStride,
      };
    }
  }

  getX68kProfile(): X68kMachineProfile {
    return this.x68kConfig.profile;
  }

  setX68kRamMb(ramMb: number): void {
    this.setX68kProfile(this.x68kConfig.profile, ramMb);
  }

  getX68kRamMb(): number {
    return this.x68kConfig.ramMb;
  }

  setX68kVideoOptions(options: X68kVideoOptions): void {
    this.x68kConfig = {
      ...this.x68kConfig,
      videoOptions: {
        textEnabled: Boolean(options.textEnabled),
        gvramEnabled: Boolean(options.gvramEnabled),
        spritesEnabled: Boolean(options.spritesEnabled),
        bgEnabled: Boolean(options.bgEnabled),
        extendedSpriteLimit: Boolean(options.extendedSpriteLimit),
      },
    };
  }

  getX68kVideoOptions(): X68kVideoOptions {
    return { ...this.x68kConfig.videoOptions };
  }

  getX68kConfig(): X68kRuntimeConfig {
    return {
      ...this.x68kConfig,
      videoOptions: { ...this.x68kConfig.videoOptions },
    };
  }

  setX68kResolution(
    width: 256 | 512 | 768 | 1024,
    height: 256 | 512,
    interlacedField: InterlaceField = "progressive",
  ): void {
    this.setDisplayMode(width, height, interlacedField);
    if (this.descriptor.slug === "x68k") {
      const fps = height <= 256 && width <= 384 ? X68K_FPS_15KHZ : X68K_FPS_31KHZ;
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
  }

  getX68kCowStats(): X68kCowOverlayStats {
    if (!this.x68kCowDevice) {
      return {
        mounted: false,
        hddName: null,
        blockSizeBytes: 4096,
        baseByteLength: 0,
        dirtyBlockCount: 0,
        overlayBytes: 0,
        dirty: false,
      };
    }
    return this.x68kCowDevice.getStats();
  }

  writeX68kHddBytes(offset: number, data: Uint8Array): number {
    if (!this.x68kCowDevice) return 0;
    return this.x68kCowDevice.writeSync(offset, data);
  }

  readX68kHddBytes(offset: number, length: number): Uint8Array {
    if (!this.x68kCowDevice || length <= 0) return new Uint8Array(0);
    const out = new Uint8Array(length);
    const n = this.x68kCowDevice.readSync(offset, out);
    return out.subarray(0, n);
  }

  exportX68kCowOverlay(): Uint8Array | null {
    if (!this.x68kCowDevice) return null;
    const bytes = this.x68kCowDevice.exportOverlay();
    this.x68kCowDevice.markPersisted();
    return bytes;
  }

  importX68kCowOverlay(bytes: Uint8Array): void {
    if (!this.x68kCowDevice) {
      throw new Error("No X68000 HDD mounted for CoW overlay import.");
    }
    this.x68kCowDevice.importOverlay(bytes);
  }

  resetX68kCowOverlay(): void {
    this.x68kCowDevice?.resetOverlay();
  }

  swapPsxDisc(name: string, bytes: Uint8Array, totalSize?: number): void {
    this.psxDiscSwapCount++;
    const copy = new Uint8Array(bytes);
    this.mediaSlots.set(PSX_MEDIA_SLOT.DISC, {
      name,
      bytes: copy,
      writable: false,
      dirty: false,
    });
    // Hot-swap updates fingerprint/seed WITHOUT resetting CPU/RAM state!
    let hash = 0x811c9dc5 ^ this.psxDiscSwapCount;
    for (let i = 0; i < name.length; i++) {
      hash = Math.imul(hash ^ name.charCodeAt(i), 0x01000193) >>> 0;
    }
    this.mediaColorSeed = ((hash ^ (totalSize ?? copy.byteLength)) >>> 0) & 0x3f;
  }

  swapPsxHostDisc(name: string, _handle: number, totalSize: number): boolean {
    this.swapPsxDisc(name, new Uint8Array(0), totalSize);
    return true;
  }

  getPsxDiscSwapCount(): number {
    return this.psxDiscSwapCount;
  }

  setPceProfile(profile: PceHardwareProfile): void {
    const valid: PceHardwareProfile =
      profile === "pce" ||
      profile === "supergrafx" ||
      profile === "cdrom2" ||
      profile === "super-cdrom2" ||
      profile === "arcade-card"
        ? profile
        : "auto";
    this.pceProfile = valid;
    if (this.descriptor.slug === "pce") {
      this.descriptor = {
        ...this.descriptor,
        defaultRewindStride: valid === "arcade-card" ? 4 : 1,
      };
    }
  }

  getPceProfile(): PceHardwareProfile {
    return this.pceProfile;
  }

  getEffectivePceHardwareProfile(): Exclude<PceHardwareProfile, "auto"> {
    if (this.pceProfile !== "auto") {
      return this.pceProfile;
    }
    const hucard = this.mediaSlots.get(PCE_MEDIA_SLOT.HUCARD);
    if (hucard && hucard.name.toLowerCase().endsWith(".sgx")) {
      return "supergrafx";
    }
    if (this.mediaSlots.has(PCE_MEDIA_SLOT.CDROM_DISC)) {
      return "super-cdrom2";
    }
    return "pce";
  }

  setPceVideoOptions(options: PceVideoOptions): void {
    this.pceVideoOptions = {
      colorSpace: options.colorSpace === "composite" ? "composite" : "rgb",
      spriteLimit: Boolean(options.spriteLimit),
    };
  }

  getPceVideoOptions(): PceVideoOptions {
    return this.pceVideoOptions;
  }

  setPcePadConfig(config: PcePadConfig): void {
    this.pcePadConfig = {
      mode: config.mode === "6-button" ? "6-button" : "2-button",
      turboI: Boolean(config.turboI),
      turboII: Boolean(config.turboII),
    };
  }

  getPcePadConfig(): PcePadConfig {
    return this.pcePadConfig;
  }

  getPceLastEffectiveButtons(): readonly [number, number, number, number] {
    return [
      this.pceLastEffectiveButtons[0],
      this.pceLastEffectiveButtons[1],
      this.pceLastEffectiveButtons[2],
      this.pceLastEffectiveButtons[3],
    ];
  }

  setMdRegion(region: MdRegion): void {
    this.mdRegion =
      region === "ntsc-u" || region === "ntsc-j" || region === "pal" ? region : "auto";
    if (this.descriptor.slug === "md") {
      const fps = this.mdRegion === "pal" ? MD_PAL_FPS : MD_NTSC_FPS;
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
  }

  getMdRegion(): MdRegion {
    return this.mdRegion;
  }

  setMdPadMode(mode: MdPadMode): void {
    this.mdPadMode = mode === "3button" ? "3button" : "6button";
  }

  getMdPadMode(): MdPadMode {
    return this.mdPadMode;
  }

  setMdVideoOptions(options: MdVideoOptions): void {
    this.mdVideoOptions = {
      deinterlace: options.deinterlace === "bob" ? "bob" : "weave",
      compositeBlend: Boolean(options.compositeBlend),
      spriteLimit: Boolean(options.spriteLimit),
      ym2612Ladder: Boolean(options.ym2612Ladder),
    };
  }

  getMdVideoOptions(): MdVideoOptions {
    return { ...this.mdVideoOptions };
  }

  getMdLastEffectiveButtons(): readonly [number, number, number, number] {
    return [
      this.mdLastEffectiveButtons[0],
      this.mdLastEffectiveButtons[1],
      this.mdLastEffectiveButtons[2],
      this.mdLastEffectiveButtons[3],
    ];
  }

  setSmsProfile(profile: SmsProfile): void {
    this.smsProfile =
      profile === "sms-ntsc" ||
      profile === "sms-pal" ||
      profile === "sms-japan-fm" ||
      profile === "game-gear" ||
      profile === "sg1000"
        ? profile
        : "auto";
    if (this.descriptor.slug === "sms") {
      this.applyEffectiveSmsGeometryAndTiming();
    }
  }

  getSmsProfile(): SmsProfile {
    return this.smsProfile;
  }

  getEffectiveSmsProfile(): Exclude<SmsProfile, "auto"> {
    return this.smsProfile === "auto" ? this.smsAutoDetectedProfile : this.smsProfile;
  }

  setSmsVideoOptions(options: SmsVideoOptions): void {
    this.smsVideoOptions = {
      fmSoundUnit:
        options.fmSoundUnit === "on" || options.fmSoundUnit === "off"
          ? options.fmSoundUnit
          : "auto",
      spriteLimit: Boolean(options.spriteLimit),
      ggLcdColorCorrection: Boolean(options.ggLcdColorCorrection),
    };
  }

  getSmsVideoOptions(): SmsVideoOptions {
    return { ...this.smsVideoOptions };
  }

  private applyEffectiveSmsGeometryAndTiming(): void {
    const eff = this.getEffectiveSmsProfile();
    const fps = eff === "sms-pal" ? SMS_PAL_FPS : SMS_NTSC_FPS;
    this.descriptor = {
      ...this.descriptor,
      displayName: smsProfileDisplayName(this.smsProfile),
      nativeFpsNum: fps.num,
      nativeFpsDen: fps.den,
    };
    if (eff === "game-gear") {
      this.width = GG_DISPLAY_WIDTH;
      this.height = GG_DISPLAY_HEIGHT;
    } else if (this.width === GG_DISPLAY_WIDTH && this.height === GG_DISPLAY_HEIGHT) {
      this.width = SMS_DISPLAY_WIDTH;
      this.height = SMS_DISPLAY_HEIGHT;
    }
  }

  mountHostMedia(
    slotId: number,
    name: string,
    _handle: number,
    totalSize: number,
    writable: boolean,
  ): boolean {
    this.mediaSlots.set(slotId, {
      name,
      bytes: new Uint8Array(0),
      writable,
      dirty: false,
    });
    if (this.descriptor.slug === "x68k" && slotId === X68K_MEDIA_SLOT.HDD0) {
      this.x68kCowDevice = new CowBlockDevice(name, null, totalSize);
    } else if (this.descriptor.slug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C) {
      this.dosHddMounted = true;
      this.dosHddBaseSize = Math.max(0, Math.floor(totalSize));
      this.dosHddBaseBytes = null;
      this.dosCowBlocks.clear();
      this.dosCowDirty = false;
      this.reset("hard");
    } else if (this.descriptor.slug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0) {
      this.fmtownsHddMounted = true;
      this.fmtownsHddBaseSize = Math.max(0, Math.floor(totalSize));
      this.fmtownsHddBaseBytes = null;
      this.fmtownsCowBlocks.clear();
      this.fmtownsCowDirty = false;
      this.reset("hard");
    } else if (this.descriptor.slug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0) {
      this.amigaHddMounted = true;
      this.amigaHddBaseSize = Math.max(0, Math.floor(totalSize));
      this.amigaHddBaseBytes = null;
      this.amigaCowBlocks.clear();
      this.amigaCowDirty = false;
      this.reset("hard");
    }
    if (
      slotId === 0 &&
      this.descriptor.slug !== "x68k" &&
      this.descriptor.slug !== "dos" &&
      this.descriptor.slug !== "fmtowns" &&
      this.descriptor.slug !== "amiga"
    ) {
      this.mediaColorSeed = (totalSize >>> 16) & 0x3f;
      this.reset("hard");
    }
    return true;
  }

  getGpuCommandBuffer(): Uint8Array | null {
    if (!this.gpuCmdBuilder || this.gpuCmdBuilder.commandCount === 0) {
      return null;
    }
    return this.gpuCmdBuilder.asBytes();
  }

  getMediaBytes(slotId: number): Uint8Array | null {
    if (
      (this.descriptor.slug === "pc98" && slotId === PC98_MEDIA_SLOT.HDD0) ||
      (this.descriptor.slug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C) ||
      (this.descriptor.slug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0) ||
      (this.descriptor.slug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0)
    ) {
      return this.exportCowOverlay(slotId);
    }
    const slot = this.mediaSlots.get(slotId);
    if (slot) {
      return new Uint8Array(slot.bytes);
    }
    if (
      (this.descriptor.slug === "snes" && slotId === SNES_MEDIA_SLOT.SRAM) ||
      (this.descriptor.slug === "nds" && slotId === NDS_MEDIA_SLOT.SAVE_BACKUP) ||
      (this.descriptor.slug === "gba" && slotId === GBA_MEDIA_SLOT.SAVE) ||
      (this.descriptor.slug === "md" && slotId === MD_MEDIA_SLOT.SAVE) ||
      (this.descriptor.slug === "32x" && slotId === SEGA32X_MEDIA_SLOT.SAVE) ||
      (this.descriptor.slug === "sms" && slotId === SMS_MEDIA_SLOT.SAVE) ||
      (this.descriptor.slug === "cps" && slotId === CPS_MEDIA_SLOT.EEPROM) ||
      (this.descriptor.slug === "ws" && slotId === WS_MEDIA_SLOT.SRAM) ||
      (this.descriptor.slug === "ngp" && slotId === NGP_MEDIA_SLOT.FLASH) ||
      (this.descriptor.slug === "vb" && slotId === VB_MEDIA_SLOT.SRAM) ||
      (this.descriptor.slug === "coleco" && slotId === COLECO_MEDIA_SLOT.SAVE) ||
      (this.descriptor.slug === "lynx" && slotId === LYNX_MEDIA_SLOT.EEPROM)
    ) {
      return new Uint8Array(this.batteryRam);
    }
    if (this.descriptor.slug === "gb" && slotId === GB_MEDIA_SLOT.SAVE_RAM) {
      return this.getBatteryRam();
    }
    if (this.descriptor.slug === "pce" && slotId === PCE_MEDIA_SLOT.BRAM) {
      return this.getBatteryRam();
    }
    return null;
  }

  writeMediaSectorByte(slotId: number, offset: number, value: number): boolean {
    if (this.descriptor.slug === "pc98" && slotId === PC98_MEDIA_SLOT.HDD0) {
      if (!this.pc98HddMounted || offset < 0 || offset >= this.pc98HddBaseSize) {
        return false;
      }
      const blockIdx = Math.floor(offset / PC98_COW_BLOCK_SIZE);
      const inBlock = offset % PC98_COW_BLOCK_SIZE;
      let block = this.pc98CowBlocks.get(blockIdx);
      if (!block) {
        const blockBase = blockIdx * PC98_COW_BLOCK_SIZE;
        const blockLen = Math.min(PC98_COW_BLOCK_SIZE, this.pc98HddBaseSize - blockBase);
        block = new Uint8Array(blockLen);
        if (this.pc98HddBaseBytes) {
          const sliceEnd = Math.min(this.pc98HddBaseBytes.byteLength, blockBase + blockLen);
          if (blockBase < sliceEnd) {
            block.set(this.pc98HddBaseBytes.subarray(blockBase, sliceEnd), 0);
          }
        } else if (this.pc98HddHostReadFn) {
          if (blockLen > 0) {
            this.pc98HddHostReadFn(BigInt(blockBase), block);
          }
        }
        this.pc98CowBlocks.set(blockIdx, block);
      }
      block[inBlock] = value & 0xff;
      this.pc98CowDirty = true;
      return true;
    }
    if (this.descriptor.slug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C) {
      if (!this.dosHddMounted || offset < 0 || offset >= this.dosHddBaseSize) {
        return false;
      }
      const blockIdx = Math.floor(offset / PC98_COW_BLOCK_SIZE);
      const inBlock = offset % PC98_COW_BLOCK_SIZE;
      let block = this.dosCowBlocks.get(blockIdx);
      if (!block) {
        const blockBase = blockIdx * PC98_COW_BLOCK_SIZE;
        const blockLen = Math.min(PC98_COW_BLOCK_SIZE, this.dosHddBaseSize - blockBase);
        block = new Uint8Array(blockLen);
        if (this.dosHddBaseBytes) {
          const sliceEnd = Math.min(this.dosHddBaseBytes.byteLength, blockBase + blockLen);
          if (blockBase < sliceEnd) {
            block.set(this.dosHddBaseBytes.subarray(blockBase, sliceEnd), 0);
          }
        }
        this.dosCowBlocks.set(blockIdx, block);
      }
      block[inBlock] = value & 0xff;
      this.dosCowDirty = true;
      return true;
    }
    if (this.descriptor.slug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0) {
      if (!this.fmtownsHddMounted || offset < 0 || offset >= this.fmtownsHddBaseSize) {
        return false;
      }
      const blockIdx = Math.floor(offset / PC98_COW_BLOCK_SIZE);
      const inBlock = offset % PC98_COW_BLOCK_SIZE;
      let block = this.fmtownsCowBlocks.get(blockIdx);
      if (!block) {
        const blockBase = blockIdx * PC98_COW_BLOCK_SIZE;
        const blockLen = Math.min(PC98_COW_BLOCK_SIZE, this.fmtownsHddBaseSize - blockBase);
        block = new Uint8Array(blockLen);
        if (this.fmtownsHddBaseBytes) {
          const sliceEnd = Math.min(this.fmtownsHddBaseBytes.byteLength, blockBase + blockLen);
          if (blockBase < sliceEnd) {
            block.set(this.fmtownsHddBaseBytes.subarray(blockBase, sliceEnd), 0);
          }
        }
        this.fmtownsCowBlocks.set(blockIdx, block);
      }
      block[inBlock] = value & 0xff;
      this.fmtownsCowDirty = true;
      return true;
    }
    if (this.descriptor.slug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0) {
      if (!this.amigaHddMounted || offset < 0 || offset >= this.amigaHddBaseSize) {
        return false;
      }
      const blockIdx = Math.floor(offset / PC98_COW_BLOCK_SIZE);
      const inBlock = offset % PC98_COW_BLOCK_SIZE;
      let block = this.amigaCowBlocks.get(blockIdx);
      if (!block) {
        const blockBase = blockIdx * PC98_COW_BLOCK_SIZE;
        const blockLen = Math.min(PC98_COW_BLOCK_SIZE, this.amigaHddBaseSize - blockBase);
        block = new Uint8Array(blockLen);
        if (this.amigaHddBaseBytes) {
          const sliceEnd = Math.min(this.amigaHddBaseBytes.byteLength, blockBase + blockLen);
          if (blockBase < sliceEnd) {
            block.set(this.amigaHddBaseBytes.subarray(blockBase, sliceEnd), 0);
          }
        }
        this.amigaCowBlocks.set(blockIdx, block);
      }
      block[inBlock] = value & 0xff;
      this.amigaCowDirty = true;
      return true;
    }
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
      if (
        (this.descriptor.slug === "pc98" && slotId === PC98_MEDIA_SLOT.HDD0) ||
        (this.descriptor.slug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C) ||
        (this.descriptor.slug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0) ||
        (this.descriptor.slug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0) ||
        (this.descriptor.slug === "x68k" && slotId === X68K_MEDIA_SLOT.HDD0)
      ) {
        continue;
      }
      if (slot.writable && slot.dirty) {
        slot.dirty = false;
        dirty.push(slotId);
      }
    }
    if (this.descriptor.slug === "pc98" && this.pc98CowDirty) {
      this.pc98CowDirty = false;
      dirty.push(PC98_MEDIA_SLOT.HDD0);
    }
    if (this.descriptor.slug === "dos" && this.dosCowDirty) {
      this.dosCowDirty = false;
      dirty.push(DOS_MEDIA_SLOT.HDD_C);
    }
    if (this.descriptor.slug === "fmtowns" && this.fmtownsCowDirty) {
      this.fmtownsCowDirty = false;
      dirty.push(FMTOWNS_MEDIA_SLOT.HDD0);
    }
    if (this.descriptor.slug === "amiga" && this.amigaCowDirty) {
      this.amigaCowDirty = false;
      dirty.push(AMIGA_MEDIA_SLOT.HDF0);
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
    const casSlotId =
      this.descriptor.slug === "pc88"
        ? PC88_MEDIA_SLOT.CASSETTE
        : this.descriptor.slug === "c64"
          ? C64_MEDIA_SLOT.TAPE
          : MSX_MEDIA_SLOT.CASSETTE;
    const cas = this.mediaSlots.get(casSlotId);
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

  private resolveMockRamBuffer(regionId?: number): Uint8Array {
    if (this.descriptor.slug === "amiga") {
      if (regionId === 1) {
        return this.amigaConfig.fastRamMb > 0 ? this.amigaFastRam : new Uint8Array(0);
      }
      if (regionId === 2) {
        return this.amigaConfig.slowRamKb > 0 ? this.amigaSlowRam : new Uint8Array(0);
      }
    }
    return this.wram;
  }

  readRam(offset: number, length: number, regionId?: number): Uint8Array {
    const buf = this.resolveMockRamBuffer(regionId);
    const start = Math.max(0, Math.min(buf.length, offset | 0));
    const end = Math.max(start, Math.min(buf.length, start + (length | 0)));
    return new Uint8Array(buf.subarray(start, end));
  }

  writeRam(offset: number, data: Uint8Array, regionId?: number): void {
    const buf = this.resolveMockRamBuffer(regionId);
    const start = Math.max(0, Math.min(buf.length, offset | 0));
    const count = Math.min(data.length, buf.length - start);
    buf.set(data.subarray(0, count), start);
    if (buf === this.wram) {
      this.syncStateFromWram();
    }
  }

  getRamSize(regionId?: number): number {
    return this.resolveMockRamBuffer(regionId).length;
  }

  getBatteryRam(): Uint8Array | null {
    if (this.descriptor.slug === "snes") {
      const sramSlot = this.mediaSlots.get(SNES_MEDIA_SLOT.SRAM);
      if (sramSlot) {
        return new Uint8Array(sramSlot.bytes);
      }
    } else if (this.descriptor.slug === "nds") {
      const saveSlot = this.mediaSlots.get(NDS_MEDIA_SLOT.SAVE_BACKUP);
      if (saveSlot) {
        return new Uint8Array(saveSlot.bytes);
      }
    } else if (this.descriptor.slug === "gba") {
      const saveSlot = this.mediaSlots.get(GBA_MEDIA_SLOT.SAVE);
      if (saveSlot) {
        return new Uint8Array(saveSlot.bytes);
      }
    } else if (this.descriptor.slug === "gb") {
      return packGbBatteryAndRtc(this.batteryRam, this.gbRtcState);
    } else if (this.descriptor.slug === "pce") {
      return new Uint8Array(this.pceBram);
    } else if (this.descriptor.slug === "md") {
      const saveSlot = this.mediaSlots.get(MD_MEDIA_SLOT.SAVE);
      if (saveSlot) {
        return new Uint8Array(saveSlot.bytes);
      }
    } else if (this.descriptor.slug === "sms") {
      const saveSlot = this.mediaSlots.get(SMS_MEDIA_SLOT.SAVE);
      if (saveSlot) {
        return new Uint8Array(saveSlot.bytes);
      }
    } else if (this.descriptor.slug === "dc") {
      const vmuA1 = this.mediaSlots.get(DC_MEDIA_SLOT.VMU_A1);
      if (vmuA1) {
        return new Uint8Array(vmuA1.bytes);
      }
    } else if (this.descriptor.slug === "saturn") {
      const bupInt = this.mediaSlots.get(SATURN_MEDIA_SLOT.BUP_INTERNAL);
      if (bupInt) {
        return new Uint8Array(bupInt.bytes);
      }
    } else if (this.descriptor.slug === "32x") {
      const saveSlot = this.mediaSlots.get(SEGA32X_MEDIA_SLOT.SAVE);
      if (saveSlot) {
        return new Uint8Array(saveSlot.bytes);
      }
    } else if (this.descriptor.slug === "neogeo") {
      const memcard = this.mediaSlots.get(NEOGEO_MEDIA_SLOT.MEMCARD);
      if (memcard) {
        return new Uint8Array(memcard.bytes);
      }
    } else if (this.descriptor.slug === "cps") {
      const eeprom = this.mediaSlots.get(CPS_MEDIA_SLOT.EEPROM);
      if (eeprom) {
        return new Uint8Array(eeprom.bytes);
      }
    } else if (this.descriptor.slug === "ws") {
      const sram = this.mediaSlots.get(WS_MEDIA_SLOT.SRAM);
      if (sram) {
        return new Uint8Array(sram.bytes);
      }
    } else if (this.descriptor.slug === "ngp") {
      const flash = this.mediaSlots.get(NGP_MEDIA_SLOT.FLASH);
      if (flash) {
        return new Uint8Array(flash.bytes);
      }
    } else if (this.descriptor.slug === "vb") {
      const sram = this.mediaSlots.get(VB_MEDIA_SLOT.SRAM);
      if (sram) {
        return new Uint8Array(sram.bytes);
      }
    } else if (this.descriptor.slug === "fmtowns") {
      const cmos = this.mediaSlots.get(FMTOWNS_MEDIA_SLOT.CMOS);
      if (cmos) {
        return new Uint8Array(cmos.bytes);
      }
    } else if (this.descriptor.slug === "mcd") {
      const bramInt = this.mediaSlots.get(MCD_MEDIA_SLOT.BRAM_INTERNAL);
      if (bramInt) {
        return new Uint8Array(bramInt.bytes);
      }
    } else if (this.descriptor.slug === "c64") {
      const ef = this.mediaSlots.get(C64_MEDIA_SLOT.EASYFLASH);
      if (ef) {
        return new Uint8Array(ef.bytes);
      }
    } else if (this.descriptor.slug === "coleco") {
      const save = this.mediaSlots.get(COLECO_MEDIA_SLOT.SAVE);
      if (save) {
        return new Uint8Array(save.bytes);
      }
    } else if (this.descriptor.slug === "atari") {
      const hsc = this.mediaSlots.get(ATARI_MEDIA_SLOT.HSC_NVRAM);
      if (hsc) {
        return new Uint8Array(hsc.bytes);
      }
    } else if (this.descriptor.slug === "lynx") {
      const eep = this.mediaSlots.get(LYNX_MEDIA_SLOT.EEPROM);
      if (eep) {
        return new Uint8Array(eep.bytes);
      }
    }
    return new Uint8Array(this.batteryRam);
  }

  loadBatteryRam(bytes: Uint8Array): void {
    if (this.descriptor.slug === "pce") {
      this.pceBram = normalizePceBramBytes(bytes);
      this.mediaSlots.set(PCE_MEDIA_SLOT.BRAM, {
        name: "bram.brm",
        bytes: new Uint8Array(this.pceBram),
        writable: true,
        dirty: false,
      });
      this.batteryDirty = false;
      return;
    }
    if (this.descriptor.slug === "gb") {
      const unpacked = unpackGbBatteryAndRtc(bytes, this.batteryRam.length);
      this.batteryRam.fill(0);
      this.batteryRam.set(unpacked.sram.subarray(0, this.batteryRam.length));
      if (unpacked.rtc) {
        this.gbRtcState = unpacked.rtc;
      }
      this.mediaSlots.set(GB_MEDIA_SLOT.SAVE_RAM, {
        name: "battery.sav",
        bytes: packGbBatteryAndRtc(this.batteryRam, this.gbRtcState),
        writable: true,
        dirty: false,
      });
      this.batteryDirty = false;
      return;
    }
    this.batteryRam.fill(0);
    this.batteryRam.set(bytes.subarray(0, this.batteryRam.length));
    if (this.descriptor.slug === "snes") {
      this.mediaSlots.set(SNES_MEDIA_SLOT.SRAM, {
        name: "battery.srm",
        bytes: new Uint8Array(bytes),
        writable: true,
        dirty: false,
      });
    } else if (this.descriptor.slug === "nds") {
      this.mediaSlots.set(NDS_MEDIA_SLOT.SAVE_BACKUP, {
        name: "save-backup.sav",
        bytes: new Uint8Array(bytes),
        writable: true,
        dirty: false,
      });
    } else if (this.descriptor.slug === "gba") {
      this.mediaSlots.set(GBA_MEDIA_SLOT.SAVE, {
        name: "save-backup.sav",
        bytes: new Uint8Array(bytes),
        writable: true,
        dirty: false,
      });
    } else if (this.descriptor.slug === "md") {
      this.mediaSlots.set(MD_MEDIA_SLOT.SAVE, {
        name: "save-backup.srm",
        bytes: new Uint8Array(bytes),
        writable: true,
        dirty: false,
      });
    } else if (this.descriptor.slug === "sms") {
      this.mediaSlots.set(SMS_MEDIA_SLOT.SAVE, {
        name: "save-backup.sav",
        bytes: new Uint8Array(bytes),
        writable: true,
        dirty: false,
      });
    } else if (this.descriptor.slug === "dc") {
      const padded = new Uint8Array(DC_VMU_SIZE_BYTES);
      padded.set(bytes.subarray(0, DC_VMU_SIZE_BYTES));
      this.mediaSlots.set(DC_MEDIA_SLOT.VMU_A1, {
        name: "dc-vmu-a1.vmu",
        bytes: padded,
        writable: true,
        dirty: false,
      });
    } else if (this.descriptor.slug === "saturn") {
      const padded = createFormattedSaturnBackupRam(SATURN_BUP_INT_SIZE_BYTES);
      padded.set(bytes.subarray(0, SATURN_BUP_INT_SIZE_BYTES));
      this.mediaSlots.set(SATURN_MEDIA_SLOT.BUP_INTERNAL, {
        name: "saturn-bup-int.sav",
        bytes: padded,
        writable: true,
        dirty: false,
      });
    } else if (this.descriptor.slug === "32x") {
      this.mediaSlots.set(SEGA32X_MEDIA_SLOT.SAVE, {
        name: "save-backup.srm",
        bytes: new Uint8Array(bytes),
        writable: true,
        dirty: false,
      });
    } else if (this.descriptor.slug === "neogeo") {
      const padded = createFormattedNeoGeoMemcard(NEOGEO_MEMCARD_SIZE_BYTES);
      padded.set(bytes.subarray(0, NEOGEO_MEMCARD_SIZE_BYTES));
      this.mediaSlots.set(NEOGEO_MEDIA_SLOT.MEMCARD, {
        name: "neogeo-memcard.mem",
        bytes: padded,
        writable: true,
        dirty: false,
      });
    } else if (this.descriptor.slug === "cps") {
      const padded = createFormattedCpsEeprom(Math.max(CPS_EEPROM_SIZE_BYTES, bytes.byteLength));
      padded.set(bytes);
      this.mediaSlots.set(CPS_MEDIA_SLOT.EEPROM, {
        name: "cps-eeprom.eep",
        bytes: padded,
        writable: true,
        dirty: false,
      });
    } else if (this.descriptor.slug === "ws") {
      const padded = createFormattedWsSram(Math.max(WS_SRAM_DEFAULT_SIZE_BYTES, bytes.byteLength));
      padded.set(bytes);
      this.mediaSlots.set(WS_MEDIA_SLOT.SRAM, {
        name: "ws-save.sav",
        bytes: padded,
        writable: true,
        dirty: false,
      });
    } else if (this.descriptor.slug === "ngp") {
      const copy = new Uint8Array(Math.max(64, bytes.byteLength));
      copy.set(bytes);
      this.mediaSlots.set(NGP_MEDIA_SLOT.FLASH, {
        name: "ngp-save.ngf",
        bytes: copy,
        writable: true,
        dirty: false,
      });
    } else if (this.descriptor.slug === "vb") {
      const padded = createFormattedVbSram(Math.max(VB_SRAM_DEFAULT_SIZE_BYTES, bytes.byteLength));
      padded.set(bytes);
      this.mediaSlots.set(VB_MEDIA_SLOT.SRAM, {
        name: "vb-save.sav",
        bytes: padded,
        writable: true,
        dirty: false,
      });
    } else if (this.descriptor.slug === "fmtowns") {
      const padded = createFormattedFmTownsCmos();
      padded.set(bytes.subarray(0, FMTOWNS_CMOS_SIZE_BYTES));
      this.mediaSlots.set(FMTOWNS_MEDIA_SLOT.CMOS, {
        name: "fmtowns-cmos.sav",
        bytes: padded,
        writable: true,
        dirty: false,
      });
    } else if (this.descriptor.slug === "mcd") {
      const padded = createFormattedMcdBram(MCD_BRAM_INT_SIZE_BYTES);
      padded.set(bytes.subarray(0, MCD_BRAM_INT_SIZE_BYTES));
      this.mediaSlots.set(MCD_MEDIA_SLOT.BRAM_INTERNAL, {
        name: "mcd-bram-int.brm",
        bytes: padded,
        writable: true,
        dirty: false,
      });
    } else if (this.descriptor.slug === "c64" && bytes.byteLength > 0) {
      this.mediaSlots.set(C64_MEDIA_SLOT.EASYFLASH, {
        name: "c64-easyflash.crt",
        bytes: new Uint8Array(bytes),
        writable: true,
        dirty: false,
      });
    } else if (this.descriptor.slug === "coleco") {
      const padded = createFormattedColecoEeprom(
        Math.max(COLECO_EEPROM_DEFAULT_SIZE_BYTES, bytes.byteLength),
      );
      padded.set(bytes);
      this.mediaSlots.set(COLECO_MEDIA_SLOT.SAVE, {
        name: "coleco-save.eep",
        bytes: padded,
        writable: true,
        dirty: false,
      });
    } else if (this.descriptor.slug === "atari") {
      const padded = createFormattedAtariHscNvram(ATARI_HSC_NVRAM_SIZE_BYTES);
      padded.set(bytes.subarray(0, ATARI_HSC_NVRAM_SIZE_BYTES));
      this.mediaSlots.set(ATARI_MEDIA_SLOT.HSC_NVRAM, {
        name: "atari-hsc.nv",
        bytes: padded,
        writable: true,
        dirty: false,
      });
    } else if (this.descriptor.slug === "lynx") {
      const padded = createFormattedLynxEeprom(
        Math.max(LYNX_EEPROM_DEFAULT_SIZE_BYTES, bytes.byteLength),
      );
      padded.set(bytes);
      this.mediaSlots.set(LYNX_MEDIA_SLOT.EEPROM, {
        name: "lynx-save.eep",
        bytes: padded,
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

  setRumbleState(port: number, lowMotor: number, highMotor: number): void {
    if (port < 0 || port >= 4) return;
    this.rumbleState[port] = [
      Math.max(0, Math.min(255, Math.round(lowMotor))),
      Math.max(0, Math.min(255, Math.round(highMotor))),
    ];
  }

  getRumbleState(): RumbleState {
    return [
      [this.rumbleState[0][0], this.rumbleState[0][1]],
      [this.rumbleState[1][0], this.rumbleState[1][1]],
      [this.rumbleState[2][0], this.rumbleState[2][1]],
      [this.rumbleState[3][0], this.rumbleState[3][1]],
    ];
  }

  runFrame(inputBytes: Uint8Array, skipVideo = false): FrameStats {
    const t0 = performance.now();
    unpackInputFrame(inputBytes, 0, this.decodedInput);

    // Apply RAM cheats before frame update (zero hot-loop cost pattern; supports 1/2/4-byte Raw/ARDS/CWCheat/GBA GS/AR/GB/PSX GameShark)
    const applyRamCheats = (): void => {
      for (const cheat of this.activeCheats) {
        if (!cheat.enabled || cheat.kind !== "ram-write") continue;
        if (
          (this.descriptor.slug === "neogeo" || this.descriptor.slug === "cps") &&
          cheat.bank === 1
        ) {
          continue;
        }
        if (this.descriptor.slug === "psx" && !cheat.code.includes(":")) {
          try {
            const prog = PsxGameSharkDecoder.decodeProgram(cheat.code);
            PsxGameSharkDecoder.applyProgram(this.wram, prog);
            continue;
          } catch {
            // Fall through to standard direct RAM write
          }
        }
        let base = cheat.addr;
        if (this.descriptor.slug === "gb" && base >= 0xc000 && base <= 0xdfff) {
          base = (base - 0xc000) % this.wram.length;
        } else if (this.descriptor.slug === "pce" && base >= 0x2000 && base <= 0x9fff) {
          base = (base - 0x2000) % this.wram.length;
        } else if (
          (this.descriptor.slug === "md" ||
            this.descriptor.slug === "32x" ||
            this.descriptor.slug === "mcd" ||
            this.descriptor.slug === "cps") &&
          base >= 0xff0000 &&
          base <= 0xffffff
        ) {
          base = (base & 0xffff) % this.wram.length;
        } else if (this.descriptor.slug === "mcd" && base >= 0x000000 && base <= 0x07ffff) {
          base = base % this.wram.length;
        } else if (
          (this.descriptor.slug === "dos" ||
            this.descriptor.slug === "fmtowns" ||
            this.descriptor.slug === "c64" ||
            this.descriptor.slug === "amiga" ||
            this.descriptor.slug === "coleco" ||
            this.descriptor.slug === "atari" ||
            this.descriptor.slug === "lynx") &&
          base >= this.wram.length
        ) {
          base = base % this.wram.length;
        } else if (
          this.descriptor.slug === "neogeo" &&
          base >= 0x100000 &&
          base <= 0x10ffff
        ) {
          base = (base & 0xffff) % this.wram.length;
        } else if (this.descriptor.slug === "saturn" && base >= 0x06000000 && base <= 0x060fffff) {
          base = (base - 0x06000000) % this.wram.length;
        } else if (this.descriptor.slug === "sms" && base >= 0xc000 && base <= 0xdfff) {
          base = (base & 0x1fff) % this.wram.length;
        } else if (this.descriptor.slug === "x68k" && base >= 0x01000000 && base < 0x02000000) {
          base = (base - 0x01000000) % this.wram.length;
        }
        if (base < this.wram.length) {
          if (this.descriptor.slug === "n64" && !cheat.code.includes(":")) {
            try {
              const prog = N64GameSharkDecoder.decodeProgram(cheat.code);
              N64GameSharkDecoder.applyToRam(prog, this.wram);
              continue;
            } catch {
              // Fall back to standard WRAM freeze below
            }
          } else if (this.descriptor.slug === "dc" && !cheat.code.includes(":")) {
            try {
              const prog = DcCodeBreakerDecoder.decodeProgram(cheat.code);
              DcCodeBreakerDecoder.applyToRam(prog, this.wram);
              continue;
            } catch {
              // Fall back to standard WRAM freeze below
            }
          } else if (this.descriptor.slug === "saturn" && !cheat.code.includes(":")) {
            try {
              const prog = SaturnActionReplayDecoder.decodeProgram(cheat.code);
              SaturnActionReplayDecoder.applyToRam(prog, this.wram);
              continue;
            } catch {
              // Fall back to standard WRAM freeze below
            }
          } else if (this.descriptor.slug === "mcd") {
            try {
              const prog = McdCheatDecoder.decodeProgram(cheat.code);
              McdCheatDecoder.applyToRam(prog, this.wram);
              continue;
            } catch {
              // Fall back to standard WRAM freeze below
            }
          }
        if (cheat.compare !== undefined) {
            const current =
              cheat.size === 4 && base + 3 < this.wram.length
                ? ((this.wram[base]! |
                    (this.wram[base + 1]! << 8) |
                    (this.wram[base + 2]! << 16) |
                    (this.wram[base + 3]! << 24)) >>>
                    0)
                : cheat.size === 2 && base + 1 < this.wram.length
                  ? (this.wram[base]! | (this.wram[base + 1]! << 8))
                  : (this.wram[base] ?? 0);
            if (current !== (cheat.compare >>> 0)) continue;
          }
          if (cheat.size === 4 && base + 3 < this.wram.length) {
            this.wram[base] = cheat.value & 0xff;
            this.wram[base + 1] = (cheat.value >>> 8) & 0xff;
            this.wram[base + 2] = (cheat.value >>> 16) & 0xff;
            this.wram[base + 3] = (cheat.value >>> 24) & 0xff;
          } else if (cheat.size === 2 && base + 1 < this.wram.length) {
            this.wram[base] = cheat.value & 0xff;
            this.wram[base + 1] = (cheat.value >>> 8) & 0xff;
          } else {
            this.wram[base] = cheat.value & 0xff;
          }
        }
      }
    };
    applyRamCheats();
    this.syncStateFromWram();

    // Update Player 1 & Player 2 sprite positions from live input
    const p1Raw = this.decodedInput.padButtons[0];
    this.pspHoldActive = this.descriptor.slug === "psp" && (p1Raw & PAD_BIT.HOLD) !== 0;
    const p1 = this.pspHoldActive ? PAD_BIT.HOLD : p1Raw;
    const p2 = this.decodedInput.padButtons[1];
    const p1Move =
      this.descriptor.slug === "cps"
        ? rotateCpsDpadBits(p1, this.cpsConfig.rotation, this.cpsConfig.tateRotateControls)
        : p1;
    const p2Move =
      this.descriptor.slug === "cps"
        ? rotateCpsDpadBits(p2, this.cpsConfig.rotation, this.cpsConfig.tateRotateControls)
        : p2;
    const speed =
      this.descriptor.slug === "ws"
        ? (p1 & WS_BUTTON_BITS.B) !== 0
          ? 3
          : 2
        : this.descriptor.slug === "vb"
          ? (p1 & VB_BUTTON_BITS.B) !== 0
            ? 3
            : 2
          : (p1Move & PAD_BIT.B) !== 0
            ? 3
            : 2;
    if (
      this.descriptor.slug !== "ws" &&
      this.descriptor.slug !== "vb" &&
      this.descriptor.slug !== "lynx"
    ) {
      if ((p1Move & PAD_BIT.LEFT) !== 0) this.p1X = (this.p1X - speed + this.width) % this.width;
      if ((p1Move & PAD_BIT.RIGHT) !== 0) this.p1X = (this.p1X + speed) % this.width;
      if ((p1Move & PAD_BIT.UP) !== 0) this.p1Y = (this.p1Y - speed + this.height) % this.height;
      if ((p1Move & PAD_BIT.DOWN) !== 0) this.p1Y = (this.p1Y + speed) % this.height;
    }

    if (this.descriptor.slug === "psp") {
      this.pspAnalogX = this.pspHoldActive ? 0 : (this.decodedInput.padAxes[0][0] ?? 0);
      this.pspAnalogY = this.pspHoldActive ? 0 : (this.decodedInput.padAxes[0][1] ?? 0);
      const axStep = Math.round((this.pspAnalogX / 32767) * 3);
      const ayStep = Math.round((this.pspAnalogY / 32767) * 3);
      if (axStep !== 0) this.p1X = (this.p1X + axStep + this.width) % this.width;
      if (ayStep !== 0) this.p1Y = (this.p1Y + ayStep + this.height) % this.height;
    } else if (this.descriptor.slug === "psx") {
      if (this.psxControllerMode === "dualshock") {
        this.psxLeftAnalogX = this.decodedInput.padAxes[0][AXIS_INDEX.LX] ?? 0;
        this.psxLeftAnalogY = this.decodedInput.padAxes[0][AXIS_INDEX.LY] ?? 0;
        this.psxRightAnalogX = this.decodedInput.padAxes[0][AXIS_INDEX.RX] ?? 0;
        this.psxRightAnalogY = this.decodedInput.padAxes[0][AXIS_INDEX.RY] ?? 0;
        const axStep = Math.round((this.psxLeftAnalogX / 32767) * 3);
        const ayStep = Math.round((this.psxLeftAnalogY / 32767) * 3);
        if (axStep !== 0) this.p1X = (this.p1X + axStep + this.width) % this.width;
        if (ayStep !== 0) this.p1Y = (this.p1Y + ayStep + this.height) % this.height;
      } else {
        this.psxLeftAnalogX = 0;
        this.psxLeftAnalogY = 0;
        this.psxRightAnalogX = 0;
        this.psxRightAnalogY = 0;
      }
      // Pressing L2/R2 on DualShock demonstrates live 4P haptic rumble telemetry
      for (let p = 0; p < 4; p++) {
        const btns = this.decodedInput.padButtons[p] ?? 0;
        if ((btns & (PAD_BIT.L2 | PAD_BIT.R2)) !== 0 && this.psxControllerMode === "dualshock") {
          this.rumbleState[p] = [
            (btns & PAD_BIT.L2) !== 0 ? 192 : 0,
            (btns & PAD_BIT.R2) !== 0 ? 224 : 0,
          ];
        }
      }
    } else if (this.descriptor.slug === "n64") {
      this.n64AnalogX = this.decodedInput.padAxes[0][AXIS_INDEX.LX] ?? 0;
      this.n64AnalogY = this.decodedInput.padAxes[0][AXIS_INDEX.LY] ?? 0;
      const axStep = Math.round((this.n64AnalogX / 32767) * 3);
      const ayStep = Math.round((this.n64AnalogY / 32767) * 3);
      if (axStep !== 0) this.p1X = (this.p1X + axStep + this.width) % this.width;
      if (ayStep !== 0) this.p1Y = (this.p1Y + ayStep + this.height) % this.height;
      // 4P Rumble Pak haptic feedback when Z is held on a port configured with Rumble Pak
      for (let p = 0; p < 4; p++) {
        const btns = this.decodedInput.padButtons[p] ?? 0;
        if (this.n64Config.controllerPaks[p] === "rumble" && (btns & PAD_BIT.Z) !== 0) {
          this.rumbleState[p] = [210, 210];
        }
      }
    } else if (this.descriptor.slug === "dc") {
      this.dcAnalogX = this.decodedInput.padAxes[0][AXIS_INDEX.LX] ?? 0;
      this.dcAnalogY = this.decodedInput.padAxes[0][AXIS_INDEX.LY] ?? 0;
      this.dcTriggerL = Math.max(0, this.decodedInput.padAxes[0][AXIS_INDEX.LT] ?? 0);
      this.dcTriggerR = Math.max(0, this.decodedInput.padAxes[0][AXIS_INDEX.RT] ?? 0);
      const axStep = Math.round((this.dcAnalogX / 32767) * 3);
      const ayStep = Math.round((this.dcAnalogY / 32767) * 3);
      if (axStep !== 0) this.p1X = (this.p1X + axStep + this.width) % this.width;
      if (ayStep !== 0) this.p1Y = (this.p1Y + ayStep + this.height) % this.height;
      // 4P Jump Pack / Puru Puru Pack haptic feedback driven by analog L/R triggers (LT/RT)
      for (let p = 0; p < 4; p++) {
        const portKind = this.dcConfig.maplePorts[p] ?? "vmu-rumble";
        if (portKind !== "vmu-rumble" && portKind !== "rumble-only") continue;
        const btns = this.decodedInput.padButtons[p] ?? 0;
        const axes = this.decodedInput.padAxes[p];
        const ltRaw = Math.max(0, axes?.[AXIS_INDEX.LT] ?? 0);
        const rtRaw = Math.max(0, axes?.[AXIS_INDEX.RT] ?? 0);
        const low =
          ltRaw > 1024
            ? Math.min(255, Math.round((ltRaw / 32767) * 255))
            : (btns & PAD_BIT.L) !== 0
              ? 200
              : 0;
        const high =
          rtRaw > 1024
            ? Math.min(255, Math.round((rtRaw / 32767) * 255))
            : (btns & PAD_BIT.R) !== 0
              ? 220
              : 0;
        if (low > 0 || high > 0) {
          this.rumbleState[p] = [low, high];
        }
      }
    } else if (this.descriptor.slug === "saturn") {
      if (this.saturnConfig.padMode === "3d-pad") {
        this.saturnAnalogX = this.decodedInput.padAxes[0][AXIS_INDEX.LX] ?? 0;
        this.saturnAnalogY = this.decodedInput.padAxes[0][AXIS_INDEX.LY] ?? 0;
        this.saturnTriggerL = Math.max(0, this.decodedInput.padAxes[0][AXIS_INDEX.LT] ?? 0);
        this.saturnTriggerR = Math.max(0, this.decodedInput.padAxes[0][AXIS_INDEX.RT] ?? 0);
        const axStep = Math.round((this.saturnAnalogX / 32767) * 3);
        const ayStep = Math.round((this.saturnAnalogY / 32767) * 3);
        if (axStep !== 0) this.p1X = (this.p1X + axStep + this.width) % this.width;
        if (ayStep !== 0) this.p1Y = (this.p1Y + ayStep + this.height) % this.height;
      } else {
        this.saturnAnalogX = 0;
        this.saturnAnalogY = 0;
        this.saturnTriggerL = (p1 & PAD_BIT.L) !== 0 ? 32767 : 0;
        this.saturnTriggerR = (p1 & PAD_BIT.R) !== 0 ? 32767 : 0;
      }
    }

    if (this.descriptor.slug === "x68k") {
      this.x68kStickX = this.decodedInput.padAxes[0][AXIS_INDEX.LX] ?? 0;
      this.x68kStickY = this.decodedInput.padAxes[0][AXIS_INDEX.LY] ?? 0;
      const sx = Math.round((this.x68kStickX / 32767) * 3);
      const sy = Math.round((this.x68kStickY / 32767) * 3);
      if (sx !== 0) this.p1X = (this.p1X + sx + this.width) % this.width;
      if (sy !== 0) this.p1Y = (this.p1Y + sy + this.height) % this.height;
    } else if (this.descriptor.slug === "dos") {
      this.dosAnalogX = this.decodedInput.padAxes[0][AXIS_INDEX.LX] ?? 0;
      this.dosAnalogY = this.decodedInput.padAxes[0][AXIS_INDEX.LY] ?? 0;
      const sx = Math.round((this.dosAnalogX / 32767) * 3);
      const sy = Math.round((this.dosAnalogY / 32767) * 3);
      if (sx !== 0) this.p1X = (this.p1X + sx + this.width) % this.width;
      if (sy !== 0) this.p1Y = (this.p1Y + sy + this.height) % this.height;
    }

    if ((p2Move & PAD_BIT.LEFT) !== 0) this.p2X = (this.p2X - 2 + this.width) % this.width;
    if ((p2Move & PAD_BIT.RIGHT) !== 0) this.p2X = (this.p2X + 2) % this.width;
    if ((p2Move & PAD_BIT.UP) !== 0) this.p2Y = (this.p2Y - 2 + this.height) % this.height;
    if ((p2Move & PAD_BIT.DOWN) !== 0) this.p2Y = (this.p2Y + 2) % this.height;

    const p3 = this.decodedInput.padButtons[2];
    const p4 = this.decodedInput.padButtons[3];
    if (this.descriptor.slug === "pce") {
      if ((p3 & PAD_BIT.LEFT) !== 0) this.p3X = (this.p3X - 2 + this.width) % this.width;
      if ((p3 & PAD_BIT.RIGHT) !== 0) this.p3X = (this.p3X + 2) % this.width;
      if ((p3 & PAD_BIT.UP) !== 0) this.p3Y = (this.p3Y - 2 + this.height) % this.height;
      if ((p3 & PAD_BIT.DOWN) !== 0) this.p3Y = (this.p3Y + 2) % this.height;

      if ((p4 & PAD_BIT.LEFT) !== 0) this.p4X = (this.p4X - 2 + this.width) % this.width;
      if ((p4 & PAD_BIT.RIGHT) !== 0) this.p4X = (this.p4X + 2) % this.width;
      if ((p4 & PAD_BIT.UP) !== 0) this.p4Y = (this.p4Y - 2 + this.height) % this.height;
      if ((p4 & PAD_BIT.DOWN) !== 0) this.p4Y = (this.p4Y + 2) % this.height;

      const turboPhaseOn = (this.frameIndex & 2) === 0;
      const maskPcePad = (raw: number): number => {
        let m = raw;
        if (this.pcePadConfig.mode === "2-button") {
          m &= ~(PAD_BIT.X | PAD_BIT.Y | PAD_BIT.L | PAD_BIT.R);
        }
        if (this.pcePadConfig.turboI && (m & PAD_BIT.A) !== 0 && !turboPhaseOn) {
          m &= ~PAD_BIT.A;
        }
        if (this.pcePadConfig.turboII && (m & PAD_BIT.B) !== 0 && !turboPhaseOn) {
          m &= ~PAD_BIT.B;
        }
        return m >>> 0;
      };
      this.pceLastEffectiveButtons = [
        maskPcePad(p1),
        maskPcePad(p2),
        maskPcePad(p3),
        maskPcePad(p4),
      ];
    } else if (this.descriptor.slug === "md") {
      if ((p3 & PAD_BIT.LEFT) !== 0) this.p3X = (this.p3X - 2 + this.width) % this.width;
      if ((p3 & PAD_BIT.RIGHT) !== 0) this.p3X = (this.p3X + 2) % this.width;
      if ((p3 & PAD_BIT.UP) !== 0) this.p3Y = (this.p3Y - 2 + this.height) % this.height;
      if ((p3 & PAD_BIT.DOWN) !== 0) this.p3Y = (this.p3Y + 2) % this.height;

      if ((p4 & PAD_BIT.LEFT) !== 0) this.p4X = (this.p4X - 2 + this.width) % this.width;
      if ((p4 & PAD_BIT.RIGHT) !== 0) this.p4X = (this.p4X + 2) % this.width;
      if ((p4 & PAD_BIT.UP) !== 0) this.p4Y = (this.p4Y - 2 + this.height) % this.height;
      if ((p4 & PAD_BIT.DOWN) !== 0) this.p4Y = (this.p4Y + 2) % this.height;

      const maskMdPad = (raw: number): number => {
        if (this.mdPadMode === "3button") {
          return (raw & ~(PAD_BIT.X | PAD_BIT.Y | PAD_BIT.Z | PAD_BIT.MODE)) >>> 0;
        }
        return raw >>> 0;
      };
      this.mdLastEffectiveButtons = [
        maskMdPad(p1),
        maskMdPad(p2),
        maskMdPad(p3),
        maskMdPad(p4),
      ];
    } else if (this.descriptor.slug === "32x") {
      if ((p3 & PAD_BIT.LEFT) !== 0) this.p3X = (this.p3X - 2 + this.width) % this.width;
      if ((p3 & PAD_BIT.RIGHT) !== 0) this.p3X = (this.p3X + 2) % this.width;
      if ((p3 & PAD_BIT.UP) !== 0) this.p3Y = (this.p3Y - 2 + this.height) % this.height;
      if ((p3 & PAD_BIT.DOWN) !== 0) this.p3Y = (this.p3Y + 2) % this.height;

      if ((p4 & PAD_BIT.LEFT) !== 0) this.p4X = (this.p4X - 2 + this.width) % this.width;
      if ((p4 & PAD_BIT.RIGHT) !== 0) this.p4X = (this.p4X + 2) % this.width;
      if ((p4 & PAD_BIT.UP) !== 0) this.p4Y = (this.p4Y - 2 + this.height) % this.height;
      if ((p4 & PAD_BIT.DOWN) !== 0) this.p4Y = (this.p4Y + 2) % this.height;

      const mask32xPad = (raw: number): number => {
        if (this.sega32xConfig.padMode === "3button") {
          return (raw & ~(PAD_BIT.X | PAD_BIT.Y | PAD_BIT.Z | PAD_BIT.MODE)) >>> 0;
        }
        return raw >>> 0;
      };
      this.sega32xLastEffectiveButtons = [
        mask32xPad(p1),
        mask32xPad(p2),
        mask32xPad(p3),
        mask32xPad(p4),
      ];
    } else if (this.descriptor.slug === "neogeo") {
      this.neogeoLastButtons = [p1 >>> 0, p2 >>> 0];
    } else if (this.descriptor.slug === "cps") {
      const rot = this.cpsConfig.rotation;
      const rotCtrl = this.cpsConfig.tateRotateControls;
      const eff1 = rotateCpsDpadBits(p1, rot, rotCtrl);
      const eff2 = rotateCpsDpadBits(p2, rot, rotCtrl);
      const eff3 = this.cpsConfig.players === 4 ? rotateCpsDpadBits(p3, rot, rotCtrl) : 0;
      const eff4 = this.cpsConfig.players === 4 ? rotateCpsDpadBits(p4, rot, rotCtrl) : 0;
      this.cpsLastEffectiveButtons = [eff1, eff2, eff3, eff4];

      if (this.cpsConfig.players === 4) {
        if ((eff3 & CPS_BUTTON_BITS.LEFT) !== 0) this.p3X = (this.p3X - 2 + this.width) % this.width;
        if ((eff3 & CPS_BUTTON_BITS.RIGHT) !== 0) this.p3X = (this.p3X + 2) % this.width;
        if ((eff3 & CPS_BUTTON_BITS.UP) !== 0) this.p3Y = (this.p3Y - 2 + this.height) % this.height;
        if ((eff3 & CPS_BUTTON_BITS.DOWN) !== 0) this.p3Y = (this.p3Y + 2) % this.height;

        if ((eff4 & CPS_BUTTON_BITS.LEFT) !== 0) this.p4X = (this.p4X - 2 + this.width) % this.width;
        if ((eff4 & CPS_BUTTON_BITS.RIGHT) !== 0) this.p4X = (this.p4X + 2) % this.width;
        if ((eff4 & CPS_BUTTON_BITS.UP) !== 0) this.p4Y = (this.p4Y - 2 + this.height) % this.height;
        if ((eff4 & CPS_BUTTON_BITS.DOWN) !== 0) this.p4Y = (this.p4Y + 2) % this.height;
      }
    } else if (this.descriptor.slug === "ws") {
      const effectiveVertical = resolveWsEffectiveVertical(
        this.wsConfig.orientation,
        this.wsCartHeaderVertical,
      );
      const effWs = rotateWsInputBits(p1, effectiveVertical, this.wsConfig.autoRotateControls);
      this.wsLastEffectiveButtons = effWs;
      if ((effWs & WS_BUTTON_BITS.X4) !== 0) this.p1X = (this.p1X - speed + this.width) % this.width;
      if ((effWs & WS_BUTTON_BITS.X2) !== 0) this.p1X = (this.p1X + speed) % this.width;
      if ((effWs & WS_BUTTON_BITS.X1) !== 0) this.p1Y = (this.p1Y - speed + this.height) % this.height;
      if ((effWs & WS_BUTTON_BITS.X3) !== 0) this.p1Y = (this.p1Y + speed) % this.height;
      if ((effWs & WS_BUTTON_BITS.Y4) !== 0) this.p2X = (this.p2X - 2 + this.width) % this.width;
      if ((effWs & WS_BUTTON_BITS.Y2) !== 0) this.p2X = (this.p2X + 2) % this.width;
      if ((effWs & WS_BUTTON_BITS.Y1) !== 0) this.p2Y = (this.p2Y - 2 + this.height) % this.height;
      if ((effWs & WS_BUTTON_BITS.Y3) !== 0) this.p2Y = (this.p2Y + 2) % this.height;
    } else if (this.descriptor.slug === "ngp") {
      this.ngpLastButtons = p1 >>> 0;
    } else if (this.descriptor.slug === "vb") {
      this.vbLastButtons = p1 >>> 0;
      const eyeW = VB_DISPLAY_WIDTH;
      if ((p1 & VB_BUTTON_BITS.L_LEFT) !== 0) this.p1X = (this.p1X - speed + eyeW) % eyeW;
      if ((p1 & VB_BUTTON_BITS.L_RIGHT) !== 0) this.p1X = (this.p1X + speed) % eyeW;
      if ((p1 & VB_BUTTON_BITS.L_UP) !== 0) this.p1Y = (this.p1Y - speed + this.height) % this.height;
      if ((p1 & VB_BUTTON_BITS.L_DOWN) !== 0) this.p1Y = (this.p1Y + speed) % this.height;
      if ((p1 & VB_BUTTON_BITS.R_LEFT) !== 0) this.p2X = (this.p2X - 2 + eyeW) % eyeW;
      if ((p1 & VB_BUTTON_BITS.R_RIGHT) !== 0) this.p2X = (this.p2X + 2) % eyeW;
      if ((p1 & VB_BUTTON_BITS.R_UP) !== 0) this.p2Y = (this.p2Y - 2 + this.height) % this.height;
      if ((p1 & VB_BUTTON_BITS.R_DOWN) !== 0) this.p2Y = (this.p2Y + 2) % this.height;
    } else if (this.descriptor.slug === "mcd") {
      if ((p3 & PAD_BIT.LEFT) !== 0) this.p3X = (this.p3X - 2 + this.width) % this.width;
      if ((p3 & PAD_BIT.RIGHT) !== 0) this.p3X = (this.p3X + 2) % this.width;
      if ((p3 & PAD_BIT.UP) !== 0) this.p3Y = (this.p3Y - 2 + this.height) % this.height;
      if ((p3 & PAD_BIT.DOWN) !== 0) this.p3Y = (this.p3Y + 2) % this.height;

      if ((p4 & PAD_BIT.LEFT) !== 0) this.p4X = (this.p4X - 2 + this.width) % this.width;
      if ((p4 & PAD_BIT.RIGHT) !== 0) this.p4X = (this.p4X + 2) % this.width;
      if ((p4 & PAD_BIT.UP) !== 0) this.p4Y = (this.p4Y - 2 + this.height) % this.height;
      if ((p4 & PAD_BIT.DOWN) !== 0) this.p4Y = (this.p4Y + 2) % this.height;

      const maskMcdPad = (raw: number): number => {
        if (this.mcdConfig.padMode === "3button") {
          return (raw & ~(PAD_BIT.X | PAD_BIT.Y | PAD_BIT.Z | PAD_BIT.MODE)) >>> 0;
        }
        return raw >>> 0;
      };
      this.mcdLastEffectiveButtons = [
        maskMcdPad(p1),
        maskMcdPad(p2),
        maskMcdPad(p3),
        maskMcdPad(p4),
      ];
    } else if (this.descriptor.slug === "coleco") {
      this.colecoLastButtons = [p1 & 0x000fffff, p2 & 0x000fffff];
    } else if (this.descriptor.slug === "atari") {
      this.atariLastSystemFlags = this.decodedInput.systemFlags & 0x003f;
      this.atariPaddleX = [
        this.decodedInput.padAxes[0][AXIS_INDEX.LX] ?? 0,
        this.decodedInput.padAxes[0][AXIS_INDEX.LY] ?? 0,
        this.decodedInput.padAxes[1][AXIS_INDEX.LX] ?? 0,
        this.decodedInput.padAxes[1][AXIS_INDEX.LY] ?? 0,
      ];
      if (this.atariConfig.controller === "paddle") {
        const pxStep = Math.round((this.atariPaddleX[0]! / 32767) * 3);
        if (pxStep !== 0) this.p1X = (this.p1X + pxStep + this.width) % this.width;
        const p2Step = Math.round((this.atariPaddleX[2]! / 32767) * 3);
        if (p2Step !== 0) this.p2X = (this.p2X + p2Step + this.width) % this.width;
      }
    } else if (this.descriptor.slug === "lynx") {
      const effOrientation = resolveLynxEffectiveOrientation(
        this.lynxConfig.orientation,
        this.lynxCartHeaderOrientation,
      );
      const effLynx = rotateLynxInputBits(
        p1,
        effOrientation,
        this.lynxConfig.autoRotateControls,
      );
      this.lynxLastEffectiveButtons = effLynx;
      // Drive hardware 160x102 LCD deltas from rotated hardware bits `effLynx`, then project
      // through Mikey's exact TATE framebuffer transform (`normal`: (dx, dy); `left-90`: (dy, -dx);
      // `right-90`: (-dy, dx)) so visual dot motion matches real sys-lynx WASM 1:1.
      let dxHw = 0;
      let dyHw = 0;
      if ((effLynx & LYNX_BUTTON_BITS.LEFT) !== 0) dxHw -= speed;
      if ((effLynx & LYNX_BUTTON_BITS.RIGHT) !== 0) dxHw += speed;
      if ((effLynx & LYNX_BUTTON_BITS.UP) !== 0) dyHw -= speed;
      if ((effLynx & LYNX_BUTTON_BITS.DOWN) !== 0) dyHw += speed;
      const dxScr =
        effOrientation === "left-90"
          ? dyHw
          : effOrientation === "right-90"
            ? -dyHw
            : dxHw;
      const dyScr =
        effOrientation === "left-90"
          ? -dxHw
          : effOrientation === "right-90"
            ? dxHw
            : dyHw;
      if (dxScr !== 0) this.p1X = (this.p1X + dxScr + this.width) % this.width;
      if (dyScr !== 0) this.p1Y = (this.p1Y + dyScr + this.height) % this.height;
    }

    // Update relative Mouse cursor (MSX/SNES) or absolute Touch Screen stylus (touch-capable Display 1)
    const secondaryDisplay = this.descriptor.displays.find((d) => d.id === 1);
    if (
      (this.decodedInput.pointerFlags & (POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE)) ===
      (POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE)
    ) {
      this.mouseX = Math.max(0, Math.min(this.width - 1, this.mouseX + this.decodedInput.pointerX));
      this.mouseY = Math.max(0, Math.min(this.height - 1, this.mouseY + this.decodedInput.pointerY));
      this.mouseButtons = this.decodedInput.pointerButtons;
    } else if (
      secondaryDisplay?.touchCapable &&
      this.secondaryWidth > 0 &&
      this.secondaryHeight > 0 &&
      (this.decodedInput.pointerFlags & POINTER_FLAG.ACTIVE) !== 0 &&
      (this.decodedInput.pointerFlags & POINTER_FLAG.RELATIVE) === 0 &&
      ((this.decodedInput.pointerFlags & POINTER_FLAG.DISPLAY_ID_MASK) >>> POINTER_FLAG.DISPLAY_ID_SHIFT) === 1
    ) {
      this.touchActive = true;
      this.touchX = Math.max(0, Math.min(this.secondaryWidth - 1, this.decodedInput.pointerX | 0));
      this.touchY = Math.max(0, Math.min(this.secondaryHeight - 1, this.decodedInput.pointerY | 0));
    } else {
      this.touchActive = false;
    }

    this.lastMicLevel = this.decodedInput.micLevel & 0xff;
    this.lastMicFlags = this.decodedInput.micFlags & 0xff;
    this.lidClosed = (p1 & PAD_BIT.LID) !== 0;

    // Persist score-like counter to battery RAM when Start is pressed so OPFS debounced flush can be observed
    const startBit =
      this.descriptor.slug === "neogeo"
        ? NEOGEO_BUTTON_BITS.START
        : this.descriptor.slug === "cps"
          ? CPS_BUTTON_BITS.START
          : this.descriptor.slug === "ws"
            ? WS_BUTTON_BITS.START
            : this.descriptor.slug === "ngp"
              ? NGP_BUTTON_BITS.OPTION
              : this.descriptor.slug === "vb"
                ? VB_BUTTON_BITS.START
                : PAD_BIT.START;
    if ((p1 & startBit) !== 0) {
      this.batteryRam[0] = ((this.batteryRam[0] ?? 0) + 1) & 0xff;
      this.batteryDirty = true;
      if (this.descriptor.slug === "snes") {
        const sramSlot = this.mediaSlots.get(SNES_MEDIA_SLOT.SRAM);
        if (sramSlot && sramSlot.writable && sramSlot.bytes.byteLength > 0) {
          sramSlot.bytes[0] = this.batteryRam[0]!;
          sramSlot.dirty = true;
        }
      } else if (this.descriptor.slug === "nds") {
        const saveSlot = this.mediaSlots.get(NDS_MEDIA_SLOT.SAVE_BACKUP);
        if (saveSlot && saveSlot.writable && saveSlot.bytes.byteLength > 0) {
          saveSlot.bytes[0] = this.batteryRam[0]!;
          saveSlot.dirty = true;
        }
      } else if (this.descriptor.slug === "gba") {
        const saveSlot = this.mediaSlots.get(GBA_MEDIA_SLOT.SAVE);
        if (saveSlot && saveSlot.writable && saveSlot.bytes.byteLength > 0) {
          saveSlot.bytes[0] = this.batteryRam[0]!;
          saveSlot.dirty = true;
        }
      } else if (this.descriptor.slug === "gb") {
        if (this.gbRtcState) {
          const nextSec = (this.gbRtcState.seconds + 1) % 60;
          const carryMin = nextSec === 0 ? 1 : 0;
          const nextMin = (this.gbRtcState.minutes + carryMin) % 60;
          this.gbRtcState = {
            ...this.gbRtcState,
            seconds: nextSec,
            minutes: nextMin,
            timestampUnixSec: this.gbRtcState.timestampUnixSec + 1,
          };
        }
        const saveSlot = this.mediaSlots.get(GB_MEDIA_SLOT.SAVE_RAM);
        if (saveSlot && saveSlot.writable) {
          saveSlot.bytes = packGbBatteryAndRtc(this.batteryRam, this.gbRtcState);
          saveSlot.dirty = true;
        }
      } else if (this.descriptor.slug === "psx") {
        // Mark mc0 (and mc1 when Select+Start pressed) dirty for OPFS auto-flush testability
        const mc0 = this.mediaSlots.get(PSX_MEDIA_SLOT.MC0);
        if (mc0 && mc0.writable && mc0.bytes.byteLength >= 128) {
          mc0.bytes[128] = this.batteryRam[0]!;
          mc0.dirty = true;
        }
        if ((p1 & PAD_BIT.SELECT) !== 0) {
          const mc1 = this.mediaSlots.get(PSX_MEDIA_SLOT.MC1);
          if (mc1 && mc1.writable && mc1.bytes.byteLength >= 128) {
            mc1.bytes[128] = this.batteryRam[0]!;
            mc1.dirty = true;
          }
        }
      } else if (this.descriptor.slug === "pce") {
        // Preserve 16-byte HUBM header; increment entry counter at byte 16
        this.pceBram[16] = ((this.pceBram[16] ?? 0) + 1) & 0xff;
        const bramSlot = this.mediaSlots.get(PCE_MEDIA_SLOT.BRAM);
        if (bramSlot && bramSlot.writable) {
          bramSlot.bytes = new Uint8Array(this.pceBram);
          bramSlot.dirty = true;
        }
      } else if (this.descriptor.slug === "md") {
        const saveSlot = this.mediaSlots.get(MD_MEDIA_SLOT.SAVE);
        if (saveSlot && saveSlot.writable && saveSlot.bytes.byteLength > 0) {
          saveSlot.bytes[0] = this.batteryRam[0]!;
          saveSlot.dirty = true;
        }
      } else if (this.descriptor.slug === "sms") {
        const saveSlot = this.mediaSlots.get(SMS_MEDIA_SLOT.SAVE);
        if (saveSlot && saveSlot.writable && saveSlot.bytes.byteLength > 0) {
          saveSlot.bytes[0] = this.batteryRam[0]!;
          saveSlot.dirty = true;
        }
      } else if (this.descriptor.slug === "n64") {
        const saveSlot = this.mediaSlots.get(N64_MEDIA_SLOT.SAVE);
        if (saveSlot && saveSlot.writable && saveSlot.bytes.byteLength > 0) {
          saveSlot.bytes[0] = this.batteryRam[0]!;
          saveSlot.dirty = true;
        }
        const pak1 = this.mediaSlots.get(N64_MEDIA_SLOT.MEMPAK1);
        if (pak1 && pak1.writable && pak1.bytes.byteLength > 0 && this.n64Config.controllerPaks[0] === "mempak") {
          pak1.bytes[0] = this.batteryRam[0]!;
          pak1.dirty = true;
        }
      } else if (this.descriptor.slug === "dc") {
        const port0Kind = this.dcConfig.maplePorts[0] ?? "vmu-rumble";
        if (port0Kind === "vmu-rumble" || port0Kind === "vmu-only") {
          const vmuA1 = this.mediaSlots.get(DC_MEDIA_SLOT.VMU_A1);
          if (vmuA1 && vmuA1.writable && vmuA1.bytes.byteLength > 0) {
            vmuA1.bytes[0] = this.batteryRam[0]!;
            vmuA1.dirty = true;
          }
        }
      } else if (this.descriptor.slug === "saturn") {
        const bupInt = this.mediaSlots.get(SATURN_MEDIA_SLOT.BUP_INTERNAL);
        if (bupInt && bupInt.writable && bupInt.bytes.byteLength >= 128) {
          bupInt.bytes[64] = this.batteryRam[0]!;
          bupInt.dirty = true;
        }
        if (
          this.saturnConfig.cartSlot === "bup-512k" ||
          this.saturnConfig.cartSlot === "bup-4m" ||
          (p1 & PAD_BIT.R) !== 0
        ) {
          const bupCart = this.mediaSlots.get(SATURN_MEDIA_SLOT.BUP_CART);
          if (bupCart && bupCart.writable && bupCart.bytes.byteLength >= 128) {
            bupCart.bytes[64] = this.batteryRam[0]!;
            bupCart.dirty = true;
          }
        }
      } else if (this.descriptor.slug === "32x") {
        const saveSlot = this.mediaSlots.get(SEGA32X_MEDIA_SLOT.SAVE);
        if (saveSlot && saveSlot.writable && saveSlot.bytes.byteLength > 0) {
          saveSlot.bytes[0] = this.batteryRam[0]!;
          saveSlot.dirty = true;
        }
      } else if (this.descriptor.slug === "neogeo") {
        const memcard = this.mediaSlots.get(NEOGEO_MEDIA_SLOT.MEMCARD);
        if (memcard && memcard.writable && memcard.bytes.byteLength > 0) {
          memcard.bytes[0] = this.batteryRam[0]!;
          memcard.dirty = true;
        }
        if (this.neogeoConfig.machineMode === "mvs" || (p1 & NEOGEO_BUTTON_BITS.COIN) !== 0) {
          const nvram = this.mediaSlots.get(NEOGEO_MEDIA_SLOT.NVRAM);
          if (nvram && nvram.writable && nvram.bytes.byteLength > 0) {
            nvram.bytes[0] = this.batteryRam[0]!;
            nvram.dirty = true;
          }
        }
      } else if (this.descriptor.slug === "cps") {
        const eeprom = this.mediaSlots.get(CPS_MEDIA_SLOT.EEPROM);
        if (eeprom && eeprom.writable && eeprom.bytes.byteLength > 0) {
          eeprom.bytes[0] = this.batteryRam[0]!;
          eeprom.dirty = true;
        }
      } else if (this.descriptor.slug === "ws") {
        const sram = this.mediaSlots.get(WS_MEDIA_SLOT.SRAM);
        if (sram && sram.writable && sram.bytes.byteLength > 0) {
          sram.bytes[0] = this.batteryRam[0]!;
          sram.dirty = true;
        }
      } else if (this.descriptor.slug === "ngp") {
        const flash = this.mediaSlots.get(NGP_MEDIA_SLOT.FLASH);
        if (flash && flash.writable && flash.bytes.byteLength > 0) {
          flash.bytes[0] = this.batteryRam[0]!;
          flash.dirty = true;
        }
      } else if (this.descriptor.slug === "vb") {
        const sram = this.mediaSlots.get(VB_MEDIA_SLOT.SRAM);
        if (sram && sram.writable && sram.bytes.byteLength > 0) {
          sram.bytes[0] = this.batteryRam[0]!;
          sram.dirty = true;
        }
      } else if (this.descriptor.slug === "fmtowns") {
        const cmos = this.mediaSlots.get(FMTOWNS_MEDIA_SLOT.CMOS);
        if (cmos && cmos.writable && cmos.bytes.byteLength >= 32) {
          cmos.bytes[16] = this.batteryRam[0]!;
          cmos.dirty = true;
        }
      } else if (this.descriptor.slug === "mcd") {
        const bramInt = this.mediaSlots.get(MCD_MEDIA_SLOT.BRAM_INTERNAL);
        if (bramInt && bramInt.writable && bramInt.bytes.byteLength >= 64) {
          bramInt.bytes[0] = this.batteryRam[0]!;
          bramInt.dirty = true;
        }
        if (this.mcdConfig.bramCartEnabled && (p1 & PAD_BIT.R) !== 0) {
          const bramCart = this.mediaSlots.get(MCD_MEDIA_SLOT.BRAM_CART);
          if (bramCart && bramCart.writable && bramCart.bytes.byteLength >= 64) {
            bramCart.bytes[0] = this.batteryRam[0]!;
            bramCart.dirty = true;
          }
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
    applyRamCheats();
    this.syncStateFromWram();

    if (!skipVideo) {
      if (this.descriptor.slug === "gb") {
        this.renderGbScreen(p1);
      } else if (this.descriptor.slug === "pce") {
        this.renderPceScreen(
          this.pceLastEffectiveButtons[0],
          this.pceLastEffectiveButtons[1],
          this.pceLastEffectiveButtons[2],
          this.pceLastEffectiveButtons[3],
        );
      } else if (this.descriptor.slug === "pc88") {
        this.renderPc88Screen(p1);
      } else if (this.descriptor.slug === "pc98") {
        this.renderPc98Screen(p1, p2);
      } else if (this.descriptor.slug === "md") {
        this.renderMdScreen(
          this.mdLastEffectiveButtons[0],
          this.mdLastEffectiveButtons[1],
          this.mdLastEffectiveButtons[2],
          this.mdLastEffectiveButtons[3],
        );
      } else if (this.descriptor.slug === "32x") {
        this.renderSega32xScreen(
          this.sega32xLastEffectiveButtons[0],
          this.sega32xLastEffectiveButtons[1],
          this.sega32xLastEffectiveButtons[2],
          this.sega32xLastEffectiveButtons[3],
        );
      } else if (this.descriptor.slug === "neogeo") {
        this.renderNeoGeoScreen(this.neogeoLastButtons[0], this.neogeoLastButtons[1]);
      } else if (this.descriptor.slug === "cps") {
        this.renderCpsScreen(
          this.cpsLastEffectiveButtons[0],
          this.cpsLastEffectiveButtons[1],
          this.cpsLastEffectiveButtons[2],
          this.cpsLastEffectiveButtons[3],
        );
      } else if (this.descriptor.slug === "ws") {
        this.renderWsScreen(this.wsLastEffectiveButtons);
      } else if (this.descriptor.slug === "ngp") {
        this.renderNgpScreen(this.ngpLastButtons);
      } else if (this.descriptor.slug === "vb") {
        this.renderVbScreen(this.vbLastButtons);
      } else if (this.descriptor.slug === "sms") {
        this.renderSmsScreen(p1, p2);
      } else if (this.descriptor.slug === "x68k") {
        this.renderX68kScreen(p1, p2);
      } else if (this.descriptor.slug === "dos") {
        this.renderDosScreen(p1, p2);
      } else if (this.descriptor.slug === "fmtowns") {
        this.renderFmTownsScreen(p1, p2);
      } else if (this.descriptor.slug === "mcd") {
        this.renderMcdScreen(
          this.mcdLastEffectiveButtons[0],
          this.mcdLastEffectiveButtons[1],
          this.mcdLastEffectiveButtons[2],
          this.mcdLastEffectiveButtons[3],
        );
      } else if (this.descriptor.slug === "c64") {
        this.renderC64Screen(p1, p2);
      } else if (this.descriptor.slug === "amiga") {
        this.renderAmigaScreen(p1, p2);
      } else if (this.descriptor.slug === "coleco") {
        this.renderColecoScreen(this.colecoLastButtons[0], this.colecoLastButtons[1]);
      } else if (this.descriptor.slug === "atari") {
        this.renderAtariScreen(p1, p2);
      } else if (this.descriptor.slug === "lynx") {
        this.renderLynxScreen(this.lynxLastEffectiveButtons);
      } else {
        this.renderTestPattern(p1, p2);
        if (this.descriptor.slug === "nds") {
          this.renderNdsSecondaryScreen(p1);
          this.emitNds3dCommands();
        } else if (this.descriptor.slug === "psp") {
          this.renderPspHudOverlay(p1);
          this.emitPspGuCommands();
        } else if (this.descriptor.slug === "psx") {
          this.renderPsxHudOverlay(p1);
          this.emitPsx3dCommands();
        } else if (this.descriptor.slug === "n64") {
          this.emitN64RdpCommands();
        } else if (this.descriptor.slug === "dc") {
          this.renderDcHudOverlay(p1);
          this.renderDcVmuLcd(p1);
          this.emitDcPvr2Commands();
        } else if (this.descriptor.slug === "saturn") {
          this.renderSaturnHudOverlay(p1);
          this.emitSaturnVdp1Commands();
        }
      }
    }

    // Generate clean 48 kHz (or host sampleRate) stereo audio
    const fps = this.descriptor.nativeFpsNum / this.descriptor.nativeFpsDen;
    const framesToGen = Math.max(
      128,
      Math.min(2048, Math.round((this.sampleRate / fps) * this.drcRatio)),
    );
    this.lastAudioFrames = framesToGen;

    const toneActive =
      this.descriptor.slug === "neogeo"
        ? (p1 & (NEOGEO_BUTTON_BITS.A | NEOGEO_BUTTON_BITS.B | NEOGEO_BUTTON_BITS.C | NEOGEO_BUTTON_BITS.D)) !== 0 ||
          (p2 & (NEOGEO_BUTTON_BITS.A | NEOGEO_BUTTON_BITS.B | NEOGEO_BUTTON_BITS.C | NEOGEO_BUTTON_BITS.D)) !== 0
        : this.descriptor.slug === "cps"
          ? (p1 & (CPS_BUTTON_BITS.LP | CPS_BUTTON_BITS.MP | CPS_BUTTON_BITS.HP | CPS_BUTTON_BITS.LK | CPS_BUTTON_BITS.MK | CPS_BUTTON_BITS.HK)) !== 0 ||
            (p2 & (CPS_BUTTON_BITS.LP | CPS_BUTTON_BITS.MP | CPS_BUTTON_BITS.HP | CPS_BUTTON_BITS.LK | CPS_BUTTON_BITS.MK | CPS_BUTTON_BITS.HK)) !== 0
          : this.descriptor.slug === "ws"
            ? (p1 & (WS_BUTTON_BITS.A | WS_BUTTON_BITS.B)) !== 0
            : this.descriptor.slug === "ngp"
              ? (p1 & (NGP_BUTTON_BITS.A | NGP_BUTTON_BITS.B)) !== 0
              : this.descriptor.slug === "vb"
                ? (p1 & (VB_BUTTON_BITS.A | VB_BUTTON_BITS.B | VB_BUTTON_BITS.L | VB_BUTTON_BITS.R)) !== 0
                : this.descriptor.slug === "coleco"
                  ? (p1 & (COLECO_BUTTON_BITS.FIRE_L | COLECO_BUTTON_BITS.FIRE_R | COLECO_BUTTON_BITS.FIRE_PURPLE | COLECO_BUTTON_BITS.FIRE_BLUE | 0x000fff00)) !== 0 ||
                    (p2 & (COLECO_BUTTON_BITS.FIRE_L | COLECO_BUTTON_BITS.FIRE_R)) !== 0
                  : this.descriptor.slug === "atari"
                    ? (p1 & (ATARI_BUTTON_BITS.A | ATARI_BUTTON_BITS.B)) !== 0 ||
                      (p2 & (ATARI_BUTTON_BITS.A | ATARI_BUTTON_BITS.B)) !== 0
                    : this.descriptor.slug === "lynx"
                      ? (p1 & (LYNX_BUTTON_BITS.A | LYNX_BUTTON_BITS.B)) !== 0
                      : (p1 & (PAD_BIT.A | PAD_BIT.B)) !== 0 || (p2 & (PAD_BIT.A | PAD_BIT.B)) !== 0;
    const freqHz = (p1 & PAD_BIT.A) !== 0 ? 440 : (p1 & PAD_BIT.B) !== 0 ? 330 : 523.25;
    const phaseStep = (2 * Math.PI * freqHz) / this.sampleRate;

    for (let i = 0; i < framesToGen; i++) {
      let s = 0;
      if (toneActive) {
        s = Math.sin(this.phase) >= 0 ? 0.08 : -0.08;
        if (this.descriptor.slug === "md" && this.mdVideoOptions.ym2612Ladder) {
          // Subtle YM2612 DAC zero-crossing step modeling when hardware ladder effect is enabled
          s = s >= 0 ? s + 0.004 : s - 0.004;
        }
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
      rumble: this.getRumbleState(),
    };
  }

  getVideoSurface(displayId = 0): VideoSurfaceView {
    if (displayId === 1 && this.rgbaSecondary) {
      const byteLen = this.secondaryWidth * this.secondaryHeight * 4;
      return {
        displayId: 1,
        width: this.secondaryWidth,
        height: this.secondaryHeight,
        strideBytes: this.secondaryWidth * 4,
        format: "rgba8888",
        pixels: this.rgbaSecondary.subarray(0, byteLen),
        interlacedField: "progressive",
      };
    }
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
    this.renderCurrentSurface(0, 0);
  }

  private renderCurrentSurface(p1: number, p2: number): void {
    if (this.descriptor.slug === "gb") {
      this.renderGbScreen(p1);
    } else if (this.descriptor.slug === "pce") {
      this.renderPceScreen(
        this.pceLastEffectiveButtons[0],
        this.pceLastEffectiveButtons[1],
        this.pceLastEffectiveButtons[2],
        this.pceLastEffectiveButtons[3],
      );
    } else if (this.descriptor.slug === "pc88") {
      this.renderPc88Screen(p1);
    } else if (this.descriptor.slug === "pc98") {
      this.renderPc98Screen(p1, p2);
    } else if (this.descriptor.slug === "md") {
      this.renderMdScreen(
        this.mdLastEffectiveButtons[0],
        this.mdLastEffectiveButtons[1],
        this.mdLastEffectiveButtons[2],
        this.mdLastEffectiveButtons[3],
      );
    } else if (this.descriptor.slug === "32x") {
      this.renderSega32xScreen(
        this.sega32xLastEffectiveButtons[0],
        this.sega32xLastEffectiveButtons[1],
        this.sega32xLastEffectiveButtons[2],
        this.sega32xLastEffectiveButtons[3],
      );
    } else if (this.descriptor.slug === "neogeo") {
      this.renderNeoGeoScreen(this.neogeoLastButtons[0], this.neogeoLastButtons[1]);
    } else if (this.descriptor.slug === "cps") {
      this.renderCpsScreen(
        this.cpsLastEffectiveButtons[0],
        this.cpsLastEffectiveButtons[1],
        this.cpsLastEffectiveButtons[2],
        this.cpsLastEffectiveButtons[3],
      );
    } else if (this.descriptor.slug === "ws") {
      this.renderWsScreen(this.wsLastEffectiveButtons);
    } else if (this.descriptor.slug === "ngp") {
      this.renderNgpScreen(this.ngpLastButtons);
    } else if (this.descriptor.slug === "vb") {
      this.renderVbScreen(this.vbLastButtons);
    } else if (this.descriptor.slug === "sms") {
      this.renderSmsScreen(p1, p2);
    } else if (this.descriptor.slug === "dos") {
      this.renderDosScreen(p1, p2);
    } else if (this.descriptor.slug === "fmtowns") {
      this.renderFmTownsScreen(p1, p2);
    } else if (this.descriptor.slug === "mcd") {
      this.renderMcdScreen(
        this.mcdLastEffectiveButtons[0],
        this.mcdLastEffectiveButtons[1],
        this.mcdLastEffectiveButtons[2],
        this.mcdLastEffectiveButtons[3],
      );
    } else if (this.descriptor.slug === "c64") {
      this.renderC64Screen(p1, p2);
    } else if (this.descriptor.slug === "amiga") {
      this.renderAmigaScreen(p1, p2);
    } else if (this.descriptor.slug === "coleco") {
      this.renderColecoScreen(this.colecoLastButtons[0], this.colecoLastButtons[1]);
    } else if (this.descriptor.slug === "atari") {
      this.renderAtariScreen(p1, p2);
    } else if (this.descriptor.slug === "lynx") {
      this.renderLynxScreen(this.lynxLastEffectiveButtons);
    } else {
      this.renderTestPattern(p1, p2);
      if (this.descriptor.slug === "nds") {
        this.renderNdsSecondaryScreen(p1);
        this.emitNds3dCommands();
      } else if (this.descriptor.slug === "psp") {
        this.renderPspHudOverlay(p1);
        this.emitPspGuCommands();
      } else if (this.descriptor.slug === "psx") {
        this.renderPsxHudOverlay(p1);
        this.emitPsx3dCommands();
      } else if (this.descriptor.slug === "n64") {
        this.emitN64RdpCommands();
      } else if (this.descriptor.slug === "dc") {
        this.renderDcHudOverlay(p1);
        this.renderDcVmuLcd(p1);
        this.emitDcPvr2Commands();
      } else if (this.descriptor.slug === "saturn") {
        this.renderSaturnHudOverlay(p1);
        this.emitSaturnVdp1Commands();
      }
    }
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

    // 7. On GBA, render 10-button handheld indicator strip & optional reflective LCD color-correction LUT
    if (this.descriptor.slug === "gba") {
      const gbaButtons = [
        PAD_BIT.UP,
        PAD_BIT.DOWN,
        PAD_BIT.LEFT,
        PAD_BIT.RIGHT,
        PAD_BIT.B,
        PAD_BIT.A,
        PAD_BIT.L,
        PAD_BIT.R,
        PAD_BIT.SELECT,
        PAD_BIT.START,
      ];
      for (let i = 0; i < gbaButtons.length; i++) {
        const pressed = (p1Buttons & gbaButtons[i]!) !== 0;
        this.drawSquare(18 + i * 12, h - 12, 6, pressed ? 0x2a : 0x00, pressed ? 0x30 : 0x01);
      }

      if (this.gbaVideoOptions.lcdColorCorrection) {
        const pixelCount = w * h;
        for (let i = 0; i < pixelCount; i++) {
          const off = i * 4;
          const r = this.rgba[off]! / 255;
          const g = this.rgba[off + 1]! / 255;
          const b = this.rgba[off + 2]! / 255;
          const lr = Math.pow(r, 2.2);
          const lg = Math.pow(g, 2.2);
          const lb = Math.pow(b, 2.2);
          const cr = Math.min(1, lr * 0.86 + lg * 0.1 + lb * 0.04);
          const cg = Math.min(1, lr * 0.06 + lg * 0.82 + lb * 0.12);
          const cb = Math.min(1, lr * 0.03 + lg * 0.14 + lb * 0.83);
          this.rgba[off] = Math.round(Math.pow(cr, 1 / 2.2) * 255);
          this.rgba[off + 1] = Math.round(Math.pow(cg, 1 / 2.2) * 255);
          this.rgba[off + 2] = Math.round(Math.pow(cb, 1 / 2.2) * 255);
        }
      }
    }
  }

  private setPixelRgb(x: number, y: number, r: number, g: number, b: number): void {
    if (x < 0 || x >= this.width || y < 0 || y >= this.height) return;
    const off = (y * this.width + x) * 4;
    this.rgba[off] = r & 0xff;
    this.rgba[off + 1] = g & 0xff;
    this.rgba[off + 2] = b & 0xff;
    this.rgba[off + 3] = 255;
  }

  /**
   * Renders a clean-room 160x144 GB / GBC calibration & interactive test screen:
   * - DMG mode strictly uses the selected 4-shade palette (Classic Olive / Pocket Gray / Custom RGB)
   * - CGB mode renders RGB555 color bands and applies the CGB LCD color-correction matrix when enabled
   * - Displays 8-button live pad indicators (D-Pad, B, A, Select, Start) and MBC5 rumble indicator.
   */
  private renderGbScreen(p1Buttons: number): void {
    const w = this.width;
    const h = this.height;
    const mode = this.getEffectiveGbHardwareMode();
    const dmgPal = resolveGbDmgPalette(this.gbDmgPalettePreset, this.gbCustomDmgPalette);

    const putCgb = (x: number, y: number, r: number, g: number, b: number): void => {
      if (this.gbColorCorrection) {
        const [cr, cg, cb] = applyCgbLcdColorCorrectionRgb(r, g, b);
        this.setPixelRgb(x, y, cr, cg, cb);
      } else {
        this.setPixelRgb(x, y, r, g, b);
      }
    };

    const putDmg = (x: number, y: number, shadeIdx: number): void => {
      const c = dmgPal[shadeIdx & 3]!;
      this.setPixelRgb(x, y, c[0], c[1], c[2]);
    };

    const scroll = (this.frameIndex >> 1) & 15;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (mode === "dmg") {
          if (y >= 8 && y < 28) {
            const shade = Math.min(3, Math.floor((x * 4) / w));
            putDmg(x, y, shade);
          } else if (y === 31 || y === h - 16) {
            putDmg(x, y, 3);
          } else {
            const isGrid = ((x + scroll) & 15) === 0 || (y & 15) === 0;
            putDmg(x, y, isGrid ? 1 : 0);
          }
        } else {
          if (y >= 8 && y < 28) {
            // 8 CGB reference color bars
            const bar = Math.min(7, Math.floor((x * 8) / w));
            const bars: ReadonlyArray<readonly [number, number, number]> = [
              [248, 248, 248],
              [248, 216, 48],
              [48, 224, 240],
              [48, 216, 64],
              [232, 64, 216],
              [240, 48, 48],
              [48, 88, 240],
              [24, 24, 32],
            ];
            const [r, g, b] = bars[bar]!;
            putCgb(x, y, r, g, b);
          } else if (y === 31 || y === h - 16) {
            putCgb(x, y, 220, 228, 240);
          } else {
            const isGrid = ((x + scroll) & 15) === 0 || (y & 15) === 0;
            putCgb(x, y, isGrid ? 36 : 16, isGrid ? 52 : 24, isGrid ? 76 : 36);
          }
        }
      }
    }

    // Controllable Player 1 10x10 sprite
    for (let dy = -5; dy < 5; dy++) {
      for (let dx = -5; dx < 5; dx++) {
        const px = this.p1X + dx;
        const py = this.p1Y + dy;
        const isBorder = dx === -5 || dy === -5 || dx === 4 || dy === 4;
        if (mode === "dmg") {
          putDmg(px, py, isBorder ? 3 : (p1Buttons & PAD_BIT.A) !== 0 ? 1 : 2);
        } else if (isBorder) {
          putCgb(px, py, 248, 248, 248);
        } else if ((p1Buttons & PAD_BIT.A) !== 0) {
          putCgb(px, py, 248, 200, 48);
        } else if ((p1Buttons & PAD_BIT.B) !== 0) {
          putCgb(px, py, 240, 64, 72);
        } else {
          putCgb(px, py, 64, 208, 248);
        }
      }
    }

    // 8-button GB live pad strip along bottom edge
    const gbButtons = [
      PAD_BIT.UP,
      PAD_BIT.DOWN,
      PAD_BIT.LEFT,
      PAD_BIT.RIGHT,
      PAD_BIT.B,
      PAD_BIT.A,
      PAD_BIT.SELECT,
      PAD_BIT.START,
    ];
    for (let i = 0; i < gbButtons.length; i++) {
      const pressed = (p1Buttons & gbButtons[i]!) !== 0;
      const bx = 12 + i * 16;
      for (let dy = 0; dy < 8; dy++) {
        for (let dx = 0; dx < 10; dx++) {
          if (mode === "dmg") {
            putDmg(bx + dx, h - 12 + dy, pressed ? 3 : 1);
          } else {
            putCgb(
              bx + dx,
              h - 12 + dy,
              pressed ? 72 : 36,
              pressed ? 232 : 48,
              pressed ? 112 : 68,
            );
          }
        }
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

  private drawRectRgb(
    x0: number,
    y0: number,
    rw: number,
    rh: number,
    fill: readonly [number, number, number],
    border?: readonly [number, number, number],
  ): void {
    for (let dy = 0; dy < rh; dy++) {
      for (let dx = 0; dx < rw; dx++) {
        const isBorder =
          border !== undefined && (dx === 0 || dy === 0 || dx === rw - 1 || dy === rh - 1);
        const c = isBorder ? border : fill;
        this.setPixelRgb(x0 + dx, y0 + dy, c[0], c[1], c[2]);
      }
    }
  }

  /**
   * Renders a crisp clean-room 640x400 PC-8801mkII SR / MA interactive demo:
   * - Top bar: 8-of-512 analog RGB333 palette strip (V2 analog 512-color vs V1/N digital RGB)
   * - Center 200-line graphics viewport (y = 56..339): scrolling GVRAM grid, OPN Joypad & Bus Mouse
   *   reticle, and authentic interleaved odd-line dark CRT scanlines when `scanlines200` is enabled
   * - Bottom status strip: live 12x8 PC-88 keyboard matrix indicators, 6-button OPN Joypad strip,
   *   Drive 1 / Drive 2 / Cassette mount & block telemetry bars.
   */
  private renderPc88Screen(p1Buttons: number): void {
    const w = this.width;
    const h = this.height;
    const dac3 = (v3: number): number => Math.round(((v3 & 7) * 255) / 7);

    // 8-of-512 analog RGB333 palette entries (distinct subtle hue accents for mk2sr vs ma and V2 vs digital modes)
    const isAnalogV2 = this.pc88Config.mode === "v2";
    const isMa = this.pc88Config.profile === "ma";
    const palette8: ReadonlyArray<readonly [number, number, number]> = isAnalogV2
      ? [
          [dac3(0), dac3(0), dac3(isMa ? 2 : 1)], // 0: Deep CRT indigo/navy
          [dac3(1), dac3(3), dac3(7)], // 1: Analog sky blue
          [dac3(7), dac3(2), dac3(2)], // 2: Analog crimson
          [dac3(6), dac3(2), dac3(7)], // 3: Analog magenta
          [dac3(1), dac3(6), dac3(3)], // 4: Analog emerald
          [dac3(2), dac3(7), dac3(7)], // 5: Analog cyan
          [dac3(7), dac3(isMa ? 6 : 5), dac3(1)], // 6: Analog amber/gold
          [dac3(7), dac3(7), dac3(6)], // 7: Warm phosphor cream
        ]
      : [
          [0, 0, 0], // 0: Digital black
          [0, 0, 255], // 1: Digital blue
          [255, 0, 0], // 2: Digital red
          [255, 0, 255], // 3: Digital magenta
          [0, 255, 0], // 4: Digital green
          [0, 255, 255], // 5: Digital cyan
          [255, 255, 0], // 6: Digital yellow
          [255, 255, 255], // 7: Digital white
        ];

    const bg = palette8[0]!;
    const gridColor: readonly [number, number, number] = isAnalogV2
      ? [dac3(1), dac3(2), dac3(isMa ? 4 : 3)]
      : [0, 36, 73];
    const scroll = (this.frameIndex * 2) & 31;

    for (let y = 0; y < h; y++) {
      const in200LineViewport = y >= 56 && y < 340;
      const isScanlineBlank = in200LineViewport && this.pc88Config.scanlines200 && (y & 1) === 1;
      for (let x = 0; x < w; x++) {
        if (isScanlineBlank) {
          this.setPixelRgb(x, y, 0, 0, 0);
          continue;
        }
        if (y >= 12 && y < 44) {
          // 8-of-512 analog RGB palette swatch bar (8 x 80px blocks)
          const idx = Math.min(7, Math.floor((x * 8) / w));
          const c = palette8[idx]!;
          this.setPixelRgb(x, y, c[0], c[1], c[2]);
        } else if (y === 48 || y === 344) {
          const rule = palette8[7]!;
          this.setPixelRgb(x, y, rule[0], rule[1], rule[2]);
        } else if (in200LineViewport) {
          const gx = (x + scroll) & 31;
          const gy = (y >> 1) & 15;
          const c = gx === 0 || gy === 0 ? gridColor : bg;
          this.setPixelRgb(x, y, c[0], c[1], c[2]);
        } else {
          this.setPixelRgb(x, y, bg[0], bg[1], bg[2]);
        }
      }
    }

    // Controllable Player 1 sprite (driven by OPN Joypad / keyboard arrows) inside 200-line viewport
    const spriteY = Math.max(68, Math.min(324, 56 + (this.p1Y % 268)));
    const spriteX = Math.max(16, Math.min(w - 16, this.p1X * 2));
    const spriteColor =
      (p1Buttons & PAD_BIT.A) !== 0
        ? palette8[6]!
        : (p1Buttons & PAD_BIT.B) !== 0
          ? palette8[2]!
          : palette8[5]!;
    this.drawRectRgb(spriteX - 8, spriteY - 8, 16, 16, spriteColor, palette8[7]!);

    // Re-apply 200-line odd scanline blanking over the viewport sprites when scanlines200 is ON
    if (this.pc88Config.scanlines200) {
      for (let y = 57; y < 340; y += 2) {
        const rowOff = y * w * 4;
        for (let x = 0; x < w; x++) {
          const off = rowOff + x * 4;
          this.rgba[off] = 0;
          this.rgba[off + 1] = 0;
          this.rgba[off + 2] = 0;
          this.rgba[off + 3] = 255;
        }
      }
    }

    // Relative Bus Mouse reticle when active
    if (
      this.mouseButtons !== 0 ||
      (this.decodedInput.pointerFlags & POINTER_FLAG.RELATIVE) !== 0
    ) {
      const mc =
        (this.mouseButtons & 1) !== 0
          ? palette8[6]!
          : (this.mouseButtons & 2) !== 0
            ? palette8[2]!
            : palette8[7]!;
      this.drawRectRgb(this.mouseX - 4, this.mouseY - 4, 9, 9, mc, palette8[5]!);
    }

    // Live 12x8 PC-8801 keyboard matrix activity grid along bottom-left (rows 0..11 x cols 0..7)
    for (let row = 0; row < 12; row++) {
      const bits = this.decodedInput.keyboardMatrix[row] ?? 0;
      for (let col = 0; col < 8; col++) {
        const pressed = (bits & (1 << col)) !== 0;
        this.drawRectRgb(
          16 + row * 14,
          352 + col * 5,
          10,
          4,
          pressed ? palette8[4]! : [28, 36, 52],
          pressed ? palette8[7]! : undefined,
        );
      }
    }

    // OPN Joypad 6-button indicators
    const joyBtns = [
      PAD_BIT.UP,
      PAD_BIT.DOWN,
      PAD_BIT.LEFT,
      PAD_BIT.RIGHT,
      PAD_BIT.A,
      PAD_BIT.B,
    ];
    for (let i = 0; i < joyBtns.length; i++) {
      const pressed = (p1Buttons & joyBtns[i]!) !== 0;
      this.drawRectRgb(
        212 + i * 18,
        360,
        12,
        12,
        pressed ? palette8[6]! : [28, 36, 52],
        palette8[7]!,
      );
    }

    // Drive 1, Drive 2, and Cassette slot status indicators on bottom-right
    const drv1 = this.mediaSlots.get(PC88_MEDIA_SLOT.DRIVE_1);
    const drv2 = this.mediaSlots.get(PC88_MEDIA_SLOT.DRIVE_2);
    const cas = this.mediaSlots.get(PC88_MEDIA_SLOT.CASSETTE);
    this.drawRectRgb(
      w - 156,
      358,
      40,
      16,
      drv1 ? (drv1.dirty ? palette8[2]! : palette8[4]!) : [28, 36, 52],
      palette8[7]!,
    );
    this.drawRectRgb(
      w - 108,
      358,
      40,
      16,
      drv2 ? (drv2.dirty ? palette8[2]! : palette8[4]!) : [28, 36, 52],
      palette8[7]!,
    );
    this.drawRectRgb(
      w - 60,
      358,
      44,
      16,
      cas ? palette8[5]! : [28, 36, 52],
      palette8[7]!,
    );
  }

  /**
   * Renders a clean-room dynamic 256 / 341 / 512 x 224-242 PC Engine / SuperGrafx test pattern:
   * - Overscan border markers when height > 224 (verifies top/bottom overscan crop toggle)
   * - HuC6260 VCE 9-bit GRB (512-color) palette ramp with optional Composite color-space transform
   * - 20-sprite scanline calibration row (clips at 16 sprites when spriteLimit=true vs all 20)
   * - 4P Multitap sprites + 2-button / 6-button Avenue Pad 6 live indicator strip.
   */
  private renderPceScreen(p1: number, p2: number, p3: number, p4: number): void {
    const w = this.width;
    const h = this.height;
    const overscanY = h > 224 && h <= 242 ? Math.floor((h - 224) / 2) : 0;
    const isComposite = this.pceVideoOptions.colorSpace === "composite";

    const putVceColor = (x: number, y: number, color9: number): void => {
      const [r, g, b] = pceVceGrb333ToRgb888(color9);
      if (isComposite) {
        const [cr, cg, cb] = applyPceCompositeColorSpaceRgb(r, g, b);
        this.setPixelRgb(x, y, cr, cg, cb);
      } else {
        this.setPixelRgb(x, y, r, g, b);
      }
    };

    const scroll = (this.frameIndex >> 1) & 15;
    for (let y = 0; y < h; y++) {
      const inOverscan = overscanY > 0 && (y < overscanY || y >= h - overscanY);
      for (let x = 0; x < w; x++) {
        if (inOverscan) {
          const checker = (((x >> 3) + (y >> 2)) & 1) === 0;
          putVceColor(x, y, checker ? 0o161 : 0o011);
        } else if (y >= 16 && y < 48) {
          // 9-bit VCE GRB palette ramp across 512 colors (16 cols x 4 rows sampled)
          const row = Math.floor((y - 16) / 8) & 3;
          const col = Math.floor((x * 16) / w) & 15;
          const color9 = (row * 128 + col * 8 + (this.mediaColorSeed & 7)) & 0x1ff;
          putVceColor(x, y, color9);
        } else if (y === 52 || y === h - 18) {
          putVceColor(x, y, 0o777);
        } else {
          const isGrid = ((x + scroll) & 15) === 0 || (y & 15) === 0;
          putVceColor(x, y, isGrid ? 0o123 : 0o001);
        }
      }
    }

    // Sprite-limit calibration band (row 60..68): 20 sprites spaced across width;
    // clips strictly to 16 sprites/scanline when spriteLimit=true, draws all 20 when false.
    const maxSprites = this.pceVideoOptions.spriteLimit ? 16 : 20;
    const spriteSpan = Math.max(10, Math.floor((w - 16) / 20));
    for (let s = 0; s < maxSprites; s++) {
      const sx0 = 8 + s * spriteSpan;
      const color9 = s >= 16 ? 0o770 : 0o374;
      for (let dy = 0; dy < 8; dy++) {
        for (let dx = 0; dx < Math.min(8, spriteSpan - 2); dx++) {
          putVceColor(sx0 + dx, 60 + dy, color9);
        }
      }
    }

    // 4P Multitap controllable sprites
    const drawPceMarker = (cx: number, cy: number, color9: number): void => {
      for (let dy = -5; dy < 5; dy++) {
        for (let dx = -5; dx < 5; dx++) {
          const isBorder = dx === -5 || dy === -5 || dx === 4 || dy === 4;
          putVceColor(cx + dx, cy + dy, isBorder ? 0o777 : color9);
        }
      }
    };
    drawPceMarker(this.p1X, this.p1Y, (p1 & PAD_BIT.A) !== 0 ? 0o760 : 0o527);
    drawPceMarker(this.p2X, this.p2Y, (p2 & PAD_BIT.A) !== 0 ? 0o734 : 0o372);
    drawPceMarker(this.p3X, this.p3Y, (p3 & PAD_BIT.A) !== 0 ? 0o770 : 0o267);
    drawPceMarker(this.p4X, this.p4Y, (p4 & PAD_BIT.A) !== 0 ? 0o752 : 0o627);

    // Active PCE button strip (2-button or 6-button Avenue Pad 6) along bottom edge
    const buttons =
      this.pcePadConfig.mode === "6-button"
        ? [
            PAD_BIT.UP,
            PAD_BIT.DOWN,
            PAD_BIT.LEFT,
            PAD_BIT.RIGHT,
            PAD_BIT.B,
            PAD_BIT.A,
            PAD_BIT.X,
            PAD_BIT.Y,
            PAD_BIT.L,
            PAD_BIT.R,
            PAD_BIT.SELECT,
            PAD_BIT.START,
          ]
        : [
            PAD_BIT.UP,
            PAD_BIT.DOWN,
            PAD_BIT.LEFT,
            PAD_BIT.RIGHT,
            PAD_BIT.B,
            PAD_BIT.A,
            PAD_BIT.SELECT,
            PAD_BIT.START,
          ];
    for (let i = 0; i < buttons.length; i++) {
      const pressed = (p1 & buttons[i]!) !== 0;
      const bx = 12 + i * 16;
      for (let dy = 0; dy < 8; dy++) {
        for (let dx = 0; dx < 10; dx++) {
          putVceColor(bx + dx, h - 14 + dy, pressed ? 0o672 : 0o112);
        }
      }
    }
  }

  /**
   * Renders a clean-room Sega Mega Drive (YM7101 VDP) test pattern (`320x224` / `256x224` / `320x448`):
   * - 9-bit CRAM palette ramp with 3-bit nonlinear DAC curve
   * - Alternating column dither strip demonstrating `compositeBlend` horizontal blending
   * - 24-sprite scanline calibration band clipping at 20 sprites when `spriteLimit=true`
   * - Interlace Mode 2 (`448i`) Weave vs Bob field handling
   * - 4P Multitap controllable sprites + 3-button / 6-button (`A/B/C/X/Y/Z/START/MODE`) indicator bar.
   */
  private renderMdScreen(p1: number, p2: number, p3: number, p4: number): void {
    const w = this.width;
    const h = this.height;
    if (h >= 400) {
      this.interlacedField = (this.frameIndex & 1) === 0 ? "even" : "odd";
    } else {
      this.interlacedField = "progressive";
    }

    const putCram9 = (x: number, y: number, cram9: number): void => {
      const [r, g, b] = mdCram9ToRgb888(cram9);
      this.setPixelRgb(x, y, r, g, b);
    };

    const scroll = (this.frameIndex >> 1) & 15;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (y >= 12 && y < 44) {
          const row = Math.floor((y - 12) / 8) & 3;
          const col = Math.floor((x * 16) / w) & 15;
          const cram9 = ((row << 7) | (col << 3) | ((col + this.mediaColorSeed) & 7)) & 0x1ff;
          putCram9(x, y, cram9);
        } else if (y === 48 || y === h - 18) {
          putCram9(x, y, 0x1ff);
        } else {
          const isGrid = ((x + scroll) & 15) === 0 || (y & 15) === 0;
          putCram9(x, y, isGrid ? 0o210 : 0o100);
        }
      }
    }

    // Alternating dither calibration strip (rows 54..64) verifying compositeBlend toggle
    for (let y = 54; y < Math.min(h - 24, 64); y++) {
      for (let x = 16; x < w - 16; x++) {
        putCram9(x, y, (x & 1) === 0 ? 0o007 : 0o700);
      }
      if (this.mdVideoOptions.compositeBlend) {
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

    // 24-sprite scanline calibration band (clips at 20 sprites/scanline when spriteLimit=true)
    const maxSprites = this.mdVideoOptions.spriteLimit ? 20 : 24;
    const span = Math.max(10, Math.floor((w - 24) / 24));
    for (let s = 0; s < maxSprites; s++) {
      const sx = 12 + s * span;
      const cram9 = s >= 20 ? 0o077 : 0o072;
      for (let dy = 0; dy < 8; dy++) {
        for (let dx = 0; dx < Math.min(8, span - 2); dx++) {
          putCram9(sx + dx, 70 + dy, cram9);
        }
      }
    }

    // 4P controllable sprites
    const drawMarker = (cx: number, cy: number, cram9: number): void => {
      for (let dy = -5; dy < 5; dy++) {
        for (let dx = -5; dx < 5; dx++) {
          const isBorder = dx === -5 || dy === -5 || dx === 4 || dy === 4;
          putCram9(cx + dx, cy + dy, isBorder ? 0o777 : cram9);
        }
      }
    };
    drawMarker(this.p1X, this.p1Y, (p1 & PAD_BIT.A) !== 0 ? 0o077 : 0o740);
    drawMarker(this.p2X, this.p2Y, (p2 & PAD_BIT.A) !== 0 ? 0o067 : 0o270);
    drawMarker(this.p3X, this.p3Y, (p3 & PAD_BIT.A) !== 0 ? 0o770 : 0o725);
    drawMarker(this.p4X, this.p4Y, (p4 & PAD_BIT.A) !== 0 ? 0o750 : 0o527);

    // 3-button or 6-button live status strip along bottom edge
    const mdButtons =
      this.mdPadMode === "6button"
        ? [
            PAD_BIT.UP,
            PAD_BIT.DOWN,
            PAD_BIT.LEFT,
            PAD_BIT.RIGHT,
            PAD_BIT.A,
            PAD_BIT.B,
            PAD_BIT.R, // C
            PAD_BIT.X,
            PAD_BIT.Y,
            PAD_BIT.Z,
            PAD_BIT.START,
            PAD_BIT.MODE,
          ]
        : [
            PAD_BIT.UP,
            PAD_BIT.DOWN,
            PAD_BIT.LEFT,
            PAD_BIT.RIGHT,
            PAD_BIT.A,
            PAD_BIT.B,
            PAD_BIT.R, // C
            PAD_BIT.START,
          ];
    for (let i = 0; i < mdButtons.length; i++) {
      const pressed = (p1 & mdButtons[i]!) !== 0;
      const bx = 12 + i * 18;
      for (let dy = 0; dy < 8; dy++) {
        for (let dx = 0; dx < 12; dx++) {
          putCram9(bx + dx, h - 14 + dy, pressed ? 0o074 : 0o211);
        }
      }
    }

    // In Bob deinterlace mode on 448i surfaces, line-double the active field cleanly
    if (h >= 400 && this.mdVideoOptions.deinterlace === "bob") {
      const fieldOffset = this.interlacedField === "odd" ? 1 : 0;
      for (let y = fieldOffset; y + 1 < h; y += 2) {
        const srcStart = y * w * 4;
        const dstY = fieldOffset === 0 ? y + 1 : y - 1;
        if (dstY >= 0 && dstY < h) {
          this.rgba.copyWithin(dstY * w * 4, srcStart, srcStart + w * 4);
        }
      }
    }
  }

  /**
   * Renders a clean-room Sega Master System / Game Gear VDP test pattern:
   * - SMS / SG-1000 (`256x192` / `256x224` / `256x240`): 6-bit 64-color CRAM palette ramp
   * - Game Gear (`160x144`): 12-bit 4096-color CRAM palette ramp with optional GG LCD color correction
   * - 12-sprite scanline calibration band clipping at 8 sprites when `spriteLimit=true`
   * - 2P sprites + live `D-Pad / 1 / 2 / PAUSE-START` status strip.
   */
  private renderSmsScreen(p1: number, p2: number): void {
    const w = this.width;
    const h = this.height;
    const eff = this.getEffectiveSmsProfile();
    const isGg = eff === "game-gear";

    const putPixel = (x: number, y: number, r: number, g: number, b: number): void => {
      if (isGg && this.smsVideoOptions.ggLcdColorCorrection) {
        const [cr, cg, cb] = applyGgLcdColorCorrectionRgb(r, g, b);
        this.setPixelRgb(x, y, cr, cg, cb);
      } else {
        this.setPixelRgb(x, y, r, g, b);
      }
    };

    const scroll = (this.frameIndex >> 1) & 15;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (y >= 8 && y < 32) {
          if (isGg) {
            const col = Math.floor((x * 16) / w) & 15;
            const row = Math.floor((y - 8) / 6) & 3;
            const cram12 = ((row << 9) | (col << 4) | ((col ^ this.mediaColorSeed) & 0xf)) & 0xfff;
            const [r, g, b] = ggCram12ToRgb888(cram12);
            putPixel(x, y, r, g, b);
          } else {
            const col = Math.floor((x * 16) / w) & 15;
            const row = Math.floor((y - 8) / 6) & 3;
            const cram6 = ((row << 4) | col) & 0x3f;
            const [r, g, b] = smsCram6ToRgb888(cram6);
            putPixel(x, y, r, g, b);
          }
        } else if (y === 36 || y === h - 16) {
          putPixel(x, y, 255, 255, 255);
        } else {
          const isGrid = ((x + scroll) & 15) === 0 || (y & 15) === 0;
          putPixel(x, y, isGrid ? 32 : 12, isGrid ? 58 : 20, isGrid ? 96 : 44);
        }
      }
    }

    // 12-sprite scanline calibration band (clips at 8 sprites/scanline when spriteLimit=true)
    const maxSprites = this.smsVideoOptions.spriteLimit ? 8 : 12;
    const span = Math.max(10, Math.floor((w - 16) / 12));
    for (let s = 0; s < maxSprites; s++) {
      const sx = 8 + s * span;
      const r = s >= 8 ? 255 : 85;
      const g = s >= 8 ? 255 : 255;
      const b = s >= 8 ? 0 : 170;
      for (let dy = 0; dy < 8; dy++) {
        for (let dx = 0; dx < Math.min(8, span - 2); dx++) {
          putPixel(sx + dx, 42 + dy, r, g, b);
        }
      }
    }

    // 2P controllable sprites (1P on GG, 2P on SMS/SG-1000)
    const drawMarker = (cx: number, cy: number, rgb: readonly [number, number, number]): void => {
      for (let dy = -5; dy < 5; dy++) {
        for (let dx = -5; dx < 5; dx++) {
          const isBorder = dx === -5 || dy === -5 || dx === 4 || dy === 4;
          putPixel(
            cx + dx,
            cy + dy,
            isBorder ? 255 : rgb[0],
            isBorder ? 255 : rgb[1],
            isBorder ? 255 : rgb[2],
          );
        }
      }
    };
    drawMarker(this.p1X, this.p1Y, (p1 & PAD_BIT.A) !== 0 ? [255, 220, 48] : [64, 196, 255]);
    if (!isGg) {
      drawMarker(this.p2X, this.p2Y, (p2 & PAD_BIT.A) !== 0 ? [255, 112, 96] : [80, 232, 128]);
    }

    // Live D-Pad + 1 + 2 + Pause/Start indicator bar along bottom edge
    const smsButtons = [
      PAD_BIT.UP,
      PAD_BIT.DOWN,
      PAD_BIT.LEFT,
      PAD_BIT.RIGHT,
      PAD_BIT.A, // 1
      PAD_BIT.B, // 2
      PAD_BIT.START, // Pause / Start
    ];
    for (let i = 0; i < smsButtons.length; i++) {
      const pressed = (p1 & smsButtons[i]!) !== 0;
      const bx = 10 + i * 18;
      for (let dy = 0; dy < 8; dy++) {
        for (let dx = 0; dx < 12; dx++) {
          putPixel(
            bx + dx,
            h - 12 + dy,
            pressed ? 85 : 32,
            pressed ? 255 : 48,
            pressed ? 128 : 72,
          );
        }
      }
    }
  }

  private renderNdsSecondaryScreen(p1Buttons: number): void {
    if (!this.rgbaSecondary) return;
    const w = this.secondaryWidth;
    const h = this.secondaryHeight;
    const dim = this.lidClosed ? 0.25 : 1.0;

    // Bottom Touch Screen background grid + calibration quadrants
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const off = (y * w + x) * 4;
        const isGrid = (x & 15) === 0 || (y & 15) === 0;
        const isBorder = x < 2 || y < 2 || x >= w - 2 || y >= h - 2;
        const baseR = isBorder ? 72 : isGrid ? 24 : 12;
        const baseG = isBorder ? 132 : isGrid ? 38 : 18;
        const baseB = isBorder ? 210 : isGrid ? 58 : 30;
        this.rgbaSecondary[off] = Math.round(baseR * dim);
        this.rgbaSecondary[off + 1] = Math.round(baseG * dim);
        this.rgbaSecondary[off + 2] = Math.round(baseB * dim);
        this.rgbaSecondary[off + 3] = 255;
      }
    }

    // Dim top screen when Lid is closed
    if (this.lidClosed) {
      for (let i = 0; i < this.rgba.length; i += 4) {
        this.rgba[i] = (this.rgba[i]! >> 2) & 0xff;
        this.rgba[i + 1] = (this.rgba[i + 1]! >> 2) & 0xff;
        this.rgba[i + 2] = (this.rgba[i + 2]! >> 2) & 0xff;
      }
    }

    // Microphone live/synthetic blow level bar along bottom edge of Display 1
    const micBarW = Math.round((this.lastMicLevel / 255) * (w - 24));
    const isBlow = (this.lastMicFlags & MIC_FLAG.SYNTHETIC_BLOW) !== 0;
    const isLive = (this.lastMicFlags & MIC_FLAG.LIVE_MIC) !== 0;
    for (let y = h - 14; y < h - 6; y++) {
      for (let x = 12; x < 12 + micBarW; x++) {
        const off = (y * w + x) * 4;
        this.rgbaSecondary[off] = isBlow ? 245 : isLive ? 64 : 100;
        this.rgbaSecondary[off + 1] = isBlow ? 180 : isLive ? 220 : 140;
        this.rgbaSecondary[off + 2] = isBlow ? 60 : isLive ? 110 : 210;
        this.rgbaSecondary[off + 3] = 255;
      }
    }

    // 13-button NDS indicator strip near top of Display 1
    const ndsButtons = [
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
      PAD_BIT.LID,
    ];
    for (let i = 0; i < ndsButtons.length; i++) {
      const pressed = (p1Buttons & ndsButtons[i]!) !== 0;
      const bx = 12 + i * 14;
      for (let dy = 0; dy < 8; dy++) {
        for (let dx = 0; dx < 8; dx++) {
          const off = ((8 + dy) * w + (bx + dx)) * 4;
          this.rgbaSecondary[off] = pressed ? 88 : 34;
          this.rgbaSecondary[off + 1] = pressed ? 220 : 48;
          this.rgbaSecondary[off + 2] = pressed ? 120 : 68;
          this.rgbaSecondary[off + 3] = 255;
        }
      }
    }

    // Stylus crosshair at current absolute Display 1 touch coordinates
    const tx = this.touchX;
    const ty = this.touchY;
    const r = this.touchActive ? 8 : 4;
    for (let d = -r; d <= r; d++) {
      const px = tx + d;
      if (px >= 0 && px < w && ty >= 0 && ty < h) {
        const off = (ty * w + px) * 4;
        this.rgbaSecondary[off] = this.touchActive ? 255 : 140;
        this.rgbaSecondary[off + 1] = this.touchActive ? 230 : 190;
        this.rgbaSecondary[off + 2] = this.touchActive ? 72 : 255;
        this.rgbaSecondary[off + 3] = 255;
      }
      const py = ty + d;
      if (tx >= 0 && tx < w && py >= 0 && py < h) {
        const off = (py * w + tx) * 4;
        this.rgbaSecondary[off] = this.touchActive ? 255 : 140;
        this.rgbaSecondary[off + 1] = this.touchActive ? 230 : 190;
        this.rgbaSecondary[off + 2] = this.touchActive ? 72 : 255;
        this.rgbaSecondary[off + 3] = 255;
      }
    }
  }

  /**
   * Emits a real deterministic locked `WGP1` `SHADER_NDS_3D` command buffer (48-byte vertices,
   * 64B Slot 0 + 640B Slot 1 uniforms, 16x16 hashed texture, indexed rotating 3D geometry, and
   * Virtual RTT capture) so 3D rendering and 1x-4x scaling operate even before wasmulator-nds.wasm
   * is deployed.
   */
  private emitNds3dCommands(): void {
    const cmd = this.gpuCmdBuilder;
    if (!cmd) return;
    cmd.clear();

    const angle = (this.frameIndex * 0.04) + ((this.p1X - 128) * 0.01);
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    const tilt = 0.25 + (this.touchActive ? (this.touchY - 96) * 0.004 : 0);
    const cosT = Math.cos(tilt);
    const sinT = Math.sin(tilt);

    const texHash = 0x4e44533344544558n; // "NDS3DTEX"
    const slot0 = createDefaultNds3dSlot0(this.nds3dScale);
    slot0.disp3dcnt =
      NDS_DISP3DCNT_BIT.TEXTURE_MAPPING |
      NDS_DISP3DCNT_BIT.ALPHA_TEST |
      NDS_DISP3DCNT_BIT.ALPHA_BLENDING |
      NDS_DISP3DCNT_BIT.EDGE_MARKING;
    slot0.alphaTestRef = 0;
    slot0.wBuffer = 1;
    slot0.edgeEnable = 1;
    slot0.clearColor = [0, 0, 0, 0];

    const slot1 = createDefaultNds3dSlot1();
    slot1.edgeColors[0] = [0.08, 0.14, 0.24, 1.0];

    // 5-vertex textured pyramid (apex + 4 base corners -> 4 triangular faces = 12 indices)
    const rawPts: ReadonlyArray<readonly [number, number, number, number, number, number, number, number]> = [
      // [x, y, z, r, g, b, u, v]
      [0.0, 0.58, 0.0, 1.0, 0.92, 0.35, 0.5, 0.0],
      [-0.45, -0.38, 0.45, 0.28, 0.78, 1.0, 0.0, 1.0],
      [0.45, -0.38, 0.45, 0.32, 0.95, 0.55, 1.0, 1.0],
      [0.45, -0.38, -0.45, 0.98, 0.42, 0.52, 0.0, 1.0],
      [-0.45, -0.38, -0.45, 0.78, 0.48, 1.0, 1.0, 1.0],
    ];

    const vertexBytes = new Uint8Array(rawPts.length * NDS_3D_VERTEX_STRIDE_BYTES);
    const vf32 = new Float32Array(vertexBytes.buffer);
    const attrFlags = packNds3dVertexAttr({
      textured: true,
      polyMode: 0,
      fogEnable: false,
      alphaTest: true,
      translucent: false,
      polyId: 1,
    });

    for (let i = 0; i < rawPts.length; i++) {
      const [lx, ly, lz, cr, cg, cb, u, v] = rawPts[i]!;
      const rx = lx * cosA - lz * sinA;
      const rz0 = lx * sinA + lz * cosA;
      const ry = ly * cosT - rz0 * sinT;
      const rz = ly * sinT + rz0 * cosT;
      const wClip = 2.4 + rz;
      const base = i * 12;
      vf32[base] = rx * 1.45;
      vf32[base + 1] = ry * 1.45;
      vf32[base + 2] = rz * 0.5;
      vf32[base + 3] = wClip;
      vf32[base + 4] = cr;
      vf32[base + 5] = cg;
      vf32[base + 6] = cb;
      vf32[base + 7] = this.lidClosed ? 0.35 : 0.95;
      vf32[base + 8] = u;
      vf32[base + 9] = v;
      vf32[base + 10] = attrFlags;
      vf32[base + 11] = wClip * 256.0;
    }

    const indices = new Uint16Array([
      0, 1, 2,
      0, 2, 3,
      0, 3, 4,
      0, 4, 1,
    ]);
    const indexBytes = new Uint8Array(indices.buffer);

    cmd.pushBeginPass(0, 3, 0x00000000, 1.0);
    cmd.pushBindPipeline(ShaderPipelineId.Nds3D, 0);
    cmd.pushSetViewport(0, 0, 256, 192, 0, 1);
    cmd.pushSetScissor(0, 0, 256, 192);
    cmd.pushUploadTexture(
      texHash,
      16,
      16,
      0,
      NDS_TEX_FLAG.REPEAT_S | NDS_TEX_FLAG.REPEAT_T,
      this.ndsTex16x16,
    );
    cmd.pushBindTexture(0, texHash);
    cmd.pushSetUniforms(0, packNds3dUniformSlot0(slot0));
    cmd.pushSetUniforms(1, packNds3dUniformSlot1(slot1));
    cmd.pushUploadVertices(NDS_3D_VERTEX_STRIDE_BYTES, rawPts.length, vertexBytes);
    cmd.pushUploadIndices(GpuIndexFormat.Uint16, indices.length, indexBytes);
    cmd.pushDrawIndexed(GpuPrimitiveTopology.TriangleList, indices.length, 0, 0);
    cmd.pushCaptureVirtualRtt(0, 0, 0, 256, 192);
    cmd.pushEndPass();
  }

  /**
   * Paints a crisp 480x272 (16:9) PSP 2D HUD overlay showing neutral button indicators
   * (D-Pad, N/S/E/W, L/R, Select/Start/Home/Hold) and live 2-axis analog stick telemetry.
   */
  private renderPspHudOverlay(p1Buttons: number): void {
    const w = this.width;
    const h = this.height;
    const pspButtons = [
      PAD_BIT.UP,
      PAD_BIT.DOWN,
      PAD_BIT.LEFT,
      PAD_BIT.RIGHT,
      PAD_BIT.Y, // N
      PAD_BIT.B, // S
      PAD_BIT.A, // E
      PAD_BIT.X, // W
      PAD_BIT.L,
      PAD_BIT.R,
      PAD_BIT.SELECT,
      PAD_BIT.START,
      PAD_BIT.HOME,
      PAD_BIT.HOLD,
    ];
    for (let i = 0; i < pspButtons.length; i++) {
      const pressed = (p1Buttons & pspButtons[i]!) !== 0;
      this.drawSquare(18 + i * 12, h - 14, 8, pressed ? 0x2a : 0x00, pressed ? 0x30 : 0x01);
    }

    // Analog stick crosshair indicator in bottom-right corner
    const cx = w - 38;
    const cy = h - 38;
    const radius = 20;
    this.drawSquare(cx - radius, cy - radius, radius * 2, 0x0f, 0x2c);
    const kx = cx + Math.round((this.pspAnalogX / 32767) * (radius - 4));
    const ky = cy + Math.round((this.pspAnalogY / 32767) * (radius - 4));
    this.drawSquare(kx - 3, ky - 3, 7, this.pspHoldActive ? 0x16 : 0x28, 0x30);
  }

  /**
   * Emits a real deterministic locked `WGP1` `SHADER_PSP_GU` (`ShaderPipelineId.PspGu = 2`)
   * command stream at 480x272 (`1x-4x`):
   * - 64-byte vertex stride (16 x f32 LE) + 128-byte Uniform Slot 0
   * - Virtual EDRAM RTT pass (`render_target_id = 1`) + `CaptureVirtualRtt` + `BindVirtualRtt`
   * - Main 3D rotating textured prism responding live to the 2-axis analog stick.
   */
  private emitPspGuCommands(): void {
    const cmd = this.gpuCmdBuilder;
    if (!cmd) return;
    cmd.clear();

    const angle = this.frameIndex * 0.035 + (this.pspAnalogX / 32767) * 0.85;
    const tilt = 0.28 + (this.pspAnalogY / 32767) * 0.55;
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    const cosT = Math.cos(tilt);
    const sinT = Math.sin(tilt);

    const texHash = 0x5053504755544558n; // "PSPGUTEX"
    const slot0 = createDefaultPspGuSlot0(this.psp3dScale);
    slot0.guFlags =
      PSP_GU_FLAG_BIT.TEX |
      PSP_GU_FLAG_BIT.DEPTH_TEST |
      PSP_GU_FLAG_BIT.ALPHA_BLEND |
      PSP_GU_FLAG_BIT.ALPHA_TEST |
      PSP_GU_FLAG_BIT.FOG;
    slot0.alphaRef = 4;
    slot0.alphaMask = 0xff;
    slot0.alphaFunc = PSP_ALPHA_FUNC.GEQUAL;
    slot0.fogColor = [0.06, 0.1, 0.18, 1.0];
    slot0.fogParams = [6.0, 0.18, 1.0, 0.0];
    slot0.clearColor = [0, 0, 0, 0];

    const slot0Bytes = packPspGuUniformSlot0(slot0);

    // 5-vertex textured pyramid (64 bytes per vertex = 16 floats)
    const rawPts: ReadonlyArray<readonly [number, number, number, number, number, number, number, number]> = [
      [0.0, 0.62, 0.0, 1.0, 0.94, 0.42, 0.5, 0.0],
      [-0.5, -0.4, 0.5, 0.24, 0.82, 1.0, 0.0, 1.0],
      [0.5, -0.4, 0.5, 0.34, 0.95, 0.58, 1.0, 1.0],
      [0.5, -0.4, -0.5, 0.98, 0.44, 0.54, 0.0, 1.0],
      [-0.5, -0.4, -0.5, 0.78, 0.52, 1.0, 1.0, 1.0],
    ];

    const vertexBytes = new Uint8Array(rawPts.length * PSP_GU_VERTEX_STRIDE_BYTES);
    const vf32 = new Float32Array(vertexBytes.buffer);
    const attrFlags = packPspGuVertexAttr({
      textured: true,
      texFunc: PSP_TEX_FUNC.MODULATE,
      texAlpha: true,
      fogEnable: true,
      alphaTestEnable: true,
      alphaFunc: PSP_ALPHA_FUNC.GEQUAL,
      separateSpecular: true,
    });

    for (let i = 0; i < rawPts.length; i++) {
      const [lx, ly, lz, cr, cg, cb, u, v] = rawPts[i]!;
      const rx = lx * cosA - lz * sinA;
      const rz0 = lx * sinA + lz * cosA;
      const ry = ly * cosT - rz0 * sinT;
      const rz = ly * sinT + rz0 * cosT;
      const wClip = 2.4 + rz;
      const base = i * 16;
      // 0..16: clip_pos
      vf32[base] = rx * 1.15;
      vf32[base + 1] = ry * 1.45;
      vf32[base + 2] = rz * 0.5;
      vf32[base + 3] = wClip;
      // 16..32: color
      vf32[base + 4] = cr;
      vf32[base + 5] = cg;
      vf32[base + 6] = cb;
      vf32[base + 7] = this.pspHoldActive ? 0.45 : 0.96;
      // 32..48: specular (rgb) + fog_z (w)
      vf32[base + 8] = 0.08;
      vf32[base + 9] = 0.1;
      vf32[base + 10] = 0.14;
      vf32[base + 11] = wClip;
      // 48..56: uv
      vf32[base + 12] = u;
      vf32[base + 13] = v;
      // 56..64: attr
      vf32[base + 14] = attrFlags;
      vf32[base + 15] = 0.0;
    }

    const indices = new Uint16Array([
      0, 1, 2,
      0, 2, 3,
      0, 3, 4,
      0, 4, 1,
    ]);
    const indexBytes = new Uint8Array(indices.buffer);

    // Pass 1: Virtual EDRAM RTT target 1
    cmd.pushBeginPass(1, 3, 0xff161020, 1.0);
    cmd.pushBindPipeline(ShaderPipelineId.PspGu, 0);
    cmd.pushSetViewport(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT, 0, 1);
    cmd.pushSetScissor(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT);
    cmd.pushUploadTexture(
      texHash,
      16,
      16,
      0,
      PSP_TEX_FLAG.NEAREST,
      this.ndsTex16x16,
    );
    cmd.pushBindTexture(0, texHash);
    cmd.pushSetUniforms(0, slot0Bytes);
    cmd.pushUploadVertices(PSP_GU_VERTEX_STRIDE_BYTES, rawPts.length, vertexBytes);
    cmd.pushUploadIndices(GpuIndexFormat.Uint16, indices.length, indexBytes);
    cmd.pushDrawIndexed(GpuPrimitiveTopology.TriangleList, indices.length, 0, 0);
    cmd.pushCaptureVirtualRtt(1, 0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT);
    cmd.pushEndPass();

    // Pass 2: Primary 480x272 display pass sampling Virtual EDRAM RTT 1 + drawing main 3D prism
    cmd.pushBeginPass(0, 3, 0x00000000, 1.0);
    cmd.pushBindPipeline(ShaderPipelineId.PspGu, 0);
    cmd.pushSetViewport(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT, 0, 1);
    cmd.pushSetScissor(0, 0, PSP_GU_BASE_WIDTH, PSP_GU_BASE_HEIGHT);
    cmd.pushSetUniforms(0, slot0Bytes);
    cmd.pushBindVirtualRtt(0, 1);
    cmd.pushDrawIndexed(GpuPrimitiveTopology.TriangleList, indices.length, 0, 0);
    cmd.pushEndPass();
    void CAPTURE_RTT_FLAG;
  }

  /**
   * Paints a clean-room PSX 2D calibration strip with neutral DualShock indicators
   * (D-Pad, N/S/E/W, L1/L2/L3/R1/R2/R3, Select/Start) and dual analog stick crosshairs.
   */
  private renderPsxHudOverlay(p1Buttons: number): void {
    const w = this.width;
    const h = this.height;
    if (h >= 400) {
      this.interlacedField = (this.frameIndex & 1) === 0 ? "even" : "odd";
    }
    const psxButtons = [
      PAD_BIT.UP,
      PAD_BIT.DOWN,
      PAD_BIT.LEFT,
      PAD_BIT.RIGHT,
      PAD_BIT.Y, // N
      PAD_BIT.B, // S
      PAD_BIT.A, // E
      PAD_BIT.X, // W
      PAD_BIT.L,
      PAD_BIT.R,
      PAD_BIT.L2,
      PAD_BIT.R2,
      PAD_BIT.L3,
      PAD_BIT.R3,
      PAD_BIT.SELECT,
      PAD_BIT.START,
    ];
    for (let i = 0; i < psxButtons.length; i++) {
      const pressed = (p1Buttons & psxButtons[i]!) !== 0;
      this.drawSquare(12 + i * 10, h - 12, 6, pressed ? 0x2a : 0x00, pressed ? 0x30 : 0x01);
    }

    // Dual analog stick gauges (LX/LY and RX/RY)
    const r = 14;
    const lxCenter = w - 62;
    const rxCenter = w - 24;
    const cy = h - 30;
    this.drawSquare(lxCenter - r, cy - r, r * 2, 0x0f, 0x2c);
    this.drawSquare(rxCenter - r, cy - r, r * 2, 0x0f, 0x24);
    const lkx = lxCenter + Math.round((this.psxLeftAnalogX / 32767) * (r - 3));
    const lky = cy + Math.round((this.psxLeftAnalogY / 32767) * (r - 3));
    const rkx = rxCenter + Math.round((this.psxRightAnalogX / 32767) * (r - 3));
    const rky = cy + Math.round((this.psxRightAnalogY / 32767) * (r - 3));
    this.drawSquare(lkx - 2, lky - 2, 5, 0x28, 0x30);
    this.drawSquare(rkx - 2, rky - 2, 5, 0x2a, 0x30);
  }

  /**
   * Emits a deterministic locked `WGP1` `SHADER_PSX_3D` (`ShaderPipelineId.Psx3d = 3`)
   * command stream respecting `resolutionScale` (`1x-4x`), `pgxpEnabled`, `dithering`,
   * `trueColor24`, `deinterlace`, semi-transparency, and 1 MiB VRAM Virtual RTT.
   */
  private emitPsx3dCommands(): void {
    const cmd = this.gpuCmdBuilder;
    if (!cmd) return;
    cmd.clear();

    const opts = this.psxVideoOptions;
    const angle = this.frameIndex * 0.035 + (this.psxLeftAnalogX / 32767) * 0.85;
    const tilt = 0.28 + (this.psxRightAnalogY / 32767) * 0.55;
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    const cosT = Math.cos(tilt);
    const sinT = Math.sin(tilt);

    const texHash = 0x5053583344544558n; // "PSX3DTEX"
    const slot0 = createDefaultPsx3dSlot0(opts.resolutionScale, this.width, this.height);
    let psxFlags = 0;
    if (opts.pgxpEnabled) psxFlags |= PSX_3D_FLAG_BIT.PGXP_ENABLED;
    if (opts.dithering) psxFlags |= PSX_3D_FLAG_BIT.DITHER_ENABLED;
    if (opts.trueColor24) psxFlags |= PSX_3D_FLAG_BIT.TRUE_COLOR_24;
    if (opts.deinterlace === "bob") psxFlags |= PSX_3D_FLAG_BIT.INTERLACED_BOB;
    slot0.psxFlags = psxFlags;
    slot0.blendMode = PSX_BLEND_MODE.OPAQUE;
    slot0.clearColor = [0.06, 0.08, 0.14, 1.0];
    const slot0Bytes = packPsx3dUniformSlot0(slot0);

    const rawPts: ReadonlyArray<readonly [number, number, number, number, number, number, number, number]> = [
      [0.0, 0.58, 0.0, 0.55, 0.52, 0.28, 0.5, 0.0],
      [-0.48, -0.38, 0.48, 0.22, 0.52, 0.62, 0.0, 1.0],
      [0.48, -0.38, 0.48, 0.25, 0.6, 0.35, 1.0, 1.0],
      [0.48, -0.38, -0.48, 0.62, 0.28, 0.34, 0.0, 1.0],
      [-0.48, -0.38, -0.48, 0.48, 0.32, 0.62, 1.0, 1.0],
    ];

    const vertexBytes = new Uint8Array(rawPts.length * PSX_3D_VERTEX_STRIDE_BYTES);
    const vf32 = new Float32Array(vertexBytes.buffer);
    const attrFlags = packPsx3dVertexAttr({
      textured: true,
      rawTexture: false,
      semiTransparent: false,
      dither: true,
      gouraud: true,
      texDepth: PSX_TEX_DEPTH.DIRECT15,
      alphaTestDiscard: true,
    });

    for (let i = 0; i < rawPts.length; i++) {
      const [lx, ly, lz, cr, cg, cb, u, v] = rawPts[i]!;
      const rx = lx * cosA - lz * sinA;
      const rz0 = lx * sinA + lz * cosA;
      const ry = ly * cosT - rz0 * sinT;
      const rz = ly * sinT + rz0 * cosT;
      const wClip = 2.4 + rz;
      const base = i * 12;
      vf32[base] = rx * 1.4;
      vf32[base + 1] = ry * 1.4;
      vf32[base + 2] = rz * 0.45;
      vf32[base + 3] = wClip;
      vf32[base + 4] = cr;
      vf32[base + 5] = cg;
      vf32[base + 6] = cb;
      vf32[base + 7] = 1.0;
      vf32[base + 8] = u;
      vf32[base + 9] = v;
      vf32[base + 10] = attrFlags;
      vf32[base + 11] = wClip;
    }

    const indices = new Uint16Array([
      0, 1, 2,
      0, 2, 3,
      0, 3, 4,
      0, 4, 1,
    ]);
    const indexBytes = new Uint8Array(indices.buffer);

    // Pass 1: Virtual 1 MiB VRAM RTT slot 1
    cmd.pushBeginPass(1, 3, 0xff221610, 1.0);
    cmd.pushBindPipeline(ShaderPipelineId.Psx3d, PSX_BLEND_MODE.OPAQUE);
    cmd.pushSetViewport(0, 0, this.width, this.height, 0, 1);
    cmd.pushSetScissor(0, 0, this.width, this.height);
    cmd.pushUploadTexture(texHash, 16, 16, 0, PSX_TEX_FLAG.REPEAT_U | PSX_TEX_FLAG.REPEAT_V, this.ndsTex16x16);
    cmd.pushBindTexture(0, texHash);
    cmd.pushSetUniforms(0, slot0Bytes);
    cmd.pushUploadVertices(PSX_3D_VERTEX_STRIDE_BYTES, rawPts.length, vertexBytes);
    cmd.pushUploadIndices(GpuIndexFormat.Uint16, indices.length, indexBytes);
    cmd.pushDrawIndexed(GpuPrimitiveTopology.TriangleList, indices.length, 0, 0);
    cmd.pushCaptureVirtualRtt(1, 0, 0, this.width, this.height);
    cmd.pushEndPass();

    // Pass 2: Primary PSX display pass sampling Virtual VRAM RTT 1 + drawing main 3D pyramid
    cmd.pushBeginPass(0, 3, 0xff24140e, 1.0);
    cmd.pushBindPipeline(ShaderPipelineId.Psx3d, PSX_BLEND_MODE.OPAQUE);
    cmd.pushSetViewport(0, 0, this.width, this.height, 0, 1);
    cmd.pushSetScissor(0, 0, this.width, this.height);
    cmd.pushSetUniforms(0, slot0Bytes);
    cmd.pushBindVirtualRtt(0, 1);
    cmd.pushDrawIndexed(GpuPrimitiveTopology.TriangleList, indices.length, 0, 0);
    cmd.pushEndPass();
  }

  /**
   * Emits a deterministic locked `WGP1` `SHADER_N64_RDP` (`ShaderPipelineId.N64Rdp = 4`) stream:
   * - Always includes HLE 48-byte vertices + 96-byte Slot 0 (for WebGPU HLE & WebGL2 fallback)
   * - When `rdpMode === "webgpu-lle"`, also sets `BindPipeline` bit 0 and attaches Slot 4 `"RDP1"`
   *   64-bit RDP command list + Slot 5 `4096`-byte TMEM snapshot for WebGPU Compute Parallel LLE RDP.
   */
  private emitN64RdpCommands(): void {
    const cmd = this.gpuCmdBuilder;
    if (!cmd) return;
    cmd.clear();

    const opts = this.n64Config.videoOptions;
    let pipeFlags = 0;
    if (opts.rdpMode === "webgpu-lle") pipeFlags |= N64_PIPELINE_FLAG.COMPUTE_LLE;
    if (opts.viAaDivot) pipeFlags |= N64_PIPELINE_FLAG.VI_AA_DIVOT;
    if (opts.viGamma) pipeFlags |= N64_PIPELINE_FLAG.VI_GAMMA;
    if (opts.widescreen16x9) pipeFlags |= N64_PIPELINE_FLAG.WIDESCREEN_16_9;

    const slot0 = createDefaultN64RdpSlot0(opts.internalScale, this.width, this.height);
    slot0.primColor = [0.95, 0.85, 0.35, 1.0];
    slot0.envColor = [0.22, 0.45, 0.88, 1.0];
    slot0.fogColor = [0.06, 0.1, 0.18, 1.0];
    slot0.blendColor = [0, 0, 0, 0.05];
    // 1-cycle Modulate Tex0 * Shade
    slot0.combineRegs = [0x00127fff, 0xfffff3f8, 0x00000000, 0x00000000];
    slot0.viFlags = [
      this.width,
      this.height,
      N64_TEX_FLAG.TEXTURED | N64_TEX_FLAG.BILINEAR | N64_TEX_FLAG.FOG_ENABLE,
      packN64ViCtrl({
        aaDivot: opts.viAaDivot,
        gamma: opts.viGamma,
        widescreen16x9: opts.widescreen16x9,
        internalScale: opts.internalScale,
      }),
    ];

    const angle = this.frameIndex * 0.03 + (this.n64AnalogX / 32767) * 0.75;
    const tilt = 0.25 + (this.n64AnalogY / 32767) * 0.45;
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    const cosT = Math.cos(tilt);
    const sinT = Math.sin(tilt);

    const pts: ReadonlyArray<readonly [number, number, number, number, number, number, number, number]> = [
      [0.0, 0.62, 0.0, 0.95, 0.32, 0.26, 0.5, 0.0],
      [-0.55, -0.42, 0.45, 0.24, 0.88, 0.42, 0.0, 1.0],
      [0.55, -0.42, 0.45, 0.28, 0.54, 0.96, 1.0, 1.0],
    ];
    const vBytes = new Uint8Array(pts.length * N64_RDP_VERTEX_STRIDE_BYTES);
    const vf = new Float32Array(vBytes.buffer);
    for (let i = 0; i < pts.length; i++) {
      const [lx, ly, lz, r, g, b, u, v] = pts[i]!;
      const rx = lx * cosA - lz * sinA;
      const rz0 = lx * sinA + lz * cosA;
      const ry = ly * cosT - rz0 * sinT;
      const rz = ly * sinT + rz0 * cosT;
      const wClip = 2.2 + rz;
      const o = i * 12;
      vf[o] = rx * 1.35;
      vf[o + 1] = ry * 1.35;
      vf[o + 2] = rz * 0.4;
      vf[o + 3] = wClip;
      vf[o + 4] = r;
      vf[o + 5] = g;
      vf[o + 6] = b;
      vf[o + 7] = 1.0;
      vf[o + 8] = u;
      vf[o + 9] = v;
      vf[o + 10] = 0.08; // fog factor
      vf[o + 11] = 0.5; // prim_lod_frac
    }

    const indices = new Uint16Array([0, 1, 2]);
    const texHash = 0x4e36345445583031n; // "N64TEX01"

    cmd.pushBeginPass(0, 3, 0xff16100a, 1.0);
    cmd.pushBindPipeline(ShaderPipelineId.N64Rdp, pipeFlags);
    cmd.pushSetViewport(0, 0, this.width, this.height, 0, 1);
    cmd.pushSetScissor(0, 0, this.width, this.height);
    cmd.pushUploadTexture(
      texHash,
      16,
      16,
      0,
      N64_TEX_FLAG.TEXTURED | N64_TEX_FLAG.BILINEAR,
      this.ndsTex16x16,
    );
    cmd.pushBindTexture(0, texHash);
    cmd.pushSetUniforms(0, packN64RdpUniformSlot0(slot0));

    if (opts.rdpMode === "webgpu-lle") {
      // Attach Slot 4 "RDP1" 64-bit RDP command list & Slot 5 4096 B TMEM snapshot
      const scXh = (this.width * 4) & 0xfff;
      const scYh = (this.height * 4) & 0xfff;
      const rdpCmds = [
        {
          hi: (N64_RDP_CMD.SET_COLOR_IMAGE << 24) | (2 << 19) | ((this.width - 1) & 0x3ff),
          lo: 0x00100000,
        },
        {
          hi: (N64_RDP_CMD.SET_SCISSOR << 24),
          lo: (scXh << 12) | scYh,
        },
        {
          hi: (N64_RDP_CMD.SET_OTHER_MODES << 24) | (3 << 20), // Fill cycle mode
          lo: 0,
        },
        {
          hi: N64_RDP_CMD.SET_FILL_COLOR << 24,
          lo: 0x08430843, // Dark slate RGBA5551 pair
        },
        {
          hi: (N64_RDP_CMD.FILL_RECTANGLE << 24) | (((this.width - 1) * 4) << 12) | ((this.height - 1) * 4),
          lo: 0,
        },
        {
          hi: N64_RDP_CMD.SET_FILL_COLOR << 24,
          lo: 0xf83ff83f, // Accent magenta/gold RGBA5551
        },
        {
          hi: (N64_RDP_CMD.FILL_RECTANGLE << 24) | ((220 * 4) << 12) | (180 * 4),
          lo: ((100 * 4) << 12) | (60 * 4),
        },
        { hi: N64_RDP_CMD.SYNC_FULL << 24, lo: 0 },
      ];
      const rdp1Payload = packN64Rdp1Payload(
        {
          fbWidth: this.width,
          fbHeight: this.height,
          fbOrigin: 0x00100000,
          fbFormatSize: (0 << 2) | 2, // RGBA16
          zbOrigin: 0x00200000,
          flags:
            (opts.internalScale & N64_RDP1_FLAG.INTERNAL_SCALE_MASK) |
            N64_RDP1_FLAG.TMEM_DIRTY |
            N64_RDP1_FLAG.ZBUF_ENABLE,
        },
        rdpCmds,
      );
      cmd.pushSetUniforms(N64_RDP_LLE_SLOT, rdp1Payload);
      cmd.pushSetUniforms(N64_RDP_TMEM_SLOT, this.n64TmemSnapshot);
    }

    cmd.pushUploadVertices(N64_RDP_VERTEX_STRIDE_BYTES, pts.length, vBytes);
    cmd.pushUploadIndices(GpuIndexFormat.Uint16, indices.length, new Uint8Array(indices.buffer));
    cmd.pushDrawIndexed(GpuPrimitiveTopology.TriangleList, indices.length, 0, 0);
    cmd.pushEndPass();
  }

  /**
   * Renders a crisp NEC PC-9801 / PC-9821 preview surface:
   * - 640x480 31.4 kHz PC-9821 PEGC 256-color gradient + Kanji block verification tiles
   * - 640x400 24.8 kHz GDC/GRCG/EGC 16-color GRB444 palette + optional 24 kHz scanlines
   * - Live 16x8 scan-code keyboard matrix indicators, 2P OPN Joypad sprites, Bus Mouse reticle,
   *   and FDD0/FDD1/HDD0 CoW/CD-ROM telemetry strip.
   */
  private renderPc98Screen(p1Buttons: number, p2Buttons: number): void {
    const w = this.width;
    const h = this.height;
    const isPegc480 = this.pc98Config.profile === "pc9821" && h >= PC98_DISPLAY_HEIGHT_31K;
    const isVx = this.pc98Config.profile === "pc9801vx";
    const bg: readonly [number, number, number] = isPegc480
      ? [10, 18, 36]
      : isVx
        ? [12, 22, 32]
        : [8, 16, 24];
    const gridCol: readonly [number, number, number] = isPegc480 ? [28, 52, 92] : [22, 48, 66];
    const accent: readonly [number, number, number] = isPegc480
      ? [88, 180, 255]
      : isVx
        ? [96, 232, 160]
        : [255, 200, 72];
    const white: readonly [number, number, number] = [240, 246, 255];

    const scroll = (this.frameIndex * 2) & 31;
    const viewportTop = 52;
    const viewportBottom = h - 56;

    for (let y = 0; y < h; y++) {
      const inViewport = y >= viewportTop && y < viewportBottom;
      const isScanlineBlank = inViewport && this.pc98Config.scanlines24k && (y & 1) === 1;
      for (let x = 0; x < w; x++) {
        if (isScanlineBlank) {
          this.setPixelRgb(x, y, 0, 0, 0);
          continue;
        }
        if (y >= 10 && y < 42) {
          if (isPegc480) {
            // Smooth 256-color PC-9821 PEGC packed-pixel gradient swatch bar
            const idx = Math.min(255, Math.floor((x * 256) / w));
            const r = ((idx * 3) & 0xff);
            const g = ((255 - idx + ((idx & 0x1f) << 3)) & 0xff);
            const b = ((64 + (idx >>> 1)) & 0xff);
            this.setPixelRgb(x, y, r, g, b);
          } else {
            // 16-color GDC/EGC GRB444 analog palette swatches
            const idx = Math.min(15, Math.floor((x * 16) / w));
            const r = ((idx & 2) !== 0 ? 180 : 30) + ((idx & 8) !== 0 ? 75 : 0);
            const g = ((idx & 4) !== 0 ? 180 : 30) + ((idx & 8) !== 0 ? 75 : 0);
            const b = ((idx & 1) !== 0 ? 180 : 30) + ((idx & 8) !== 0 ? 75 : 0);
            this.setPixelRgb(x, y, Math.min(255, r), Math.min(255, g), Math.min(255, b));
          }
        } else if (y === viewportTop - 4 || y === viewportBottom + 4) {
          this.setPixelRgb(x, y, white[0], white[1], white[2]);
        } else if (inViewport) {
          const gx = (x + scroll) & 31;
          const gy = (y - viewportTop) & 31;
          const c = gx === 0 || gy === 0 ? gridCol : bg;
          this.setPixelRgb(x, y, c[0], c[1], c[2]);
        } else {
          this.setPixelRgb(x, y, bg[0], bg[1], bg[2]);
        }
      }
    }

    // Crisp 16x16 Kanji-style verification glyph tiles ("PC98" + JIS box glyph) in upper viewport
    const tileY = viewportTop + 14;
    const kanjiGlyph: readonly number[] = [
      0x7ffe, 0x4002, 0x5ffa, 0x500a, 0x5ffa, 0x500a, 0x5ffa, 0x4002,
      0x7ffe, 0x0180, 0x3ffc, 0x0180, 0x7ffe, 0x0180, 0x0180, 0x0180,
    ];
    for (let t = 0; t < 4; t++) {
      const ox = 24 + t * 24;
      for (let gy = 0; gy < 16; gy++) {
        const bits = kanjiGlyph[gy]!;
        for (let gx = 0; gx < 16; gx++) {
          if ((bits & (0x8000 >>> gx)) !== 0) {
            this.setPixelRgb(ox + gx, tileY + gy, accent[0], accent[1], accent[2]);
          }
        }
      }
    }

    // Controllable P1 & P2 OPN Joypad sprites inside viewport
    const vpSpan = Math.max(32, viewportBottom - viewportTop - 32);
    const s1x = Math.max(16, Math.min(w - 16, this.p1X * 2));
    const s1y = viewportTop + 16 + (this.p1Y % vpSpan);
    const s1Color: readonly [number, number, number] =
      (p1Buttons & PAD_BIT.A) !== 0
        ? [255, 210, 64]
        : (p1Buttons & PAD_BIT.B) !== 0
          ? [255, 88, 96]
          : accent;
    this.drawRectRgb(s1x - 8, s1y - 8, 16, 16, s1Color, white);

    const s2x = Math.max(16, Math.min(w - 16, this.p2X * 2));
    const s2y = viewportTop + 16 + (this.p2Y % vpSpan);
    const s2Color: readonly [number, number, number] =
      (p2Buttons & PAD_BIT.A) !== 0
        ? [120, 255, 160]
        : (p2Buttons & PAD_BIT.B) !== 0
          ? [240, 120, 255]
          : [90, 210, 200];
    this.drawRectRgb(s2x - 7, s2y - 7, 14, 14, s2Color, white);

    // Re-apply 24 kHz odd scanline darkening when scanlines24k is active
    if (this.pc98Config.scanlines24k) {
      for (let y = viewportTop + 1; y < viewportBottom; y += 2) {
        const rowOff = y * w * 4;
        for (let x = 0; x < w; x++) {
          const off = rowOff + x * 4;
          this.rgba[off] = 0;
          this.rgba[off + 1] = 0;
          this.rgba[off + 2] = 0;
          this.rgba[off + 3] = 255;
        }
      }
    }

    // Relative PC-98 Bus Mouse reticle
    if (
      this.mouseButtons !== 0 ||
      (this.decodedInput.pointerFlags & POINTER_FLAG.RELATIVE) !== 0
    ) {
      const mx = Math.max(8, Math.min(w - 9, this.mouseX * 2));
      const my = Math.max(viewportTop + 8, Math.min(viewportBottom - 9, this.mouseY * 2));
      const mc: readonly [number, number, number] =
        (this.mouseButtons & 1) !== 0
          ? [255, 224, 64]
          : (this.mouseButtons & 2) !== 0
            ? [255, 96, 120]
            : white;
      this.drawRectRgb(mx - 6, my - 1, 13, 3, mc, mc);
      this.drawRectRgb(mx - 1, my - 6, 3, 13, mc, mc);
    }

    // Bottom telemetry strip: 16x8 PC-98 scan-code matrix LEDs + 4 media slot LEDs (FDD0/FDD1/HDD0 CoW/CDROM)
    const stripY = viewportBottom + 12;
    for (let row = 0; row < 16; row++) {
      const byte = this.decodedInput.keyboardMatrix[row] ?? 0;
      const cellX = 16 + row * 24;
      for (let col = 0; col < 8; col++) {
        const pressed = (byte & (1 << col)) !== 0;
        const c: readonly [number, number, number] = pressed ? accent : [32, 46, 68];
        this.drawRectRgb(cellX + (col & 3) * 5, stripY + (col >> 2) * 10, 4, 8, c, c);
      }
    }
    const slotStates: readonly [boolean, readonly [number, number, number]][] = [
      [this.mediaSlots.has(PC98_MEDIA_SLOT.FDD0), [80, 220, 120]],
      [this.mediaSlots.has(PC98_MEDIA_SLOT.FDD1), [80, 200, 240]],
      [
        this.pc98HddMounted,
        this.pc98CowBlocks.size > 0 ? [255, 190, 64] : [120, 230, 160],
      ],
      [this.mediaSlots.has(PC98_MEDIA_SLOT.CDROM), [200, 140, 255]],
    ];
    for (let i = 0; i < slotStates.length; i++) {
      const [mounted, activeCol] = slotStates[i]!;
      const c: readonly [number, number, number] = mounted ? activeCol : [36, 44, 58];
      this.drawRectRgb(420 + i * 50, stripY + 2, 40, 16, c, white);
    }
  }

  /**
   * Renders a clean-room Sharp X68000 / X68030 multi-layer CRTC + Cynthia + Vicon test pattern
   * across dynamic resolutions (`256×256`, `512×512`, `768×512`, `1024×512`), visibly toggling
   * Text plane, GVRAM gradient/grid, BG0/BG1 tiles, and Cynthia sprites (incl. extended sprite
   * limit), plus 2P joypad, Bus Mouse reticle, keyboard matrix, and CoW HDD telemetry bars.
   */
  private renderX68kScreen(p1Buttons: number, p2Buttons: number): void {
    const w = this.width;
    const h = this.height;
    const opts = this.x68kConfig.videoOptions;
    const is030 = this.x68kConfig.profile === "x68030";
    const isAce = this.x68kConfig.profile === "x68000-ace";
    const scroll = (this.frameIndex * 2) & 31;

    // 1. Base backdrop + optional GVRAM layer (RGB555I style rich color bands)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let r = is030 ? 14 : isAce ? 18 : 10;
        let g = is030 ? 18 : isAce ? 14 : 16;
        let b = is030 ? 34 : isAce ? 26 : 30;

        if (opts.gvramEnabled) {
          if (y >= 16 && y < 44) {
            const band = Math.floor((x * 8) / w) & 7;
            const colors: ReadonlyArray<readonly [number, number, number]> = [
              [240, 240, 248],
              [248, 208, 48],
              [48, 224, 248],
              [56, 224, 96],
              [232, 72, 224],
              [240, 64, 72],
              [64, 112, 248],
              [24, 28, 40],
            ];
            const c = colors[band]!;
            r = c[0];
            g = c[1];
            b = c[2];
          } else {
            const grid = (((x + scroll) & 31) === 0 || (y & 31) === 0);
            if (grid) {
              r = is030 ? 38 : 26;
              g = is030 ? 58 : 48;
              b = is030 ? 96 : 76;
            }
          }
        }

        // 2. Optional BG0/BG1 scrollable tile layer (Cynthia checkerboard band)
        if (opts.bgEnabled && y >= 52 && y < 84) {
          const tile = (((x + scroll) >> 4) + (y >> 4)) & 1;
          r = tile ? 42 : 20;
          g = tile ? 132 : 76;
          b = tile ? 168 : 104;
        }

        this.setPixelRgb(x, y, r, g, b);
      }
    }

    // 3. Optional Text Plane (TVRAM crisp phosphor status header & JIS bar)
    if (opts.textEnabled) {
      this.drawRectRgb(8, 6, Math.max(16, w - 16), 6, [180, 232, 255], [240, 248, 255]);
      // RAM capacity pips (2..12 MiB)
      for (let mb = 0; mb < this.x68kConfig.ramMb; mb++) {
        this.drawRectRgb(12 + mb * 10, h - 28, 7, 6, [96, 224, 160], [216, 248, 232]);
      }
    }

    // 4. Optional Cynthia Sprites layer (2P sprites + scanline sprite bar)
    if (opts.spritesEnabled) {
      const spriteCount = opts.extendedSpriteLimit ? 24 : 16;
      const sprY = Math.min(h - 48, 96);
      for (let i = 0; i < spriteCount; i++) {
        const sx = 12 + i * 10;
        if (sx + 8 < w) {
          this.drawRectRgb(sx, sprY, 8, 8, i >= 16 ? [248, 176, 48] : [80, 200, 248]);
        }
      }
      // P1 & P2 movable 16x16 sprites
      const p1Fill: readonly [number, number, number] =
        (p1Buttons & PAD_BIT.A) !== 0 ? [248, 212, 64] : [80, 216, 255];
      const p2Fill: readonly [number, number, number] =
        (p2Buttons & PAD_BIT.A) !== 0 ? [248, 108, 128] : [112, 232, 128];
      this.drawRectRgb(this.p1X - 8, this.p1Y - 8, 16, 16, p1Fill, [255, 255, 255]);
      this.drawRectRgb(this.p2X - 8, this.p2Y - 8, 16, 16, p2Fill, [255, 255, 255]);
    }

    // Bus Mouse reticle
    const mx = Math.max(4, Math.min(w - 5, this.mouseX));
    const my = Math.max(4, Math.min(h - 5, this.mouseY));
    const mouseCol: readonly [number, number, number] =
      this.mouseButtons !== 0 ? [255, 96, 96] : [255, 240, 128];
    this.drawRectRgb(mx - 4, my - 1, 9, 3, mouseCol);
    this.drawRectRgb(mx - 1, my - 4, 3, 9, mouseCol);

    // Bottom status strip: keyboard matrix activity + FDD0/FDD1/HDD0 CoW indicator
    for (let row = 0; row < 15; row++) {
      const active = (this.decodedInput.keyboardMatrix[row] ?? 0) !== 0;
      const rx = 12 + row * 12;
      if (rx + 8 < w) {
        this.drawRectRgb(rx, h - 14, 8, 8, active ? [112, 248, 144] : [36, 48, 64]);
      }
    }
  }

  /**
   * Renders a clean-room Dreamcast HUD strip on Display 0 (`640x480`) showing Maple 11-button
   * states, analog stick position, and live analog L/R trigger gauges (`LT` / `RT`).
   */
  private renderDcHudOverlay(p1Buttons: number): void {
    const w = this.width;
    const h = this.height;
    const dcButtons = [
      PAD_BIT.UP,
      PAD_BIT.DOWN,
      PAD_BIT.LEFT,
      PAD_BIT.RIGHT,
      PAD_BIT.A,
      PAD_BIT.B,
      PAD_BIT.X,
      PAD_BIT.Y,
      PAD_BIT.L,
      PAD_BIT.R,
      PAD_BIT.START,
    ];
    for (let i = 0; i < dcButtons.length; i++) {
      const pressed = (p1Buttons & dcButtons[i]!) !== 0;
      this.drawSquare(16 + i * 14, h - 16, 10, pressed ? 0x2a : 0x00, pressed ? 0x30 : 0x01);
    }

    // Analog L & R trigger pressure bars
    const ltFill = Math.round((this.dcTriggerL / 32767) * 60);
    const rtFill = Math.round((this.dcTriggerR / 32767) * 60);
    this.drawRectRgb(w - 156, h - 22, 64, 10, [18, 28, 42], [180, 200, 224]);
    if (ltFill > 0) this.drawRectRgb(w - 154, h - 20, ltFill, 6, [84, 212, 255]);
    this.drawRectRgb(w - 82, h - 22, 64, 10, [18, 28, 42], [180, 200, 224]);
    if (rtFill > 0) this.drawRectRgb(w - 80, h - 20, rtFill, 6, [255, 168, 72]);
  }

  /**
   * Renders the live `48 x 32` monochrome VMU Secondary LCD (`display_id = 1`) into
   * `this.rgbaSecondary`, reflecting active Maple buttons, analog L/R triggers, and frame motion.
   */
  private renderDcVmuLcd(p1Buttons: number): void {
    const buf = this.rgbaSecondary;
    if (!buf || this.secondaryWidth !== DC_VMU_LCD_WIDTH || this.secondaryHeight !== DC_VMU_LCD_HEIGHT) {
      return;
    }
    const w = DC_VMU_LCD_WIDTH;
    const h = DC_VMU_LCD_HEIGHT;
    const setVmuPx = (x: number, y: number, on: boolean): void => {
      if (x < 0 || x >= w || y < 0 || y >= h) return;
      const off = (y * w + x) * 4;
      // Authentic monochrome green-gray VMU reflective LCD tones
      buf[off] = on ? 22 : 162;
      buf[off + 1] = on ? 38 : 186;
      buf[off + 2] = on ? 30 : 158;
      buf[off + 3] = 255;
    };

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const border = x === 0 || y === 0 || x === w - 1 || y === h - 1;
        setVmuPx(x, y, border);
      }
    }

    // Animated diamond emblem in upper-center reflecting live frame ticking
    const cx = 24 + ((this.frameIndex >> 2) % 7) - 3;
    const cy = 11;
    const radius = (p1Buttons & PAD_BIT.A) !== 0 ? 6 : 5;
    for (let dy = -radius; dy <= radius; dy++) {
      for (let dx = -radius; dx <= radius; dx++) {
        const d = Math.abs(dx) + Math.abs(dy);
        if (d === radius || d === radius - 1 || d <= 1) {
          setVmuPx(cx + dx, cy + dy, true);
        }
      }
    }

    // Trigger pressure mini-bars on VMU LCD (y = 22..24)
    const ltCols = Math.min(18, Math.round((this.dcTriggerL / 32767) * 18));
    const rtCols = Math.min(18, Math.round((this.dcTriggerR / 32767) * 18));
    for (let i = 0; i < ltCols; i++) {
      setVmuPx(4 + i, 22, true);
      setVmuPx(4 + i, 23, true);
    }
    for (let i = 0; i < rtCols; i++) {
      setVmuPx(43 - i, 22, true);
      setVmuPx(43 - i, 23, true);
    }

    // Bottom 8-dot button telemetry row on VMU LCD (y = 27..28)
    const bits = [
      PAD_BIT.UP,
      PAD_BIT.DOWN,
      PAD_BIT.LEFT,
      PAD_BIT.RIGHT,
      PAD_BIT.A,
      PAD_BIT.B,
      PAD_BIT.X,
      PAD_BIT.Y,
    ];
    for (let i = 0; i < bits.length; i++) {
      const pressed = (p1Buttons & bits[i]!) !== 0;
      const bx = 5 + i * 5;
      setVmuPx(bx, 27, true);
      setVmuPx(bx + 1, 27, pressed);
      setVmuPx(bx, 28, pressed);
      setVmuPx(bx + 1, 28, pressed);
    }
  }

  /**
   * Emits a deterministic locked `WGP1` `SHADER_DC_PVR2` (`ShaderPipelineId.DcPvr2 = 5`) scene:
   * - Locked 64-byte `DcPvr2Vertex` stride, 96-byte Slot 0, 512-byte Slot 1 128-entry fog table
   * - Opaque textured backdrop quad (`list_type = 0`, `shadow_affected`)
   * - 2-Volume Modifier Volume shadow quad (`list_type = 1`, `FirstPolygonInclude`)
   * - Punch-Through cutout quad (`list_type = 4`)
   * - Overlapping Translucent quads submitted near-then-far (`list_type = 2`, `oit_preferred`)
   *   exercising WebGPU per-pixel OIT depth-sorted resolve.
   */
  private emitDcPvr2Commands(): void {
    const cmd = this.gpuCmdBuilder;
    if (!cmd) return;
    cmd.clear();

    const opts = this.dcConfig.videoOptions;
    const displayCtrl = packDcPvr2DisplayCtrl({
      vga: this.dcConfig.cable === "vga",
      widescreen16x9: opts.widescreen16x9,
      oitEnabled: opts.oitEnabled,
      modifierVolumes: opts.modifierVolumes,
    });

    const texHash = 0x4443505652325458n; // "DCPVR2TX"
    const makeQuad = (
      x0: number,
      y0: number,
      x1: number,
      y1: number,
      invW: number,
      base: readonly [number, number, number, number],
      offset: readonly [number, number, number, number],
      texEnv: number,
      ptRef: number,
    ): Uint8Array => {
      const pts: ReadonlyArray<readonly [number, number, number, number]> = [
        [x0, y1, 0, 0],
        [x0, y0, 0, 1],
        [x1, y0, 1, 1],
        [x0, y1, 0, 0],
        [x1, y0, 1, 1],
        [x1, y1, 1, 0],
      ];
      const out = new Uint8Array(pts.length * DC_PVR2_VERTEX_STRIDE_BYTES);
      const f = new Float32Array(out.buffer);
      const zNorm = invW / (invW + 1.0);
      for (let i = 0; i < pts.length; i++) {
        const o = i * 16;
        f[o] = pts[i]![0];
        f[o + 1] = pts[i]![1];
        f[o + 2] = zNorm;
        f[o + 3] = invW;
        f[o + 4] = base[0];
        f[o + 5] = base[1];
        f[o + 6] = base[2];
        f[o + 7] = base[3];
        f[o + 8] = offset[0];
        f[o + 9] = offset[1];
        f[o + 10] = offset[2];
        f[o + 11] = offset[3];
        f[o + 12] = pts[i]![2];
        f[o + 13] = pts[i]![3];
        f[o + 14] = texEnv;
        f[o + 15] = ptRef;
      }
      return out;
    };

    const shift = Math.sin(this.frameIndex * 0.04 + (this.dcAnalogX / 32767) * 0.5) * 0.08;
    const slot0 = createDefaultDcPvr2Slot0(opts.internalScale, this.width, this.height);
    slot0.fogColor = [0.05, 0.09, 0.16, 1.0];
    slot0.pvrParams = [this.width, this.height, 0.5, 0.45];
    slot0.fogParams = [128.0, 0.0, 0.6, opts.internalScale];
    slot0.blendModes = [DC_BLEND_FACTOR.SRC_ALPHA, DC_BLEND_FACTOR.INV_SRC_ALPHA, 0, 0];

    // Begin main pass (Reverse-Z 1/w cleared to 0.0)
    cmd.pushBeginPass(0, 3, 0xff16100a, 0.0);
    cmd.pushSetViewport(0, 0, this.width, this.height, 0, 1);
    cmd.pushSetScissor(0, 0, this.width, this.height);
    cmd.pushSetUniforms(1, packDcPvr2FogTable(this.dcFogTable));
    cmd.pushUploadTexture(texHash, 16, 16, 0, DC_TEX_FLAG.BILINEAR, this.ndsTex16x16);
    cmd.pushBindTexture(0, texHash);

    // 1. Opaque textured quad (shadow_affected = true, table fog)
    const opaqueFlags = packDcPvr2BindFlags({
      listType: DC_LIST_TYPE.OPAQUE,
      depthWrite: true,
      depthFunc: DC_DEPTH_FUNC.GEQUAL,
      textured: true,
      fogMode: DC_FOG_MODE.TABLE,
      shadowAffected: true,
    });
    slot0.flagsExt = [opaqueFlags, DC_TEX_FLAG.BILINEAR, 0, displayCtrl];
    cmd.pushBindPipeline(ShaderPipelineId.DcPvr2, opaqueFlags);
    cmd.pushSetUniforms(0, packDcPvr2UniformSlot0(slot0));
    cmd.pushUploadVertices(
      DC_PVR2_VERTEX_STRIDE_BYTES,
      6,
      makeQuad(-0.72, -0.62, 0.72, 0.62, 0.35, [0.85, 0.9, 1.0, 1.0], [0, 0, 0, 0], DC_TEX_ENV_MODE.MODULATE, 0),
    );
    cmd.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);

    // 2. Modifier Volume shadow quad (list_type = 1, FirstPolygonInclude = 1.0)
    if (opts.modifierVolumes) {
      const mvFlags = packDcPvr2BindFlags({
        listType: DC_LIST_TYPE.OPAQUE_MV,
        depthWrite: false,
        depthFunc: DC_DEPTH_FUNC.GEQUAL,
        fogMode: DC_FOG_MODE.OFF,
      });
      slot0.flagsExt = [mvFlags, 0, 0, displayCtrl];
      cmd.pushBindPipeline(ShaderPipelineId.DcPvr2, mvFlags);
      cmd.pushSetUniforms(0, packDcPvr2UniformSlot0(slot0));
      cmd.pushUploadVertices(
        DC_PVR2_VERTEX_STRIDE_BYTES,
        6,
        makeQuad(-0.45 + shift, -0.45, 0.15 + shift, 0.45, 0.55, [0, 0, 0, 1], [0, 0, 0, DC_MV_TAG.FIRST_POLYGON_INCLUDE], 0, 0),
      );
      cmd.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    }

    // 3. Punch-Through quad (list_type = 4)
    const ptFlags = packDcPvr2BindFlags({
      listType: DC_LIST_TYPE.PUNCH_THROUGH,
      depthWrite: true,
      depthFunc: DC_DEPTH_FUNC.GEQUAL,
      useAlpha: true,
      fogMode: DC_FOG_MODE.OFF,
    });
    slot0.flagsExt = [ptFlags, 0, 0, displayCtrl];
    cmd.pushBindPipeline(ShaderPipelineId.DcPvr2, ptFlags);
    cmd.pushSetUniforms(0, packDcPvr2UniformSlot0(slot0));
    cmd.pushUploadVertices(
      DC_PVR2_VERTEX_STRIDE_BYTES,
      6,
      makeQuad(-0.65, 0.25, -0.25, 0.55, 0.5, [0.96, 0.72, 0.2, 0.9], [0, 0, 0, 0], 0, 0.5),
    );
    cmd.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);

    // 4. Translucent overlapping quads submitted near-first then far-second (WebGPU OIT sorts back-to-front)
    const transFlags = packDcPvr2BindFlags({
      listType: DC_LIST_TYPE.TRANSLUCENT,
      depthWrite: false,
      depthFunc: DC_DEPTH_FUNC.GEQUAL,
      useAlpha: true,
      offsetColor: true,
      fogMode: DC_FOG_MODE.OFF,
      oitPreferred: opts.oitEnabled,
      shadowAffected: true,
    });
    slot0.flagsExt = [transFlags, 0, 0, displayCtrl];
    cmd.pushBindPipeline(ShaderPipelineId.DcPvr2, transFlags);
    cmd.pushSetUniforms(0, packDcPvr2UniformSlot0(slot0));
    // Nearer cyan translucent quad (inv_w = 0.85)
    cmd.pushUploadVertices(
      DC_PVR2_VERTEX_STRIDE_BYTES,
      6,
      makeQuad(-0.12 + shift, -0.32, 0.52 + shift, 0.32, 0.85, [0.15, 0.8, 0.95, 0.55], [0.05, 0.08, 0.1, 0], 0, 0),
    );
    cmd.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    // Farther coral translucent quad (inv_w = 0.6)
    cmd.pushUploadVertices(
      DC_PVR2_VERTEX_STRIDE_BYTES,
      6,
      makeQuad(-0.32 - shift, -0.22, 0.32 - shift, 0.42, 0.6, [0.95, 0.32, 0.28, 0.6], [0.08, 0.03, 0.02, 0], 0, 0),
    );
    cmd.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);

    cmd.pushEndPass();
  }

  /**
   * Renders a clean-room Sega Saturn HUD overlay showing all 13 digital Control Pad buttons
   * (UP/DOWN/LEFT/RIGHT/A/B/C/X/Y/Z/L/R/START) and 3D Control Pad analog stick + LT/RT gauges.
   */
  private renderSaturnHudOverlay(p1Buttons: number): void {
    const w = this.width;
    const h = this.height;
    if (h >= 400) {
      this.interlacedField = (this.frameIndex & 1) === 0 ? "even" : "odd";
    }
    const saturnButtons = [
      PAD_BIT.UP,
      PAD_BIT.DOWN,
      PAD_BIT.LEFT,
      PAD_BIT.RIGHT,
      PAD_BIT.A,
      PAD_BIT.B,
      PAD_BIT.C_RIGHT, // Saturn C
      PAD_BIT.X,
      PAD_BIT.Y,
      PAD_BIT.Z,
      PAD_BIT.L,
      PAD_BIT.R,
      PAD_BIT.START,
    ];
    for (let i = 0; i < saturnButtons.length; i++) {
      const pressed = (p1Buttons & saturnButtons[i]!) !== 0;
      this.drawSquare(10 + i * 12, h - 14, 8, pressed ? 0x2a : 0x00, pressed ? 0x30 : 0x01);
    }

    if (this.saturnConfig.padMode === "3d-pad") {
      // Analog stick gauge + LT/RT pressure bars
      const r = 12;
      const cx = w - 24;
      const cy = h - 24;
      this.drawSquare(cx - r, cy - r, r * 2, 0x0f, 0x2c);
      const kx = cx + Math.round((this.saturnAnalogX / 32767) * (r - 3));
      const ky = cy + Math.round((this.saturnAnalogY / 32767) * (r - 3));
      this.drawSquare(kx - 2, ky - 2, 5, 0x28, 0x30);

      const ltFill = Math.round((this.saturnTriggerL / 32767) * 32);
      const rtFill = Math.round((this.saturnTriggerR / 32767) * 32);
      this.drawRectRgb(w - 116, h - 14, 34, 8, [18, 28, 42], [180, 200, 224]);
      if (ltFill > 0) this.drawRectRgb(w - 115, h - 13, ltFill, 6, [84, 212, 255]);
      this.drawRectRgb(w - 78, h - 14, 34, 8, [18, 28, 42], [180, 200, 224]);
      if (rtFill > 0) this.drawRectRgb(w - 77, h - 13, rtFill, 6, [255, 168, 72]);
    }
  }

  /**
   * Emits a deterministic locked `WGP1` `SHADER_SATURN_VDP1` (`ShaderPipelineId.SaturnVdp1 = 6`)
   * 2-pass command stream:
   * - Pass 0 (`rt=1`, `pass_kind=0` VDP1_RTT): distorted textured quad (non-unit `q_persp` on corners)
   *   with Gouraud shading + mesh dither/smooth toggle + `clip_inside` clipping window, captured to
   *   Virtual RTT slot 1.
   * - Pass 1 (`rt=0`, `pass_kind=1` VDP2_COMPOSITE): VDP2 backdrop quad + Virtual RTT slot 1 blit.
   */
  private emitSaturnVdp1Commands(): void {
    const cmd = this.gpuCmdBuilder;
    if (!cmd) return;
    cmd.clear();

    const opts = this.saturnConfig.videoOptions;
    const scale = opts.internalScale;
    const smoothMesh = opts.meshSmoothAlpha;
    const texHash = 0x5341545644503131n; // "SATVDP11"

    const packQuad48 = (
      corners: ReadonlyArray<
        readonly [
          xNdc: number,
          yNdc: number,
          z: number,
          q: number,
          u: number,
          v: number,
          texMode: number,
          meshFlags: number,
          r: number,
          g: number,
          b: number,
          a: number,
        ]
      >,
    ): Uint8Array => {
      // Two triangles (0,1,2) and (0,2,3) -> 6 vertices * 48 bytes
      const idxs = [0, 1, 2, 0, 2, 3];
      const out = new Uint8Array(idxs.length * SATURN_VDP1_VERTEX_STRIDE_BYTES);
      const f = new Float32Array(out.buffer);
      for (let i = 0; i < idxs.length; i++) {
        const c = corners[idxs[i]!]!;
        const o = i * 12;
        const q = c[3];
        f[o] = c[0];
        f[o + 1] = c[1];
        f[o + 2] = c[2];
        f[o + 3] = q;
        f[o + 4] = c[4] * q;
        f[o + 5] = c[5] * q;
        f[o + 6] = c[6];
        f[o + 7] = c[7];
        f[o + 8] = c[8];
        f[o + 9] = c[9];
        f[o + 10] = c[10];
        f[o + 11] = c[11];
      }
      return out;
    };

    const sway = Math.sin(this.frameIndex * 0.04 + (this.saturnAnalogX / 32767) * 0.5) * 0.1;

    // Pass 0: VDP1 Virtual RTT (rt=1)
    const vdp1UniformFlags =
      SATURN_UNIFORM_FLAG.CLIP_INSIDE | (smoothMesh ? SATURN_UNIFORM_FLAG.VDP1_MESH_SMOOTH : 0);
    const vdp1Slot0 = createDefaultSaturnVdp1Slot0(scale, this.width, this.height);
    vdp1Slot0.viewportParams = [this.width, this.height, scale, smoothMesh ? 1.0 : 0.0];
    vdp1Slot0.clipRect = [8, 8, this.width - 8, this.height - 8];
    vdp1Slot0.colorOffset = [0, 0, 0, 1.0];
    vdp1Slot0.flagsExt = [
      SATURN_PASS_KIND.VDP1_RTT,
      SATURN_BLEND_MODE.OPAQUE,
      vdp1UniformFlags,
      4,
    ];
    const vdp1BindFlags = packSaturnVdp1BindFlags({
      blendMode: SATURN_BLEND_MODE.OPAQUE,
      passKind: SATURN_PASS_KIND.VDP1_RTT,
      uniformFlags: vdp1UniformFlags,
    });

    const vdp1QuadFlags =
      SATURN_MESH_FLAG.GOURAUD |
      SATURN_MESH_FLAG.MESH_DITHER |
      (smoothMesh ? SATURN_MESH_FLAG.MESH_SMOOTH : 0);

    // Distorted trapezoid quad with varying projective q_persp (top narrows with q=0.72, bottom widens with q=1.28)
    const vdp1Verts = packQuad48([
      [-0.45 + sway, 0.55, 0.5, 0.72, 0, 0, SATURN_TEX_MODE.VDP1_TEXTURED, vdp1QuadFlags, 0.25, 0.1, -0.1, 1.0],
      [0.45 + sway, 0.52, 0.5, 0.78, 1, 0, SATURN_TEX_MODE.VDP1_TEXTURED, vdp1QuadFlags, -0.1, 0.25, 0.1, 1.0],
      [0.68 - sway, -0.58, 0.5, 1.28, 1, 1, SATURN_TEX_MODE.VDP1_TEXTURED, vdp1QuadFlags, 0.1, -0.1, 0.25, 1.0],
      [-0.68 - sway, -0.55, 0.5, 1.22, 0, 1, SATURN_TEX_MODE.VDP1_TEXTURED, vdp1QuadFlags, -0.15, -0.05, 0.2, 1.0],
    ]);

    cmd.pushBeginPass(1, 3, 0x00000000, 1.0);
    cmd.pushBindPipeline(ShaderPipelineId.SaturnVdp1, vdp1BindFlags);
    cmd.pushSetViewport(0, 0, this.width, this.height, 0, 1);
    cmd.pushSetScissor(0, 0, this.width, this.height);
    cmd.pushUploadTexture(texHash, 16, 16, 0, 0, this.ndsTex16x16);
    cmd.pushBindTexture(0, texHash);
    cmd.pushSetUniforms(0, packSaturnVdp1UniformSlot0(vdp1Slot0));
    cmd.pushUploadVertices(SATURN_VDP1_VERTEX_STRIDE_BYTES, 6, vdp1Verts);
    cmd.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    cmd.pushCaptureVirtualRtt(1, 0, 0, this.width, this.height);
    cmd.pushEndPass();

    // Pass 1: VDP2 Composite (rt=0) — untextured VDP2 backdrop + VDP1 Virtual RTT blit
    const compSlot0 = createDefaultSaturnVdp1Slot0(scale, this.width, this.height);
    compSlot0.viewportParams = [this.width, this.height, scale, smoothMesh ? 1.0 : 0.0];
    compSlot0.clipRect = [0, 0, this.width, this.height];
    compSlot0.colorOffset = [0, 0, 0, 1.0];
    compSlot0.flagsExt = [
      SATURN_PASS_KIND.VDP2_COMPOSITE,
      SATURN_BLEND_MODE.RATIO_ALPHA,
      0,
      0,
    ];
    const compBindFlags = packSaturnVdp1BindFlags({
      blendMode: SATURN_BLEND_MODE.RATIO_ALPHA,
      passKind: SATURN_PASS_KIND.VDP2_COMPOSITE,
    });

    const backdropVerts = packQuad48([
      [-1, 1, 0.9, 1.0, 0, 0, SATURN_TEX_MODE.UNTEXTURED, 0, 0.06, 0.1, 0.2, 1.0],
      [1, 1, 0.9, 1.0, 1, 0, SATURN_TEX_MODE.UNTEXTURED, 0, 0.08, 0.14, 0.26, 1.0],
      [1, -1, 0.9, 1.0, 1, 1, SATURN_TEX_MODE.UNTEXTURED, 0, 0.04, 0.07, 0.14, 1.0],
      [-1, -1, 0.9, 1.0, 0, 1, SATURN_TEX_MODE.UNTEXTURED, 0, 0.04, 0.07, 0.14, 1.0],
    ]);
    const blitVerts = packQuad48([
      [-1, 1, 0.2, 1.0, 0, 0, SATURN_TEX_MODE.VDP1_RTT_BLIT, 0, 0, 0, 0, 1.0],
      [1, 1, 0.2, 1.0, 1, 0, SATURN_TEX_MODE.VDP1_RTT_BLIT, 0, 0, 0, 0, 1.0],
      [1, -1, 0.2, 1.0, 1, 1, SATURN_TEX_MODE.VDP1_RTT_BLIT, 0, 0, 0, 0, 1.0],
      [-1, -1, 0.2, 1.0, 0, 1, SATURN_TEX_MODE.VDP1_RTT_BLIT, 0, 0, 0, 0, 1.0],
    ]);

    cmd.pushBeginPass(0, 3, 0xff140c08, 1.0);
    cmd.pushBindPipeline(ShaderPipelineId.SaturnVdp1, compBindFlags);
    cmd.pushSetViewport(0, 0, this.width, this.height, 0, 1);
    cmd.pushSetScissor(0, 0, this.width, this.height);
    cmd.pushSetUniforms(0, packSaturnVdp1UniformSlot0(compSlot0));
    cmd.pushUploadVertices(SATURN_VDP1_VERTEX_STRIDE_BYTES, 6, backdropVerts);
    cmd.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    cmd.pushBindVirtualRtt(0, 1);
    cmd.pushUploadVertices(SATURN_VDP1_VERTEX_STRIDE_BYTES, 6, blitVerts);
    cmd.pushDrawArrays(GpuPrimitiveTopology.TriangleList, 0, 6);
    cmd.pushEndPass();
  }

  /**
   * Renders a clean-room Sega 32X SuperVDP + Mega Drive VDP composite test pattern:
   * - Top band: 32X RGB555 direct-color 32,768-color smooth gradient
   * - Middle band: MD VDP background grid + optional composite dither horizontal blend
   * - 4P controllable sprites + live 3-button / 6-button status bar.
   */
  private renderSega32xScreen(p1: number, p2: number, p3: number, p4: number): void {
    const w = this.width;
    const h = this.height;
    const scroll = (this.frameIndex * 2) & 31;

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (y >= 8 && y < 44) {
          // 32X RGB555 direct-color ramp
          const r5 = Math.min(31, Math.floor((x * 32) / w));
          const g5 = Math.min(31, Math.floor(((y - 8) * 32) / 36));
          const b5 = (r5 ^ g5 ^ (this.mediaColorSeed & 31)) & 31;
          this.setPixelRgb(
            x,
            y,
            (r5 << 3) | (r5 >> 2),
            (g5 << 3) | (g5 >> 2),
            (b5 << 3) | (b5 >> 2),
          );
        } else if (y === 48 || y === h - 18) {
          this.setPixelRgb(x, y, 240, 246, 255);
        } else if (y >= 54 && y < 78) {
          // Vertical dither calibration strip for Composite Blend toggle
          const odd = (x & 1) !== 0;
          this.setPixelRgb(x, y, odd ? 48 : 220, odd ? 192 : 96, odd ? 248 : 64);
        } else {
          const isGrid = ((x + scroll) & 15) === 0 || (y & 15) === 0;
          this.setPixelRgb(
            x,
            y,
            isGrid ? 36 : 14,
            isGrid ? 58 : 22,
            isGrid ? 104 : 44,
          );
        }
      }
    }

    if (this.sega32xConfig.videoOptions.compositeBlend) {
      for (let y = 54; y < 78; y++) {
        const rowOff = y * w * 4;
        for (let x = 0; x + 1 < w; x++) {
          const a = rowOff + x * 4;
          const b = a + 4;
          this.rgba[a] = ((this.rgba[a]! + this.rgba[b]!) >> 1) & 0xff;
          this.rgba[a + 1] = ((this.rgba[a + 1]! + this.rgba[b + 1]!) >> 1) & 0xff;
          this.rgba[a + 2] = ((this.rgba[a + 2]! + this.rgba[b + 2]!) >> 1) & 0xff;
        }
      }
    }

    // 4P controllable sprites
    const drawMarker = (cx: number, cy: number, rgb: readonly [number, number, number]): void => {
      this.drawRectRgb(cx - 5, cy - 5, 10, 10, rgb, [255, 255, 255]);
    };
    drawMarker(this.p1X, this.p1Y, (p1 & PAD_BIT.A) !== 0 ? [84, 240, 255] : [255, 148, 56]);
    drawMarker(this.p2X, this.p2Y, (p2 & PAD_BIT.A) !== 0 ? [120, 255, 224] : [80, 232, 112]);
    drawMarker(this.p3X, this.p3Y, (p3 & PAD_BIT.A) !== 0 ? [255, 240, 80] : [240, 96, 176]);
    drawMarker(this.p4X, this.p4Y, (p4 & PAD_BIT.A) !== 0 ? [255, 180, 80] : [168, 112, 248]);

    // 3-button or 6-button live status strip along bottom edge
    const buttons32x =
      this.sega32xConfig.padMode === "6button"
        ? [
            PAD_BIT.UP,
            PAD_BIT.DOWN,
            PAD_BIT.LEFT,
            PAD_BIT.RIGHT,
            PAD_BIT.A,
            PAD_BIT.B,
            PAD_BIT.R, // C
            PAD_BIT.X,
            PAD_BIT.Y,
            PAD_BIT.Z,
            PAD_BIT.START,
            PAD_BIT.MODE,
          ]
        : [
            PAD_BIT.UP,
            PAD_BIT.DOWN,
            PAD_BIT.LEFT,
            PAD_BIT.RIGHT,
            PAD_BIT.A,
            PAD_BIT.B,
            PAD_BIT.R, // C
            PAD_BIT.START,
          ];
    for (let i = 0; i < buttons32x.length; i++) {
      const pressed = (p1 & buttons32x[i]!) !== 0;
      this.drawRectRgb(
        12 + i * 18,
        h - 14,
        12,
        8,
        pressed ? [80, 240, 144] : [48, 36, 44],
      );
    }
  }

  /**
   * Renders a clean-room SNK Neo Geo LSPC2 2D test pattern (`320×224` or `304×224` cropped):
   * - Top band: RGB555 + dark-bit palette ramp & AES/MVS mode accent bar
   * - Middle: scrolling vertical sprite strips + Fix-layer HUD bar
   * - 2P controllable markers + live 13-bit Neo Geo button telemetry strip.
   */
  private renderNeoGeoScreen(p1: number, p2: number): void {
    const w = this.width;
    const h = this.height;
    const scroll = (this.frameIndex * 2) & 31;
    const isMvs = this.neogeoConfig.machineMode === "mvs";

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (y >= 8 && y < 38) {
          const r5 = Math.min(31, Math.floor((x * 32) / w));
          const g5 = isMvs ? Math.min(31, Math.floor(((y - 8) * 32) / 30)) : (31 - r5);
          const b5 = ((this.mediaColorSeed + (x >> 4)) ^ (y >> 2)) & 31;
          this.setPixelRgb(
            x,
            y,
            (r5 << 3) | (r5 >> 2),
            (g5 << 3) | (g5 >> 2),
            (b5 << 3) | (b5 >> 2),
          );
        } else if (y === 42 || y === h - 18) {
          this.setPixelRgb(x, y, isMvs ? 255 : 220, isMvs ? 210 : 185, 80);
        } else {
          const strip = ((x + scroll) & 15) === 0;
          const scan = (y & 15) === 0;
          this.setPixelRgb(
            x,
            y,
            strip || scan ? 44 : 18,
            strip || scan ? 38 : 14,
            strip || scan ? 72 : 30,
          );
        }
      }
    }

    this.drawRectRgb(
      this.p1X - 6,
      this.p1Y - 6,
      12,
      12,
      (p1 & NEOGEO_BUTTON_BITS.A) !== 0 ? [255, 224, 64] : [240, 88, 72],
      [255, 255, 255],
    );
    this.drawRectRgb(
      this.p2X - 6,
      this.p2Y - 6,
      12,
      12,
      (p2 & NEOGEO_BUTTON_BITS.A) !== 0 ? [120, 255, 220] : [72, 180, 255],
      [255, 255, 255],
    );

    const neoButtons = [
      NEOGEO_BUTTON_BITS.UP,
      NEOGEO_BUTTON_BITS.DOWN,
      NEOGEO_BUTTON_BITS.LEFT,
      NEOGEO_BUTTON_BITS.RIGHT,
      NEOGEO_BUTTON_BITS.A,
      NEOGEO_BUTTON_BITS.B,
      NEOGEO_BUTTON_BITS.C,
      NEOGEO_BUTTON_BITS.D,
      NEOGEO_BUTTON_BITS.START,
      NEOGEO_BUTTON_BITS.SELECT,
      NEOGEO_BUTTON_BITS.COIN,
      NEOGEO_BUTTON_BITS.SERVICE,
      NEOGEO_BUTTON_BITS.TEST,
    ];
    for (let i = 0; i < neoButtons.length; i++) {
      const pressed = (p1 & neoButtons[i]!) !== 0;
      this.drawRectRgb(
        10 + i * 20,
        h - 14,
        14,
        8,
        pressed ? [255, 212, 64] : [48, 36, 54],
      );
    }
  }

  /**
   * Renders a clean-room Capcom CPS-1 / CPS-2 2D test pattern (`384×224` normal or `224×384` TATE):
   * - Distinct orientation accent bands for `normal`, `tate-cw` (90° CW), and `tate-ccw` (270° CCW)
   * - Scroll 1/2/3 parallax grid + 2P/4P markers + live 14-bit CPS button telemetry strip.
   */
  private renderCpsScreen(p1: number, p2: number, p3: number, p4: number): void {
    const w = this.width;
    const h = this.height;
    const scroll = (this.frameIndex * 2) & 31;
    const rot = this.cpsConfig.rotation;
    const isCps2 = this.cpsConfig.board === "cps2";

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (y >= 8 && y < 34) {
          const t = Math.floor((x * 255) / Math.max(1, w - 1));
          const r = rot === "tate-cw" ? 255 - t : rot === "tate-ccw" ? 64 : t;
          const g = isCps2 ? 180 : 128 + ((y * 3) & 127);
          const b = rot === "tate-ccw" ? t : 255 - (t >> 1);
          this.setPixelRgb(x, y, r & 0xff, g & 0xff, b & 0xff);
        } else if (y === 38 || y === h - 18) {
          this.setPixelRgb(
            x,
            y,
            rot === "tate-cw" ? 80 : rot === "tate-ccw" ? 255 : 100,
            rot === "tate-cw" ? 240 : rot === "tate-ccw" ? 160 : 210,
            255,
          );
        } else {
          const rowShift = ((y >> 3) * 3 + scroll) & 15;
          const isGrid = ((x + rowShift) & 15) === 0 || (y & 15) === 0;
          this.setPixelRgb(
            x,
            y,
            isGrid ? 32 : 12,
            isGrid ? 68 : 24,
            isGrid ? 108 : 42,
          );
        }
      }
    }

    const drawPlayer = (cx: number, cy: number, rgb: readonly [number, number, number]): void => {
      this.drawRectRgb(cx - 5, cy - 5, 10, 10, rgb, [255, 255, 255]);
    };
    drawPlayer(this.p1X, this.p1Y, (p1 & CPS_BUTTON_BITS.LP) !== 0 ? [255, 240, 80] : [255, 96, 80]);
    drawPlayer(this.p2X, this.p2Y, (p2 & CPS_BUTTON_BITS.LP) !== 0 ? [120, 255, 232] : [64, 210, 128]);
    if (this.cpsConfig.players === 4) {
      drawPlayer(this.p3X, this.p3Y, (p3 & CPS_BUTTON_BITS.LP) !== 0 ? [255, 210, 120] : [232, 112, 224]);
      drawPlayer(this.p4X, this.p4Y, (p4 & CPS_BUTTON_BITS.LP) !== 0 ? [180, 240, 255] : [140, 140, 255]);
    }

    const cpsButtons = [
      CPS_BUTTON_BITS.UP,
      CPS_BUTTON_BITS.DOWN,
      CPS_BUTTON_BITS.LEFT,
      CPS_BUTTON_BITS.RIGHT,
      CPS_BUTTON_BITS.LP,
      CPS_BUTTON_BITS.MP,
      CPS_BUTTON_BITS.HP,
      CPS_BUTTON_BITS.LK,
      CPS_BUTTON_BITS.MK,
      CPS_BUTTON_BITS.HK,
      CPS_BUTTON_BITS.START,
      CPS_BUTTON_BITS.COIN,
      CPS_BUTTON_BITS.SERVICE,
      CPS_BUTTON_BITS.TEST,
    ];
    const step = Math.max(12, Math.floor((w - 16) / cpsButtons.length));
    for (let i = 0; i < cpsButtons.length; i++) {
      const pressed = (p1 & cpsButtons[i]!) !== 0;
      this.drawRectRgb(
        8 + i * step,
        h - 14,
        Math.max(8, step - 4),
        8,
        pressed ? [80, 248, 176] : [36, 48, 60],
      );
    }
  }

  /**
   * Renders a clean-room Bandai WonderSwan / Color 2D test pattern (`224×144` horizontal
   * or `144×224` vertical TATE) supporting Mono 8-shade palettes (`classic`/`grayscale`/`amber`),
   * Color/SwanCrystal 12-bit RGB444 (`4096` colors), LCD color correction, and live 11-bit dual-D-pad HUD.
   */
  private renderWsScreen(effButtons: number): void {
    const w = this.width;
    const h = this.height;
    const isMono =
      this.wsConfig.model === "mono" ||
      (this.wsConfig.model === "auto" && !this.wsCartColorSupported);
    const monoLut = resolveWsMonoPaletteRgb(this.wsConfig.monoPalette);
    const scroll = (this.frameIndex * 2) & 31;

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let r: number;
        let g: number;
        let b: number;
        if (isMono) {
          const shadeIdx =
            y >= 8 && y < 28
              ? Math.min(7, Math.floor((x * 8) / Math.max(1, w)))
              : ((x + scroll) & 15) === 0 || (y & 15) === 0
                ? 3
                : 6;
          const rgb = monoLut[shadeIdx]!;
          r = rgb[0];
          g = rgb[1];
          b = rgb[2];
        } else if (y >= 8 && y < 28) {
          const r4 = Math.min(15, Math.floor((x * 16) / Math.max(1, w)));
          const g4 = Math.min(15, Math.floor(((y - 8) * 16) / 20));
          const b4 = 15 - r4;
          r = r4 * 17;
          g = g4 * 17;
          b = b4 * 17;
        } else {
          const grid = ((x + scroll) & 15) === 0 || (y & 15) === 0;
          r = grid ? 44 : 18;
          g = grid ? 88 : 30;
          b = grid ? 124 : 52;
        }
        if (!isMono && this.wsConfig.lcdColorCorrection) {
          [r, g, b] = applyCgbLcdColorCorrectionRgb(r, g, b);
        }
        this.setPixelRgb(x, y, r, g, b);
      }
    }

    // X-pad marker (p1) & Y-pad marker (p2)
    this.drawRectRgb(
      this.p1X - 4,
      this.p1Y - 4,
      9,
      9,
      (effButtons & WS_BUTTON_BITS.A) !== 0 ? [255, 224, 64] : [240, 96, 84],
      [255, 255, 255],
    );
    this.drawRectRgb(
      this.p2X - 4,
      this.p2Y - 4,
      9,
      9,
      (effButtons & WS_BUTTON_BITS.B) !== 0 ? [120, 255, 200] : [80, 180, 255],
      [255, 255, 255],
    );

    const wsBtns = [
      WS_BUTTON_BITS.X1,
      WS_BUTTON_BITS.X2,
      WS_BUTTON_BITS.X3,
      WS_BUTTON_BITS.X4,
      WS_BUTTON_BITS.Y1,
      WS_BUTTON_BITS.Y2,
      WS_BUTTON_BITS.Y3,
      WS_BUTTON_BITS.Y4,
      WS_BUTTON_BITS.A,
      WS_BUTTON_BITS.B,
      WS_BUTTON_BITS.START,
    ];
    const step = Math.max(10, Math.floor((w - 12) / wsBtns.length));
    for (let i = 0; i < wsBtns.length; i++) {
      const pressed = (effButtons & wsBtns[i]!) !== 0;
      this.drawRectRgb(
        6 + i * step,
        h - 12,
        Math.max(6, step - 3),
        7,
        pressed ? [255, 212, 64] : [40, 48, 56],
      );
    }
  }

  /**
   * Renders a clean-room SNK Neo Geo Pocket / Color 2D test pattern (`160×152`, `20:19`):
   * - K1GE 8-shade monochrome (`grayscale`/`k1ge-green`/`k1ge-amber`/`k1ge-red`) or K2GE 4096-color
   * - Optional LCD color correction + JP/EN indicator + 7-bit NGP button telemetry strip.
   */
  private renderNgpScreen(buttons: number): void {
    const w = this.width;
    const h = this.height;
    const isMono =
      this.ngpConfig.model === "mono" ||
      (this.ngpConfig.model === "auto" && !this.ngpCartColorSupported);
    const monoLut = resolveNgpMonoPaletteRgb(this.ngpConfig.monoPalette);
    const scroll = (this.frameIndex * 2) & 31;

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let r: number;
        let g: number;
        let b: number;
        if (isMono) {
          const shadeIdx =
            y >= 6 && y < 24
              ? Math.min(7, Math.floor((x * 8) / Math.max(1, w)))
              : ((x + scroll) & 15) === 0 || (y & 15) === 0
                ? 2
                : 6;
          const rgb = monoLut[shadeIdx]!;
          r = rgb[0];
          g = rgb[1];
          b = rgb[2];
        } else if (y >= 6 && y < 24) {
          const r4 = Math.min(15, Math.floor((x * 16) / Math.max(1, w)));
          const g4 = this.ngpConfig.language === "jp" ? 12 : 8;
          const b4 = 15 - r4;
          r = r4 * 17;
          g = g4 * 17;
          b = b4 * 17;
        } else {
          const grid = ((x + scroll) & 15) === 0 || (y & 15) === 0;
          r = grid ? 52 : 20;
          g = grid ? 72 : 28;
          b = grid ? 116 : 48;
        }
        if (!isMono && this.ngpConfig.lcdColorCorrection) {
          [r, g, b] = applyCgbLcdColorCorrectionRgb(r, g, b);
        }
        this.setPixelRgb(x, y, r, g, b);
      }
    }

    this.drawRectRgb(
      this.p1X - 4,
      this.p1Y - 4,
      9,
      9,
      (buttons & NGP_BUTTON_BITS.A) !== 0 ? [255, 224, 64] : [80, 220, 160],
      [255, 255, 255],
    );

    const ngpBtns = [
      NGP_BUTTON_BITS.UP,
      NGP_BUTTON_BITS.DOWN,
      NGP_BUTTON_BITS.LEFT,
      NGP_BUTTON_BITS.RIGHT,
      NGP_BUTTON_BITS.A,
      NGP_BUTTON_BITS.B,
      NGP_BUTTON_BITS.OPTION,
    ];
    for (let i = 0; i < ngpBtns.length; i++) {
      const pressed = (buttons & ngpBtns[i]!) !== 0;
      this.drawRectRgb(
        10 + i * 20,
        h - 12,
        14,
        7,
        pressed ? [120, 255, 192] : [36, 44, 56],
      );
    }
  }

  /**
   * Renders a clean-room Nintendo Virtual Boy stereoscopic VIP test pattern:
   * - `384×224` in `anaglyph-red-cyan`, `anaglyph-red-blue`, `2d-red`, `2d-grayscale`
   * - `768×224` in `sbs-3d` (Left-Eye `0..383`, Right-Eye `384..767` with live parallax offset).
   */
  private renderVbScreen(buttons: number): void {
    const eyeW = VB_DISPLAY_WIDTH;
    const h = this.height;
    const mode = this.vbConfig.stereoMode;
    const eyeSelect = this.vbConfig.eyeSelect;
    const ghosting = this.vbConfig.anaglyphGhosting;
    const parallaxPx = Math.round((6 * this.vbConfig.parallaxScale) / 100);
    const scroll = (this.frameIndex * 2) & 31;

    const sampleEye = (ex: number, ey: number, shift: number): number => {
      const sx = ex + shift;
      // Foreground L-Pad marker (high parallax depth)
      if (Math.abs(sx - this.p1X) <= 6 && Math.abs(ey - this.p1Y) <= 6) {
        return (buttons & VB_BUTTON_BITS.A) !== 0 ? 255 : 210;
      }
      // Midground R-Pad marker (half parallax depth)
      const midShift = Math.round(shift * 0.5);
      if (Math.abs(ex + midShift - this.p2X) <= 5 && Math.abs(ey - this.p2Y) <= 5) {
        return (buttons & VB_BUTTON_BITS.B) !== 0 ? 245 : 175;
      }
      // Background wireframe grid
      if (ey >= 8 && ey < 24) {
        return Math.min(255, Math.floor((ex * 255) / Math.max(1, eyeW - 1)));
      }
      if (((ex + scroll) & 15) === 0 || (ey & 15) === 0) {
        return 76;
      }
      return 12;
    };

    if (mode === "sbs-3d") {
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < eyeW; x++) {
          const leftVal = sampleEye(x, y, -parallaxPx);
          const rightVal = sampleEye(x, y, parallaxPx);
          this.setPixelRgb(x, y, leftVal, 0, 0);
          this.setPixelRgb(eyeW + x, y, rightVal, 0, 0);
        }
      }
    } else {
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < eyeW; x++) {
          const leftVal = sampleEye(x, y, -parallaxPx);
          const rightVal = sampleEye(x, y, parallaxPx);
          const [r, g, b] = compositeVbStereoPixel(leftVal, rightVal, mode, eyeSelect, ghosting);
          this.setPixelRgb(x, y, r, g, b);
        }
      }
    }

    // 14-bit Virtual Boy Dual-D-Pad button telemetry strip
    const vbBtns = [
      VB_BUTTON_BITS.L_UP,
      VB_BUTTON_BITS.L_DOWN,
      VB_BUTTON_BITS.L_LEFT,
      VB_BUTTON_BITS.L_RIGHT,
      VB_BUTTON_BITS.R_UP,
      VB_BUTTON_BITS.R_DOWN,
      VB_BUTTON_BITS.R_LEFT,
      VB_BUTTON_BITS.R_RIGHT,
      VB_BUTTON_BITS.A,
      VB_BUTTON_BITS.B,
      VB_BUTTON_BITS.L,
      VB_BUTTON_BITS.R,
      VB_BUTTON_BITS.START,
      VB_BUTTON_BITS.SELECT,
    ];
    for (let i = 0; i < vbBtns.length; i++) {
      const pressed = (buttons & vbBtns[i]!) !== 0;
      const rgb: readonly [number, number, number] =
        mode === "2d-grayscale"
          ? pressed
            ? [240, 240, 240]
            : [42, 42, 42]
          : pressed
            ? [255, 64, 64]
            : [48, 12, 12];
      this.drawRectRgb(12 + i * 26, h - 12, 18, 7, rgb);
      if (mode === "sbs-3d") {
        this.drawRectRgb(eyeW + 12 + i * 26, h - 12, 18, 7, rgb);
      }
    }
  }

  /**
   * Renders a clean-room IBM PC / MS-DOS VGA/EGA/CGA test pattern (`640×400` or `640×200` PC/XT):
   * - Top band: 16-color EGA/VGA BIOS text/palette ramp (or CGA NTSC composite artifact blend)
   * - Live 16×8 PC keyboard matrix telemetry + PS/2/Serial 3-button mouse cursor + 2P Gameport markers.
   */
  private renderDosScreen(p1: number, p2: number): void {
    const w = this.width;
    const h = this.height;
    const scroll = (this.frameIndex * 2) & 31;
    const cgaPal: ReadonlyArray<readonly [number, number, number]> = [
      [0, 0, 0],
      [0, 0, 170],
      [0, 170, 0],
      [0, 170, 170],
      [170, 0, 0],
      [170, 0, 170],
      [170, 85, 0],
      [170, 170, 170],
      [85, 85, 85],
      [85, 85, 255],
      [85, 255, 85],
      [85, 255, 255],
      [255, 85, 85],
      [255, 85, 255],
      [255, 255, 85],
      [255, 255, 255],
    ];

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (y >= 8 && y < 36) {
          const idx = Math.min(15, Math.floor((x * 16) / Math.max(1, w)));
          const c = cgaPal[idx]!;
          this.setPixelRgb(x, y, c[0], c[1], c[2]);
        } else if (y === 40 || y === h - 44) {
          this.setPixelRgb(x, y, 85, 255, 255);
        } else {
          const grid = ((x + scroll) & 31) === 0 || (y & 31) === 0;
          this.setPixelRgb(x, y, grid ? 24 : 8, grid ? 44 : 16, grid ? 120 : 48);
        }
      }
    }

    if (this.dosConfig.cgaComposite) {
      for (let y = 8; y < 36; y++) {
        const rowOff = y * w * 4;
        for (let x = 0; x + 1 < w; x++) {
          const a = rowOff + x * 4;
          const b = a + 4;
          this.rgba[a] = ((this.rgba[a]! + this.rgba[b]!) >> 1) & 0xff;
          this.rgba[a + 1] = ((this.rgba[a + 1]! + this.rgba[b + 1]!) >> 1) & 0xff;
          this.rgba[a + 2] = ((this.rgba[a + 2]! + this.rgba[b + 2]!) >> 1) & 0xff;
        }
      }
    }

    // 2P Gameport markers
    this.drawRectRgb(
      this.p1X - 6,
      this.p1Y - 6,
      12,
      12,
      (p1 & PAD_BIT.A) !== 0 ? [255, 255, 85] : [85, 255, 85],
      [255, 255, 255],
    );
    this.drawRectRgb(
      this.p2X - 6,
      this.p2Y - 6,
      12,
      12,
      (p2 & PAD_BIT.A) !== 0 ? [255, 85, 255] : [85, 255, 255],
      [255, 255, 255],
    );

    // 16x8 PC keyboard matrix strip
    for (let row = 0; row < 16; row++) {
      const bits = this.decodedInput.keyboardMatrix[row] ?? 0;
      for (let col = 0; col < 8; col++) {
        const pressed = (bits & (1 << col)) !== 0;
        this.drawRectRgb(
          16 + row * 18,
          h - 36 + col * 4,
          12,
          3,
          pressed ? [85, 255, 85] : [28, 38, 60],
        );
      }
    }

    // PS/2 / Serial 3-button Mouse cursor
    if (this.mouseButtons !== 0 || (this.decodedInput.pointerFlags & POINTER_FLAG.RELATIVE) !== 0) {
      const cursorRgb: readonly [number, number, number] =
        (this.mouseButtons & 1) !== 0
          ? [255, 255, 85]
          : (this.mouseButtons & 2) !== 0
            ? [255, 85, 85]
            : (this.mouseButtons & 4) !== 0
              ? [85, 255, 255]
              : [255, 255, 255];
      this.drawRectRgb(this.mouseX - 4, this.mouseY - 4, 9, 9, cursorRgb, [0, 0, 0]);
    }
  }

  /**
   * Renders a clean-room Fujitsu FM Towns CRTC 2D test pattern (`640×480`):
   * - Top band: RGB555 32,768-color Towns palette ramp + optional 15/31 kHz scanline darkening
   * - Live 16×8 FM Towns keyboard matrix + 2-button Bus Mouse cursor + 2P 6-button Towns Pads.
   */
  private renderFmTownsScreen(p1: number, p2: number): void {
    const w = this.width;
    const h = this.height;
    const scroll = (this.frameIndex * 2) & 31;
    const scanMode = this.fmtownsConfig.scanlineMode;

    for (let y = 0; y < h; y++) {
      const darken =
        (scanMode === "15khz" && (y & 1) === 1) ||
        (scanMode === "31khz" && (y & 3) === 3);
      for (let x = 0; x < w; x++) {
        let r: number;
        let g: number;
        let b: number;
        if (y >= 8 && y < 40) {
          const r5 = Math.min(31, Math.floor((x * 32) / Math.max(1, w)));
          const g5 = Math.min(31, Math.floor(((y - 8) * 32) / 32));
          const b5 = 31 - r5;
          r = (r5 << 3) | (r5 >> 2);
          g = (g5 << 3) | (g5 >> 2);
          b = (b5 << 3) | (b5 >> 2);
        } else if (y === 44 || y === h - 44) {
          r = 120;
          g = 224;
          b = 255;
        } else {
          const grid = ((x + scroll) & 31) === 0 || (y & 31) === 0;
          r = grid ? 36 : 12;
          g = grid ? 64 : 20;
          b = grid ? 112 : 40;
        }
        if (darken) {
          r = (r * 3) >> 2;
          g = (g * 3) >> 2;
          b = (b * 3) >> 2;
        }
        this.setPixelRgb(x, y, r, g, b);
      }
    }

    // 2P 6-button Towns Pad markers
    this.drawRectRgb(
      this.p1X - 6,
      this.p1Y - 6,
      12,
      12,
      (p1 & PAD_BIT.A) !== 0 ? [255, 224, 64] : [80, 220, 255],
      [255, 255, 255],
    );
    this.drawRectRgb(
      this.p2X - 6,
      this.p2Y - 6,
      12,
      12,
      (p2 & PAD_BIT.A) !== 0 ? [120, 255, 192] : [255, 128, 176],
      [255, 255, 255],
    );

    // 16x8 FM Towns keyboard matrix strip
    for (let row = 0; row < 16; row++) {
      const bits = this.decodedInput.keyboardMatrix[row] ?? 0;
      for (let col = 0; col < 8; col++) {
        const pressed = (bits & (1 << col)) !== 0;
        this.drawRectRgb(
          16 + row * 18,
          h - 36 + col * 4,
          12,
          3,
          pressed ? [120, 240, 255] : [32, 42, 64],
        );
      }
    }

    // Bus Mouse cursor
    if (this.mouseButtons !== 0 || (this.decodedInput.pointerFlags & POINTER_FLAG.RELATIVE) !== 0) {
      const cursorRgb: readonly [number, number, number] =
        (this.mouseButtons & 1) !== 0
          ? [255, 224, 64]
          : (this.mouseButtons & 2) !== 0
            ? [255, 96, 96]
            : [255, 255, 255];
      this.drawRectRgb(this.mouseX - 4, this.mouseY - 4, 9, 9, cursorRgb, [0, 0, 0]);
    }
  }

  /**
   * Renders a clean-room Sega Mega-CD / Sega CD test pattern (`320×224` or `320×448i`):
   * - Top band: Mega Drive 9-bit CRAM gradient + ASIC affine-rotation calibration bar
   * - Composite dither horizontal blend toggle + 4P markers + live 3/6-button status strip.
   */
  private renderMcdScreen(p1: number, p2: number, p3: number, p4: number): void {
    const w = this.width;
    const h = this.height;
    const scroll = (this.frameIndex * 2) & 31;

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (y >= 8 && y < 38) {
          const r3 = Math.min(7, Math.floor((x * 8) / Math.max(1, w)));
          const g3 = Math.min(7, Math.floor(((y - 8) * 8) / 30));
          const b3 = (7 - r3) & 7;
          const cram = (b3 << 6) | (g3 << 3) | r3;
          const [r, g, b] = mdCram9ToRgb888(cram);
          this.setPixelRgb(x, y, r, g, b);
        } else if (y === 42 || y === h - 18) {
          this.setPixelRgb(x, y, 224, 236, 255);
        } else if (y >= 48 && y < 70) {
          const odd = (x & 1) !== 0;
          this.setPixelRgb(x, y, odd ? 44 : 224, odd ? 184 : 88, odd ? 248 : 164);
        } else {
          const grid = ((x + scroll) & 15) === 0 || (y & 15) === 0;
          this.setPixelRgb(x, y, grid ? 38 : 14, grid ? 52 : 20, grid ? 112 : 48);
        }
      }
    }

    if (this.mcdConfig.videoOptions.compositeBlend) {
      for (let y = 48; y < 70; y++) {
        const rowOff = y * w * 4;
        for (let x = 0; x + 1 < w; x++) {
          const a = rowOff + x * 4;
          const b = a + 4;
          this.rgba[a] = ((this.rgba[a]! + this.rgba[b]!) >> 1) & 0xff;
          this.rgba[a + 1] = ((this.rgba[a + 1]! + this.rgba[b + 1]!) >> 1) & 0xff;
          this.rgba[a + 2] = ((this.rgba[a + 2]! + this.rgba[b + 2]!) >> 1) & 0xff;
        }
      }
    }

    const drawMarker = (cx: number, cy: number, rgb: readonly [number, number, number]): void => {
      this.drawRectRgb(cx - 5, cy - 5, 10, 10, rgb, [255, 255, 255]);
    };
    drawMarker(this.p1X, this.p1Y, (p1 & PAD_BIT.A) !== 0 ? [84, 240, 255] : [64, 152, 255]);
    drawMarker(this.p2X, this.p2Y, (p2 & PAD_BIT.A) !== 0 ? [120, 255, 224] : [80, 232, 112]);
    drawMarker(this.p3X, this.p3Y, (p3 & PAD_BIT.A) !== 0 ? [255, 240, 80] : [240, 96, 176]);
    drawMarker(this.p4X, this.p4Y, (p4 & PAD_BIT.A) !== 0 ? [255, 180, 80] : [168, 112, 248]);

    const mcdBtns =
      this.mcdConfig.padMode === "6button"
        ? [
            PAD_BIT.UP,
            PAD_BIT.DOWN,
            PAD_BIT.LEFT,
            PAD_BIT.RIGHT,
            PAD_BIT.A,
            PAD_BIT.B,
            PAD_BIT.R,
            PAD_BIT.X,
            PAD_BIT.Y,
            PAD_BIT.Z,
            PAD_BIT.START,
            PAD_BIT.MODE,
          ]
        : [
            PAD_BIT.UP,
            PAD_BIT.DOWN,
            PAD_BIT.LEFT,
            PAD_BIT.RIGHT,
            PAD_BIT.A,
            PAD_BIT.B,
            PAD_BIT.R,
            PAD_BIT.START,
          ];
    for (let i = 0; i < mcdBtns.length; i++) {
      const pressed = (p1 & mcdBtns[i]!) !== 0;
      this.drawRectRgb(12 + i * 18, h - 14, 12, 8, pressed ? [80, 224, 255] : [36, 42, 60]);
    }
  }

  /**
   * Renders a clean-room Commodore 64 VIC-II test pattern (`320x200` borderless or
   * `384x272` PAL / `384x242` NTSC with classic light-blue border & 16-color VIC-II palette bar).
   */
  private renderC64Screen(p1: number, p2: number): void {
    const w = this.width;
    const h = this.height;
    const hasBorder = this.c64Config.showBorders && w > 320;
    const bx = hasBorder ? Math.floor((w - 320) / 2) : 0;
    const by = hasBorder ? Math.floor((h - 200) / 2) : 0;
    const palette: readonly (readonly [number, number, number])[] = [
      [0, 0, 0],
      [255, 255, 255],
      [136, 57, 50],
      [103, 182, 189],
      [139, 63, 150],
      [85, 160, 73],
      [64, 49, 141],
      [191, 206, 114],
      [139, 84, 41],
      [87, 66, 0],
      [184, 105, 98],
      [80, 80, 80],
      [120, 120, 120],
      [148, 224, 137],
      [120, 105, 196],
      [159, 159, 159],
    ];
    const borderRgb = palette[14]!;
    const bgRgb = palette[6]!;
    const scroll = this.frameIndex & 31;

    for (let y = 0; y < h; y++) {
      const inInnerY = y >= by && y < by + 200;
      for (let x = 0; x < w; x++) {
        const inInner = inInnerY && x >= bx && x < bx + 320;
        if (!inInner) {
          this.setPixelRgb(x, y, borderRgb[0], borderRgb[1], borderRgb[2]);
        } else {
          const ix = x - bx;
          const iy = y - by;
          if (iy >= 8 && iy < 28) {
            const col = palette[(Math.floor(ix / 20) + this.mediaColorSeed) & 15]!;
            this.setPixelRgb(x, y, col[0], col[1], col[2]);
          } else {
            const grid = ((ix + scroll) & 15) === 0 || (iy & 15) === 0;
            this.setPixelRgb(
              x,
              y,
              grid ? borderRgb[0] : bgRgb[0],
              grid ? borderRgb[1] : bgRgb[1],
              grid ? borderRgb[2] : bgRgb[2],
            );
          }
        }
      }
    }

    const effP1 = this.c64Config.joySwap ? p2 : p1;
    const effP2 = this.c64Config.joySwap ? p1 : p2;
    this.drawRectRgb(
      this.p1X - 5,
      this.p1Y - 5,
      10,
      10,
      (effP1 & PAD_BIT.A) !== 0 ? palette[7]! : palette[3]!,
      palette[1]!,
    );
    this.drawRectRgb(
      this.p2X - 5,
      this.p2Y - 5,
      10,
      10,
      (effP2 & PAD_BIT.A) !== 0 ? palette[13]! : palette[10]!,
      palette[1]!,
    );
    if (
      this.c64Config.mouse1351 ||
      this.mouseButtons !== 0 ||
      (this.decodedInput.pointerFlags & POINTER_FLAG.RELATIVE) !== 0
    ) {
      this.drawRectRgb(this.mouseX - 3, this.mouseY - 3, 7, 7, palette[1]!, palette[0]!);
    }
  }

  /**
   * Renders a clean-room Commodore Amiga 500/1200 Copper-bar + Blitter test pattern
   * (`320x256` PAL / `320x200` NTSC up to `640x512` AGA).
   */
  private renderAmigaScreen(p1: number, p2: number): void {
    const w = this.width;
    const h = this.height;
    const isA1200 = this.amigaConfig.model === "a1200";
    const scroll = (this.frameIndex * 2) & 63;

    for (let y = 0; y < h; y++) {
      // Copper raster gradient band across the top 48 scanlines
      if (y < 48) {
        const t = ((y + scroll) & 63) / 63;
        const r = Math.round((isA1200 ? 64 : 32) + Math.sin(t * Math.PI) * 192);
        const g = Math.round(40 + Math.sin((t + 0.33) * Math.PI) * 160);
        const b = Math.round(96 + Math.sin((t + 0.66) * Math.PI) * 150);
        for (let x = 0; x < w; x++) {
          this.setPixelRgb(x, y, r, g, b);
        }
        continue;
      }
      for (let x = 0; x < w; x++) {
        const checker = (((x + scroll) >> 4) ^ (y >> 4)) & 1;
        if (isA1200) {
          this.setPixelRgb(x, y, checker ? 28 : 16, checker ? 36 : 22, checker ? 74 : 44);
        } else {
          this.setPixelRgb(x, y, checker ? 22 : 12, checker ? 48 : 28, checker ? 92 : 56);
        }
      }
    }

    this.drawRectRgb(
      this.p1X - 5,
      this.p1Y - 5,
      10,
      10,
      (p1 & PAD_BIT.A) !== 0 ? [255, 136, 48] : [255, 224, 96],
      [255, 255, 255],
    );
    this.drawRectRgb(
      this.p2X - 5,
      this.p2Y - 5,
      10,
      10,
      (p2 & PAD_BIT.A) !== 0 ? [96, 255, 160] : [80, 192, 255],
      [255, 255, 255],
    );
    if (this.mouseButtons !== 0 || (this.decodedInput.pointerFlags & POINTER_FLAG.RELATIVE) !== 0) {
      const rgb: readonly [number, number, number] =
        (this.mouseButtons & 1) !== 0
          ? [255, 100, 48]
          : (this.mouseButtons & 4) !== 0
            ? [120, 255, 128]
            : (this.mouseButtons & 2) !== 0
              ? [100, 220, 255]
              : [255, 255, 255];
      this.drawRectRgb(this.mouseX - 4, this.mouseY - 4, 9, 9, rgb, [0, 0, 0]);
    }
  }

  /**
   * Renders a clean-room ColecoVision TMS9918A 15-color test pattern (`256x192` active or
   * `288x216` with overscan border), visualizing SGM mode, 12-key numeric keypad, and Roller pointer.
   */
  private renderColecoScreen(p1: number, p2: number): void {
    const w = this.width;
    const h = this.height;
    const palette: readonly [number, number, number][] = [
      [0, 0, 0],
      [33, 200, 66],
      [94, 220, 120],
      [84, 85, 237],
      [125, 118, 252],
      [212, 82, 77],
      [66, 235, 245],
      [252, 85, 84],
      [255, 121, 120],
      [212, 193, 84],
      [230, 206, 128],
      [33, 176, 59],
      [201, 91, 186],
      [204, 204, 204],
      [255, 255, 255],
    ];
    const borderX = this.colecoConfig.overscanBorder ? 16 : 0;
    const borderY = this.colecoConfig.overscanBorder ? 12 : 0;
    const borderRgb = this.colecoConfig.sgm ? palette[12]! : palette[3]!;
    const bgRgb = palette[0]!;
    const scroll = this.frameIndex & 63;

    for (let y = 0; y < h; y++) {
      const inBorderY = y < borderY || y >= h - borderY;
      for (let x = 0; x < w; x++) {
        if (inBorderY || x < borderX || x >= w - borderX) {
          this.setPixelRgb(x, y, borderRgb[0], borderRgb[1], borderRgb[2]);
        } else {
          const ax = x - borderX;
          const ay = y - borderY;
          if (ay < 20) {
            const c = palette[Math.floor((ax * palette.length) / 256) % palette.length]!;
            this.setPixelRgb(x, y, c[0], c[1], c[2]);
          } else {
            const grid = (((ax + scroll) >> 4) ^ (ay >> 4)) & 1;
            const c = grid ? palette[3]! : bgRgb;
            this.setPixelRgb(x, y, c[0], c[1], c[2]);
          }
        }
      }
    }

    for (let k = 0; k < 12; k++) {
      const pressed = (p1 & (1 << (8 + k))) !== 0;
      const kx = borderX + 8 + k * 20;
      const ky = h - borderY - 14;
      this.drawRectRgb(kx, ky, 14, 10, pressed ? palette[10]! : palette[13]!, palette[14]!);
    }

    this.drawRectRgb(
      this.p1X - 5,
      this.p1Y - 5,
      10,
      10,
      (p1 & COLECO_BUTTON_BITS.FIRE_L) !== 0 ? palette[7]! : palette[9]!,
      palette[14]!,
    );
    this.drawRectRgb(
      this.p2X - 5,
      this.p2Y - 5,
      10,
      10,
      (p2 & COLECO_BUTTON_BITS.FIRE_L) !== 0 ? palette[6]! : palette[2]!,
      palette[14]!,
    );
    if (
      this.colecoConfig.controller === "roller" ||
      this.mouseButtons !== 0 ||
      (this.decodedInput.pointerFlags & POINTER_FLAG.RELATIVE) !== 0
    ) {
      this.drawRectRgb(this.mouseX - 3, this.mouseY - 3, 7, 7, palette[14]!, palette[0]!);
    }
  }

  /**
   * Renders a clean-room Atari 2600 (TIA) / Atari 7800 (MARIA) test pattern supporting
   * B&W switch tint, 2600 phosphor persistence softening, and 7800 NTSC artifact chroma tint.
   */
  private renderAtariScreen(p1: number, p2: number): void {
    const w = this.width;
    const h = this.height;
    const is7800 = this.getAtariActiveModel() === "atari7800";
    const bw = (this.atariLastSystemFlags & ATARI_SYSTEM_FLAGS.BW_MODE) !== 0;
    const scroll = (this.frameIndex * 2) & 63;

    for (let y = 0; y < h; y++) {
      const band = ((y + scroll) >> 4) & 7;
      for (let x = 0; x < w; x++) {
        let r: number;
        let g: number;
        let b: number;
        if (y < 24) {
          const hue = ((x * 16) / Math.max(1, w)) & 15;
          r = 40 + ((hue * 19) & 0xbf);
          g = 36 + (((hue * 37) + (is7800 ? 60 : 12)) & 0xbf);
          b = 48 + (((hue * 53) + (this.atariConfig.region === "pal" ? 40 : 0)) & 0xbf);
        } else {
          const pf = (((x >> 3) + band) & 1) !== 0;
          if (is7800) {
            r = pf ? 44 : 18;
            g = pf ? 72 : 24;
            b = pf ? 148 : 52;
            if (this.atariConfig.artifactColors && (x & 1) === 0) {
              r = Math.min(255, r + 32);
              b = Math.max(0, b - 18);
            }
          } else {
            r = pf ? 124 : 28;
            g = pf ? 54 : 18;
            b = pf ? 30 : 16;
          }
        }
        if (this.atariConfig.phosphorBlend) {
          r = (r * 3 + 48) >> 2;
          g = (g * 3 + 40) >> 2;
          b = (b * 3 + 44) >> 2;
        }
        if (bw) {
          const luma = (r * 77 + g * 150 + b * 29) >> 8;
          r = luma;
          g = luma;
          b = luma;
        }
        this.setPixelRgb(x, y, r, g, b);
      }
    }

    this.drawRectRgb(
      this.p1X - 4,
      this.p1Y - 4,
      8,
      8,
      (p1 & ATARI_BUTTON_BITS.A) !== 0 ? [255, 110, 64] : [255, 224, 96],
      [255, 255, 255],
    );
    this.drawRectRgb(
      this.p2X - 4,
      this.p2Y - 4,
      8,
      8,
      (p2 & ATARI_BUTTON_BITS.A) !== 0 ? [96, 255, 160] : [88, 200, 255],
      [255, 255, 255],
    );
  }

  /**
   * Renders a clean-room Atari Lynx `160x102` (Normal) or `102x160` (Left-90 / Right-90 TATE)
   * 12-bit LCD test pattern with optional LCD color correction and dot-grid overlay.
   */
  private renderLynxScreen(effButtons: number): void {
    const w = this.width;
    const h = this.height;
    const isLynx1 = this.lynxConfig.model === "lynx1";
    const effOri = resolveLynxEffectiveOrientation(
      this.lynxConfig.orientation,
      this.lynxCartHeaderOrientation,
    );
    const scroll = this.frameIndex & 31;

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const tile = (((x + scroll) >> 3) ^ (y >> 3)) & 1;
        let r = tile ? (isLynx1 ? 42 : 34) : 16;
        let g = tile ? (effOri === "left-90" ? 86 : effOri === "right-90" ? 64 : 74) : 28;
        let b = tile ? (isLynx1 ? 96 : 138) : 58;
        if (y < 14) {
          r = 48 + ((x * 2) & 0x9f);
          g = 92 + ((x * 3) & 0x7f);
          b = 148 + (x & 0x5f);
        }
        if (this.lynxConfig.lcdColorCorrection) {
          r = Math.min(255, Math.round(r * 0.92 + 12));
          g = Math.min(255, Math.round(g * 0.96 + 8));
          b = Math.min(255, Math.round(b * 0.9 + 10));
        }
        if (this.lynxConfig.lcdGrid && ((x & 1) === 1 || (y & 1) === 1)) {
          r = (r * 7) >> 3;
          g = (g * 7) >> 3;
          b = (b * 7) >> 3;
        }
        this.setPixelRgb(x, y, r, g, b);
      }
    }

    this.drawRectRgb(
      this.p1X - 4,
      this.p1Y - 4,
      8,
      8,
      (effButtons & LYNX_BUTTON_BITS.A) !== 0
        ? [255, 112, 64]
        : (effButtons & LYNX_BUTTON_BITS.B) !== 0
          ? [96, 240, 160]
          : [255, 224, 96],
      [255, 255, 255],
    );
  }
}
