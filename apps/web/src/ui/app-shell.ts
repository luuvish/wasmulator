// SPDX-License-Identifier: MIT
// Pure Vanilla TypeScript Application Shell orchestrating Worker, Renderer, AudioEngine,
// FramePacer, InputManager, OPFS Storage + BroadcastChannel Lock Guard, and Web Components.

import { parseCheatCode, RamSearcher } from "../abi/cheats.js";
import { createSystemDescriptor } from "../abi/mock-core.js";
import {
  AMIGA_MEDIA_SLOT,
  ATARI_MEDIA_SLOT,
  C64_MEDIA_SLOT,
  COLECO_MEDIA_SLOT,
  CPS_MEDIA_SLOT,
  DC_MEDIA_SLOT,
  DC_VMU_LCD_HEIGHT,
  DC_VMU_LCD_WIDTH,
  DEFAULT_MSX_EXPANSION_AUDIO,
  detectMediaSlotForFilename,
  detectSystemFromMedia,
  DOS_MEDIA_SLOT,
  FMTOWNS_MEDIA_SLOT,
  GB_MEDIA_SLOT,
  GBA_MEDIA_SLOT,
  LYNX_MEDIA_SLOT,
  MCD_MEDIA_SLOT,
  MD_MEDIA_SLOT,
  MSX_MEDIA_SLOT,
  N64_MEDIA_SLOT,
  NDS_MEDIA_SLOT,
  NEOGEO_MEDIA_SLOT,
  NGP_MEDIA_SLOT,
  PC88_MEDIA_SLOT,
  PC98_DISPLAY_HEIGHT_31K,
  PC98_FPS_24KHZ,
  PC98_FPS_31KHZ,
  PC98_MEDIA_SLOT,
  PCE_MEDIA_SLOT,
  PSP_MEDIA_SLOT,
  PSX_MEDIA_SLOT,
  SATURN_MEDIA_SLOT,
  SEGA32X_MEDIA_SLOT,
  SMS_MEDIA_SLOT,
  SNES_MEDIA_SLOT,
  VB_MEDIA_SLOT,
  WS_MEDIA_SLOT,
  X68K_MEDIA_SLOT,
  type AmigaAudioFilterMode,
  type AmigaChipRamKb,
  type AmigaCowStats,
  type AmigaDeinterlaceMode,
  type AmigaFastRamMb,
  type AmigaModel,
  type AmigaRegion,
  type AmigaRuntimeConfig,
  type AmigaSlowRamKb,
  type AtariConsoleSwitches,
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
  type CpsBoardProfile,
  type CpsPlayers,
  type CpsRegion,
  type CpsRotation,
  type CpsRuntimeConfig,
  type DcCableKind,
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
  type GbDmgPaletteColors,
  type GbDmgPalettePreset,
  type GbHardwareProfile,
  type GbRuntimeConfig,
  type GbaRuntimeConfig,
  type GbaVideoOptions,
  type KeyboardLayoutId,
  type LynxBiosMode,
  type LynxModel,
  type LynxOrientation,
  type LynxRuntimeConfig,
  type McdPadMode,
  type McdRegion,
  type McdRuntimeConfig,
  type McdVideoOptions,
  type MdPadMode,
  type MdRegion,
  type MdRuntimeConfig,
  type MdVideoOptions,
  type MsxExpansionAudioConfig,
  type MsxMachineProfile,
  type MsxProfileConfig,
  type MsxRegion,
  type N64PakKind,
  type N64RdpMode,
  type N64Region,
  type N64RspMode,
  type N64RuntimeConfig,
  type N64VideoOptions,
  type Nds3dScale,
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
  type Pc88DiskSlotInfo,
  type Pc88MachineProfile,
  type Pc88RuntimeConfig,
  type Pc98CowStats,
  type Pc98DiskSlotInfo,
  type Pc98JitStats,
  type Pc98MachineProfile,
  type Pc98RuntimeConfig,
  type Pc98SoundBoard,
  type PceHardwareProfile,
  type PcePadConfig,
  type PceRuntimeConfig,
  type PceVideoOptions,
  type Psp3dScale,
  type PspRuntimeConfig,
  type PspUtilityDialogResponse,
  type PsxControllerMode,
  type PsxRegion,
  type PsxRuntimeConfig,
  type PsxVideoOptions,
  type RendererBackendKind,
  type SaturnCartSlot,
  type SaturnPadMode,
  type SaturnRegion,
  type SaturnRuntimeConfig,
  type SaturnVideoOptions,
  type Sega32xPadMode,
  type Sega32xRegion,
  type Sega32xRuntimeConfig,
  type Sega32xVideoOptions,
  type SmsProfile,
  type SmsRuntimeConfig,
  type SmsVideoOptions,
  type SnesMousePort,
  type SnesRegion,
  type SnesRuntimeConfig,
  type SnesVideoOptions,
  type SystemDescriptor,
  type SystemSlug,
  type TransportMode,
  type VbEyeSelect,
  type VbRuntimeConfig,
  type VbStereoMode,
  type WsModel,
  type WsMonoPalette,
  type WsOrientation,
  type WsRuntimeConfig,
  type X68kCowOverlayStats,
  type X68kJoypadMode,
  type X68kMachineProfile,
  type X68kRuntimeConfig,
  type X68kVideoOptions,
} from "../abi/types.js";
import { AudioEngine } from "../audio/audio-engine.js";
import {
  WasmHybridCore,
  type CoreInstance,
  type ServerVideoMode,
} from "../server/core-instance.js";
import {
  LocalServerCore,
  parseServerFragmentResult,
  type ServerFrameTelemetry,
} from "../server/local-server-core.js";
import {
  formatServerGpuBackend,
  formatServerJitBackend,
  formatServerVideoTier,
} from "../server/protocol.js";
import {
  InputManager,
  type AnalogKeyBindings,
  type InputBindingsSnapshot,
} from "../input/input-manager.js";
import { MicCaptureController } from "../input/mic-capture.js";
import {
  bindVirtualPadPointerEvents,
  renderVirtualPadSvgMarkup,
} from "../input/virtual-pad-svg.js";
import {
  FramePacer,
  type FastForwardMode,
  type RewindMode,
} from "../pacing/frame-pacer.js";
import {
  cloneGbDmgPalette,
  createDefaultCalibration,
  FMTOWNS_SCANLINE_15KHZ_PARAMS,
  FMTOWNS_SCANLINE_31KHZ_PARAMS,
  GB_LCD_DOT_GRID_PARAMS,
  parsePalFile,
  X68K_CRT_SCANLINE_PARAMS,
  type CalibrationConfig,
} from "../renderer/calibration.js";
import { parseCustomShaderPreset } from "../renderer/post-shaders.js";
import type { BuiltInShaderId } from "../renderer/types.js";
import {
  attachLifecycleFlushHooks,
  DebouncedFlushController,
  type FlushReason,
} from "../storage/debounced-flush.js";
import { CowOverlayPersistenceStore } from "../storage/cow-overlay.js";
import { isOpfsLockError, OpfsLockManager } from "../storage/opfs-lock.js";
import {
  amigaCowOverlayKey,
  dosCowOverlayKey,
  fmtownsCowOverlayKey,
  inspectLynxMediaHeader,
  OpfsStore,
  pc98CowOverlayKey,
  VirtualMemoryStickStore,
} from "../storage/opfs-store.js";
import { createTransportBundle } from "../transport/transport.js";
import { hasAmigaTelemetryChanged } from "../worker/amiga-control.js";
import {
  cycleLynxOrientation,
  parseLynxEffectiveOrientationFromObject,
  resolveLynxEffectiveOrientation,
  resolveLynxOrientationFromFrameDimensions,
} from "../worker/lynx-control.js";
import {
  matchGdiTrackFiles,
  partitionDroppedMediaFiles,
} from "../worker/dc-control.js";
import { hasDosTelemetryChanged } from "../worker/dos-control.js";
import { hasFmTownsTelemetryChanged } from "../worker/fmtowns-control.js";
import { createStreamingRomBundleZipFile } from "../worker/neogeo-control.js";
import { matchCueTrackFiles } from "../worker/saturn-control.js";
import {
  hasPc98TelemetryChanged,
  readPersistedPinnedFloppyOverride,
} from "../worker/pc98-control.js";
import { EmulatorWorkerClient, type TelemetryFrameEvent } from "../worker/worker-client.js";
import "./components/wmul-cheat-panel.js";
import "./components/wmul-display-panel.js";
import "./components/wmul-hud.js";
import "./components/wmul-input-mapper.js";
import "./components/wmul-movie-panel.js";
import "./components/wmul-server-panel.js";
import "./components/wmul-storage-panel.js";
import "./components/wmul-toolbar.js";
import "./components/wmul-utility-modal.js";
import type { WmulCheatPanelElement } from "./components/wmul-cheat-panel.js";
import type { WmulDisplayPanelElement } from "./components/wmul-display-panel.js";
import type { WmulHudElement } from "./components/wmul-hud.js";
import type { WmulInputMapperElement } from "./components/wmul-input-mapper.js";
import type { WmulMoviePanelElement } from "./components/wmul-movie-panel.js";
import type { WmulServerPanel } from "./components/wmul-server-panel.js";
import type {
  MountedMediaSlotInfo,
  WmulStoragePanelElement,
} from "./components/wmul-storage-panel.js";
import type { PanelTabId, WmulToolbarElement } from "./components/wmul-toolbar.js";
import type { WmulUtilityModalElement } from "./components/wmul-utility-modal.js";
import {
  AMIGA_CONFIG_STORAGE_KEY,
  AMIGA_HLE_KICKSTART_BADGE,
  ATARI_CONFIG_STORAGE_KEY,
  ATARI_DIRECT_BOOT_BADGE,
  ATARI_HSC_LOCK_KEY,
  atariHscNvramFilename,
  atariSaveKeyEepromFilename,
  buildAmigaServerConfigPayload,
  buildAtariServerConfigPayload,
  buildC64ServerConfigPayload,
  buildColecoServerConfigPayload,
  buildCpsServerConfigPayload,
  buildDcServerConfigPayload,
  buildDcVideoOptionsServerPatch,
  buildDosServerConfigPayload,
  buildFmTownsServerConfigPayload,
  buildLynxServerConfigPayload,
  buildMcdServerConfigPayload,
  buildN64ServerConfigPayload,
  buildN64VideoOptionsServerPatch,
  buildNeoGeoServerConfigPayload,
  buildNgpServerConfigPayload,
  buildSaturnServerConfigPayload,
  buildSaturnVideoOptionsServerPatch,
  buildSega32xServerConfigPayload,
  buildSega32xVideoOptionsServerPatch,
  buildVbServerConfigPayload,
  buildWsServerConfigPayload,
  C64_CONFIG_STORAGE_KEY,
  C64_HLE_KERNAL_BADGE,
  c64EasyFlashSaveFilename,
  COLECO_CONFIG_STORAGE_KEY,
  COLECO_HLE_OS7_BADGE,
  colecoSaveFilename,
  CPS_CONFIG_STORAGE_KEY,
  CPS_DIRECT_BOOT_BADGE,
  cpsEepromFilename,
  createInitialAtariHscSlotEntry,
  createInitialAtariSaveKeySlotEntry,
  createInitialCpsEepromSlotEntry,
  createInitialDcVmuSlotEntries,
  createInitialFmTownsCmosSlotEntry,
  createInitialMcdBramSlotEntries,
  createInitialNeoGeoSaveSlotEntries,
  createInitialSaturnBupSlotEntries,
  DC_CONFIG_STORAGE_KEY,
  DC_HLE_BIOS_BADGE,
  dcVmuFilename,
  DOS_CONFIG_STORAGE_KEY,
  DOS_HLE_BIOS_BADGE,
  FMTOWNS_CMOS_LOCK_KEY,
  FMTOWNS_CONFIG_STORAGE_KEY,
  FMTOWNS_HLE_BIOS_BADGE,
  fmtownsCmosFilename,
  formatAmigaCowStatsSummary,
  formatAmigaFirmwareStatus,
  formatAtariFirmwareStatus,
  formatC64FirmwareStatus,
  formatColecoFirmwareStatus,
  formatDcFirmwareStatus,
  formatDosCowStatsSummary,
  formatDosFirmwareStatus,
  formatFmTownsCowStatsSummary,
  formatFmTownsFirmwareStatus,
  formatGbFirmwareStatus,
  formatGbaFirmwareStatus,
  formatLynxFirmwareStatus,
  formatMcdFirmwareStatus,
  formatNdsFirmwareStatus,
  formatNeoGeoFirmwareStatus,
  formatNgpFirmwareStatus,
  formatPc88FirmwareStatus,
  formatPc88SubDiskOptionLabel,
  formatPc98CowStatsSummary,
  formatPc98FirmwareStatus,
  formatPc98SubDiskOptionLabel,
  formatPceFirmwareStatus,
  formatPspFirmwareStatus,
  formatPsxFirmwareStatus,
  formatSaturnFirmwareStatus,
  formatSega32xFirmwareStatus,
  formatSmsFirmwareStatus,
  formatSnesDspFirmwareStatus,
  formatWsFirmwareStatus,
  formatX68kFirmwareStatus,
  GB_CONFIG_STORAGE_KEY,
  GB_FAST_BOOT_DEFAULT_BADGE,
  gbBatterySaveFilename,
  gbRtcSaveFilename,
  gbaBatterySaveFilename,
  GBA_CONFIG_STORAGE_KEY,
  GBA_HLE_DEFAULT_BADGE,
  getDependentMediaSlotsOnPrimaryEject,
  getGlobalSystemSaveLockKey,
  getKeyboardCaptureReleaseHint,
  hasPrimaryMountedMedia,
  isDedicatedSaveNamespaceMediaSlot,
  isIdleWaitingForMedia,
  LYNX_CONFIG_STORAGE_KEY,
  LYNX_HLE_BOOT_BADGE,
  lynxEepromFilename,
  MCD_BRAM_LOCK_KEY,
  MCD_CONFIG_STORAGE_KEY,
  MCD_HLE_BIOS_BADGE,
  mcdCartBramFilename,
  mcdInternalBramFilename,
  MD_CONFIG_STORAGE_KEY,
  MD_DIRECT_BOOT_BADGE,
  mdBatterySaveFilename,
  mountServerFirmwareWithOpfsCleanup,
  MSX_EXPANSION_AUDIO_STORAGE_KEY,
  N64_CONFIG_STORAGE_KEY,
  N64_HLE_PIF_BOOT_BADGE,
  n64MempakFilename,
  n64SaveFilename,
  ndsBatterySaveFilename,
  NDS_CONFIG_STORAGE_KEY,
  NDS_HLE_DEFAULT_BADGE,
  LEGACY_NEOGEO_NVRAM_FILENAME,
  NEOGEO_CONFIG_STORAGE_KEY,
  NEOGEO_HLE_BIOS_BADGE,
  neogeoMemcardFilename,
  neogeoNvramFilename,
  NGP_CONFIG_STORAGE_KEY,
  NGP_HLE_BIOS_BADGE,
  ngpFlashFilename,
  readPersistedNeoGeoNvram,
  PC88_CONFIG_STORAGE_KEY,
  PC88_HLE_DEFAULT_BADGE,
  PC98_CONFIG_STORAGE_KEY,
  PC98_HLE_DEFAULT_BADGE,
  PCE_CONFIG_STORAGE_KEY,
  PCE_HLE_DEFAULT_BADGE,
  pceBramSaveFilename,
  PSP_CONFIG_STORAGE_KEY,
  PSP_HLE_DEFAULT_BADGE,
  pspBatterySaveFilename,
  PSX_CONFIG_STORAGE_KEY,
  PSX_HLE_DEFAULT_BADGE,
  psxMemoryCardFilename,
  resolveBatteryFlushFilename,
  resolveAmigaRuntimeConfig,
  resolveAtariActiveModelFromMedia,
  resolveC64RuntimeConfig,
  resolveCpsRuntimeConfig,
  resolveDcRuntimeConfig,
  resolveDosRuntimeConfig,
  resolveFmTownsRuntimeConfig,
  resolveGbRuntimeConfig,
  resolveGbaRuntimeConfig,
  resolveGlobalShortcut,
  resolveLocalServerDiscSwapSlot,
  resolveMcdRuntimeConfig,
  resolveMdRuntimeConfig,
  resolveMsxExpansionAudioConfig,
  resolveN64RuntimeConfig,
  resolveNdsRuntimeConfig,
  resolveNeoGeoRuntimeConfig,
  resolveNgpRuntimeConfig,
  resolvePc88RuntimeConfig,
  resolvePc98RuntimeConfig,
  resolvePceRuntimeConfig,
  resolvePspRuntimeConfig,
  resolvePsxRuntimeConfig,
  resolveSaturnRuntimeConfig,
  resolveSecondaryDisplayUiPolicy,
  resolveSega32xRuntimeConfig,
  resolveServerLibraryMountedSlotId,
  resolveSmsRuntimeConfig,
  resolveSnesRuntimeConfig,
  resolveSystemCalibrationConfig,
  resolveVbRuntimeConfig,
  resolveWsRuntimeConfig,
  resolveX68kRuntimeConfig,
  sanitizeLocalServerConfigPatch,
  SATURN_CONFIG_STORAGE_KEY,
  SATURN_HLE_BIOS_BADGE,
  saturnCartBupFilename,
  saturnInternalBupFilename,
  SEGA32X_CONFIG_STORAGE_KEY,
  SEGA32X_HLE_BOOT_BADGE,
  sega32xBatterySaveFilename,
  shouldAcquireSeparateSlotLock,
  shouldAllowPinningMediaFile,
  shouldAutoEnableC64Mouse1351OnPointerLock,
  shouldAutoMountSaturnCartBackupRam,
  shouldFlushMediaSlotInBatteryPass,
  shouldHardResetOnMediaMount,
  shouldKeepActiveSystemForSharedOpticalMedia,
  shouldLoadPerGameBatteryFileOnMediaMount,
  shouldPersistSaturnCartBackupRam,
  shouldResetAfterOpfsFirmwareAutoMount,
  shouldRouteServerDisplay1ToVmuCanvas,
  shouldUpdatePrimaryMediaSession,
  shouldUpdateServerHudRuntimeModeForDisplay,
  SMS_CONFIG_STORAGE_KEY,
  SMS_DIRECT_BOOT_DEFAULT_BADGE,
  smsBatterySaveFilename,
  snesBatterySaveFilename,
  SNES_CONFIG_STORAGE_KEY,
  SNES_HLE_DEFAULT_BADGE,
  SystemInitBarrier,
  VB_CONFIG_STORAGE_KEY,
  VB_DIRECT_BOOT_BADGE,
  vbSramFilename,
  WS_CONFIG_STORAGE_KEY,
  WS_DIRECT_BOOT_BADGE,
  wsSramFilename,
  X68K_CONFIG_STORAGE_KEY,
  X68K_HLE_DEFAULT_BADGE,
  x68kCowOverlayKey,
  type AmigaFirmwareStatusSummary,
  type AmigaServerConfigPatch,
  type C64FirmwareStatusSummary,
  type C64ServerConfigPatch,
  type CpsServerConfigPatch,
  type DcFirmwareStatusSummary,
  type DcServerConfigPatch,
  type DosFirmwareStatusSummary,
  type DosServerConfigPatch,
  type FmTownsFirmwareStatusSummary,
  type FmTownsServerConfigPatch,
  type GlobalShortcutAction,
  type McdFirmwareStatusSummary,
  type McdServerConfigPatch,
  type N64ServerConfigPatch,
  type NeoGeoFirmwareStatusSummary,
  type NeoGeoServerConfigPatch,
  type NgpFirmwareStatusSummary,
  type NgpServerConfigPatch,
  type Pc88FirmwareStatusSummary,
  type Pc98FirmwareStatusSummary,
  type SaturnFirmwareStatusSummary,
  type SaturnServerConfigPatch,
  type SecondaryDisplayUiPolicy,
  type Sega32xFirmwareStatusSummary,
  type Sega32xServerConfigPatch,
  type SmsFirmwareStatusSummary,
  type VbServerConfigPatch,
  type WsFirmwareStatusSummary,
  type WsServerConfigPatch,
  type X68kFirmwareStatusSummary,
  resolveAtariRuntimeConfig,
  resolveColecoRuntimeConfig,
  resolveLynxRuntimeConfig,
  type AtariFirmwareStatusSummary,
  type AtariServerConfigPatch,
  type ColecoFirmwareStatusSummary,
  type ColecoServerConfigPatch,
  type LynxFirmwareStatusSummary,
  type LynxServerConfigPatch,
} from "./shell-policy.js";
import { ToastManager } from "./toast.js";

export {
  AMIGA_CONFIG_STORAGE_KEY,
  AMIGA_HLE_KICKSTART_BADGE,
  ATARI_CONFIG_STORAGE_KEY,
  ATARI_DIRECT_BOOT_BADGE,
  ATARI_HSC_LOCK_KEY,
  atariHscNvramFilename,
  atariSaveKeyEepromFilename,
  buildAmigaServerConfigPayload,
  buildAtariServerConfigPayload,
  buildC64ServerConfigPayload,
  buildColecoServerConfigPayload,
  buildCpsServerConfigPayload,
  buildDcServerConfigPayload,
  buildDcVideoOptionsServerPatch,
  buildDosServerConfigPayload,
  buildFmTownsServerConfigPayload,
  buildLynxServerConfigPayload,
  buildMcdServerConfigPayload,
  buildN64ServerConfigPayload,
  buildN64VideoOptionsServerPatch,
  buildNeoGeoServerConfigPayload,
  buildNgpServerConfigPayload,
  buildSaturnServerConfigPayload,
  buildSaturnVideoOptionsServerPatch,
  buildSega32xServerConfigPayload,
  buildSega32xVideoOptionsServerPatch,
  buildVbServerConfigPayload,
  buildWsServerConfigPayload,
  C64_CONFIG_STORAGE_KEY,
  C64_HLE_KERNAL_BADGE,
  c64EasyFlashSaveFilename,
  COLECO_CONFIG_STORAGE_KEY,
  COLECO_HLE_OS7_BADGE,
  colecoSaveFilename,
  CPS_CONFIG_STORAGE_KEY,
  CPS_DIRECT_BOOT_BADGE,
  cpsEepromFilename,
  createInitialAtariHscSlotEntry,
  createInitialAtariSaveKeySlotEntry,
  createInitialCpsEepromSlotEntry,
  createInitialDcVmuSlotEntries,
  createInitialFmTownsCmosSlotEntry,
  createInitialMcdBramSlotEntries,
  createInitialNeoGeoSaveSlotEntries,
  createInitialSaturnBupSlotEntries,
  DC_CONFIG_STORAGE_KEY,
  DC_HLE_BIOS_BADGE,
  dcVmuFilename,
  DOS_CONFIG_STORAGE_KEY,
  DOS_HLE_BIOS_BADGE,
  FMTOWNS_CMOS_LOCK_KEY,
  FMTOWNS_CONFIG_STORAGE_KEY,
  FMTOWNS_HLE_BIOS_BADGE,
  fmtownsCmosFilename,
  formatAmigaCowStatsSummary,
  formatAmigaFirmwareStatus,
  formatAtariFirmwareStatus,
  formatC64FirmwareStatus,
  formatColecoFirmwareStatus,
  formatDcFirmwareStatus,
  formatDosCowStatsSummary,
  formatDosFirmwareStatus,
  formatFmTownsCowStatsSummary,
  formatFmTownsFirmwareStatus,
  formatGbFirmwareStatus,
  formatGbaFirmwareStatus,
  formatLynxFirmwareStatus,
  formatMcdFirmwareStatus,
  formatNdsFirmwareStatus,
  formatNeoGeoFirmwareStatus,
  formatNgpFirmwareStatus,
  formatPc88FirmwareStatus,
  formatPc88SubDiskOptionLabel,
  formatPc98CowStatsSummary,
  formatPc98FirmwareStatus,
  formatPc98SubDiskOptionLabel,
  formatPceFirmwareStatus,
  formatPspFirmwareStatus,
  formatPsxFirmwareStatus,
  formatSaturnFirmwareStatus,
  formatSega32xFirmwareStatus,
  formatSmsFirmwareStatus,
  formatSnesDspFirmwareStatus,
  formatWsFirmwareStatus,
  formatX68kFirmwareStatus,
  GB_CONFIG_STORAGE_KEY,
  GB_FAST_BOOT_DEFAULT_BADGE,
  gbBatterySaveFilename,
  gbRtcSaveFilename,
  gbaBatterySaveFilename,
  GBA_CONFIG_STORAGE_KEY,
  GBA_HLE_DEFAULT_BADGE,
  getDependentMediaSlotsOnPrimaryEject,
  getGlobalSystemSaveLockKey,
  getKeyboardCaptureReleaseHint,
  hasPrimaryMountedMedia,
  isDedicatedSaveNamespaceMediaSlot,
  isIdleWaitingForMedia,
  LYNX_CONFIG_STORAGE_KEY,
  LYNX_HLE_BOOT_BADGE,
  lynxEepromFilename,
  MCD_BRAM_LOCK_KEY,
  MCD_CONFIG_STORAGE_KEY,
  MCD_HLE_BIOS_BADGE,
  mcdCartBramFilename,
  mcdInternalBramFilename,
  MD_CONFIG_STORAGE_KEY,
  MD_DIRECT_BOOT_BADGE,
  mdBatterySaveFilename,
  mountServerFirmwareWithOpfsCleanup,
  MSX_EXPANSION_AUDIO_STORAGE_KEY,
  N64_CONFIG_STORAGE_KEY,
  N64_HLE_PIF_BOOT_BADGE,
  n64MempakFilename,
  n64SaveFilename,
  ndsBatterySaveFilename,
  NDS_CONFIG_STORAGE_KEY,
  NDS_HLE_DEFAULT_BADGE,
  LEGACY_NEOGEO_NVRAM_FILENAME,
  NEOGEO_CONFIG_STORAGE_KEY,
  NEOGEO_HLE_BIOS_BADGE,
  neogeoMemcardFilename,
  neogeoNvramFilename,
  NGP_CONFIG_STORAGE_KEY,
  NGP_HLE_BIOS_BADGE,
  ngpFlashFilename,
  readPersistedNeoGeoNvram,
  PC88_CONFIG_STORAGE_KEY,
  PC88_HLE_DEFAULT_BADGE,
  PC98_CONFIG_STORAGE_KEY,
  PC98_HLE_DEFAULT_BADGE,
  PCE_CONFIG_STORAGE_KEY,
  PCE_HLE_DEFAULT_BADGE,
  pceBramSaveFilename,
  PSP_CONFIG_STORAGE_KEY,
  PSP_HLE_DEFAULT_BADGE,
  pspBatterySaveFilename,
  PSX_CONFIG_STORAGE_KEY,
  PSX_HLE_DEFAULT_BADGE,
  psxMemoryCardFilename,
  resolveBatteryFlushFilename,
  resolveAmigaRuntimeConfig,
  resolveAtariActiveModelFromMedia,
  resolveC64RuntimeConfig,
  resolveCpsRuntimeConfig,
  resolveDcRuntimeConfig,
  resolveDosRuntimeConfig,
  resolveFmTownsRuntimeConfig,
  resolveGbRuntimeConfig,
  resolveGbaRuntimeConfig,
  resolveGlobalShortcut,
  resolveLocalServerDiscSwapSlot,
  resolveMcdRuntimeConfig,
  resolveMdRuntimeConfig,
  resolveMsxExpansionAudioConfig,
  resolveN64RuntimeConfig,
  resolveNdsRuntimeConfig,
  resolveNeoGeoRuntimeConfig,
  resolveNgpRuntimeConfig,
  resolvePc88RuntimeConfig,
  resolvePc98RuntimeConfig,
  resolvePceRuntimeConfig,
  resolvePspRuntimeConfig,
  resolvePsxRuntimeConfig,
  resolveSaturnRuntimeConfig,
  resolveSecondaryDisplayUiPolicy,
  resolveSega32xRuntimeConfig,
  resolveServerLibraryMountedSlotId,
  resolveSmsRuntimeConfig,
  resolveSnesRuntimeConfig,
  resolveSystemCalibrationConfig,
  resolveVbRuntimeConfig,
  resolveWsRuntimeConfig,
  resolveX68kRuntimeConfig,
  sanitizeLocalServerConfigPatch,
  SATURN_CONFIG_STORAGE_KEY,
  SATURN_HLE_BIOS_BADGE,
  saturnCartBupFilename,
  saturnInternalBupFilename,
  SEGA32X_CONFIG_STORAGE_KEY,
  SEGA32X_HLE_BOOT_BADGE,
  sega32xBatterySaveFilename,
  shouldAcquireSeparateSlotLock,
  shouldAllowPinningMediaFile,
  shouldAutoEnableC64Mouse1351OnPointerLock,
  shouldAutoMountSaturnCartBackupRam,
  shouldFlushMediaSlotInBatteryPass,
  shouldHardResetOnMediaMount,
  shouldKeepActiveSystemForSharedOpticalMedia,
  shouldLoadPerGameBatteryFileOnMediaMount,
  shouldPersistSaturnCartBackupRam,
  shouldResetAfterOpfsFirmwareAutoMount,
  shouldRouteServerDisplay1ToVmuCanvas,
  shouldUpdatePrimaryMediaSession,
  shouldUpdateServerHudRuntimeModeForDisplay,
  SMS_CONFIG_STORAGE_KEY,
  SMS_DIRECT_BOOT_DEFAULT_BADGE,
  smsBatterySaveFilename,
  snesBatterySaveFilename,
  SNES_CONFIG_STORAGE_KEY,
  SNES_HLE_DEFAULT_BADGE,
  SystemInitBarrier,
  VB_CONFIG_STORAGE_KEY,
  VB_DIRECT_BOOT_BADGE,
  vbSramFilename,
  WS_CONFIG_STORAGE_KEY,
  WS_DIRECT_BOOT_BADGE,
  wsSramFilename,
  X68K_CONFIG_STORAGE_KEY,
  X68K_HLE_DEFAULT_BADGE,
  x68kCowOverlayKey,
  type AmigaFirmwareStatusSummary,
  type AmigaServerConfigPatch,
  type C64FirmwareStatusSummary,
  type C64ServerConfigPatch,
  type CpsServerConfigPatch,
  type DcFirmwareStatusSummary,
  type DcServerConfigPatch,
  type DosFirmwareStatusSummary,
  type DosServerConfigPatch,
  type FmTownsFirmwareStatusSummary,
  type FmTownsServerConfigPatch,
  type GlobalShortcutAction,
  type McdFirmwareStatusSummary,
  type McdServerConfigPatch,
  type N64ServerConfigPatch,
  type NeoGeoFirmwareStatusSummary,
  type NeoGeoServerConfigPatch,
  type NgpFirmwareStatusSummary,
  type NgpServerConfigPatch,
  type Pc88FirmwareStatusSummary,
  type Pc98FirmwareStatusSummary,
  type SaturnFirmwareStatusSummary,
  type SaturnServerConfigPatch,
  type SecondaryDisplayUiPolicy,
  type Sega32xFirmwareStatusSummary,
  type Sega32xServerConfigPatch,
  type SmsFirmwareStatusSummary,
  type VbServerConfigPatch,
  type WsFirmwareStatusSummary,
  type WsServerConfigPatch,
  type X68kFirmwareStatusSummary,
  resolveAtariRuntimeConfig,
  resolveColecoRuntimeConfig,
  resolveLynxRuntimeConfig,
  type AtariFirmwareStatusSummary,
  type AtariServerConfigPatch,
  type ColecoFirmwareStatusSummary,
  type ColecoServerConfigPatch,
  type LynxFirmwareStatusSummary,
  type LynxServerConfigPatch,
};

function triggerDownload(filename: string, bytes: Uint8Array): void {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const blob = new Blob([copy.buffer], { type: "application/octet-stream" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export class WasmulatorApp {
  private readonly root: HTMLElement;
  private readonly toast: ToastManager;
  private readonly opfs = new OpfsStore();
  private readonly locks = new OpfsLockManager();
  private readonly ms0: VirtualMemoryStickStore;
  private readonly x68kCow: CowOverlayPersistenceStore;
  private readonly pc98Cow: CowOverlayPersistenceStore;
  private readonly dosCow: CowOverlayPersistenceStore;
  private readonly fmtownsCow: CowOverlayPersistenceStore;
  private readonly amigaCow: CowOverlayPersistenceStore;
  private readonly audio = new AudioEngine();
  private readonly pacer = new FramePacer();
  private readonly input: InputManager;
  private readonly micCapture = new MicCaptureController();
  private readonly flushCtrl: DebouncedFlushController;
  private workerClient: EmulatorWorkerClient | null = null;
  private wasmCore: WasmHybridCore | null = null;
  private serverCore: LocalServerCore | null = null;
  private activeCore: CoreInstance | null = null;
  private serverConnected = false;
  private serverConnecting = false;
  private serverSystemLoaded = false;
  private serverVideoMode: ServerVideoMode = "auto";

  private descriptor: SystemDescriptor = createSystemDescriptor("nes");
  private systemSlug: SystemSlug = "nes";
  private coreIsMock = true;
  private hasMountedMedia = false;
  private transportMode: TransportMode = "transferable";
  private rendererBackend: RendererBackendKind = "webgl2";
  private running = true;
  private workerReady = false;
  private hudVisible = true;
  private vpadVisible = false;
  private activePanel: PanelTabId = "display";
  private calibration: CalibrationConfig = createDefaultCalibration();
  private activeShaderId: BuiltInShaderId = "nearest-integer";
  private activeShaderName = "Nearest Integer";
  private currentFile: File | null = null;
  private currentMediaKey = "nes-default";
  private currentMediaName: string | null = null;
  private currentMediaBacking: string | undefined;
  private readonly mountedSlots = new Map<
    number,
    {
      slotId: number;
      name: string;
      sizeBytes: number;
      writable: boolean;
      dirty: boolean;
      opfsKey: string;
    }
  >();
  private readonly dirtyFloppySlots = new Set<number>();
  private readonly pc88DiskInfoBySlot = new Map<number, Pc88DiskSlotInfo>();
  private readonly pc98DiskInfoBySlot = new Map<number, Pc98DiskSlotInfo>();
  private readonly systemInitBarrier = new SystemInitBarrier();
  private msxProfile: MsxProfileConfig = { profile: "msx2plus", region: "ntsc" };
  private msxExpansionAudio: MsxExpansionAudioConfig = { ...DEFAULT_MSX_EXPANSION_AUDIO };
  private hasSavedMsxExpansionAudio = false;
  private snesConfig: SnesRuntimeConfig = resolveSnesRuntimeConfig(null);
  private ndsConfig: NdsRuntimeConfig = resolveNdsRuntimeConfig(null);
  private pspConfig: PspRuntimeConfig = resolvePspRuntimeConfig(null);
  private gbaConfig: GbaRuntimeConfig = resolveGbaRuntimeConfig(null);
  private gbConfig: GbRuntimeConfig = resolveGbRuntimeConfig(null);
  private psxConfig: PsxRuntimeConfig = resolvePsxRuntimeConfig(null);
  private pceConfig: PceRuntimeConfig = resolvePceRuntimeConfig(null);
  private pc88Config: Pc88RuntimeConfig = resolvePc88RuntimeConfig(null);
  private pc98Config: Pc98RuntimeConfig = resolvePc98RuntimeConfig(null);
  private pc98CowStats: Pc98CowStats | null = null;
  private pc98JitStats: Pc98JitStats | null = null;
  private pc98LastVideoHeight = 0;
  private mdConfig: MdRuntimeConfig = resolveMdRuntimeConfig(null);
  private smsConfig: SmsRuntimeConfig = resolveSmsRuntimeConfig(null);
  private x68kConfig: X68kRuntimeConfig = resolveX68kRuntimeConfig(null);
  private x68kCowStats: X68kCowOverlayStats | null = null;
  private n64Config: N64RuntimeConfig = resolveN64RuntimeConfig(null);
  private dcConfig: DcRuntimeConfig = resolveDcRuntimeConfig(null);
  private saturnConfig: SaturnRuntimeConfig = resolveSaturnRuntimeConfig(null);
  private sega32xConfig: Sega32xRuntimeConfig = resolveSega32xRuntimeConfig(null);
  private neogeoConfig: NeoGeoRuntimeConfig = resolveNeoGeoRuntimeConfig(null);
  private cpsConfig: CpsRuntimeConfig = resolveCpsRuntimeConfig(null);
  private wsConfig: WsRuntimeConfig = resolveWsRuntimeConfig(null);
  private wsActiveVertical = false;
  private ngpConfig: NgpRuntimeConfig = resolveNgpRuntimeConfig(null);
  private vbConfig: VbRuntimeConfig = resolveVbRuntimeConfig(null);
  private dosConfig: DosRuntimeConfig = resolveDosRuntimeConfig(null);
  private dosCowStats: DosCowStats | null = null;
  private dosJitStats: DosJitStats | null = null;
  private fmtownsConfig: FmTownsRuntimeConfig = resolveFmTownsRuntimeConfig(null);
  private fmtownsCowStats: FmTownsCowStats | null = null;
  private fmtownsJitStats: FmTownsJitStats | null = null;
  private mcdConfig: McdRuntimeConfig = resolveMcdRuntimeConfig(null);
  private c64Config: C64RuntimeConfig = resolveC64RuntimeConfig(null);
  private amigaConfig: AmigaRuntimeConfig = resolveAmigaRuntimeConfig(null);
  private amigaCowStats: AmigaCowStats | null = null;
  private colecoConfig: ColecoRuntimeConfig = resolveColecoRuntimeConfig(null);
  private atariConfig: AtariRuntimeConfig = resolveAtariRuntimeConfig(null);
  private atariActiveModel: "atari2600" | "atari7800" = "atari2600";
  private lynxConfig: LynxRuntimeConfig = resolveLynxRuntimeConfig(null);
  private lynxActiveOrientation: "normal" | "left-90" | "right-90" = "normal";
  private lynxCartHeaderOrientation: "normal" | "left-90" | "right-90" = "normal";
  private nextDemoUtilityReqId = 1000;
  private cassetteStatus: CassetteStatus | null = null;
  private opl4WavebankLoaded = false;
  private pendingBiosHardReset = false;
  private readonly pendingFirmwareUploads = new Map<string, string>();
  private readOnlyConflict = false;
  private readOnlyReason = "";
  private activeGlobalSaveLockKey: string | null = null;
  private cheats: CheatEntry[] = [];
  private readonly serverRamSearcher = new RamSearcher();
  private serverRamSearchRegionId: number | undefined;
  private rewindMaxMiB = 64;
  private rafId = 0;
  private canvasPixelWidth = 640;
  private canvasPixelHeight = 480;
  private unbindVpad: (() => void) | null = null;
  private unbindLifecycle: (() => void) | null = null;
  private unbindPointerLock: (() => void) | null = null;
  private unbindAbsoluteTouch: (() => void) | null = null;
  private lastHudUpdate = 0;
  private viewportCssWidth = 640;
  private viewportCssHeight = 480;
  private viewportDpr = 1;

  // DOM Elements
  private toolbarEl!: WmulToolbarElement;
  private hudEl!: WmulHudElement;
  private displayPanelEl!: WmulDisplayPanelElement;
  private inputPanelEl!: WmulInputMapperElement;
  private storagePanelEl!: WmulStoragePanelElement;
  private cheatPanelEl!: WmulCheatPanelElement;
  private moviePanelEl!: WmulMoviePanelElement;
  private serverPanelEl!: WmulServerPanel;
  private utilityModalEl!: WmulUtilityModalElement;
  private canvasEl!: HTMLCanvasElement;
  private serverCanvasEl!: HTMLCanvasElement;
  private vmuBezelEl!: HTMLElement;
  private vmuCanvasEl!: HTMLCanvasElement;
  private vmuCtx: CanvasRenderingContext2D | null = null;
  private stageEl!: HTMLElement;
  private viewportEl!: HTMLElement;
  private emptyOverlayEl!: HTMLElement;
  private drawerEl!: HTMLElement;
  private vpadEl!: HTMLElement;
  private conflictBannerEl!: HTMLElement;
  private conflictMsgEl!: HTMLElement;
  private dropOverlayEl!: HTMLElement;
  private romFileInput!: HTMLInputElement;

  constructor(root: HTMLElement) {
    this.root = root;
    this.toast = new ToastManager(root);
    this.input = new InputManager(this.descriptor);
    this.ms0 = new VirtualMemoryStickStore(this.opfs, this.locks, 2000);
    this.x68kCow = new CowOverlayPersistenceStore(
      this.opfs,
      this.locks,
      {
        exportOverlayBytes: async (reason) => {
          if (!this.workerClient) return null;
          const res = await this.workerClient.exportX68kCowOverlay(reason);
          this.x68kCowStats = res.stats;
          return res.bytes;
        },
      },
      2000,
    );
    this.pc98Cow = new CowOverlayPersistenceStore(
      this.opfs,
      this.locks,
      {
        exportOverlayBytes: async (reason) => {
          if (!this.workerClient) return null;
          const bytes = await this.workerClient.flushMediaSlot(PC98_MEDIA_SLOT.HDD0, reason);
          if (!bytes || bytes.byteLength === 0) return null;
          return bytes;
        },
        onOverlayFlushed: () => {
          const info = this.mountedSlots.get(PC98_MEDIA_SLOT.HDD0);
          if (info) {
            info.dirty = false;
          }
          this.dirtyFloppySlots.delete(PC98_MEDIA_SLOT.HDD0);
        },
      },
      2000,
    );
    this.dosCow = new CowOverlayPersistenceStore(
      this.opfs,
      this.locks,
      {
        exportOverlayBytes: async (reason) => {
          if (!this.workerClient) return null;
          const bytes = await this.workerClient.flushMediaSlot(DOS_MEDIA_SLOT.HDD_C, reason);
          if (!bytes || bytes.byteLength === 0) return null;
          return bytes;
        },
        onOverlayFlushed: () => {
          const info = this.mountedSlots.get(DOS_MEDIA_SLOT.HDD_C);
          if (info) {
            info.dirty = false;
          }
          this.dirtyFloppySlots.delete(DOS_MEDIA_SLOT.HDD_C);
        },
      },
      2000,
    );
    this.fmtownsCow = new CowOverlayPersistenceStore(
      this.opfs,
      this.locks,
      {
        exportOverlayBytes: async (reason) => {
          if (!this.workerClient) return null;
          const bytes = await this.workerClient.flushMediaSlot(FMTOWNS_MEDIA_SLOT.HDD0, reason);
          if (!bytes || bytes.byteLength === 0) return null;
          return bytes;
        },
        onOverlayFlushed: () => {
          const info = this.mountedSlots.get(FMTOWNS_MEDIA_SLOT.HDD0);
          if (info) {
            info.dirty = false;
          }
          this.dirtyFloppySlots.delete(FMTOWNS_MEDIA_SLOT.HDD0);
        },
      },
      2000,
    );
    this.amigaCow = new CowOverlayPersistenceStore(
      this.opfs,
      this.locks,
      {
        exportOverlayBytes: async (reason) => {
          if (!this.workerClient) return null;
          const bytes = await this.workerClient.flushMediaSlot(AMIGA_MEDIA_SLOT.HDF0, reason);
          if (!bytes || bytes.byteLength === 0) return null;
          return bytes;
        },
        onOverlayFlushed: () => {
          const info = this.mountedSlots.get(AMIGA_MEDIA_SLOT.HDF0);
          if (info) {
            info.dirty = false;
          }
          this.dirtyFloppySlots.delete(AMIGA_MEDIA_SLOT.HDF0);
        },
      },
      2000,
    );
    this.flushCtrl = new DebouncedFlushController(
      (reason) => this.performBatteryFlush(reason),
      2000,
    );
  }

  async mount(): Promise<void> {
    this.buildLayout();
    await this.opfs.init();

    // Load persisted user preferences
    const savedCal =
      (await this.opfs.loadJson<CalibrationConfig>(`calibration-${this.systemSlug}`)) ??
      (await this.opfs.loadJson<CalibrationConfig>("calibration"));
    if (savedCal) {
      this.calibration = { ...this.calibration, ...savedCal };
    }
    const savedMsxProfile = await this.opfs.loadJson<MsxProfileConfig>("msx-profile");
    if (savedMsxProfile) {
      this.msxProfile = savedMsxProfile;
    }
    const savedMsxExpansionAudio = await this.opfs.loadJson<MsxExpansionAudioConfig>(
      MSX_EXPANSION_AUDIO_STORAGE_KEY,
    );
    if (savedMsxExpansionAudio) {
      this.hasSavedMsxExpansionAudio = true;
      this.msxExpansionAudio = resolveMsxExpansionAudioConfig(savedMsxExpansionAudio, false);
    }
    const savedSnesConfig = await this.opfs.loadJson<SnesRuntimeConfig>(SNES_CONFIG_STORAGE_KEY);
    if (savedSnesConfig) {
      this.snesConfig = resolveSnesRuntimeConfig(savedSnesConfig);
    }
    const savedNdsConfig = await this.opfs.loadJson<NdsRuntimeConfig>(NDS_CONFIG_STORAGE_KEY);
    if (savedNdsConfig) {
      this.ndsConfig = resolveNdsRuntimeConfig(savedNdsConfig);
    }
    const savedPspConfig = await this.opfs.loadJson<PspRuntimeConfig>(PSP_CONFIG_STORAGE_KEY);
    if (savedPspConfig) {
      this.pspConfig = resolvePspRuntimeConfig(savedPspConfig);
    }
    const savedGbaConfig = await this.opfs.loadJson<GbaRuntimeConfig>(GBA_CONFIG_STORAGE_KEY);
    if (savedGbaConfig) {
      this.gbaConfig = resolveGbaRuntimeConfig(savedGbaConfig);
    }
    const savedGbConfig = await this.opfs.loadJson<GbRuntimeConfig>(GB_CONFIG_STORAGE_KEY);
    if (savedGbConfig) {
      this.gbConfig = resolveGbRuntimeConfig(savedGbConfig);
    }
    const savedPsxConfig = await this.opfs.loadJson<PsxRuntimeConfig>(PSX_CONFIG_STORAGE_KEY);
    if (savedPsxConfig) {
      this.psxConfig = resolvePsxRuntimeConfig(savedPsxConfig);
    }
    const savedPceConfig = await this.opfs.loadJson<PceRuntimeConfig>(PCE_CONFIG_STORAGE_KEY);
    if (savedPceConfig) {
      this.pceConfig = resolvePceRuntimeConfig(savedPceConfig);
    }
    const savedPc88Config = await this.opfs.loadJson<Pc88RuntimeConfig>(PC88_CONFIG_STORAGE_KEY);
    if (savedPc88Config) {
      this.pc88Config = resolvePc88RuntimeConfig(savedPc88Config);
    }
    const savedPc98Config = await this.opfs.loadJson<Pc98RuntimeConfig>(PC98_CONFIG_STORAGE_KEY);
    if (savedPc98Config) {
      this.pc98Config = resolvePc98RuntimeConfig(savedPc98Config);
    }
    const savedMdConfig = await this.opfs.loadJson<MdRuntimeConfig>(MD_CONFIG_STORAGE_KEY);
    if (savedMdConfig) {
      this.mdConfig = resolveMdRuntimeConfig(savedMdConfig);
    }
    const savedSmsConfig = await this.opfs.loadJson<SmsRuntimeConfig>(SMS_CONFIG_STORAGE_KEY);
    if (savedSmsConfig) {
      this.smsConfig = resolveSmsRuntimeConfig(savedSmsConfig);
    }
    const savedX68kConfig = await this.opfs.loadJson<X68kRuntimeConfig>(X68K_CONFIG_STORAGE_KEY);
    if (savedX68kConfig) {
      this.x68kConfig = resolveX68kRuntimeConfig(savedX68kConfig);
    }
    const savedN64Config = await this.opfs.loadJson<N64RuntimeConfig>(N64_CONFIG_STORAGE_KEY);
    if (savedN64Config) {
      this.n64Config = resolveN64RuntimeConfig(savedN64Config);
    }
    const savedDcConfig = await this.opfs.loadJson<DcRuntimeConfig>(DC_CONFIG_STORAGE_KEY);
    if (savedDcConfig) {
      this.dcConfig = resolveDcRuntimeConfig(savedDcConfig);
    }
    const savedSaturnConfig = await this.opfs.loadJson<SaturnRuntimeConfig>(
      SATURN_CONFIG_STORAGE_KEY,
    );
    if (savedSaturnConfig) {
      this.saturnConfig = resolveSaturnRuntimeConfig(savedSaturnConfig);
    }
    const saved32xConfig = await this.opfs.loadJson<Sega32xRuntimeConfig>(
      SEGA32X_CONFIG_STORAGE_KEY,
    );
    if (saved32xConfig) {
      this.sega32xConfig = resolveSega32xRuntimeConfig(saved32xConfig);
    }
    const savedNeoGeoConfig = await this.opfs.loadJson<NeoGeoRuntimeConfig>(
      NEOGEO_CONFIG_STORAGE_KEY,
    );
    if (savedNeoGeoConfig) {
      this.neogeoConfig = resolveNeoGeoRuntimeConfig(savedNeoGeoConfig);
    }
    const savedCpsConfig = await this.opfs.loadJson<CpsRuntimeConfig>(
      CPS_CONFIG_STORAGE_KEY,
    );
    if (savedCpsConfig) {
      this.cpsConfig = resolveCpsRuntimeConfig(savedCpsConfig);
    }
    const savedWsConfig = await this.opfs.loadJson<WsRuntimeConfig>(
      WS_CONFIG_STORAGE_KEY,
    );
    if (savedWsConfig) {
      this.wsConfig = resolveWsRuntimeConfig(savedWsConfig);
    }
    const savedNgpConfig = await this.opfs.loadJson<NgpRuntimeConfig>(
      NGP_CONFIG_STORAGE_KEY,
    );
    if (savedNgpConfig) {
      this.ngpConfig = resolveNgpRuntimeConfig(savedNgpConfig);
    }
    const savedVbConfig = await this.opfs.loadJson<VbRuntimeConfig>(
      VB_CONFIG_STORAGE_KEY,
    );
    if (savedVbConfig) {
      this.vbConfig = resolveVbRuntimeConfig(savedVbConfig);
    }
    const savedDosConfig = await this.opfs.loadJson<DosRuntimeConfig>(
      DOS_CONFIG_STORAGE_KEY,
    );
    if (savedDosConfig) {
      this.dosConfig = resolveDosRuntimeConfig(savedDosConfig);
    }
    const savedFmTownsConfig = await this.opfs.loadJson<FmTownsRuntimeConfig>(
      FMTOWNS_CONFIG_STORAGE_KEY,
    );
    if (savedFmTownsConfig) {
      this.fmtownsConfig = resolveFmTownsRuntimeConfig(savedFmTownsConfig);
    }
    const savedMcdConfig = await this.opfs.loadJson<McdRuntimeConfig>(
      MCD_CONFIG_STORAGE_KEY,
    );
    if (savedMcdConfig) {
      this.mcdConfig = resolveMcdRuntimeConfig(savedMcdConfig);
    }
    const savedC64Config = await this.opfs.loadJson<C64RuntimeConfig>(
      C64_CONFIG_STORAGE_KEY,
    );
    if (savedC64Config) {
      this.c64Config = resolveC64RuntimeConfig(savedC64Config);
    }
    const savedAmigaConfig = await this.opfs.loadJson<AmigaRuntimeConfig>(
      AMIGA_CONFIG_STORAGE_KEY,
    );
    if (savedAmigaConfig) {
      this.amigaConfig = resolveAmigaRuntimeConfig(savedAmigaConfig);
    }
    const savedColecoConfig = await this.opfs.loadJson<ColecoRuntimeConfig>(
      COLECO_CONFIG_STORAGE_KEY,
    );
    if (savedColecoConfig) {
      this.colecoConfig = resolveColecoRuntimeConfig(savedColecoConfig);
    }
    const savedAtariConfig = await this.opfs.loadJson<AtariRuntimeConfig>(
      ATARI_CONFIG_STORAGE_KEY,
    );
    if (savedAtariConfig) {
      this.atariConfig = resolveAtariRuntimeConfig(savedAtariConfig);
    }
    const savedLynxConfig = await this.opfs.loadJson<LynxRuntimeConfig>(
      LYNX_CONFIG_STORAGE_KEY,
    );
    if (savedLynxConfig) {
      this.lynxConfig = resolveLynxRuntimeConfig(savedLynxConfig);
    }
    this.ms0.onChange(() => {
      if (this.systemSlug === "psp") {
        void this.refreshStoragePanel();
      }
    });
    this.x68kCow.onChange(() => {
      if (this.systemSlug === "x68k") {
        void this.refreshStoragePanel();
      }
    });
    this.pc98Cow.onChange(() => {
      if (this.systemSlug === "pc98") {
        void this.refreshStoragePanel();
      }
    });
    this.dosCow.onChange(() => {
      if (this.systemSlug === "dos") {
        void this.refreshStoragePanel();
      }
    });
    this.fmtownsCow.onChange(() => {
      if (this.systemSlug === "fmtowns") {
        void this.refreshStoragePanel();
      }
    });
    this.amigaCow.onChange(() => {
      if (this.systemSlug === "amiga") {
        void this.refreshStoragePanel();
      }
    });

    // Acquire exclusive OPFS lock for initial save namespace
    this.locks.onChange((state) => {
      if (state.status === "read-only-conflict") {
        this.setReadOnlyConflict(true, state.reason ?? "Active in another tab.");
      } else if (state.status === "owned") {
        this.syncReadOnlyConflictBanner();
      } else if (state.status === "released" && this.readOnlyConflict) {
        this.toast.show(
          state.reason ?? "Lock released in other tab. Click 'Claim Lock' to resume saving.",
          "info",
        );
      }
    });
    await this.acquireSaveLock(this.currentMediaKey);

    // Initialize Audio + Transport (Mode A SAB if crossOriginIsolated, else Mode B Transferable)
    const transport = createTransportBundle(48000);
    this.transportMode = transport.mode;
    this.hudEl.update({ transportMode: transport.mode });
    let actualSampleRate = 48000;
    try {
      actualSampleRate = await this.audio.init(transport);
    } catch {
      // Keep running silently if host audio subsystem is unavailable
    }

    this.workerClient = new EmulatorWorkerClient({
      onReady: (ev) => {
        const readyGen = this.systemInitBarrier.currentGeneration;
        this.coreIsMock = ev.isMock;
        this.transportMode = ev.transportMode;
        this.rendererBackend = ev.rendererBackend;
        this.descriptor = ev.descriptor;
        this.systemSlug = ev.descriptor.slug;
        this.activeShaderName = ev.activeShaderName;
        this.cassetteStatus = ev.cassetteStatus ?? null;
        this.opl4WavebankLoaded = Boolean(ev.opl4WavebankLoaded);
        if (ev.msxProfile && this.systemSlug !== "msx") {
          this.msxProfile = ev.msxProfile;
        }
        if (ev.snesConfig && this.systemSlug !== "snes") {
          this.snesConfig = resolveSnesRuntimeConfig(ev.snesConfig);
        }
        if (ev.ndsConfig && this.systemSlug !== "nds") {
          this.ndsConfig = resolveNdsRuntimeConfig(ev.ndsConfig);
        }
        if (ev.pspConfig && this.systemSlug !== "psp") {
          this.pspConfig = resolvePspRuntimeConfig(ev.pspConfig);
        }
        if (ev.gbaConfig && this.systemSlug !== "gba") {
          this.gbaConfig = resolveGbaRuntimeConfig(ev.gbaConfig);
        }
        if (ev.gbConfig && this.systemSlug !== "gb") {
          this.gbConfig = resolveGbRuntimeConfig(ev.gbConfig);
        }
        if (ev.psxConfig && this.systemSlug !== "psx") {
          this.psxConfig = resolvePsxRuntimeConfig(ev.psxConfig);
        }
        if (ev.pceConfig && this.systemSlug !== "pce") {
          this.pceConfig = resolvePceRuntimeConfig(ev.pceConfig);
        }
        if (ev.pc88Config && this.systemSlug !== "pc88") {
          this.pc88Config = resolvePc88RuntimeConfig(ev.pc88Config);
        }
        if (ev.pc98Config && this.systemSlug !== "pc98") {
          this.pc98Config = resolvePc98RuntimeConfig(ev.pc98Config);
        }
        this.pc98CowStats = ev.pc98CowStats ?? null;
        this.pc98JitStats = ev.pc98JitStats ?? null;
        this.pc98LastVideoHeight = 0;
        if (this.systemSlug === "pc98") {
          this.workerClient?.setPc98TelemetryActive(this.activePanel === "storage");
        }
        if (ev.mdConfig && this.systemSlug !== "md") {
          this.mdConfig = resolveMdRuntimeConfig(ev.mdConfig);
        }
        if (ev.smsConfig && this.systemSlug !== "sms") {
          this.smsConfig = resolveSmsRuntimeConfig(ev.smsConfig);
        }
        if (ev.x68kConfig && this.systemSlug !== "x68k") {
          this.x68kConfig = resolveX68kRuntimeConfig(ev.x68kConfig);
        }
        this.x68kCowStats = ev.x68kCowStats ?? null;
        if (ev.n64Config && this.systemSlug !== "n64") {
          this.n64Config = resolveN64RuntimeConfig(ev.n64Config);
        }
        if (ev.dcConfig && this.systemSlug !== "dc") {
          this.dcConfig = resolveDcRuntimeConfig(ev.dcConfig);
        }
        if (ev.saturnConfig && this.systemSlug !== "saturn") {
          this.saturnConfig = resolveSaturnRuntimeConfig(ev.saturnConfig);
        }
        if (ev.sega32xConfig && this.systemSlug !== "32x") {
          this.sega32xConfig = resolveSega32xRuntimeConfig(ev.sega32xConfig);
        }
        if (ev.neogeoConfig && this.systemSlug !== "neogeo") {
          this.neogeoConfig = resolveNeoGeoRuntimeConfig(ev.neogeoConfig);
        }
        if (ev.cpsConfig && this.systemSlug !== "cps") {
          this.cpsConfig = resolveCpsRuntimeConfig(ev.cpsConfig);
        }
        if (ev.wsConfig && this.systemSlug !== "ws") {
          this.wsConfig = resolveWsRuntimeConfig(ev.wsConfig);
        }
        if (ev.ngpConfig && this.systemSlug !== "ngp") {
          this.ngpConfig = resolveNgpRuntimeConfig(ev.ngpConfig);
        }
        if (ev.vbConfig && this.systemSlug !== "vb") {
          this.vbConfig = resolveVbRuntimeConfig(ev.vbConfig);
        }
        if (ev.dosConfig && this.systemSlug !== "dos") {
          this.dosConfig = resolveDosRuntimeConfig(ev.dosConfig);
        }
        this.dosCowStats = ev.dosCowStats ?? null;
        this.dosJitStats = ev.dosJitStats ?? null;
        if (this.systemSlug === "dos") {
          this.workerClient?.setDosTelemetryActive(this.activePanel === "storage");
        }
        if (ev.fmtownsConfig && this.systemSlug !== "fmtowns") {
          this.fmtownsConfig = resolveFmTownsRuntimeConfig(ev.fmtownsConfig);
        }
        this.fmtownsCowStats = ev.fmtownsCowStats ?? null;
        this.fmtownsJitStats = ev.fmtownsJitStats ?? null;
        if (this.systemSlug === "fmtowns") {
          this.workerClient?.setFmTownsTelemetryActive(this.activePanel === "storage");
        }
        if (ev.mcdConfig && this.systemSlug !== "mcd") {
          this.mcdConfig = resolveMcdRuntimeConfig(ev.mcdConfig);
        }
        if (ev.c64Config && this.systemSlug !== "c64") {
          this.c64Config = resolveC64RuntimeConfig(ev.c64Config);
        }
        if (ev.amigaConfig && this.systemSlug !== "amiga") {
          this.amigaConfig = resolveAmigaRuntimeConfig(ev.amigaConfig);
        }
        this.amigaCowStats = ev.amigaCowStats ?? null;
        if (this.systemSlug === "amiga") {
          this.workerClient?.setAmigaTelemetryActive(this.activePanel === "storage");
        }
        if (ev.colecoConfig && this.systemSlug !== "coleco") {
          this.colecoConfig = resolveColecoRuntimeConfig(ev.colecoConfig);
        }
        if (ev.atariConfig && this.systemSlug !== "atari") {
          this.atariConfig = resolveAtariRuntimeConfig(ev.atariConfig);
        }
        if (ev.atariActiveModel) {
          this.atariActiveModel = ev.atariActiveModel;
        }
        if (ev.lynxConfig && this.systemSlug !== "lynx") {
          this.lynxConfig = resolveLynxRuntimeConfig(ev.lynxConfig);
        }
        if (ev.lynxEffectiveOrientation) {
          this.lynxActiveOrientation = ev.lynxEffectiveOrientation;
        }
        this.pacer.updateConfig({
          nativeFpsNum: ev.descriptor.nativeFpsNum,
          nativeFpsDen: ev.descriptor.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.hudEl.update({
          transportMode: ev.transportMode,
          rendererBackend: ev.rendererBackend,
          activeShaderName: ev.activeShaderName,
          sampleRate: actualSampleRate,
          rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
          rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
        });
        this.moviePanelEl.update({
          rewind: ev.rewindStats,
          movie: ev.movieStats,
          rewindMode: this.pacer.getConfig().rewind,
        });
        if (ev.notice) {
          this.toast.show(ev.notice, "info", 5500);
        }

        // Complete UI descriptor binding and OPFS BYO firmware auto-mount BEFORE releasing the
        // system-init barrier and starting rAF so drag-and-drop media mounts and diskless boots
        // always run with saved BYO firmware already mounted.
        void (async () => {
          try {
            await this.applyDescriptorToUi(ev.descriptor);
            if (readyGen !== this.systemInitBarrier.currentGeneration) return;
            this.toolbarEl.update({
              systemSlug: this.systemSlug,
              isMockCore: ev.isMock,
              mediaName: this.currentMediaName,
              hasKeyboardMatrix: this.input.hasKeyboardMatrix(),
              keyboardCaptured: this.input.isKeyboardCaptured(),
              hasRelativePointer: this.input.hasRelativePointer(),
              pointerLocked: this.input.isPointerLockActive(),
              hasMicrophone: this.input.hasMicrophone(),
              liveMicActive: this.micCapture.isLiveMicEnabled,
              syntheticBlowActive: this.micCapture.isSyntheticBlowActive,
              lidClosed: this.input.isLidClosed(),
              pc98Config: this.pc98Config,
            });
            await this.initializeSystemRuntimeState(ev.descriptor);
            if (readyGen !== this.systemInitBarrier.currentGeneration) return;
            this.workerReady = true;
            this.pacer.resetClock();
            this.syncEmptyStateOverlay();
          } finally {
            this.systemInitBarrier.complete(readyGen);
          }
        })();
      },
      onFrame: (ev) => this.handleFrameTelemetry(ev),
      onShaderResult: (res) => {
        this.activeShaderName = res.activeShaderName;
        this.hudEl.update({ activeShaderName: res.activeShaderName });
        this.displayPanelEl.update({
          activeShaderName: res.activeShaderName,
          ...(res.fellBackToNearest ? { shaderId: "nearest-integer" } : {}),
        });
        if (res.warning) {
          this.toast.show(res.warning, "warn", 6500);
        } else {
          this.toast.show(`Shader active: ${res.activeShaderName}`, "info", 2400);
        }
      },
      onOpfsLockError: (resourceKey, reason) => {
        this.locks.markSyncHandleConflict(resourceKey, reason);
      },
      onNotice: (message, severity) => this.toast.show(message, severity),
      onCassetteStatus: (status) => {
        this.cassetteStatus = status;
        void this.refreshStoragePanel();
      },
      onMsxProfileUpdated: (ev) => {
        this.msxProfile = { profile: ev.profile, region: ev.region };
        this.descriptor = {
          ...this.descriptor,
          displayName: ev.displayName,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        void this.refreshStoragePanel();
      },
      onMsxExpansionAudioUpdated: (cfg) => {
        this.msxExpansionAudio = {
          msxAudio: Boolean(cfg.msxAudio),
          moonsound: Boolean(cfg.moonsound),
        };
        void this.refreshStoragePanel();
      },
      onPc88ProfileUpdated: (ev) => {
        this.pc88Config = {
          profile: ev.profile,
          mode: ev.mode,
          scanlines200: ev.scanlines200,
        };
        this.descriptor = {
          ...this.descriptor,
          displayName: ev.displayName,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        if (ev.rewindStats) {
          this.hudEl.update({
            rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
            rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
          });
          this.moviePanelEl.update({
            rewind: ev.rewindStats,
            rewindMode: this.pacer.getConfig().rewind,
          });
        }
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          pc88Config: this.pc88Config,
        });
        void this.refreshStoragePanel();
      },
      onPc88DiskInfo: (info) => {
        if (info.diskCount > 0) {
          this.pc88DiskInfoBySlot.set(info.slotId, info);
        } else {
          this.pc88DiskInfoBySlot.delete(info.slotId);
        }
        void this.refreshStoragePanel();
      },
      onPc98ProfileUpdated: (ev) => {
        this.pc98Config = {
          profile: ev.profile,
          soundBoard: ev.soundBoard,
          scanlines24k: ev.scanlines24k,
        };
        this.descriptor = {
          ...this.descriptor,
          displayName: ev.displayName,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        if (ev.rewindStats) {
          this.hudEl.update({
            rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
            rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
          });
          this.moviePanelEl.update({
            rewind: ev.rewindStats,
            rewindMode: this.pacer.getConfig().rewind,
          });
        }
        this.toolbarEl.update({ pc98Config: this.pc98Config });
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          pc98Config: this.pc98Config,
        });
        void this.refreshStoragePanel();
      },
      onPc98DiskInfo: (info) => {
        if (info.diskCount > 0) {
          this.pc98DiskInfoBySlot.set(info.slotId, info);
        } else {
          this.pc98DiskInfoBySlot.delete(info.slotId);
        }
        void this.refreshStoragePanel();
      },
      onPc98CowStats: (stats) => {
        this.pc98CowStats = stats;
        void this.refreshStoragePanel();
      },
      onPc98JitStats: (stats) => {
        this.pc98JitStats = stats;
        if (this.activePanel === "storage" && this.systemSlug === "pc98") {
          void this.refreshStoragePanel();
        }
      },
      onX68kProfileUpdated: (ev) => {
        this.x68kConfig = {
          ...this.x68kConfig,
          profile: ev.profile,
          ramMb: ev.ramMb,
        };
        this.descriptor = {
          ...this.descriptor,
          displayName: ev.displayName,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.hudEl.update({ rewindUsedMiB: 0 });
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          x68kConfig: this.x68kConfig,
        });
        void this.refreshStoragePanel();
      },
      onX68kVideoOptionsUpdated: (options) => {
        this.x68kConfig = {
          ...this.x68kConfig,
          videoOptions: { ...options },
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          x68kConfig: this.x68kConfig,
        });
      },
      onSnesRegionUpdated: (ev) => {
        this.snesConfig = { ...this.snesConfig, region: ev.region };
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          snesRegion: this.snesConfig.region,
          snesVideoOptions: this.snesConfig.videoOptions,
        });
        void this.refreshStoragePanel();
      },
      onSnesVideoOptionsUpdated: (options) => {
        this.snesConfig = { ...this.snesConfig, videoOptions: options };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          snesRegion: this.snesConfig.region,
          snesVideoOptions: this.snesConfig.videoOptions,
        });
      },
      onSnesMousePortUpdated: (port) => {
        this.snesConfig = { ...this.snesConfig, mousePort: port };
        this.refreshInputPanel();
      },
      onNds3dScaleUpdated: (scale) => {
        this.ndsConfig = { ...this.ndsConfig, internal3dScale: scale };
        this.calibration = { ...this.calibration, scale3d: scale };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          calibration: this.calibration,
        });
      },
      onPsp3dScaleUpdated: (scale) => {
        this.pspConfig = { ...this.pspConfig, internal3dScale: scale };
        this.calibration = { ...this.calibration, scale3d: scale };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          calibration: this.calibration,
        });
      },
      onGbaVideoOptionsUpdated: (options) => {
        this.gbaConfig = { videoOptions: options };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          gbaVideoOptions: this.gbaConfig.videoOptions,
        });
      },
      onGbProfileUpdated: (profile) => {
        this.gbConfig = { ...this.gbConfig, hardwareProfile: profile };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          gbConfig: this.gbConfig,
        });
        void this.refreshStoragePanel();
      },
      onGbDmgPaletteUpdated: (ev) => {
        this.gbConfig = {
          ...this.gbConfig,
          dmgPalettePreset: ev.preset,
          ...(ev.preset === "custom" ? { customDmgPalette: cloneGbDmgPalette(ev.colors) } : {}),
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          gbConfig: this.gbConfig,
        });
      },
      onGbColorCorrectionUpdated: (enabled) => {
        this.gbConfig = { ...this.gbConfig, cgbLcdColorCorrection: enabled };
        this.calibration = { ...this.calibration, lcdColorCorrection: enabled };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          calibration: this.calibration,
          gbConfig: this.gbConfig,
        });
      },
      onPsxRegionUpdated: (ev) => {
        this.psxConfig = { ...this.psxConfig, region: ev.region };
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          psxRegion: this.psxConfig.region,
          psxVideoOptions: this.psxConfig.videoOptions,
        });
        void this.refreshStoragePanel();
      },
      onPsxVideoOptionsUpdated: (options) => {
        this.psxConfig = { ...this.psxConfig, videoOptions: options };
        this.calibration = {
          ...this.calibration,
          scale3d: options.resolutionScale,
          deinterlace: options.deinterlace,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          calibration: this.calibration,
          psxRegion: this.psxConfig.region,
          psxVideoOptions: this.psxConfig.videoOptions,
        });
      },
      onPsxControllerModeUpdated: (mode) => {
        this.psxConfig = { ...this.psxConfig, controllerMode: mode };
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onN64ConfigUpdated: (ev) => {
        this.n64Config = resolveN64RuntimeConfig(ev.config);
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.calibration = {
          ...this.calibration,
          scale3d: this.n64Config.videoOptions.internalScale,
          viAaDivot: this.n64Config.videoOptions.viAaDivot,
          viGamma: this.n64Config.videoOptions.viGamma,
          widescreen16x9: this.n64Config.videoOptions.widescreen16x9,
          parMode: this.n64Config.videoOptions.widescreen16x9 ? "16:9" : "4:3",
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          calibration: this.calibration,
          n64Config: this.n64Config,
        });
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onN64RegionUpdated: (ev) => {
        this.n64Config = { ...this.n64Config, region: ev.region };
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          n64Config: this.n64Config,
        });
        void this.refreshStoragePanel();
      },
      onN64VideoOptionsUpdated: (options) => {
        this.n64Config = { ...this.n64Config, videoOptions: options };
        this.calibration = {
          ...this.calibration,
          scale3d: options.internalScale,
          viAaDivot: options.viAaDivot,
          viGamma: options.viGamma,
          widescreen16x9: options.widescreen16x9,
          parMode: options.widescreen16x9 ? "16:9" : "4:3",
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          calibration: this.calibration,
          n64Config: this.n64Config,
        });
      },
      onN64ControllerPakUpdated: (ev) => {
        this.n64Config = { ...this.n64Config, controllerPaks: ev.controllerPaks };
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onDcConfigUpdated: (ev) => {
        this.dcConfig = resolveDcRuntimeConfig(ev.config);
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.calibration = {
          ...this.calibration,
          scale3d: this.dcConfig.videoOptions.internalScale,
          widescreen16x9: this.dcConfig.videoOptions.widescreen16x9,
          parMode: this.dcConfig.videoOptions.widescreen16x9 ? "16:9" : "4:3",
        };
        this.syncVmuBezelVisibility();
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          calibration: this.calibration,
          dcConfig: this.dcConfig,
        });
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onDcRegionUpdated: (ev) => {
        this.dcConfig = { ...this.dcConfig, region: ev.region, cable: ev.cable };
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          dcConfig: this.dcConfig,
        });
        void this.refreshStoragePanel();
      },
      onDcVideoOptionsUpdated: (options) => {
        this.dcConfig = { ...this.dcConfig, videoOptions: options };
        this.calibration = {
          ...this.calibration,
          scale3d: options.internalScale,
          widescreen16x9: options.widescreen16x9,
          parMode: options.widescreen16x9 ? "16:9" : "4:3",
        };
        this.syncVmuBezelVisibility();
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          calibration: this.calibration,
          dcConfig: this.dcConfig,
        });
      },
      onDcMaplePortUpdated: (ev) => {
        this.dcConfig = { ...this.dcConfig, maplePorts: ev.maplePorts };
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onDcDiscSwapped: (ev) => {
        this.currentMediaName = ev.name;
        this.currentMediaBacking = ev.backing;
        this.hasMountedMedia = true;
        this.mountedSlots.set(DC_MEDIA_SLOT.DISC, {
          slotId: DC_MEDIA_SLOT.DISC,
          name: ev.name,
          sizeBytes: ev.byteLength,
          writable: false,
          dirty: false,
          opfsKey: `dc-disc-${ev.name}`,
        });
        this.toolbarEl.update({ mediaName: ev.name });
        this.toast.show(
          `Swapped Dreamcast GD-ROM disc to '${ev.name}' (${ev.backing}).`,
          "info",
          3200,
        );
        void this.refreshStoragePanel();
      },
      onSaturnConfigUpdated: (ev) => {
        this.saturnConfig = resolveSaturnRuntimeConfig(ev.config);
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.calibration = {
          ...this.calibration,
          scale3d: this.saturnConfig.videoOptions.internalScale,
          deinterlace: this.saturnConfig.videoOptions.deinterlace,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          calibration: this.calibration,
          saturnConfig: this.saturnConfig,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onSaturnRegionUpdated: (ev) => {
        this.saturnConfig = { ...this.saturnConfig, region: ev.region };
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          saturnConfig: this.saturnConfig,
        });
        void this.refreshStoragePanel();
      },
      onSaturnCartSlotUpdated: (ev) => {
        this.saturnConfig = { ...this.saturnConfig, cartSlot: ev.cartSlot };
        this.descriptor = {
          ...this.descriptor,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          saturnConfig: this.saturnConfig,
        });
        void this.refreshStoragePanel();
      },
      onSaturnPadModeUpdated: (padMode) => {
        this.saturnConfig = { ...this.saturnConfig, padMode };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          saturnConfig: this.saturnConfig,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onSaturnVideoOptionsUpdated: (options) => {
        this.saturnConfig = { ...this.saturnConfig, videoOptions: options };
        this.calibration = {
          ...this.calibration,
          scale3d: options.internalScale,
          deinterlace: options.deinterlace,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          calibration: this.calibration,
          saturnConfig: this.saturnConfig,
        });
      },
      onSaturnWasmJitUpdated: (enabled) => {
        this.saturnConfig = { ...this.saturnConfig, useWasmJit: enabled };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          saturnConfig: this.saturnConfig,
        });
      },
      onSaturnDiscSwapped: (ev) => {
        this.currentMediaName = ev.name;
        this.currentMediaBacking = ev.backing;
        this.hasMountedMedia = true;
        this.mountedSlots.set(SATURN_MEDIA_SLOT.DISC, {
          slotId: SATURN_MEDIA_SLOT.DISC,
          name: ev.name,
          sizeBytes: ev.byteLength,
          writable: false,
          dirty: false,
          opfsKey: `saturn-disc-${ev.name}`,
        });
        this.toolbarEl.update({ mediaName: ev.name });
        this.toast.show(
          `Swapped Sega Saturn disc to '${ev.name}' (${ev.backing}).`,
          "info",
          3200,
        );
        void this.refreshStoragePanel();
      },
      onSega32xConfigUpdated: (ev) => {
        this.sega32xConfig = resolveSega32xRuntimeConfig(ev.config);
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          sega32xConfig: this.sega32xConfig,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onSega32xRegionUpdated: (ev) => {
        this.sega32xConfig = { ...this.sega32xConfig, region: ev.region };
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          sega32xConfig: this.sega32xConfig,
        });
        void this.refreshStoragePanel();
      },
      onSega32xPadModeUpdated: (mode) => {
        this.sega32xConfig = { ...this.sega32xConfig, padMode: mode };
        this.rebuildVirtualPad();
        this.refreshInputPanel();
      },
      onSega32xVideoOptionsUpdated: (options) => {
        this.sega32xConfig = { ...this.sega32xConfig, videoOptions: options };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          sega32xConfig: this.sega32xConfig,
        });
      },
      onSega32xWasmJitUpdated: (enabled) => {
        this.sega32xConfig = { ...this.sega32xConfig, useWasmJit: enabled };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          sega32xConfig: this.sega32xConfig,
        });
      },
      onNeoGeoConfigUpdated: (ev) => {
        this.neogeoConfig = resolveNeoGeoRuntimeConfig(ev.config);
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.rebuildVirtualPad();
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          neogeoConfig: this.neogeoConfig,
        });
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onNeoGeoMachineModeUpdated: (ev) => {
        this.neogeoConfig = { ...this.neogeoConfig, machineMode: ev.machineMode };
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.rebuildVirtualPad();
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          neogeoConfig: this.neogeoConfig,
        });
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onNeoGeoRegionUpdated: (region) => {
        this.neogeoConfig = { ...this.neogeoConfig, region };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          neogeoConfig: this.neogeoConfig,
        });
        void this.refreshStoragePanel();
      },
      onNeoGeoVideoOptionsUpdated: (ev) => {
        this.neogeoConfig = {
          ...this.neogeoConfig,
          cropOverscan: ev.cropOverscan,
          spriteLimit: ev.spriteLimit,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          neogeoConfig: this.neogeoConfig,
        });
      },
      onNeoGeoBiosModeUpdated: (biosMode) => {
        this.neogeoConfig = { ...this.neogeoConfig, biosMode };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          neogeoConfig: this.neogeoConfig,
        });
        void this.refreshStoragePanel();
      },
      onNeoGeoDipSwitchesUpdated: (dipSwitches) => {
        this.neogeoConfig = { ...this.neogeoConfig, dipSwitches };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          neogeoConfig: this.neogeoConfig,
        });
      },
      onCpsConfigUpdated: (ev) => {
        this.cpsConfig = resolveCpsRuntimeConfig(ev.config);
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.calibration = {
          ...this.calibration,
          tateRotation: this.cpsConfig.rotation,
          parMode: this.cpsConfig.rotation === "normal" ? "4:3" : "3:4",
        };
        this.workerClient?.setCalibration(this.calibration);
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          calibration: this.calibration,
          cpsConfig: this.cpsConfig,
        });
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onCpsBoardUpdated: (board) => {
        this.cpsConfig = { ...this.cpsConfig, board };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          cpsConfig: this.cpsConfig,
        });
        void this.refreshStoragePanel();
      },
      onCpsRotationUpdated: (ev) => {
        this.cpsConfig = {
          ...this.cpsConfig,
          rotation: ev.rotation,
          tateRotateControls: ev.tateRotateControls,
        };
        this.calibration = {
          ...this.calibration,
          tateRotation: ev.rotation,
          parMode: ev.rotation === "normal" ? "4:3" : "3:4",
        };
        this.workerClient?.setCalibration(this.calibration);
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          calibration: this.calibration,
          cpsConfig: this.cpsConfig,
        });
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onCpsPlayersUpdated: (players) => {
        this.cpsConfig = { ...this.cpsConfig, players };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          cpsConfig: this.cpsConfig,
        });
        this.refreshInputPanel();
      },
      onCpsRegionUpdated: (region) => {
        this.cpsConfig = { ...this.cpsConfig, region };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          cpsConfig: this.cpsConfig,
        });
        void this.refreshStoragePanel();
      },
      onCpsQsoundEchoUpdated: (enabled) => {
        this.cpsConfig = { ...this.cpsConfig, qsoundEcho: enabled };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          cpsConfig: this.cpsConfig,
        });
      },
      onCpsDipsUpdated: (ev) => {
        this.cpsConfig = {
          ...this.cpsConfig,
          dipA: ev.dipA,
          dipB: ev.dipB,
          dipC: ev.dipC,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          cpsConfig: this.cpsConfig,
        });
      },
      onWsConfigUpdated: (ev) => {
        this.wsConfig = resolveWsRuntimeConfig(ev.config);
        if (this.wsConfig.orientation === "vertical") {
          this.wsActiveVertical = true;
        } else if (this.wsConfig.orientation === "horizontal") {
          this.wsActiveVertical = false;
        }
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          wsConfig: this.wsConfig,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onWsModelUpdated: (model) => {
        this.wsConfig = { ...this.wsConfig, model };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          wsConfig: this.wsConfig,
        });
        void this.refreshStoragePanel();
      },
      onWsOrientationUpdated: (ev) => {
        this.wsConfig = {
          ...this.wsConfig,
          orientation: ev.orientation,
          autoRotateControls: ev.autoRotateControls,
        };
        if (ev.orientation === "vertical") {
          this.wsActiveVertical = true;
        } else if (ev.orientation === "horizontal") {
          this.wsActiveVertical = false;
        }
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          wsConfig: this.wsConfig,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onWsVideoOptionsUpdated: (ev) => {
        this.wsConfig = {
          ...this.wsConfig,
          lcdColorCorrection: ev.lcdColorCorrection,
          lcdPersistence: ev.lcdPersistence,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          wsConfig: this.wsConfig,
        });
      },
      onWsMonoPaletteUpdated: (monoPalette) => {
        this.wsConfig = { ...this.wsConfig, monoPalette };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          wsConfig: this.wsConfig,
        });
      },
      onNgpConfigUpdated: (ev) => {
        this.ngpConfig = resolveNgpRuntimeConfig(ev.config);
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          ngpConfig: this.ngpConfig,
        });
        void this.refreshStoragePanel();
      },
      onNgpModelUpdated: (model) => {
        this.ngpConfig = { ...this.ngpConfig, model };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          ngpConfig: this.ngpConfig,
        });
        void this.refreshStoragePanel();
      },
      onNgpLanguageUpdated: (language) => {
        this.ngpConfig = { ...this.ngpConfig, language };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          ngpConfig: this.ngpConfig,
        });
        void this.refreshStoragePanel();
      },
      onNgpVideoOptionsUpdated: (ev) => {
        this.ngpConfig = {
          ...this.ngpConfig,
          lcdColorCorrection: ev.lcdColorCorrection,
          monoPalette: ev.monoPalette,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          ngpConfig: this.ngpConfig,
        });
      },
      onNgpBiosModeUpdated: (biosMode) => {
        this.ngpConfig = { ...this.ngpConfig, biosMode };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          ngpConfig: this.ngpConfig,
        });
        void this.refreshStoragePanel();
      },
      onVbConfigUpdated: (ev) => {
        this.vbConfig = resolveVbRuntimeConfig(ev.config);
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          vbConfig: this.vbConfig,
        });
        void this.refreshStoragePanel();
      },
      onVbStereoModeUpdated: (stereoMode) => {
        this.vbConfig = { ...this.vbConfig, stereoMode };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          vbConfig: this.vbConfig,
        });
        void this.refreshStoragePanel();
      },
      onVbEyeSelectUpdated: (eyeSelect) => {
        this.vbConfig = { ...this.vbConfig, eyeSelect };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          vbConfig: this.vbConfig,
        });
      },
      onVbAnaglyphGhostingUpdated: (anaglyphGhosting) => {
        this.vbConfig = { ...this.vbConfig, anaglyphGhosting };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          vbConfig: this.vbConfig,
        });
      },
      onVbParallaxScaleUpdated: (parallaxScale) => {
        this.vbConfig = { ...this.vbConfig, parallaxScale };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          vbConfig: this.vbConfig,
        });
      },
      onDosConfigUpdated: (ev) => {
        this.dosConfig = resolveDosRuntimeConfig(ev.config);
        this.descriptor = {
          ...this.descriptor,
          displayName: ev.displayName,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        if (ev.rewindStats) {
          this.hudEl.update({
            rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
            rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
          });
          this.moviePanelEl.update({
            rewind: ev.rewindStats,
            rewindMode: this.pacer.getConfig().rewind,
          });
        }
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          dosConfig: this.dosConfig,
        });
        void this.refreshStoragePanel();
      },
      onDosVideoOptionsUpdated: (cgaComposite) => {
        this.dosConfig = { ...this.dosConfig, cgaComposite };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          dosConfig: this.dosConfig,
        });
      },
      onDosWasmJitUpdated: (enabled) => {
        this.dosConfig = { ...this.dosConfig, useWasmJit: enabled };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          dosConfig: this.dosConfig,
        });
        void this.refreshStoragePanel();
      },
      onDosCowStats: (stats) => {
        this.dosCowStats = stats;
        void this.refreshStoragePanel();
      },
      onDosJitStats: (stats) => {
        this.dosJitStats = stats;
        if (this.activePanel === "storage" && this.systemSlug === "dos") {
          void this.refreshStoragePanel();
        }
      },
      onDosDiscSwapped: (ev) => {
        this.currentMediaName = ev.name;
        this.currentMediaBacking = ev.backing;
        this.hasMountedMedia = true;
        this.mountedSlots.set(DOS_MEDIA_SLOT.CDROM, {
          slotId: DOS_MEDIA_SLOT.CDROM,
          name: ev.name,
          sizeBytes: ev.byteLength,
          writable: false,
          dirty: false,
          opfsKey: `dos-cdrom-${ev.name}`,
        });
        this.toolbarEl.update({ mediaName: ev.name });
        this.toast.show(
          `Swapped MS-DOS CD-ROM disc to '${ev.name}' (${ev.backing}).`,
          "info",
          3200,
        );
        void this.refreshStoragePanel();
      },
      onFmTownsConfigUpdated: (ev) => {
        this.fmtownsConfig = resolveFmTownsRuntimeConfig(ev.config);
        this.descriptor = {
          ...this.descriptor,
          displayName: ev.displayName,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        if (ev.rewindStats) {
          this.hudEl.update({
            rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
            rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
          });
          this.moviePanelEl.update({
            rewind: ev.rewindStats,
            rewindMode: this.pacer.getConfig().rewind,
          });
        }
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          fmtownsConfig: this.fmtownsConfig,
        });
        void this.refreshStoragePanel();
      },
      onFmTownsVideoOptionsUpdated: (scanlineMode) => {
        this.fmtownsConfig = { ...this.fmtownsConfig, scanlineMode };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          fmtownsConfig: this.fmtownsConfig,
        });
        void this.refreshStoragePanel();
      },
      onFmTownsWasmJitUpdated: (enabled) => {
        this.fmtownsConfig = { ...this.fmtownsConfig, useWasmJit: enabled };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          fmtownsConfig: this.fmtownsConfig,
        });
        void this.refreshStoragePanel();
      },
      onFmTownsCowStats: (stats) => {
        this.fmtownsCowStats = stats;
        void this.refreshStoragePanel();
      },
      onFmTownsJitStats: (stats) => {
        this.fmtownsJitStats = stats;
        if (this.activePanel === "storage" && this.systemSlug === "fmtowns") {
          void this.refreshStoragePanel();
        }
      },
      onFmTownsDiscSwapped: (ev) => {
        this.currentMediaName = ev.name;
        this.currentMediaBacking = ev.backing;
        this.hasMountedMedia = true;
        this.mountedSlots.set(FMTOWNS_MEDIA_SLOT.CDROM, {
          slotId: FMTOWNS_MEDIA_SLOT.CDROM,
          name: ev.name,
          sizeBytes: ev.byteLength,
          writable: false,
          dirty: false,
          opfsKey: `fmtowns-cdrom-${ev.name}`,
        });
        this.toolbarEl.update({ mediaName: ev.name });
        this.toast.show(
          `Swapped FM Towns CD-ROM disc to '${ev.name}' (${ev.backing}).`,
          "info",
          3200,
        );
        void this.refreshStoragePanel();
      },
      onMcdConfigUpdated: (ev) => {
        this.mcdConfig = resolveMcdRuntimeConfig(ev.config);
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        if (ev.rewindStats) {
          this.hudEl.update({
            rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
            rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
          });
          this.moviePanelEl.update({
            rewind: ev.rewindStats,
            rewindMode: this.pacer.getConfig().rewind,
          });
        }
        this.calibration = {
          ...this.calibration,
          deinterlace: this.mcdConfig.videoOptions.deinterlace,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          calibration: this.calibration,
          mcdConfig: this.mcdConfig,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onMcdRegionUpdated: (ev) => {
        this.mcdConfig = { ...this.mcdConfig, region: ev.region };
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        if (ev.rewindStats) {
          this.hudEl.update({
            rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
            rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
          });
          this.moviePanelEl.update({
            rewind: ev.rewindStats,
            rewindMode: this.pacer.getConfig().rewind,
          });
        }
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          mcdConfig: this.mcdConfig,
        });
        void this.refreshStoragePanel();
      },
      onMcdPadModeUpdated: (mode) => {
        this.mcdConfig = { ...this.mcdConfig, padMode: mode };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          mcdConfig: this.mcdConfig,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onMcdVideoOptionsUpdated: (options) => {
        this.mcdConfig = { ...this.mcdConfig, videoOptions: options };
        this.calibration = {
          ...this.calibration,
          deinterlace: options.deinterlace,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          calibration: this.calibration,
          mcdConfig: this.mcdConfig,
        });
      },
      onMcdBramCartUpdated: (ev) => {
        this.mcdConfig = { ...this.mcdConfig, bramCartEnabled: ev.enabled };
        this.descriptor = {
          ...this.descriptor,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        if (ev.rewindStats) {
          this.hudEl.update({
            rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
            rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
          });
          this.moviePanelEl.update({
            rewind: ev.rewindStats,
            rewindMode: this.pacer.getConfig().rewind,
          });
        }
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          mcdConfig: this.mcdConfig,
        });
        void this.refreshStoragePanel();
      },
      onRewindStatsUpdated: (stats) => {
        this.hudEl.update({
          rewindUsedMiB: stats.usedBytes / (1024 * 1024),
          rewindMaxMiB: Math.round(stats.maxBytes / (1024 * 1024)),
        });
        this.moviePanelEl.update({
          rewind: stats,
          rewindMode: this.pacer.getConfig().rewind,
        });
      },
      onC64ConfigUpdated: (ev) => {
        this.c64Config = resolveC64RuntimeConfig(ev.config);
        this.descriptor = {
          ...this.descriptor,
          displayName: ev.displayName,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        if (ev.rewindStats) {
          this.hudEl.update({
            rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
            rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
          });
          this.moviePanelEl.update({
            rewind: ev.rewindStats,
            rewindMode: this.pacer.getConfig().rewind,
          });
        }
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          c64Config: this.c64Config,
        });
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onC64RegionUpdated: (ev) => {
        this.c64Config = { ...this.c64Config, region: ev.region };
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        if (ev.rewindStats) {
          this.hudEl.update({
            rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
            rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
          });
          this.moviePanelEl.update({
            rewind: ev.rewindStats,
            rewindMode: this.pacer.getConfig().rewind,
          });
        }
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          c64Config: this.c64Config,
        });
        void this.refreshStoragePanel();
      },
      onC64SidUpdated: (ev) => {
        this.c64Config = {
          ...this.c64Config,
          sidModel: ev.sidModel,
          digiBoost: ev.digiBoost,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          c64Config: this.c64Config,
        });
        void this.refreshStoragePanel();
      },
      onC64VideoOptionsUpdated: (showBorders) => {
        this.c64Config = { ...this.c64Config, showBorders };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          c64Config: this.c64Config,
        });
      },
      onC64JoySwapUpdated: (joySwap) => {
        this.c64Config = { ...this.c64Config, joySwap };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          c64Config: this.c64Config,
        });
        this.refreshInputPanel();
      },
      onC64Mouse1351Updated: (enabled) => {
        this.c64Config = { ...this.c64Config, mouse1351: enabled };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          c64Config: this.c64Config,
        });
        this.refreshInputPanel();
      },
      onC64TrueDrive1541Updated: (enabled) => {
        this.c64Config = { ...this.c64Config, trueDrive1541: enabled };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          c64Config: this.c64Config,
        });
        void this.refreshStoragePanel();
      },
      onAmigaConfigUpdated: (ev) => {
        this.amigaConfig = resolveAmigaRuntimeConfig(ev.config);
        this.descriptor = {
          ...this.descriptor,
          displayName: ev.displayName,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        if (ev.rewindStats) {
          this.hudEl.update({
            rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
            rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
          });
          this.moviePanelEl.update({
            rewind: ev.rewindStats,
            rewindMode: this.pacer.getConfig().rewind,
          });
        }
        this.calibration = {
          ...this.calibration,
          deinterlace: this.amigaConfig.deinterlace,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          calibration: this.calibration,
          amigaConfig: this.amigaConfig,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onAmigaRegionUpdated: (ev) => {
        this.amigaConfig = { ...this.amigaConfig, region: ev.region };
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        if (ev.rewindStats) {
          this.hudEl.update({
            rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
            rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
          });
          this.moviePanelEl.update({
            rewind: ev.rewindStats,
            rewindMode: this.pacer.getConfig().rewind,
          });
        }
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          amigaConfig: this.amigaConfig,
        });
        void this.refreshStoragePanel();
      },
      onAmigaVideoOptionsUpdated: (deinterlace) => {
        this.amigaConfig = { ...this.amigaConfig, deinterlace };
        this.calibration = {
          ...this.calibration,
          deinterlace,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          calibration: this.calibration,
          amigaConfig: this.amigaConfig,
        });
      },
      onAmigaAudioOptionsUpdated: (ev) => {
        this.amigaConfig = {
          ...this.amigaConfig,
          audioFilter: ev.audioFilter,
          stereoSeparation: ev.stereoSeparation,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          amigaConfig: this.amigaConfig,
        });
      },
      onAmigaFloppyTurboUpdated: (enabled) => {
        this.amigaConfig = { ...this.amigaConfig, floppyTurbo: enabled };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          amigaConfig: this.amigaConfig,
        });
        void this.refreshStoragePanel();
      },
      onAmigaCd32PadUpdated: (enabled) => {
        this.amigaConfig = { ...this.amigaConfig, cd32Pad: enabled };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          amigaConfig: this.amigaConfig,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
      },
      onAmigaCowStats: (stats) => {
        this.amigaCowStats = stats;
        void this.refreshStoragePanel();
      },
      onColecoConfigUpdated: (ev) => {
        this.colecoConfig = resolveColecoRuntimeConfig(ev.config);
        this.descriptor = {
          ...this.descriptor,
          displayName: ev.displayName,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        if (ev.rewindStats) {
          this.hudEl.update({
            rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
            rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
          });
          this.moviePanelEl.update({
            rewind: ev.rewindStats,
            rewindMode: this.pacer.getConfig().rewind,
          });
        }
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          colecoConfig: this.colecoConfig,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onColecoRegionUpdated: (ev) => {
        this.colecoConfig = { ...this.colecoConfig, region: ev.region };
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        if (ev.rewindStats) {
          this.hudEl.update({
            rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
            rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
          });
          this.moviePanelEl.update({
            rewind: ev.rewindStats,
            rewindMode: this.pacer.getConfig().rewind,
          });
        }
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          colecoConfig: this.colecoConfig,
        });
        void this.refreshStoragePanel();
      },
      onColecoSgmUpdated: (ev) => {
        this.colecoConfig = { ...this.colecoConfig, sgm: ev.enabled };
        this.descriptor = {
          ...this.descriptor,
          displayName: ev.displayName,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          colecoConfig: this.colecoConfig,
        });
        void this.refreshStoragePanel();
      },
      onColecoVideoOptionsUpdated: (ev) => {
        this.colecoConfig = {
          ...this.colecoConfig,
          spriteLimit: ev.spriteLimit,
          overscanBorder: ev.overscanBorder,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          colecoConfig: this.colecoConfig,
        });
      },
      onColecoBiosModeUpdated: (biosMode) => {
        this.colecoConfig = { ...this.colecoConfig, biosMode };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          colecoConfig: this.colecoConfig,
        });
      },
      onColecoControllerUpdated: (controller) => {
        this.colecoConfig = { ...this.colecoConfig, controller };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          colecoConfig: this.colecoConfig,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
      },
      onAtariConfigUpdated: (ev) => {
        this.atariConfig = resolveAtariRuntimeConfig(ev.config);
        this.atariActiveModel = ev.activeModel;
        this.descriptor = {
          ...this.descriptor,
          displayName: ev.displayName,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        if (ev.rewindStats) {
          this.hudEl.update({
            rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
            rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
          });
          this.moviePanelEl.update({
            rewind: ev.rewindStats,
            rewindMode: this.pacer.getConfig().rewind,
          });
        }
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          atariConfig: this.atariConfig,
          atariActiveModel: this.atariActiveModel,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onAtariModelUpdated: (ev) => {
        this.atariConfig = { ...this.atariConfig, model: ev.model };
        this.atariActiveModel = ev.activeModel;
        this.descriptor = {
          ...this.descriptor,
          displayName: ev.displayName,
        };
        if (ev.rewindStats) {
          this.hudEl.update({
            rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
            rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
          });
          this.moviePanelEl.update({
            rewind: ev.rewindStats,
            rewindMode: this.pacer.getConfig().rewind,
          });
        }
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          atariConfig: this.atariConfig,
          atariActiveModel: this.atariActiveModel,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onAtariRegionUpdated: (ev) => {
        this.atariConfig = { ...this.atariConfig, region: ev.region };
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        if (ev.rewindStats) {
          this.hudEl.update({
            rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
            rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
          });
          this.moviePanelEl.update({
            rewind: ev.rewindStats,
            rewindMode: this.pacer.getConfig().rewind,
          });
        }
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          atariConfig: this.atariConfig,
        });
        void this.refreshStoragePanel();
      },
      onAtariVideoOptionsUpdated: (ev) => {
        this.atariConfig = {
          ...this.atariConfig,
          phosphorBlend: ev.phosphorBlend,
          artifactColors: ev.artifactColors,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          atariConfig: this.atariConfig,
        });
      },
      onAtariControllerUpdated: (controller) => {
        this.atariConfig = { ...this.atariConfig, controller };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          atariConfig: this.atariConfig,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
      },
      onAtariPokeyUpdated: (pokey) => {
        this.atariConfig = { ...this.atariConfig, pokey };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          atariConfig: this.atariConfig,
        });
      },
      onAtariHscEnabledUpdated: (enabled) => {
        this.atariConfig = { ...this.atariConfig, hscEnabled: enabled };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          atariConfig: this.atariConfig,
        });
        void this.refreshStoragePanel();
      },
      onLynxConfigUpdated: (ev) => {
        this.lynxConfig = resolveLynxRuntimeConfig(ev.config);
        if (ev.effectiveOrientation) {
          this.lynxActiveOrientation = ev.effectiveOrientation;
        } else if (this.lynxConfig.orientation !== "auto") {
          this.lynxActiveOrientation = this.lynxConfig.orientation;
        }
        this.descriptor = {
          ...this.descriptor,
          displayName: ev.displayName,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        if (ev.rewindStats) {
          this.hudEl.update({
            rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
            rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
          });
          this.moviePanelEl.update({
            rewind: ev.rewindStats,
            rewindMode: this.pacer.getConfig().rewind,
          });
        }
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          lynxConfig: this.lynxConfig,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onLynxModelUpdated: (ev) => {
        this.lynxConfig = { ...this.lynxConfig, model: ev.model };
        this.descriptor = {
          ...this.descriptor,
          displayName: ev.displayName,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          lynxConfig: this.lynxConfig,
        });
        void this.refreshStoragePanel();
      },
      onLynxOrientationUpdated: (ev) => {
        this.lynxConfig = {
          ...this.lynxConfig,
          orientation: ev.orientation,
          autoRotateControls: ev.autoRotateControls,
        };
        if (ev.effectiveOrientation) {
          this.lynxActiveOrientation = ev.effectiveOrientation;
        } else if (ev.orientation !== "auto") {
          this.lynxActiveOrientation = ev.orientation;
        }
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          lynxConfig: this.lynxConfig,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
        void this.refreshStoragePanel();
      },
      onLynxVideoOptionsUpdated: (ev) => {
        this.lynxConfig = {
          ...this.lynxConfig,
          lcdColorCorrection: ev.lcdColorCorrection,
          lcdGrid: ev.lcdGrid,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          lynxConfig: this.lynxConfig,
        });
      },
      onLynxBiosModeUpdated: (biosMode) => {
        this.lynxConfig = { ...this.lynxConfig, biosMode };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          lynxConfig: this.lynxConfig,
        });
      },
      onMcdDiscSwapped: (ev) => {
        this.currentMediaName = ev.name;
        this.currentMediaBacking = ev.backing;
        this.hasMountedMedia = true;
        this.mountedSlots.set(MCD_MEDIA_SLOT.DISC, {
          slotId: MCD_MEDIA_SLOT.DISC,
          name: ev.name,
          sizeBytes: ev.byteLength,
          writable: false,
          dirty: false,
          opfsKey: `mcd-disc-${ev.name}`,
        });
        this.toolbarEl.update({ mediaName: ev.name });
        this.toast.show(
          `Swapped Sega Mega-CD disc to '${ev.name}' (${ev.backing}).`,
          "info",
          3200,
        );
        void this.refreshStoragePanel();
      },
      onPsxDiscSwapped: (ev) => {
        this.currentMediaName = ev.name;
        this.currentMediaBacking = ev.backing;
        this.hasMountedMedia = true;
        this.mountedSlots.set(PSX_MEDIA_SLOT.DISC, {
          slotId: PSX_MEDIA_SLOT.DISC,
          name: ev.name,
          sizeBytes: ev.byteLength,
          writable: false,
          dirty: false,
          opfsKey: `psx-disc-${ev.name}`,
        });
        this.toolbarEl.update({ mediaName: ev.name });
        this.toast.show(
          `Hot-swapped PSX disc '${ev.name}' (${(ev.byteLength / (1024 * 1024)).toFixed(1)} MiB · ${ev.backing}).`,
          "info",
          3000,
        );
        void this.refreshStoragePanel();
      },
      onPceProfileUpdated: (ev) => {
        this.pceConfig = { ...this.pceConfig, hardwareProfile: ev.profile };
        this.descriptor = {
          ...this.descriptor,
          defaultRewindStride: ev.recommendedRewindStride,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          pceConfig: this.pceConfig,
        });
        void this.refreshStoragePanel();
      },
      onPceVideoOptionsUpdated: (options) => {
        this.pceConfig = { ...this.pceConfig, videoOptions: options };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          pceConfig: this.pceConfig,
        });
      },
      onPcePadModeUpdated: (config) => {
        this.pceConfig = { ...this.pceConfig, padConfig: config };
        this.rebuildVirtualPad();
        this.refreshInputPanel();
      },
      onMdRegionUpdated: (ev) => {
        this.mdConfig = { ...this.mdConfig, region: ev.region };
        this.descriptor = {
          ...this.descriptor,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          mdConfig: this.mdConfig,
        });
        void this.refreshStoragePanel();
      },
      onMdPadModeUpdated: (mode) => {
        this.mdConfig = { ...this.mdConfig, padMode: mode };
        this.rebuildVirtualPad();
        this.refreshInputPanel();
      },
      onMdVideoOptionsUpdated: (options) => {
        this.mdConfig = { ...this.mdConfig, videoOptions: options };
        this.calibration = {
          ...this.calibration,
          deinterlace: options.deinterlace,
        };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          calibration: this.calibration,
          mdConfig: this.mdConfig,
        });
      },
      onSmsProfileUpdated: (ev) => {
        this.smsConfig = { ...this.smsConfig, profile: ev.profile };
        this.descriptor = {
          ...this.descriptor,
          displayName: ev.displayName,
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        };
        this.pacer.updateConfig({
          nativeFpsNum: ev.nativeFpsNum,
          nativeFpsDen: ev.nativeFpsDen,
        });
        this.pacer.resetClock();
        this.rebuildVirtualPad();
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          smsConfig: this.smsConfig,
        });
        void this.refreshStoragePanel();
      },
      onSmsVideoOptionsUpdated: (options) => {
        this.smsConfig = { ...this.smsConfig, videoOptions: options };
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          smsConfig: this.smsConfig,
        });
      },
      onPspUtilityDialog: (request) => {
        this.utilityModalEl.openRequest(request);
      },
      onFirmwareMounted: (ev) => {
        if (ev.opl4WavebankLoaded !== undefined) {
          this.opl4WavebankLoaded = ev.opl4WavebankLoaded;
        }
        const uploadedFilename = this.pendingFirmwareUploads.get(ev.slotKey);
        this.pendingFirmwareUploads.delete(ev.slotKey);

        if (!ev.ok) {
          if (uploadedFilename) {
            void this.opfs.deleteFirmware(this.systemSlug, ev.slotKey).then(() => {
              void this.refreshStoragePanel();
            });
          }
          this.toast.show(
            `Firmware '${ev.slotKey}' rejected: ${ev.error ?? "invalid image"}`,
            "warn",
            7000,
          );
          void this.refreshStoragePanel();
          return;
        }

        let autoEnabledMoonsound = false;
        if (
          uploadedFilename &&
          ev.slotKey === "opl4_wavebank" &&
          !this.msxExpansionAudio.moonsound
        ) {
          this.msxExpansionAudio = {
            ...this.msxExpansionAudio,
            moonsound: true,
          };
          this.hasSavedMsxExpansionAudio = true;
          autoEnabledMoonsound = true;
          void this.opfs.saveJson(MSX_EXPANSION_AUDIO_STORAGE_KEY, this.msxExpansionAudio);
        }

        if (uploadedFilename) {
          const moonsoundSuffix = autoEnabledMoonsound
            ? " MoonSound (OPL4 FM + 24ch PCM) auto-enabled."
            : "";
          if (!this.hasMountedMedia) {
            this.pendingBiosHardReset = false;
            this.workerClient?.reset("hard");
            this.toast.show(
              `Stored local firmware '${uploadedFilename}' in OPFS (firmware/${this.systemSlug}/${ev.slotKey}).${moonsoundSuffix}`,
              "info",
            );
          } else {
            this.pendingBiosHardReset = true;
            this.toast.show(
              this.systemSlug === "snes"
                ? `BYO DSP firmware '${uploadedFilename}' stored — click Reset to reboot with LLE DSP.`
                : this.systemSlug === "gb"
                  ? `BYO Boot ROM '${uploadedFilename}' stored — click Reset to reboot with Boot ROM.`
                  : this.systemSlug === "pce"
                    ? `BYO System Card '${uploadedFilename}' stored — click Reset to reboot with System Card.`
                    : this.systemSlug === "x68k"
                      ? `BYO X68000 ROM '${uploadedFilename}' stored — click Reset to reboot with local ROM.`
                      : this.systemSlug === "ws"
                        ? `BYO WonderSwan Boot ROM '${uploadedFilename}' stored — click Reset to reboot with Boot ROM.`
                        : this.systemSlug === "ngp"
                          ? `BYO Neo Geo Pocket BIOS '${uploadedFilename}' stored — click Reset to reboot with local BIOS.`
                          : this.systemSlug === "dos"
                            ? `BYO PC BIOS '${uploadedFilename}' stored — click Reset to reboot with local BIOS.`
                            : this.systemSlug === "fmtowns"
                              ? `BYO FM Towns ROM '${uploadedFilename}' stored — click Reset to reboot with local ROM.`
                              : this.systemSlug === "mcd"
                                ? `BYO Mega-CD BIOS '${uploadedFilename}' stored — click Reset to reboot with local BIOS.`
                                : this.systemSlug === "c64"
                                  ? `BYO Commodore 64 ROM '${uploadedFilename}' stored — click Reset to reboot with local ROM.`
                                  : this.systemSlug === "amiga"
                                    ? `BYO Amiga Kickstart ROM '${uploadedFilename}' stored — click Reset to reboot with local Kickstart.`
                                    : this.systemSlug === "coleco"
                                      ? `BYO ColecoVision OS7 BIOS '${uploadedFilename}' stored — click Reset to reboot with local BIOS.`
                                      : this.systemSlug === "atari"
                                        ? `BYO Atari 7800 BIOS '${uploadedFilename}' stored — click Reset to reboot with local BIOS.`
                                        : this.systemSlug === "lynx"
                                          ? `BYO Atari Lynx Boot ROM '${uploadedFilename}' stored — click Reset to reboot with local Boot ROM.`
                                          : `Firmware '${uploadedFilename}' stored — click Reset to reboot with new BIOS.${moonsoundSuffix}`,
              "info",
              4500,
            );
          }
        }
        void this.refreshStoragePanel();
      },
      onFirmwareCleared: (ev) => {
        if (ev.opl4WavebankLoaded !== undefined) {
          this.opl4WavebankLoaded = ev.opl4WavebankLoaded;
        }
        if (!ev.ok && ev.error) {
          this.toast.show(`Clear firmware '${ev.slotKey}' failed: ${ev.error}`, "warn");
        }
        void this.refreshStoragePanel();
      },
    });

    this.systemInitBarrier.begin();
    await this.workerClient.init({
      systemSlug: this.systemSlug,
      canvas: this.canvasEl,
      transport,
      sampleRate: actualSampleRate,
    });
    this.wasmCore = new WasmHybridCore(this.workerClient);
    this.activeCore = this.wasmCore;

    this.serverCore = new LocalServerCore({
      primaryCanvas: this.serverCanvasEl,
      secondaryCanvas: shouldRouteServerDisplay1ToVmuCanvas(this.systemSlug)
        ? this.vmuCanvasEl
        : null,
      audioSink: {
        pushStereoFloat32: (samples) => this.audio.pushServerPcm(samples),
        getWatermark: () => this.audio.getServerWatermark(),
        clear: () => this.audio.clearBuffer(),
      },
      callbacks: {
        onConnected: (auth, hostPort) => {
          this.serverConnected = true;
          this.serverConnecting = false;
          this.serverSystemLoaded = false;
          this.activeCore = this.serverCore;
          this.syncServerCanvases();
          this.syncServerDisplayCalibration();
          this.canvasEl.hidden = true;
          this.serverCanvasEl.hidden = false;
          this.emptyOverlayEl.hidden = true;
          this.audio.clearBuffer();
          this.pacer.resetClock();
          this.toolbarEl.update({
            serverConnected: true,
            serverConnecting: false,
          });
          this.hudEl.update({
            runtimeModeLabel: "Local Server [Raw/LZ4]",
            gpuLabel: formatServerGpuBackend(auth.gpuBackend),
            cpuJitLabel: formatServerJitBackend(auth.jitBackend),
            rewindMaxMiB: auth.rewindCapMb,
            rewindUsedMiB: 0,
            encodeMs: 0,
          });
          this.serverPanelEl.update({
            connected: true,
            connecting: false,
            hostPort,
            token: "",
            auth,
            lastError: null,
          });
          this.toast.show(
            `Connected to Local Native Server (${formatServerGpuBackend(auth.gpuBackend)} · ${formatServerJitBackend(auth.jitBackend)}).`,
            "info",
            4500,
          );
          if (auth.hasLocalLibrary) {
            void this.refreshServerLibrary();
          }
        },
        onDisconnected: (reason) => {
          this.handleServerDisconnected(reason);
        },
        onFrameMeta: (meta) => {
          this.handleServerFrameMeta(meta);
        },
        onVideoFrame: (pkt) => {
          if (pkt.displayId === 0) {
            if (this.systemSlug === "ws" && pkt.width > 0 && pkt.height > 0) {
              const isVert = pkt.height > pkt.width;
              if (isVert !== this.wsActiveVertical) {
                this.wsActiveVertical = isVert;
                this.rebuildVirtualPad();
              }
            } else if (this.systemSlug === "lynx" && pkt.width > 0 && pkt.height > 0) {
              const nextOri = resolveLynxOrientationFromFrameDimensions(
                pkt.width,
                pkt.height,
                this.lynxConfig.orientation,
                this.lynxActiveOrientation,
              );
              if (nextOri !== this.lynxActiveOrientation) {
                this.lynxActiveOrientation = nextOri;
                this.rebuildVirtualPad();
              }
            } else if (
              this.systemSlug === "atari" &&
              this.atariConfig.model === "auto" &&
              pkt.width > 160 &&
              this.atariActiveModel !== "atari7800"
            ) {
              this.atariActiveModel = "atari7800";
              this.displayPanelEl.update({
                systemSlug: this.systemSlug,
                atariConfig: this.atariConfig,
                atariActiveModel: this.atariActiveModel,
              });
              this.rebuildVirtualPad();
              this.refreshInputPanel();
            }
            this.syncServerDisplayCalibration();
          }
          if (shouldUpdateServerHudRuntimeModeForDisplay(pkt.displayId)) {
            this.hudEl.update({
              runtimeModeLabel: formatServerVideoTier(pkt.codec),
            });
          }
        },
        onNotice: (message, severity) => {
          this.toast.show(message, severity);
        },
      },
    });

    // Attach keyboard, pointer lock, absolute touch (NDS Display 1), resize observer, drag-and-drop, and lifecycle flush hooks
    this.input.attachKeyboard(window);
    this.unbindPointerLock = this.input.attachPointerLock(this.canvasEl, document, window);
    this.unbindAbsoluteTouch = this.input.attachAbsoluteTouch(
      this.canvasEl,
      () => this.calibration,
      () => ({ width: this.canvasPixelWidth, height: this.canvasPixelHeight }),
      window,
    );
    this.input.onChange(() => {
      this.syncInputBadges();
      this.refreshInputPanel();
    });
    this.attachGlobalShortcuts();
    this.attachDragAndDrop();
    this.attachCanvasResizeObserver();

    this.flushCtrl.onStatus(() => {
      void this.refreshStoragePanel();
    });

    this.unbindLifecycle = attachLifecycleFlushHooks((reason) => {
      void this.flushCtrl.flushNow(reason);
      void this.ms0.flushNow(reason);
      void this.x68kCow.flushNow(reason);
      void this.pc98Cow.flushNow(reason);
      void this.dosCow.flushNow(reason);
      void this.fmtownsCow.flushNow(reason);
      void this.amigaCow.flushNow(reason);
      if (reason === "visibility-hidden") {
        void this.audio.suspend();
      }
    });

    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "visible" && this.running) {
        this.pacer.resetClock();
        void this.audio.resume();
      }
    });

    window.addEventListener("gamepadconnected", () => this.refreshInputPanel());
    window.addEventListener("gamepaddisconnected", () => this.refreshInputPanel());

    // Start main rAF pacing loop
    void this.audio.resume();
    this.startLoop();

    // Auto-pair if launched with #server=127.0.0.1:<port>&token=<tok> (strips fragment immediately)
    if (typeof window !== "undefined" && window.location?.hash) {
      const parsed = parseServerFragmentResult(window.location.hash, window);
      if (parsed.kind === "ok") {
        this.serverPanelEl.update({ hostPort: parsed.config.hostPort });
        void this.connectToServer(parsed.config.hostPort, parsed.config.token, false);
      } else if (parsed.kind === "rejected") {
        this.toast.show(`Server URL pairing rejected: ${parsed.reason}`, "warn", 6000);
      }
    }
  }

  private buildLayout(): void {
    this.root.innerHTML = `
      <wmul-toolbar></wmul-toolbar>
      <div class="wmul-conflict-banner" data-el="conflict-banner" hidden role="alert">
        <span data-el="conflict-msg">Save storage is locked by another tab. Running in safe Read-Only mode.</span>
        <button type="button" class="wmul-btn wmul-btn--accent" data-el="claim-lock">Claim Lock</button>
      </div>
      <main class="wmul-workspace">
        <div class="wmul-stage" data-el="stage">
          <wmul-hud></wmul-hud>
          <div class="wmul-viewport" data-el="viewport">
            <canvas class="wmul-canvas" data-el="canvas" width="640" height="480" aria-label="Emulator Display"></canvas>
            <canvas class="wmul-canvas wmul-server-canvas" data-el="server-canvas" width="640" height="480" aria-label="Local Server Display" hidden></canvas>
            <div class="wmul-vmu-bezel" data-el="vmu-bezel" hidden aria-label="Dreamcast VMU Secondary LCD">
              <div class="wmul-vmu-bezel-head">
                <span>VMU A1 · 48×32</span>
                <button type="button" class="wmul-btn wmul-vmu-bezel-hide" data-el="vmu-bezel-toggle" title="Hide VMU Secondary LCD">Hide</button>
              </div>
              <div class="wmul-vmu-screen-frame">
                <canvas class="wmul-vmu-canvas" data-el="vmu-canvas" width="${DC_VMU_LCD_WIDTH}" height="${DC_VMU_LCD_HEIGHT}" aria-label="VMU 48x32 Monochrome LCD"></canvas>
              </div>
            </div>
            <div class="wmul-empty-overlay" data-el="empty-overlay" hidden>
              <div class="wmul-empty-card">
                <div class="wmul-empty-badges">
                  <span class="wmul-badge wmul-badge--wasm" data-el="empty-core-badge">NES · WASM simd128</span>
                  <span class="wmul-badge" data-el="empty-transport-badge">SAB (COOP/COEP)</span>
                  <span class="wmul-badge" data-el="empty-renderer-badge">WebGPU</span>
                </div>
                <h2 class="wmul-empty-title" data-el="empty-prompt">Drop a .nes ROM here or click Open ROM</h2>
                <button type="button" class="wmul-btn wmul-btn--accent wmul-empty-cta" data-el="empty-open-rom">Open ROM</button>
                <p class="wmul-empty-note">100% local in-browser execution — zero files leave your device. Audio activates automatically on your first click or keypress.</p>
              </div>
            </div>
            <div class="wmul-drop-overlay" data-el="drop-overlay" hidden>
              <div class="wmul-drop-card">Drop ROM / Media / .wstate / .wmov / .wshader.json / .pal</div>
            </div>
            <div class="wmul-vpad-container" data-el="vpad" hidden></div>
          </div>
        </div>
        <aside class="wmul-drawer" data-el="drawer">
          <wmul-display-panel data-tab="display"></wmul-display-panel>
          <wmul-input-mapper data-tab="input" hidden></wmul-input-mapper>
          <wmul-storage-panel data-tab="storage" hidden></wmul-storage-panel>
          <wmul-cheat-panel data-tab="cheats" hidden></wmul-cheat-panel>
          <wmul-movie-panel data-tab="movie" hidden></wmul-movie-panel>
          <wmul-server-panel data-tab="server" hidden></wmul-server-panel>
        </aside>
      </main>
      <footer class="wmul-footer">
        <span><strong>wasmulator</strong> (MIT Clean-Room) — Local browser execution; zero ROMs/BIOS/saves leave your device.</span>
        <span>Independent project not affiliated with or endorsed by any hardware manufacturer. All trademarks (NES, MSX, SNES, NDS, PSP, GBA, GB/GBC, PS1/PSX, PCE/TG-16, PC-8801, PC-9801/PC-9821, Mega Drive, SMS/Game Gear, X68000/X68030, N64, Dreamcast, Saturn, 32X, Neo Geo, CPS, WonderSwan, Neo Geo Pocket, Virtual Boy, MS-DOS/IBM PC, FM Towns, Mega-CD/Sega CD, Commodore 64, Amiga, ColecoVision, Atari 2600/7800, Atari Lynx) belong to their respective owners.</span>
      </footer>
      <wmul-utility-modal hidden></wmul-utility-modal>
      <input type="file" multiple hidden data-el="rom-input" accept=".nes,.unf,.fds,.rom,.mx1,.mx2,.dsk,.cas,.sfc,.smc,.fig,.swc,.nds,.srl,.ids,.iso,.cso,.pbp,.elf,.prx,.gba,.gb,.gbc,.cue,.chd,.bin,.raw,.wav,.psexe,.psx,.m3u,.mcr,.mcd,.pce,.sgx,.d88,.d77,.t88,.cmt,.d98,.fdi,.hdm,.nfd,.xdf,.flp,.hdi,.nhd,.thd,.md,.gen,.smd,.sms,.gg,.sg,.dim,.hdf,.hds,.z64,.n64,.v64,.gdi,.cdi,.vmu,.vms,.dci,.32x,.bup,.neo,.cps,.cps1,.cps2,.zip,.mem,.nv,.nvram,.eep,.ws,.wsc,.ngp,.ngc,.npc,.ngf,.fla,.vb,.vboy,.exe,.com,.ima,.img,.vhd,.hd0,.cmos,.brm,.prg,.crt,.d64,.g64,.t64,.tap,.ef,.adf,.col,.a26,.a78,.hsc,.lnx,.lyx,.o" />
    `;

    this.toolbarEl = this.root.querySelector("wmul-toolbar") as WmulToolbarElement;
    this.hudEl = this.root.querySelector("wmul-hud") as WmulHudElement;
    this.displayPanelEl = this.root.querySelector("wmul-display-panel") as WmulDisplayPanelElement;
    this.inputPanelEl = this.root.querySelector("wmul-input-mapper") as WmulInputMapperElement;
    this.storagePanelEl = this.root.querySelector("wmul-storage-panel") as WmulStoragePanelElement;
    this.cheatPanelEl = this.root.querySelector("wmul-cheat-panel") as WmulCheatPanelElement;
    this.moviePanelEl = this.root.querySelector("wmul-movie-panel") as WmulMoviePanelElement;
    this.serverPanelEl = this.root.querySelector("wmul-server-panel") as WmulServerPanel;
    this.utilityModalEl = this.root.querySelector("wmul-utility-modal") as WmulUtilityModalElement;
    this.canvasEl = this.root.querySelector('[data-el="canvas"]') as HTMLCanvasElement;
    this.serverCanvasEl = this.root.querySelector('[data-el="server-canvas"]') as HTMLCanvasElement;
    this.vmuBezelEl = this.root.querySelector('[data-el="vmu-bezel"]') as HTMLElement;
    this.vmuCanvasEl = this.root.querySelector('[data-el="vmu-canvas"]') as HTMLCanvasElement;
    this.vmuCtx = this.vmuCanvasEl?.getContext?.("2d") ?? null;
    this.stageEl = this.root.querySelector('[data-el="stage"]') as HTMLElement;
    this.viewportEl = this.root.querySelector('[data-el="viewport"]') as HTMLElement;
    this.emptyOverlayEl = this.root.querySelector('[data-el="empty-overlay"]') as HTMLElement;
    this.drawerEl = this.root.querySelector('[data-el="drawer"]') as HTMLElement;
    this.vpadEl = this.root.querySelector('[data-el="vpad"]') as HTMLElement;
    this.conflictBannerEl = this.root.querySelector('[data-el="conflict-banner"]') as HTMLElement;
    this.conflictMsgEl = this.root.querySelector('[data-el="conflict-msg"]') as HTMLElement;
    this.dropOverlayEl = this.root.querySelector('[data-el="drop-overlay"]') as HTMLElement;
    this.romFileInput = this.root.querySelector('[data-el="rom-input"]') as HTMLInputElement;

    this.wireUiEvents();
    this.updatePanelVisibility();
  }

  private wireUiEvents(): void {
    this.root.querySelector('[data-el="empty-open-rom"]')?.addEventListener("click", () => {
      this.romFileInput.click();
    });

    this.root.querySelector('[data-el="vmu-bezel-toggle"]')?.addEventListener("click", () => {
      const showVmuLcd = !this.dcConfig.videoOptions.showVmuLcd;
      this.dcConfig = {
        ...this.dcConfig,
        videoOptions: { ...this.dcConfig.videoOptions, showVmuLcd },
      };
      void this.opfs.saveJson(DC_CONFIG_STORAGE_KEY, this.dcConfig);
      this.workerClient?.setDcVideoOptions(this.dcConfig.videoOptions);
      this.forwardServerConfig({ dcShowVmuLcd: showVmuLcd });
      this.syncVmuBezelVisibility();
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        dcConfig: this.dcConfig,
      });
    });

    this.root.querySelector('[data-el="claim-lock"]')?.addEventListener("click", async () => {
      await this.acquireSaveLock(this.currentMediaKey);
      if (this.activeGlobalSaveLockKey) {
        await this.acquireSaveLock(this.activeGlobalSaveLockKey);
      }
      if (this.x68kCow.getActiveOverlayKey()) {
        await this.x68kCow.claimLock();
      }
      if (this.pc98Cow.getActiveOverlayKey()) {
        await this.pc98Cow.claimLock();
      }
      if (this.dosCow.getActiveOverlayKey()) {
        await this.dosCow.claimLock();
      }
      if (this.fmtownsCow.getActiveOverlayKey()) {
        await this.fmtownsCow.claimLock();
      }
      if (this.amigaCow.getActiveOverlayKey()) {
        await this.amigaCow.claimLock();
      }
      const extraConflictKeys = new Set<string>(this.locks.getConflictingKeys());
      for (const slot of this.mountedSlots.values()) {
        if (slot.writable && slot.opfsKey && this.locks.isReadOnly(slot.opfsKey)) {
          extraConflictKeys.add(slot.opfsKey);
        }
      }
      const x68kCowLockKey = this.x68kCow.getActiveOverlayKey()
        ? `cow/${this.x68kCow.getActiveOverlayKey()}`
        : null;
      const pc98CowLockKey = this.pc98Cow.getActiveOverlayKey()
        ? `cow/${this.pc98Cow.getActiveOverlayKey()}`
        : null;
      const dosCowLockKey = this.dosCow.getActiveOverlayKey()
        ? `cow/${this.dosCow.getActiveOverlayKey()}`
        : null;
      const fmtownsCowLockKey = this.fmtownsCow.getActiveOverlayKey()
        ? `cow/${this.fmtownsCow.getActiveOverlayKey()}`
        : null;
      const amigaCowLockKey = this.amigaCow.getActiveOverlayKey()
        ? `cow/${this.amigaCow.getActiveOverlayKey()}`
        : null;
      for (const key of extraConflictKeys) {
        if (
          key === this.currentMediaKey ||
          key === this.activeGlobalSaveLockKey ||
          key === x68kCowLockKey ||
          key === pc98CowLockKey ||
          key === dosCowLockKey ||
          key === fmtownsCowLockKey ||
          key === amigaCowLockKey
        ) {
          continue;
        }
        await this.locks.acquire(key);
      }
      this.syncReadOnlyConflictBanner();
      if (
        !this.readOnlyConflict &&
        !this.x68kCow.isReadOnly() &&
        !this.pc98Cow.isReadOnly() &&
        !this.dosCow.isReadOnly() &&
        !this.fmtownsCow.isReadOnly() &&
        !this.amigaCow.isReadOnly()
      ) {
        this.toast.show("OPFS exclusive save lock acquired.", "info");
      } else {
        this.toast.show("Another tab still holds the lock. Close the other tab and retry.", "warn");
      }
    });

    this.romFileInput.addEventListener("change", () => {
      const files = Array.from(this.romFileInput.files ?? []);
      if (files.length > 0) {
        void this.handleDroppedOrSelectedFiles(files);
      }
      this.romFileInput.value = "";
    });

    // Toolbar actions
    this.root.addEventListener("wmul:system-change", (ev) => {
      const slug = (ev as CustomEvent<{ systemSlug: SystemSlug }>).detail.systemSlug;
      void this.switchSystem(slug);
    });
    this.root.addEventListener("wmul:open-rom", () => this.romFileInput.click());
    this.root.addEventListener("wmul:toggle-play", () => this.togglePause());
    this.root.addEventListener("wmul:reset-soft", () => {
      this.audio.clearBuffer();
      if (this.serverConnected && this.serverCore) {
        const kind = this.pendingBiosHardReset ? "hard" : "soft";
        this.pendingBiosHardReset = false;
        void this.serverCore.reset(kind).catch((err) => {
          this.toast.show(`Server reset failed: ${err instanceof Error ? err.message : String(err)}`, "warn");
        });
        this.toast.show(`Local Server ${kind} reset triggered.`, "info", 1800);
        return;
      }
      if (this.pendingBiosHardReset) {
        this.pendingBiosHardReset = false;
        this.workerClient?.reset("hard");
        this.toast.show("Hard reset triggered with updated BIOS.", "info", 2200);
      } else {
        this.workerClient?.reset("soft");
        this.toast.show("Soft reset triggered.", "info", 1800);
      }
    });
    this.root.addEventListener("wmul:ff-change", (ev) => {
      const mode = (ev as CustomEvent<{ mode: FastForwardMode }>).detail.mode;
      this.pacer.updateConfig({ fastForward: mode, rewind: "off" });
      if (mode === "off") {
        this.audio.clearBuffer();
      }
      this.audio.setModeMuted(mode !== "off");
      this.toolbarEl.update({ fastForward: mode, rewind: "off" });
    });
    this.root.addEventListener("wmul:toggle-rewind", () => {
      const cur = this.pacer.getConfig().rewind;
      const next: RewindMode = cur === "off" ? "1x" : cur === "1x" ? "2x" : "off";
      this.setRewindMode(next);
    });
    this.root.addEventListener("wmul:quick-save", () => void this.saveStateToSlot(1));
    this.root.addEventListener("wmul:quick-load", () => void this.loadStateFromSlot(1));
    this.root.addEventListener("wmul:toggle-mute", () => {
      const nextMuted = !this.audio.getStatus().muted;
      this.audio.setUserMuted(nextMuted);
      this.toolbarEl.update({ muted: nextMuted });
    });
    this.root.addEventListener("wmul:toggle-vpad", () => this.setVirtualPadVisible(!this.vpadVisible));
    this.root.addEventListener("wmul:toggle-kbd-capture", () => {
      const next = !this.input.isKeyboardCaptured();
      this.input.setKeyboardCapture(next);
      const targetName =
        this.systemSlug === "pc98"
          ? "PC-98"
          : this.systemSlug === "pc88"
            ? "PC-8801"
            : this.systemSlug === "x68k"
              ? "X68000"
              : this.systemSlug === "dos"
                ? "MS-DOS"
                : this.systemSlug === "fmtowns"
                  ? "FM Towns"
                  : this.systemSlug === "c64"
                    ? "Commodore 64"
                    : this.systemSlug === "amiga"
                      ? "Amiga"
                      : "MSX";
      const releaseHint = getKeyboardCaptureReleaseHint(this.systemSlug);
      this.toast.show(
        next
          ? `Keyboard Capture ON — typing routed to ${targetName} matrix (press ${releaseHint} to release).`
          : "Keyboard Capture OFF.",
        "info",
        2600,
      );
    });
    this.root.addEventListener("wmul:toggle-mouse-lock", () => {
      this.toggleMousePointerLock(!this.input.isPointerLockActive());
    });
    this.root.addEventListener("wmul:mic-blow-set", (ev) => {
      const { active } = (ev as CustomEvent<{ active: boolean }>).detail;
      this.micCapture.setSyntheticBlow(active);
      this.syncInputBadges();
      this.refreshInputPanel();
    });
    this.root.addEventListener("wmul:toggle-live-mic", async () => {
      if (this.micCapture.isLiveMicEnabled) {
        this.micCapture.disableLiveMic();
        this.toast.show("Live Web Audio microphone disabled.", "info", 2200);
      } else {
        const res = await this.micCapture.enableLiveMic();
        if (res.ok) {
          this.toast.show("Live Web Audio microphone enabled.", "info", 2400);
        } else {
          this.toast.show(
            res.error ?? "Live microphone unavailable; hold Blow Mic for Synthetic Blow.",
            "warn",
            4500,
          );
        }
      }
      this.syncInputBadges();
      this.refreshInputPanel();
    });
    this.root.addEventListener("wmul:toggle-lid", () => {
      const next = !this.input.isLidClosed();
      this.input.setLidClosed(next);
      this.ndsConfig = { ...this.ndsConfig, lidClosed: next };
      void this.opfs.saveJson(NDS_CONFIG_STORAGE_KEY, this.ndsConfig);
      this.toast.show(next ? "NDS Lid Closed (Sleep Switch ON)." : "NDS Lid Opened.", "info", 2000);
    });
    this.root.addEventListener("wmul:lid-set", (ev) => {
      const { closed } = (ev as CustomEvent<{ closed: boolean }>).detail;
      this.input.setLidClosed(closed);
      this.ndsConfig = { ...this.ndsConfig, lidClosed: closed };
      void this.opfs.saveJson(NDS_CONFIG_STORAGE_KEY, this.ndsConfig);
    });
    this.root.addEventListener("wmul:nds-3d-scale-change", (ev) => {
      const { scale } = (ev as CustomEvent<{ scale: Nds3dScale }>).detail;
      this.ndsConfig = { ...this.ndsConfig, internal3dScale: scale };
      this.calibration = { ...this.calibration, scale3d: scale };
      void this.opfs.saveJson(NDS_CONFIG_STORAGE_KEY, this.ndsConfig);
      void this.opfs.saveJson(`calibration-${this.systemSlug}`, this.calibration);
      this.workerClient?.setNds3dScale(scale);
      this.workerClient?.setCalibration(this.calibration);
      this.toast.show(
        `NDS 3D internal resolution set to ${scale}× (${256 * scale}×${192 * scale}).`,
        "info",
        2400,
      );
    });
    this.root.addEventListener("wmul:psp-3d-scale-change", (ev) => {
      const { scale } = (ev as CustomEvent<{ scale: Psp3dScale }>).detail;
      this.pspConfig = { ...this.pspConfig, internal3dScale: scale };
      this.calibration = { ...this.calibration, scale3d: scale };
      void this.opfs.saveJson(PSP_CONFIG_STORAGE_KEY, this.pspConfig);
      void this.opfs.saveJson(`calibration-${this.systemSlug}`, this.calibration);
      this.workerClient?.setPsp3dScale(scale);
      this.workerClient?.setCalibration(this.calibration);
      this.toast.show(
        `PSP GU 3D internal resolution set to ${scale}× (${480 * scale}×${272 * scale}).`,
        "info",
        2400,
      );
    });
    this.root.addEventListener("wmul:psp-utility-response", (ev) => {
      const response = (ev as CustomEvent<PspUtilityDialogResponse>).detail;
      this.workerClient?.respondPspUtilityDialog(response);
      if (
        response.kind === "savedata" &&
        response.status === "confirmed" &&
        response.selectedSlot &&
        !this.ms0.isReadOnly()
      ) {
        const sample = new TextEncoder().encode(
          JSON.stringify({ slot: response.selectedSlot, savedAt: Date.now() }),
        );
        this.ms0.writeFile(`PSP/SAVEDATA/${response.selectedSlot}/PARAM.JSON`, sample);
      }
      this.toast.show(`sceUtility (${response.kind}): ${response.status}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:psp-test-utility", () => {
      const reqId = this.nextDemoUtilityReqId++;
      this.utilityModalEl.openRequest({
        kind: "savedata",
        requestId: reqId,
        mode: "save",
        title: "Memory Stick SaveData",
        gameTitle: this.currentMediaName ?? "PSP Homebrew Session",
        saveName: "WMUL00001_DATA0",
        detail: "Write save data to virtual Memory Stick (ms0:/PSP/SAVEDATA/) backed by OPFS.",
        dataSizeBytes: 16384,
      });
    });
    this.root.addEventListener("wmul:ms0-flush", async () => {
      const flushed = await this.ms0.flushNow("manual-save");
      this.toast.show(
        flushed ? "Flushed ms0:/ Memory Stick to OPFS." : "ms0:/ Memory Stick is clean or Read-Only.",
        "info",
        2200,
      );
      await this.refreshStoragePanel();
    });
    this.root.addEventListener("wmul:ms0-export", async (ev) => {
      const { path } = (ev as CustomEvent<{ path: string }>).detail;
      const bytes = await this.ms0.readFile(path);
      if (!bytes) {
        this.toast.show(`File ms0:/${path} not found.`, "warn");
        return;
      }
      const filename = path.split("/").pop() || "ms0-file.bin";
      triggerDownload(filename, bytes);
    });
    this.root.addEventListener("wmul:ms0-delete", async (ev) => {
      const { path } = (ev as CustomEvent<{ path: string }>).detail;
      const res = this.ms0.deleteFile(path);
      if (res.readOnlyBlocked) {
        this.toast.show("ms0:/ is locked by another tab (Read-Only mode).", "warn");
        return;
      }
      await this.ms0.flushNow("manual-save");
      await this.refreshStoragePanel();
    });
    this.root.addEventListener("wmul:toggle-hud", () => {
      this.hudVisible = !this.hudVisible;
      this.hudEl.update({ visible: this.hudVisible });
      this.toolbarEl.update({ hudVisible: this.hudVisible });
    });
    this.root.addEventListener("wmul:fullscreen", () => {
      if (document.fullscreenElement) {
        void document.exitFullscreen();
      } else {
        void this.stageEl.requestFullscreen?.();
      }
    });
    this.root.addEventListener("wmul:panel-change", (ev) => {
      this.activePanel = (ev as CustomEvent<{ panel: PanelTabId }>).detail.panel;
      this.updatePanelVisibility();
    });

    // Display panel events
    this.root.addEventListener("wmul:shader-select", (ev) => {
      const { shaderId, params } = (
        ev as CustomEvent<{ shaderId: BuiltInShaderId; params: [number, number, number, number] }>
      ).detail;
      this.activeShaderId = shaderId;
      if (this.systemSlug === "gb") {
        this.gbConfig = { ...this.gbConfig, lcdDotGridShader: shaderId === "lcd-dot-grid" };
        void this.opfs.saveJson(GB_CONFIG_STORAGE_KEY, this.gbConfig);
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          shaderId,
          gbConfig: this.gbConfig,
        });
      } else if (this.systemSlug === "x68k") {
        this.x68kConfig = { ...this.x68kConfig, scanlines: shaderId === "lightweight-crt" };
        void this.opfs.saveJson(X68K_CONFIG_STORAGE_KEY, this.x68kConfig);
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          shaderId,
          x68kConfig: this.x68kConfig,
        });
      }
      void this.workerClient?.setBuiltInShader(shaderId, params);
    });
    this.root.addEventListener("wmul:gb-profile-change", (ev) => {
      const { profile } = (ev as CustomEvent<{ profile: GbHardwareProfile }>).detail;
      this.gbConfig = { ...this.gbConfig, hardwareProfile: profile };
      void this.opfs.saveJson(GB_CONFIG_STORAGE_KEY, this.gbConfig);
      this.workerClient?.setGbProfile(profile);
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        gbConfig: this.gbConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(`GB / GBC hardware profile set to ${profile.toUpperCase()}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:gb-dmg-palette-change", (ev) => {
      const { preset, customColors } = (
        ev as CustomEvent<{ preset: GbDmgPalettePreset; customColors?: GbDmgPaletteColors }>
      ).detail;
      this.gbConfig = {
        ...this.gbConfig,
        dmgPalettePreset: preset,
        ...(customColors ? { customDmgPalette: cloneGbDmgPalette(customColors) } : {}),
      };
      void this.opfs.saveJson(GB_CONFIG_STORAGE_KEY, this.gbConfig);
      this.workerClient?.setGbDmgPalette(preset, this.gbConfig.customDmgPalette);
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        gbConfig: this.gbConfig,
      });
    });
    this.root.addEventListener("wmul:gb-color-correction-change", (ev) => {
      const { enabled } = (ev as CustomEvent<{ enabled: boolean }>).detail;
      this.gbConfig = { ...this.gbConfig, cgbLcdColorCorrection: enabled };
      this.calibration = { ...this.calibration, lcdColorCorrection: enabled };
      void this.opfs.saveJson(GB_CONFIG_STORAGE_KEY, this.gbConfig);
      void this.opfs.saveJson(`calibration-${this.systemSlug}`, this.calibration);
      this.workerClient?.setGbColorCorrection(enabled);
      this.workerClient?.setCalibration(this.calibration);
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        calibration: this.calibration,
        gbConfig: this.gbConfig,
      });
    });
    this.root.addEventListener("wmul:gb-lcd-dot-grid-change", (ev) => {
      const { enabled } = (ev as CustomEvent<{ enabled: boolean }>).detail;
      this.gbConfig = { ...this.gbConfig, lcdDotGridShader: enabled };
      void this.opfs.saveJson(GB_CONFIG_STORAGE_KEY, this.gbConfig);
      const nextShader: BuiltInShaderId = enabled ? "lcd-dot-grid" : "nearest-integer";
      const nextParams: [number, number, number, number] = enabled
        ? [...GB_LCD_DOT_GRID_PARAMS]
        : [0, 0, 0, 0];
      this.activeShaderId = nextShader;
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        shaderId: nextShader,
        params: nextParams,
        gbConfig: this.gbConfig,
      });
      void this.workerClient?.setBuiltInShader(nextShader, nextParams);
    });
    this.root.addEventListener("wmul:pce-profile-change", (ev) => {
      const { profile } = (ev as CustomEvent<{ profile: PceHardwareProfile }>).detail;
      this.pceConfig = { ...this.pceConfig, hardwareProfile: profile };
      void this.opfs.saveJson(PCE_CONFIG_STORAGE_KEY, this.pceConfig);
      this.workerClient?.setPceProfile(profile);
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        pceConfig: this.pceConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(`PCE hardware profile set to ${profile}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:pce-video-options-change", (ev) => {
      const { options } = (ev as CustomEvent<{ options: PceVideoOptions }>).detail;
      this.pceConfig = {
        ...this.pceConfig,
        videoOptions: {
          colorSpace: options.colorSpace === "composite" ? "composite" : "rgb",
          spriteLimit: Boolean(options.spriteLimit),
        },
      };
      void this.opfs.saveJson(PCE_CONFIG_STORAGE_KEY, this.pceConfig);
      this.workerClient?.setPceVideoOptions(this.pceConfig.videoOptions);
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        pceConfig: this.pceConfig,
      });
    });
    this.root.addEventListener("wmul:pce-pad-mode-change", (ev) => {
      const { config } = (ev as CustomEvent<{ config: PcePadConfig }>).detail;
      this.pceConfig = {
        ...this.pceConfig,
        padConfig: {
          mode: config.mode === "6-button" ? "6-button" : "2-button",
          turboI: Boolean(config.turboI),
          turboII: Boolean(config.turboII),
        },
      };
      void this.opfs.saveJson(PCE_CONFIG_STORAGE_KEY, this.pceConfig);
      this.workerClient?.setPcePadConfig(this.pceConfig.padConfig);
      this.rebuildVirtualPad();
      this.refreshInputPanel();
      this.toast.show(
        `PCE controller set to ${this.pceConfig.padConfig.mode === "6-button" ? "6-Button Avenue Pad 6" : "2-Button Pad"}.`,
        "info",
        2200,
      );
    });
    this.root.addEventListener("wmul:custom-shader-upload", (ev) => {
      const { filename, jsonText } = (
        ev as CustomEvent<{ filename: string; jsonText: string }>
      ).detail;
      this.applyCustomShaderJson(filename, jsonText);
    });
    this.root.addEventListener("wmul:calibration-change", (ev) => {
      const prevScale3d = this.calibration.scale3d;
      this.calibration = (ev as CustomEvent<{ calibration: CalibrationConfig }>).detail.calibration;
      this.workerClient?.setCalibration(this.calibration);
      this.syncServerDisplayCalibration();
      void this.opfs.saveJson(`calibration-${this.systemSlug}`, this.calibration);
      if (this.systemSlug === "nds") {
        this.ndsConfig = {
          ...this.ndsConfig,
          dualScreenLayout: this.calibration.dualScreenLayout,
          hingeGapPx: this.calibration.hingeGapPx,
          lcdColorCorrection: this.calibration.lcdColorCorrection,
          internal3dScale: this.calibration.scale3d,
        };
        void this.opfs.saveJson(NDS_CONFIG_STORAGE_KEY, this.ndsConfig);
      } else if (this.systemSlug === "psp") {
        this.pspConfig = {
          ...this.pspConfig,
          lcdColorCorrection: this.calibration.lcdColorCorrection,
          internal3dScale: this.calibration.scale3d,
        };
        void this.opfs.saveJson(PSP_CONFIG_STORAGE_KEY, this.pspConfig);
      } else if (this.systemSlug === "n64") {
        const rawScale = this.calibration.scale3d;
        const internalScale = rawScale === 2 || rawScale === 3 || rawScale === 4 ? rawScale : 1;
        if (internalScale !== this.n64Config.videoOptions.internalScale) {
          this.n64Config = {
            ...this.n64Config,
            videoOptions: { ...this.n64Config.videoOptions, internalScale },
          };
          void this.opfs.saveJson(N64_CONFIG_STORAGE_KEY, this.n64Config);
        }
      } else if (this.systemSlug === "dc") {
        const rawScale = this.calibration.scale3d;
        const internalScale = rawScale === 2 || rawScale === 3 || rawScale === 4 ? rawScale : 1;
        if (internalScale !== this.dcConfig.videoOptions.internalScale) {
          this.dcConfig = {
            ...this.dcConfig,
            videoOptions: { ...this.dcConfig.videoOptions, internalScale },
          };
          void this.opfs.saveJson(DC_CONFIG_STORAGE_KEY, this.dcConfig);
        }
      } else if (this.systemSlug === "saturn") {
        const rawScale = this.calibration.scale3d;
        const internalScale = rawScale === 2 || rawScale === 3 || rawScale === 4 ? rawScale : 1;
        if (internalScale !== this.saturnConfig.videoOptions.internalScale) {
          this.saturnConfig = {
            ...this.saturnConfig,
            videoOptions: { ...this.saturnConfig.videoOptions, internalScale },
          };
          void this.opfs.saveJson(SATURN_CONFIG_STORAGE_KEY, this.saturnConfig);
        }
      }
      if (this.calibration.scale3d !== prevScale3d) {
        this.forwardServerConfig({ internalScale: this.calibration.scale3d });
      }
    });
    this.root.addEventListener("wmul:snes-region-change", (ev) => {
      const { region } = (ev as CustomEvent<{ region: SnesRegion }>).detail;
      this.snesConfig = { ...this.snesConfig, region };
      void this.opfs.saveJson(SNES_CONFIG_STORAGE_KEY, this.snesConfig);
      this.workerClient?.setSnesRegion(region);
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        snesRegion: this.snesConfig.region,
        snesVideoOptions: this.snesConfig.videoOptions,
      });
      void this.refreshStoragePanel();
      this.toast.show(
        region === "pal" ? "SNES region set to PAL (50.01 Hz)." : "SNES region set to NTSC (60.10 Hz).",
        "info",
        2400,
      );
    });
    this.root.addEventListener("wmul:snes-video-options-change", (ev) => {
      const { options } = (ev as CustomEvent<{ options: SnesVideoOptions }>).detail;
      this.snesConfig = {
        ...this.snesConfig,
        videoOptions: {
          pseudoHiresBlend: Boolean(options.pseudoHiresBlend),
          deinterlace: options.deinterlace === "bob" ? "bob" : "weave",
        },
      };
      this.calibration = {
        ...this.calibration,
        pseudoHiresBlend: this.snesConfig.videoOptions.pseudoHiresBlend,
        deinterlace: this.snesConfig.videoOptions.deinterlace,
      };
      void this.opfs.saveJson(SNES_CONFIG_STORAGE_KEY, this.snesConfig);
      void this.opfs.saveJson(`calibration-${this.systemSlug}`, this.calibration);
      this.workerClient?.setSnesVideoOptions(this.snesConfig.videoOptions);
      this.workerClient?.setCalibration(this.calibration);
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        calibration: this.calibration,
        snesRegion: this.snesConfig.region,
        snesVideoOptions: this.snesConfig.videoOptions,
      });
    });
    this.root.addEventListener("wmul:snes-mouse-port-change", (ev) => {
      const { port } = (ev as CustomEvent<{ port: SnesMousePort }>).detail;
      this.snesConfig = { ...this.snesConfig, mousePort: port };
      void this.opfs.saveJson(SNES_CONFIG_STORAGE_KEY, this.snesConfig);
      this.workerClient?.setSnesMousePort(port);
      this.refreshInputPanel();
      const label = port === 0 ? "Port 1" : port === 1 ? "Port 2" : "Auto / Off";
      this.toast.show(`SNES Mouse routed to ${label}.`, "info", 2400);
    });
    this.root.addEventListener("wmul:gba-video-options-change", (ev) => {
      const { options } = (ev as CustomEvent<{ options: GbaVideoOptions }>).detail;
      this.gbaConfig = {
        videoOptions: {
          lcdColorCorrection: Boolean(options.lcdColorCorrection),
        },
      };
      void this.opfs.saveJson(GBA_CONFIG_STORAGE_KEY, this.gbaConfig);
      this.workerClient?.setGbaVideoOptions(this.gbaConfig.videoOptions);
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        gbaVideoOptions: this.gbaConfig.videoOptions,
      });
    });
    this.root.addEventListener("wmul:psx-region-change", (ev) => {
      const { region } = (ev as CustomEvent<{ region: PsxRegion }>).detail;
      this.psxConfig = { ...this.psxConfig, region };
      void this.opfs.saveJson(PSX_CONFIG_STORAGE_KEY, this.psxConfig);
      this.workerClient?.setPsxRegion(region);
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        psxRegion: this.psxConfig.region,
        psxVideoOptions: this.psxConfig.videoOptions,
      });
      void this.refreshStoragePanel();
      this.toast.show(`PSX region set to ${region.toUpperCase()}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:psx-video-options-change", (ev) => {
      const { options } = (ev as CustomEvent<{ options: PsxVideoOptions }>).detail;
      this.psxConfig = { ...this.psxConfig, videoOptions: { ...options } };
      this.calibration = {
        ...this.calibration,
        scale3d: options.resolutionScale,
        deinterlace: options.deinterlace,
      };
      void this.opfs.saveJson(PSX_CONFIG_STORAGE_KEY, this.psxConfig);
      void this.opfs.saveJson(`calibration-${this.systemSlug}`, this.calibration);
      this.workerClient?.setPsxVideoOptions(this.psxConfig.videoOptions);
      this.workerClient?.setCalibration(this.calibration);
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        calibration: this.calibration,
        psxRegion: this.psxConfig.region,
        psxVideoOptions: this.psxConfig.videoOptions,
      });
    });
    this.root.addEventListener("wmul:psx-controller-mode-change", (ev) => {
      const { mode } = (ev as CustomEvent<{ mode: PsxControllerMode }>).detail;
      this.psxConfig = { ...this.psxConfig, controllerMode: mode };
      void this.opfs.saveJson(PSX_CONFIG_STORAGE_KEY, this.psxConfig);
      this.workerClient?.setPsxControllerMode(mode);
      this.refreshInputPanel();
      void this.refreshStoragePanel();
      this.toast.show(
        mode === "dualshock"
          ? "PSX controller mode: DualShock (Dual Analog + Rumble)."
          : "PSX controller mode: Digital Pad.",
        "info",
        2200,
      );
    });
    this.root.addEventListener("wmul:psx-disc-swap", (ev) => {
      const { file } = (ev as CustomEvent<{ file: File }>).detail;
      this.currentFile = file;
      this.workerClient?.swapPsxDiscFile(file);
    });
    this.root.addEventListener("wmul:pc88-profile-change", (ev) => {
      const { profile, mode, scanlines200 } = (
        ev as CustomEvent<{
          profile: Pc88MachineProfile;
          mode: Pc88BootMode;
          scanlines200: boolean;
        }>
      ).detail;
      this.pc88Config = resolvePc88RuntimeConfig({ profile, mode, scanlines200 });
      void this.opfs.saveJson(PC88_CONFIG_STORAGE_KEY, this.pc88Config);
      this.workerClient?.setPc88Profile(
        this.pc88Config.profile,
        this.pc88Config.mode,
        this.pc88Config.scanlines200,
      );
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        pc88Config: this.pc88Config,
      });
      void this.refreshStoragePanel();
      const label = this.pc88Config.profile === "ma" ? "PC-8801MA" : "PC-8801mkII SR";
      this.toast.show(
        `${label} · ${this.pc88Config.mode.toUpperCase()} mode${this.pc88Config.scanlines200 ? " · 200-line scanlines ON" : ""}.`,
        "info",
        2400,
      );
    });
    this.root.addEventListener("wmul:pc98-profile-change", (ev) => {
      const { profile, soundBoard, scanlines24k } = (
        ev as CustomEvent<{
          profile: Pc98MachineProfile;
          soundBoard: Pc98SoundBoard;
          scanlines24k: boolean;
        }>
      ).detail;
      this.pc98Config = resolvePc98RuntimeConfig({ profile, soundBoard, scanlines24k });
      void this.opfs.saveJson(PC98_CONFIG_STORAGE_KEY, this.pc98Config);
      this.workerClient?.setPc98Profile(
        this.pc98Config.profile,
        this.pc98Config.soundBoard,
        this.pc98Config.scanlines24k,
      );
      this.toolbarEl.update({ pc98Config: this.pc98Config });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        pc98Config: this.pc98Config,
      });
      void this.refreshStoragePanel();
      const label =
        this.pc98Config.profile === "pc9801vm"
          ? "PC-9801VM"
          : this.pc98Config.profile === "pc9801vx"
            ? "PC-9801VX"
            : "PC-9821";
      this.toast.show(
        `${label} · Sound ${this.pc98Config.soundBoard.toUpperCase()}${this.pc98Config.scanlines24k ? " · 24 kHz scanlines ON" : ""}.`,
        "info",
        2400,
      );
    });
    this.root.addEventListener("wmul:md-region-change", (ev) => {
      const { region } = (ev as CustomEvent<{ region: MdRegion }>).detail;
      this.mdConfig = { ...this.mdConfig, region };
      void this.opfs.saveJson(MD_CONFIG_STORAGE_KEY, this.mdConfig);
      this.workerClient?.setMdRegion(region);
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        mdConfig: this.mdConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(`Mega Drive region set to ${region.toUpperCase()}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:md-pad-mode-change", (ev) => {
      const { mode } = (ev as CustomEvent<{ mode: MdPadMode }>).detail;
      this.mdConfig = { ...this.mdConfig, padMode: mode };
      void this.opfs.saveJson(MD_CONFIG_STORAGE_KEY, this.mdConfig);
      this.workerClient?.setMdPadMode(mode);
      this.rebuildVirtualPad();
      this.refreshInputPanel();
      this.toast.show(
        `Mega Drive controller set to ${mode === "6button" ? "6-Button Pad" : "3-Button Pad"}.`,
        "info",
        2200,
      );
    });
    this.root.addEventListener("wmul:md-video-options-change", (ev) => {
      const { options } = (ev as CustomEvent<{ options: MdVideoOptions }>).detail;
      this.mdConfig = {
        ...this.mdConfig,
        videoOptions: {
          deinterlace: options.deinterlace === "bob" ? "bob" : "weave",
          compositeBlend: Boolean(options.compositeBlend),
          spriteLimit: Boolean(options.spriteLimit),
          ym2612Ladder: Boolean(options.ym2612Ladder),
        },
      };
      this.calibration = {
        ...this.calibration,
        deinterlace: this.mdConfig.videoOptions.deinterlace,
      };
      void this.opfs.saveJson(MD_CONFIG_STORAGE_KEY, this.mdConfig);
      void this.opfs.saveJson(`calibration-${this.systemSlug}`, this.calibration);
      this.workerClient?.setMdVideoOptions(this.mdConfig.videoOptions);
      this.workerClient?.setCalibration(this.calibration);
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        calibration: this.calibration,
        mdConfig: this.mdConfig,
      });
    });
    this.root.addEventListener("wmul:sms-profile-change", (ev) => {
      const { profile } = (ev as CustomEvent<{ profile: SmsProfile }>).detail;
      this.smsConfig = { ...this.smsConfig, profile };
      void this.opfs.saveJson(SMS_CONFIG_STORAGE_KEY, this.smsConfig);
      this.workerClient?.setSmsProfile(profile);
      this.rebuildVirtualPad();
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        smsConfig: this.smsConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(`SMS / Game Gear profile set to ${profile}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:sms-video-options-change", (ev) => {
      const { options } = (ev as CustomEvent<{ options: SmsVideoOptions }>).detail;
      this.smsConfig = {
        ...this.smsConfig,
        videoOptions: {
          fmSoundUnit:
            options.fmSoundUnit === "on" || options.fmSoundUnit === "off"
              ? options.fmSoundUnit
              : "auto",
          spriteLimit: Boolean(options.spriteLimit),
          ggLcdColorCorrection: Boolean(options.ggLcdColorCorrection),
        },
      };
      void this.opfs.saveJson(SMS_CONFIG_STORAGE_KEY, this.smsConfig);
      this.workerClient?.setSmsVideoOptions(this.smsConfig.videoOptions);
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        smsConfig: this.smsConfig,
      });
    });
    this.root.addEventListener("wmul:x68k-profile-change", (ev) => {
      const { profile, ramMb } = (
        ev as CustomEvent<{ profile: X68kMachineProfile; ramMb?: number }>
      ).detail;
      this.x68kConfig = resolveX68kRuntimeConfig({
        ...this.x68kConfig,
        profile,
        ...(ramMb !== undefined ? { ramMb } : {}),
      });
      void this.opfs.saveJson(X68K_CONFIG_STORAGE_KEY, this.x68kConfig);
      this.workerClient?.setX68kProfile(this.x68kConfig.profile, this.x68kConfig.ramMb);
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        x68kConfig: this.x68kConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(
        `X68000 profile set to ${this.x68kConfig.profile} (${this.x68kConfig.ramMb} MiB RAM).`,
        "info",
        2400,
      );
    });
    this.root.addEventListener("wmul:x68k-ram-change", (ev) => {
      const { ramMb } = (ev as CustomEvent<{ ramMb: number }>).detail;
      this.x68kConfig = resolveX68kRuntimeConfig({
        ...this.x68kConfig,
        ramMb,
      });
      void this.opfs.saveJson(X68K_CONFIG_STORAGE_KEY, this.x68kConfig);
      this.workerClient?.setX68kRamMb(this.x68kConfig.ramMb);
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        x68kConfig: this.x68kConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(`X68000 Main RAM set to ${this.x68kConfig.ramMb} MiB.`, "info", 2200);
    });
    this.root.addEventListener("wmul:x68k-video-options-change", (ev) => {
      const { options } = (ev as CustomEvent<{ options: X68kVideoOptions }>).detail;
      this.x68kConfig = resolveX68kRuntimeConfig({
        ...this.x68kConfig,
        videoOptions: options,
      });
      void this.opfs.saveJson(X68K_CONFIG_STORAGE_KEY, this.x68kConfig);
      this.workerClient?.setX68kVideoOptions(this.x68kConfig.videoOptions);
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        x68kConfig: this.x68kConfig,
      });
    });
    this.root.addEventListener("wmul:x68k-scanlines-change", (ev) => {
      const { enabled } = (ev as CustomEvent<{ enabled: boolean }>).detail;
      this.x68kConfig = { ...this.x68kConfig, scanlines: Boolean(enabled) };
      void this.opfs.saveJson(X68K_CONFIG_STORAGE_KEY, this.x68kConfig);
      const nextShader: BuiltInShaderId = enabled ? "lightweight-crt" : "nearest-integer";
      const nextParams: [number, number, number, number] = enabled
        ? [...X68K_CRT_SCANLINE_PARAMS]
        : [0, 0, 0, 0];
      this.activeShaderId = nextShader;
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        shaderId: nextShader,
        params: nextParams,
        x68kConfig: this.x68kConfig,
      });
      void this.workerClient?.setBuiltInShader(nextShader, nextParams);
    });
    this.root.addEventListener("wmul:x68k-joypad-mode-change", (ev) => {
      const { mode } = (ev as CustomEvent<{ mode: X68kJoypadMode }>).detail;
      this.x68kConfig = resolveX68kRuntimeConfig({
        ...this.x68kConfig,
        joypadMode: mode,
      });
      void this.opfs.saveJson(X68K_CONFIG_STORAGE_KEY, this.x68kConfig);
      this.rebuildVirtualPad();
      this.refreshInputPanel();
      this.toast.show(`X68000 controller profile set to ${this.x68kConfig.joypadMode}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:n64-region-change", (ev) => {
      const { region } = (ev as CustomEvent<{ region: N64Region }>).detail;
      this.n64Config = { ...this.n64Config, region };
      void this.opfs.saveJson(N64_CONFIG_STORAGE_KEY, this.n64Config);
      this.workerClient?.setN64Region(region);
      this.forwardServerConfig({ n64Region: region });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        n64Config: this.n64Config,
      });
      void this.refreshStoragePanel();
      this.toast.show(`N64 region set to ${region.toUpperCase()}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:n64-rsp-mode-change", (ev) => {
      const { mode } = (ev as CustomEvent<{ mode: N64RspMode }>).detail;
      this.n64Config = { ...this.n64Config, rspMode: mode };
      void this.opfs.saveJson(N64_CONFIG_STORAGE_KEY, this.n64Config);
      this.workerClient?.setN64RspMode(mode);
      this.forwardServerConfig({ n64RspMode: mode });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        n64Config: this.n64Config,
      });
      this.toast.show(`N64 RSP mode set to ${mode.toUpperCase()}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:n64-rdp-mode-change", (ev) => {
      const { mode } = (ev as CustomEvent<{ mode: N64RdpMode }>).detail;
      this.n64Config = {
        ...this.n64Config,
        videoOptions: { ...this.n64Config.videoOptions, rdpMode: mode },
      };
      void this.opfs.saveJson(N64_CONFIG_STORAGE_KEY, this.n64Config);
      this.workerClient?.setN64RdpMode(mode);
      this.forwardServerConfig({ n64RdpMode: mode });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        n64Config: this.n64Config,
      });
      this.toast.show(
        mode === "webgpu-lle"
          ? "N64 RDP mode: WebGPU Compute Parallel LLE RDP."
          : "N64 RDP mode: HLE SHADER_N64_RDP (WebGPU / WebGL2).",
        "info",
        2400,
      );
    });
    this.root.addEventListener("wmul:n64-expansion-pak-change", (ev) => {
      const { enabled } = (ev as CustomEvent<{ enabled: boolean }>).detail;
      this.n64Config = { ...this.n64Config, expansionPak: Boolean(enabled) };
      void this.opfs.saveJson(N64_CONFIG_STORAGE_KEY, this.n64Config);
      this.workerClient?.setN64ExpansionPak(this.n64Config.expansionPak);
      this.forwardServerConfig({ n64ExpansionPak: this.n64Config.expansionPak });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        n64Config: this.n64Config,
      });
      void this.refreshStoragePanel();
      this.toast.show(
        this.n64Config.expansionPak
          ? "N64 Expansion Pak enabled (8 MiB RDRAM)."
          : "N64 standard Jumper Pak active (4 MiB RDRAM).",
        "info",
        2200,
      );
    });
    this.root.addEventListener("wmul:n64-video-options-change", (ev) => {
      const { options } = (ev as CustomEvent<{ options: N64VideoOptions }>).detail;
      this.n64Config = resolveN64RuntimeConfig({
        ...this.n64Config,
        videoOptions: options,
      });
      this.calibration = {
        ...this.calibration,
        scale3d: this.n64Config.videoOptions.internalScale,
        viAaDivot: this.n64Config.videoOptions.viAaDivot,
        viGamma: this.n64Config.videoOptions.viGamma,
        widescreen16x9: this.n64Config.videoOptions.widescreen16x9,
        parMode: this.n64Config.videoOptions.widescreen16x9 ? "16:9" : "4:3",
      };
      void this.opfs.saveJson(N64_CONFIG_STORAGE_KEY, this.n64Config);
      void this.opfs.saveJson(`calibration-${this.systemSlug}`, this.calibration);
      this.workerClient?.setN64VideoOptions(this.n64Config.videoOptions);
      this.workerClient?.setCalibration(this.calibration);
      this.forwardServerConfig(buildN64VideoOptionsServerPatch(this.n64Config.videoOptions));
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        calibration: this.calibration,
        n64Config: this.n64Config,
      });
    });
    this.root.addEventListener("wmul:n64-controller-pak-change", (ev) => {
      const { port, pak } = (ev as CustomEvent<{ port: number; pak: N64PakKind }>).detail;
      const p = Math.max(0, Math.min(3, Math.trunc(port)));
      const nextPaks = [...this.n64Config.controllerPaks] as typeof this.n64Config.controllerPaks;
      nextPaks[p] = pak;
      this.n64Config = { ...this.n64Config, controllerPaks: nextPaks };
      void this.opfs.saveJson(N64_CONFIG_STORAGE_KEY, this.n64Config);
      this.workerClient?.setN64ControllerPak(p, pak);
      this.forwardServerConfig({ controllerPaks: [...this.n64Config.controllerPaks] });
      this.refreshInputPanel();
      void this.refreshStoragePanel();
      const label = pak === "rumble" ? "Rumble Pak" : pak === "mempak" ? "Controller Pak" : "None";
      this.toast.show(`N64 Port ${p + 1} Pak set to ${label}.`, "info", 2000);
    });
    this.root.addEventListener("wmul:dc-region-change", (ev) => {
      const { region } = (ev as CustomEvent<{ region: DcRegion }>).detail;
      this.dcConfig = { ...this.dcConfig, region };
      void this.opfs.saveJson(DC_CONFIG_STORAGE_KEY, this.dcConfig);
      this.workerClient?.setDcRegion(region);
      this.forwardServerConfig({ dcRegion: region });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        dcConfig: this.dcConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(`Dreamcast region set to ${region.toUpperCase()}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:dc-cable-change", (ev) => {
      const { cable } = (ev as CustomEvent<{ cable: DcCableKind }>).detail;
      this.dcConfig = { ...this.dcConfig, cable };
      void this.opfs.saveJson(DC_CONFIG_STORAGE_KEY, this.dcConfig);
      this.workerClient?.setDcCable(cable);
      this.forwardServerConfig({ dcCable: cable });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        dcConfig: this.dcConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(`Dreamcast cable set to ${cable.toUpperCase()}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:dc-video-options-change", (ev) => {
      const { options } = (ev as CustomEvent<{ options: DcVideoOptions }>).detail;
      this.dcConfig = resolveDcRuntimeConfig({
        ...this.dcConfig,
        videoOptions: options,
      });
      this.calibration = {
        ...this.calibration,
        scale3d: this.dcConfig.videoOptions.internalScale,
        widescreen16x9: this.dcConfig.videoOptions.widescreen16x9,
        parMode: this.dcConfig.videoOptions.widescreen16x9 ? "16:9" : "4:3",
      };
      void this.opfs.saveJson(DC_CONFIG_STORAGE_KEY, this.dcConfig);
      void this.opfs.saveJson(`calibration-${this.systemSlug}`, this.calibration);
      this.workerClient?.setDcVideoOptions(this.dcConfig.videoOptions);
      this.workerClient?.setCalibration(this.calibration);
      this.forwardServerConfig(buildDcVideoOptionsServerPatch(this.dcConfig.videoOptions));
      this.syncVmuBezelVisibility();
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        calibration: this.calibration,
        dcConfig: this.dcConfig,
      });
    });
    this.root.addEventListener("wmul:dc-maple-port-change", (ev) => {
      const { port, slot } = (ev as CustomEvent<{ port: number; slot: DcMapleSlotKind }>).detail;
      const p = Math.max(0, Math.min(3, Math.trunc(port)));
      const nextPorts = [...this.dcConfig.maplePorts] as typeof this.dcConfig.maplePorts;
      nextPorts[p] = slot;
      this.dcConfig = { ...this.dcConfig, maplePorts: nextPorts };
      void this.opfs.saveJson(DC_CONFIG_STORAGE_KEY, this.dcConfig);
      this.workerClient?.setDcMaplePort(p, slot);
      this.forwardServerConfig({ dcMaplePorts: [...this.dcConfig.maplePorts] });
      this.refreshInputPanel();
      void this.refreshStoragePanel();
      const letter = ["A", "B", "C", "D"][p] ?? String(p + 1);
      this.toast.show(`Dreamcast Port ${letter} Maple set to ${slot}.`, "info", 2000);
    });
    this.root.addEventListener("wmul:dc-disc-swap", (ev) => {
      const detail = (ev as CustomEvent<{ file: File; files?: File[] }>).detail;
      const files = detail.files && detail.files.length > 0 ? detail.files : [detail.file];
      const selection = partitionDroppedMediaFiles(files);
      if (selection?.kind === "dc-gdi-bundle") {
        void this.handleDcGdiBundle(selection.gdiFile, selection.companionFiles, true);
        return;
      }
      const file = detail.file;
      this.currentFile = file;
      if (this.serverConnected && this.serverCore) {
        this.syncServerCanvases();
        void this.serverCore
          .mountDragFile(DC_MEDIA_SLOT.DISC, file, "dc")
          .then((mode) => {
            this.serverSystemLoaded = true;
            this.hasMountedMedia = true;
            this.currentMediaName = file.name;
            this.pacer.resetClock();
            this.forwardServerConfig(buildDcServerConfigPayload(this.dcConfig));
            this.syncVmuBezelVisibility();
            this.toolbarEl.update({ mediaName: file.name, serverConnected: true });
            this.toast.show(
              mode === "remote-chunks"
                ? `Swapped Dreamcast disc '${file.name}' on Local Server via 64 KiB on-demand chunks.`
                : `Swapped Dreamcast disc '${file.name}' on Local Server (${(file.size / 1024).toFixed(1)} KiB inline).`,
              "info",
              3200,
            );
          })
          .catch((err) => {
            this.toast.show(
              `Local Server Dreamcast disc swap failed: ${err instanceof Error ? err.message : String(err)}`,
              "error",
            );
          });
        return;
      }
      this.workerClient?.swapDcDiscFile(file);
    });
    this.root.addEventListener("wmul:saturn-region-change", (ev) => {
      const { region } = (ev as CustomEvent<{ region: SaturnRegion }>).detail;
      this.saturnConfig = { ...this.saturnConfig, region };
      void this.opfs.saveJson(SATURN_CONFIG_STORAGE_KEY, this.saturnConfig);
      this.workerClient?.setSaturnRegion(region);
      this.forwardServerConfig({ saturnRegion: region });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        saturnConfig: this.saturnConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(`Sega Saturn region set to ${region.toUpperCase()}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:saturn-cart-slot-change", (ev) => {
      const { cartSlot } = (ev as CustomEvent<{ cartSlot: SaturnCartSlot }>).detail;
      this.saturnConfig = { ...this.saturnConfig, cartSlot };
      void this.opfs.saveJson(SATURN_CONFIG_STORAGE_KEY, this.saturnConfig);
      this.workerClient?.setSaturnCartSlot(cartSlot);
      this.forwardServerConfig({ saturnCartSlot: cartSlot });
      if (cartSlot === "bup-512k" || cartSlot === "bup-4m") {
        void this.opfs.readBytes("saves", saturnCartBupFilename()).then((savedCart) => {
          if (
            this.systemSlug === "saturn" &&
            savedCart &&
            shouldAutoMountSaturnCartBackupRam(this.saturnConfig.cartSlot, savedCart)
          ) {
            this.workerClient?.mountMediaBytes(
              SATURN_MEDIA_SLOT.BUP_CART,
              saturnCartBupFilename(),
              savedCart,
              true,
            );
            this.mountedSlots.set(SATURN_MEDIA_SLOT.BUP_CART, {
              slotId: SATURN_MEDIA_SLOT.BUP_CART,
              name: saturnCartBupFilename(),
              sizeBytes: savedCart.byteLength,
              writable: true,
              dirty: false,
              opfsKey: saturnCartBupFilename(),
            });
            void this.refreshStoragePanel();
          }
        });
      }
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        saturnConfig: this.saturnConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(`Sega Saturn cartridge slot set to ${cartSlot}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:saturn-pad-mode-change", (ev) => {
      const { padMode } = (ev as CustomEvent<{ padMode: SaturnPadMode }>).detail;
      this.saturnConfig = { ...this.saturnConfig, padMode };
      void this.opfs.saveJson(SATURN_CONFIG_STORAGE_KEY, this.saturnConfig);
      this.workerClient?.setSaturnPadMode(padMode);
      this.forwardServerConfig({ saturnPadMode: padMode });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        saturnConfig: this.saturnConfig,
      });
      this.rebuildVirtualPad();
      this.refreshInputPanel();
      void this.refreshStoragePanel();
      this.toast.show(
        padMode === "3d-pad"
          ? "Sega Saturn pad set to 3D Control Pad (Analog LX/LY + LT/RT)."
          : "Sega Saturn pad set to Standard 6-Button Control Pad.",
        "info",
        2200,
      );
    });
    this.root.addEventListener("wmul:saturn-video-options-change", (ev) => {
      const { options } = (ev as CustomEvent<{ options: SaturnVideoOptions }>).detail;
      this.saturnConfig = resolveSaturnRuntimeConfig({
        ...this.saturnConfig,
        videoOptions: options,
      });
      this.calibration = {
        ...this.calibration,
        scale3d: this.saturnConfig.videoOptions.internalScale,
        deinterlace: this.saturnConfig.videoOptions.deinterlace,
      };
      void this.opfs.saveJson(SATURN_CONFIG_STORAGE_KEY, this.saturnConfig);
      void this.opfs.saveJson(`calibration-${this.systemSlug}`, this.calibration);
      this.workerClient?.setSaturnVideoOptions(this.saturnConfig.videoOptions);
      this.workerClient?.setCalibration(this.calibration);
      this.forwardServerConfig(buildSaturnVideoOptionsServerPatch(this.saturnConfig.videoOptions));
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        calibration: this.calibration,
        saturnConfig: this.saturnConfig,
      });
    });
    this.root.addEventListener("wmul:saturn-wasm-jit-change", (ev) => {
      const { enabled } = (ev as CustomEvent<{ enabled: boolean }>).detail;
      this.saturnConfig = { ...this.saturnConfig, useWasmJit: Boolean(enabled) };
      void this.opfs.saveJson(SATURN_CONFIG_STORAGE_KEY, this.saturnConfig);
      this.workerClient?.setSaturnUseWasmJit(this.saturnConfig.useWasmJit);
      this.forwardServerConfig({ useWasmJit: this.saturnConfig.useWasmJit });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        saturnConfig: this.saturnConfig,
      });
    });
    this.root.addEventListener("wmul:saturn-disc-swap", (ev) => {
      const detail = (ev as CustomEvent<{ file: File; files?: File[] }>).detail;
      const files = detail.files && detail.files.length > 0 ? detail.files : detail.file ? [detail.file] : [];
      if (files.length === 0) return;
      const selection = partitionDroppedMediaFiles(files, "saturn");
      if (selection?.kind === "saturn-cue-bundle") {
        void this.handleSaturnCueBundle(selection.cueFile, selection.companionFiles, true);
        return;
      }
      const file = detail.file ?? files[0]!;
      this.currentFile = file;
      if (this.serverConnected && this.serverCore) {
        this.syncServerCanvases();
        void this.serverCore
          .mountDragFile(SATURN_MEDIA_SLOT.DISC, file, "saturn")
          .then((mode) => {
            this.serverSystemLoaded = true;
            this.hasMountedMedia = true;
            this.currentMediaName = file.name;
            this.pacer.resetClock();
            this.forwardServerConfig(buildSaturnServerConfigPayload(this.saturnConfig));
            this.toolbarEl.update({ mediaName: file.name, serverConnected: true });
            this.toast.show(
              mode === "remote-chunks"
                ? `Swapped Saturn disc '${file.name}' on Local Server via 64 KiB on-demand chunks.`
                : `Swapped Saturn disc '${file.name}' on Local Server (${(file.size / 1024).toFixed(1)} KiB inline).`,
              "info",
              3200,
            );
          })
          .catch((err) => {
            this.toast.show(
              `Local Server Saturn disc swap failed: ${err instanceof Error ? err.message : String(err)}`,
              "error",
            );
          });
        return;
      }
      this.workerClient?.swapSaturnDiscFile(file);
    });
    this.root.addEventListener("wmul:32x-region-change", (ev) => {
      const { region } = (ev as CustomEvent<{ region: Sega32xRegion }>).detail;
      this.sega32xConfig = { ...this.sega32xConfig, region };
      void this.opfs.saveJson(SEGA32X_CONFIG_STORAGE_KEY, this.sega32xConfig);
      this.workerClient?.setSega32xRegion(region);
      this.forwardServerConfig({ sega32xRegion: region });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        sega32xConfig: this.sega32xConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(`Sega 32X region set to ${region.toUpperCase()}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:32x-pad-mode-change", (ev) => {
      const { mode } = (ev as CustomEvent<{ mode: Sega32xPadMode }>).detail;
      this.sega32xConfig = { ...this.sega32xConfig, padMode: mode };
      void this.opfs.saveJson(SEGA32X_CONFIG_STORAGE_KEY, this.sega32xConfig);
      this.workerClient?.setSega32xPadMode(mode);
      this.forwardServerConfig({ sega32xPadMode: mode });
      this.rebuildVirtualPad();
      this.refreshInputPanel();
      this.toast.show(
        mode === "6button" ? "Sega 32X pad set to 6-Button." : "Sega 32X pad set to 3-Button.",
        "info",
        2000,
      );
    });
    this.root.addEventListener("wmul:32x-video-options-change", (ev) => {
      const { options } = (ev as CustomEvent<{ options: Sega32xVideoOptions }>).detail;
      this.sega32xConfig = resolveSega32xRuntimeConfig({
        ...this.sega32xConfig,
        videoOptions: options,
      });
      void this.opfs.saveJson(SEGA32X_CONFIG_STORAGE_KEY, this.sega32xConfig);
      this.workerClient?.setSega32xVideoOptions(this.sega32xConfig.videoOptions);
      this.forwardServerConfig(buildSega32xVideoOptionsServerPatch(this.sega32xConfig.videoOptions));
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        sega32xConfig: this.sega32xConfig,
      });
    });
    this.root.addEventListener("wmul:32x-wasm-jit-change", (ev) => {
      const { enabled } = (ev as CustomEvent<{ enabled: boolean }>).detail;
      this.sega32xConfig = { ...this.sega32xConfig, useWasmJit: Boolean(enabled) };
      void this.opfs.saveJson(SEGA32X_CONFIG_STORAGE_KEY, this.sega32xConfig);
      this.workerClient?.setSega32xUseWasmJit(this.sega32xConfig.useWasmJit);
      this.forwardServerConfig({ useWasmJit: this.sega32xConfig.useWasmJit });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        sega32xConfig: this.sega32xConfig,
      });
    });
    this.root.addEventListener("wmul:neogeo-machine-mode-change", (ev) => {
      const { machineMode } = (ev as CustomEvent<{ machineMode: NeoGeoMachineMode }>).detail;
      this.neogeoConfig = { ...this.neogeoConfig, machineMode };
      void this.opfs.saveJson(NEOGEO_CONFIG_STORAGE_KEY, this.neogeoConfig);
      this.workerClient?.setNeoGeoMachineMode(machineMode);
      this.forwardServerConfig({ neogeoMachineMode: machineMode });
      this.rebuildVirtualPad();
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        neogeoConfig: this.neogeoConfig,
      });
      this.refreshInputPanel();
      void this.refreshStoragePanel();
      this.toast.show(
        machineMode === "mvs"
          ? "Neo Geo mode set to MVS Arcade (59.1856 Hz · Coin/Service/Test active)."
          : "Neo Geo mode set to AES Home Console (59.5995 Hz).",
        "info",
        2400,
      );
    });
    this.root.addEventListener("wmul:neogeo-region-change", (ev) => {
      const { region } = (ev as CustomEvent<{ region: NeoGeoRegion }>).detail;
      this.neogeoConfig = { ...this.neogeoConfig, region };
      void this.opfs.saveJson(NEOGEO_CONFIG_STORAGE_KEY, this.neogeoConfig);
      this.workerClient?.setNeoGeoRegion(region);
      this.forwardServerConfig({ neogeoRegion: region });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        neogeoConfig: this.neogeoConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(`Neo Geo region set to ${region.toUpperCase()}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:neogeo-video-options-change", (ev) => {
      const { cropOverscan, spriteLimit } = (
        ev as CustomEvent<{ cropOverscan: boolean; spriteLimit: boolean }>
      ).detail;
      this.neogeoConfig = {
        ...this.neogeoConfig,
        cropOverscan: Boolean(cropOverscan),
        spriteLimit: Boolean(spriteLimit),
      };
      void this.opfs.saveJson(NEOGEO_CONFIG_STORAGE_KEY, this.neogeoConfig);
      this.workerClient?.setNeoGeoVideoOptions(
        this.neogeoConfig.cropOverscan,
        this.neogeoConfig.spriteLimit,
      );
      this.forwardServerConfig({
        neogeoCropOverscan: this.neogeoConfig.cropOverscan,
        neogeoSpriteLimit: this.neogeoConfig.spriteLimit,
      });
      this.syncServerDisplayCalibration();
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        neogeoConfig: this.neogeoConfig,
      });
    });
    this.root.addEventListener("wmul:neogeo-bios-mode-change", (ev) => {
      const { biosMode } = (ev as CustomEvent<{ biosMode: NeoGeoBiosMode }>).detail;
      this.neogeoConfig = { ...this.neogeoConfig, biosMode };
      void this.opfs.saveJson(NEOGEO_CONFIG_STORAGE_KEY, this.neogeoConfig);
      this.workerClient?.setNeoGeoBiosMode(biosMode);
      this.forwardServerConfig({ neogeoBiosMode: biosMode });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        neogeoConfig: this.neogeoConfig,
      });
      void this.refreshStoragePanel();
    });
    this.root.addEventListener("wmul:neogeo-dip-switches-change", (ev) => {
      const { dipSwitches } = (ev as CustomEvent<{ dipSwitches: number }>).detail;
      const clamped = Math.max(0, Math.min(255, Math.trunc(dipSwitches))) & 0xff;
      this.neogeoConfig = { ...this.neogeoConfig, dipSwitches: clamped };
      void this.opfs.saveJson(NEOGEO_CONFIG_STORAGE_KEY, this.neogeoConfig);
      this.workerClient?.setNeoGeoDipSwitches(clamped);
      this.forwardServerConfig({ neogeoDipSwitches: clamped });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        neogeoConfig: this.neogeoConfig,
      });
    });
    this.root.addEventListener("wmul:cps-board-change", (ev) => {
      const { board } = (ev as CustomEvent<{ board: CpsBoardProfile }>).detail;
      this.cpsConfig = { ...this.cpsConfig, board };
      void this.opfs.saveJson(CPS_CONFIG_STORAGE_KEY, this.cpsConfig);
      this.workerClient?.setCpsBoard(board);
      this.forwardServerConfig({ cpsBoard: board });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        cpsConfig: this.cpsConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(`CPS board profile set to ${board.toUpperCase()}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:cps-rotation-change", (ev) => {
      const { rotation, tateRotateControls } = (
        ev as CustomEvent<{ rotation: CpsRotation; tateRotateControls?: boolean }>
      ).detail;
      const nextRotateControls =
        typeof tateRotateControls === "boolean"
          ? tateRotateControls
          : this.cpsConfig.tateRotateControls;
      this.cpsConfig = {
        ...this.cpsConfig,
        rotation,
        tateRotateControls: nextRotateControls,
      };
      this.calibration = {
        ...this.calibration,
        tateRotation: rotation,
        parMode: rotation === "normal" ? "4:3" : "3:4",
      };
      void this.opfs.saveJson(CPS_CONFIG_STORAGE_KEY, this.cpsConfig);
      void this.opfs.saveJson(`calibration-${this.systemSlug}`, this.calibration);
      this.workerClient?.setCpsRotation(rotation, nextRotateControls);
      this.workerClient?.setCalibration(this.calibration);
      this.syncServerDisplayCalibration();
      this.forwardServerConfig({
        cpsRotation: rotation,
        cpsTateRotateControls: nextRotateControls,
      });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        calibration: this.calibration,
        cpsConfig: this.cpsConfig,
      });
      this.refreshInputPanel();
      void this.refreshStoragePanel();
    });
    this.root.addEventListener("wmul:cps-players-change", (ev) => {
      const { players } = (ev as CustomEvent<{ players: CpsPlayers }>).detail;
      const normalized: CpsPlayers = players === 4 ? 4 : 2;
      this.cpsConfig = { ...this.cpsConfig, players: normalized };
      void this.opfs.saveJson(CPS_CONFIG_STORAGE_KEY, this.cpsConfig);
      this.workerClient?.setCpsPlayers(normalized);
      this.forwardServerConfig({ cpsPlayers: normalized });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        cpsConfig: this.cpsConfig,
      });
      this.refreshInputPanel();
      this.toast.show(
        normalized === 4
          ? "CPS cabinet set to 4-Player Beat-'Em-Up mode."
          : "CPS cabinet set to 2-Player 6-Button Fighting mode.",
        "info",
        2200,
      );
    });
    this.root.addEventListener("wmul:cps-region-change", (ev) => {
      const { region } = (ev as CustomEvent<{ region: CpsRegion }>).detail;
      this.cpsConfig = { ...this.cpsConfig, region };
      void this.opfs.saveJson(CPS_CONFIG_STORAGE_KEY, this.cpsConfig);
      this.workerClient?.setCpsRegion(region);
      this.forwardServerConfig({ cpsRegion: region });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        cpsConfig: this.cpsConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(`CPS region set to ${region.toUpperCase()}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:cps-qsound-echo-change", (ev) => {
      const { enabled } = (ev as CustomEvent<{ enabled: boolean }>).detail;
      this.cpsConfig = { ...this.cpsConfig, qsoundEcho: Boolean(enabled) };
      void this.opfs.saveJson(CPS_CONFIG_STORAGE_KEY, this.cpsConfig);
      this.workerClient?.setCpsQsoundEcho(this.cpsConfig.qsoundEcho);
      this.forwardServerConfig({ cpsQsoundEcho: this.cpsConfig.qsoundEcho });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        cpsConfig: this.cpsConfig,
      });
    });
    this.root.addEventListener("wmul:cps-dips-change", (ev) => {
      const { dipA, dipB, dipC } = (
        ev as CustomEvent<{ dipA: number; dipB: number; dipC: number }>
      ).detail;
      const clamp = (v: number) => Math.max(0, Math.min(255, Math.trunc(v))) & 0xff;
      this.cpsConfig = {
        ...this.cpsConfig,
        dipA: clamp(dipA),
        dipB: clamp(dipB),
        dipC: clamp(dipC),
      };
      void this.opfs.saveJson(CPS_CONFIG_STORAGE_KEY, this.cpsConfig);
      this.workerClient?.setCpsDips(this.cpsConfig.dipA, this.cpsConfig.dipB, this.cpsConfig.dipC);
      this.forwardServerConfig({
        cpsDipA: this.cpsConfig.dipA,
        cpsDipB: this.cpsConfig.dipB,
        cpsDipC: this.cpsConfig.dipC,
      });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        cpsConfig: this.cpsConfig,
      });
    });
    this.root.addEventListener("wmul:ws-model-change", (ev) => {
      const { model } = (ev as CustomEvent<{ model: WsModel }>).detail;
      this.wsConfig = resolveWsRuntimeConfig({ ...this.wsConfig, model });
      void this.opfs.saveJson(WS_CONFIG_STORAGE_KEY, this.wsConfig);
      this.workerClient?.setWsModel(this.wsConfig.model);
      this.forwardServerConfig({ wsModel: this.wsConfig.model });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        wsConfig: this.wsConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(`WonderSwan model set to ${this.wsConfig.model}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:ws-orientation-change", (ev) => {
      const { orientation, autoRotateControls } = (
        ev as CustomEvent<{ orientation: WsOrientation; autoRotateControls?: boolean }>
      ).detail;
      const nextAutoRotate =
        typeof autoRotateControls === "boolean"
          ? autoRotateControls
          : this.wsConfig.autoRotateControls;
      this.wsConfig = resolveWsRuntimeConfig({
        ...this.wsConfig,
        orientation,
        autoRotateControls: nextAutoRotate,
      });
      if (this.wsConfig.orientation === "vertical") {
        this.wsActiveVertical = true;
      } else if (this.wsConfig.orientation === "horizontal") {
        this.wsActiveVertical = false;
      }
      void this.opfs.saveJson(WS_CONFIG_STORAGE_KEY, this.wsConfig);
      this.workerClient?.setWsOrientation(
        this.wsConfig.orientation,
        this.wsConfig.autoRotateControls,
      );
      this.syncServerDisplayCalibration();
      this.forwardServerConfig({
        wsOrientation: this.wsConfig.orientation,
        wsAutoRotateControls: this.wsConfig.autoRotateControls,
      });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        wsConfig: this.wsConfig,
      });
      this.rebuildVirtualPad();
      this.refreshInputPanel();
      void this.refreshStoragePanel();
    });
    this.root.addEventListener("wmul:ws-video-options-change", (ev) => {
      const { lcdColorCorrection, lcdPersistence } = (
        ev as CustomEvent<{ lcdColorCorrection: boolean; lcdPersistence: boolean }>
      ).detail;
      this.wsConfig = resolveWsRuntimeConfig({
        ...this.wsConfig,
        lcdColorCorrection,
        lcdPersistence,
      });
      void this.opfs.saveJson(WS_CONFIG_STORAGE_KEY, this.wsConfig);
      this.workerClient?.setWsVideoOptions(
        this.wsConfig.lcdColorCorrection,
        this.wsConfig.lcdPersistence,
      );
      this.forwardServerConfig({
        wsLcdColorCorrection: this.wsConfig.lcdColorCorrection,
        wsLcdPersistence: this.wsConfig.lcdPersistence,
      });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        wsConfig: this.wsConfig,
      });
    });
    this.root.addEventListener("wmul:ws-mono-palette-change", (ev) => {
      const { monoPalette } = (ev as CustomEvent<{ monoPalette: WsMonoPalette }>).detail;
      this.wsConfig = resolveWsRuntimeConfig({ ...this.wsConfig, monoPalette });
      void this.opfs.saveJson(WS_CONFIG_STORAGE_KEY, this.wsConfig);
      this.workerClient?.setWsMonoPalette(this.wsConfig.monoPalette);
      this.forwardServerConfig({ wsMonoPalette: this.wsConfig.monoPalette });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        wsConfig: this.wsConfig,
      });
    });
    this.root.addEventListener("wmul:ngp-model-change", (ev) => {
      const { model } = (ev as CustomEvent<{ model: NgpModel }>).detail;
      this.ngpConfig = resolveNgpRuntimeConfig({ ...this.ngpConfig, model });
      void this.opfs.saveJson(NGP_CONFIG_STORAGE_KEY, this.ngpConfig);
      this.workerClient?.setNgpModel(this.ngpConfig.model);
      this.forwardServerConfig({ ngpModel: this.ngpConfig.model });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        ngpConfig: this.ngpConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(`Neo Geo Pocket model set to ${this.ngpConfig.model}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:ngp-language-change", (ev) => {
      const { language } = (ev as CustomEvent<{ language: NgpLanguage }>).detail;
      this.ngpConfig = resolveNgpRuntimeConfig({ ...this.ngpConfig, language });
      void this.opfs.saveJson(NGP_CONFIG_STORAGE_KEY, this.ngpConfig);
      this.workerClient?.setNgpLanguage(this.ngpConfig.language);
      this.forwardServerConfig({ ngpLanguage: this.ngpConfig.language });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        ngpConfig: this.ngpConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(
        `Neo Geo Pocket language set to ${this.ngpConfig.language.toUpperCase()}.`,
        "info",
        2200,
      );
    });
    this.root.addEventListener("wmul:ngp-video-options-change", (ev) => {
      const { lcdColorCorrection, monoPalette } = (
        ev as CustomEvent<{ lcdColorCorrection: boolean; monoPalette: NgpMonoPalette }>
      ).detail;
      this.ngpConfig = resolveNgpRuntimeConfig({
        ...this.ngpConfig,
        lcdColorCorrection,
        monoPalette,
      });
      void this.opfs.saveJson(NGP_CONFIG_STORAGE_KEY, this.ngpConfig);
      this.workerClient?.setNgpVideoOptions(
        this.ngpConfig.lcdColorCorrection,
        this.ngpConfig.monoPalette,
      );
      this.forwardServerConfig({
        ngpLcdColorCorrection: this.ngpConfig.lcdColorCorrection,
        ngpMonoPalette: this.ngpConfig.monoPalette,
      });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        ngpConfig: this.ngpConfig,
      });
    });
    this.root.addEventListener("wmul:ngp-bios-mode-change", (ev) => {
      const { biosMode } = (ev as CustomEvent<{ biosMode: NgpBiosMode }>).detail;
      this.ngpConfig = resolveNgpRuntimeConfig({ ...this.ngpConfig, biosMode });
      void this.opfs.saveJson(NGP_CONFIG_STORAGE_KEY, this.ngpConfig);
      this.workerClient?.setNgpBiosMode(this.ngpConfig.biosMode);
      this.forwardServerConfig({ ngpBiosMode: this.ngpConfig.biosMode });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        ngpConfig: this.ngpConfig,
      });
      void this.refreshStoragePanel();
    });
    this.root.addEventListener("wmul:vb-stereo-mode-change", (ev) => {
      const { stereoMode } = (ev as CustomEvent<{ stereoMode: VbStereoMode }>).detail;
      this.vbConfig = resolveVbRuntimeConfig({ ...this.vbConfig, stereoMode });
      void this.opfs.saveJson(VB_CONFIG_STORAGE_KEY, this.vbConfig);
      this.workerClient?.setVbStereoMode(this.vbConfig.stereoMode);
      this.syncServerDisplayCalibration();
      this.forwardServerConfig({ vbStereoMode: this.vbConfig.stereoMode });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        vbConfig: this.vbConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(
        `Virtual Boy stereo mode set to ${this.vbConfig.stereoMode}.`,
        "info",
        2200,
      );
    });
    this.root.addEventListener("wmul:vb-eye-select-change", (ev) => {
      const { eyeSelect } = (ev as CustomEvent<{ eyeSelect: VbEyeSelect }>).detail;
      this.vbConfig = resolveVbRuntimeConfig({ ...this.vbConfig, eyeSelect });
      void this.opfs.saveJson(VB_CONFIG_STORAGE_KEY, this.vbConfig);
      this.workerClient?.setVbEyeSelect(this.vbConfig.eyeSelect);
      this.forwardServerConfig({ vbEyeSelect: this.vbConfig.eyeSelect });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        vbConfig: this.vbConfig,
      });
    });
    this.root.addEventListener("wmul:vb-anaglyph-ghosting-change", (ev) => {
      const { anaglyphGhosting } = (ev as CustomEvent<{ anaglyphGhosting: number }>).detail;
      this.vbConfig = resolveVbRuntimeConfig({ ...this.vbConfig, anaglyphGhosting });
      void this.opfs.saveJson(VB_CONFIG_STORAGE_KEY, this.vbConfig);
      this.workerClient?.setVbAnaglyphGhosting(this.vbConfig.anaglyphGhosting);
      this.forwardServerConfig({ vbAnaglyphGhosting: this.vbConfig.anaglyphGhosting });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        vbConfig: this.vbConfig,
      });
    });
    this.root.addEventListener("wmul:vb-parallax-scale-change", (ev) => {
      const { parallaxScale } = (ev as CustomEvent<{ parallaxScale: number }>).detail;
      this.vbConfig = resolveVbRuntimeConfig({ ...this.vbConfig, parallaxScale });
      void this.opfs.saveJson(VB_CONFIG_STORAGE_KEY, this.vbConfig);
      this.workerClient?.setVbParallaxScale(this.vbConfig.parallaxScale);
      this.forwardServerConfig({ vbParallaxScale: this.vbConfig.parallaxScale });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        vbConfig: this.vbConfig,
      });
    });
    this.root.addEventListener("wmul:dos-profile-change", (ev) => {
      const { profile, ramMb } = (
        ev as CustomEvent<{ profile: DosMachineProfile; ramMb?: number }>
      ).detail;
      this.dosConfig = resolveDosRuntimeConfig({
        ...this.dosConfig,
        profile,
        ramMb: ramMb ?? this.dosConfig.ramMb,
      });
      void this.opfs.saveJson(DOS_CONFIG_STORAGE_KEY, this.dosConfig);
      this.workerClient?.setDosProfile(this.dosConfig.profile, this.dosConfig.ramMb);
      this.forwardServerConfig(buildDosServerConfigPayload(this.dosConfig));
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        dosConfig: this.dosConfig,
      });
      void this.refreshStoragePanel();
      const label =
        this.dosConfig.profile === "pcxt8086"
          ? "IBM PC/XT (8086)"
          : this.dosConfig.profile === "pcat286"
            ? "IBM PC/AT (286)"
            : "386DX PC";
      this.toast.show(`${label} · ${this.dosConfig.ramMb} MiB RAM.`, "info", 2400);
    });
    this.root.addEventListener("wmul:dos-video-options-change", (ev) => {
      const { cgaComposite } = (ev as CustomEvent<{ cgaComposite: boolean }>).detail;
      this.dosConfig = resolveDosRuntimeConfig({ ...this.dosConfig, cgaComposite });
      void this.opfs.saveJson(DOS_CONFIG_STORAGE_KEY, this.dosConfig);
      this.workerClient?.setDosVideoOptions(this.dosConfig.cgaComposite);
      this.forwardServerConfig({ dosCgaComposite: this.dosConfig.cgaComposite });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        dosConfig: this.dosConfig,
      });
    });
    this.root.addEventListener("wmul:dos-wasm-jit-change", (ev) => {
      const { enabled } = (ev as CustomEvent<{ enabled: boolean }>).detail;
      this.dosConfig = resolveDosRuntimeConfig({ ...this.dosConfig, useWasmJit: enabled });
      void this.opfs.saveJson(DOS_CONFIG_STORAGE_KEY, this.dosConfig);
      this.workerClient?.setDosUseWasmJit(this.dosConfig.useWasmJit);
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        dosConfig: this.dosConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(
        this.dosConfig.useWasmJit
          ? "MS-DOS experimental WASM JIT enabled."
          : "MS-DOS WASM JIT disabled (interpreter mode).",
        "info",
        2400,
      );
    });
    this.root.addEventListener("wmul:dos-reset-cow-overlay", async (ev) => {
      const { slotId } = (ev as CustomEvent<{ slotId: number }>).detail;
      if (this.dosCow.isReadOnly() || this.readOnlyConflict) {
        this.toast.show("Cannot reset CoW overlay while in Read-Only Lock Conflict mode.", "warn");
        return;
      }
      const hddInfo = this.mountedSlots.get(slotId);
      if (this.dosCow.getActiveOverlayKey()) {
        await this.dosCow.resetPersistedOverlay();
      } else if (hddInfo) {
        await this.opfs.deleteCowOverlay(hddInfo.opfsKey);
      }
      if (hddInfo) {
        hddInfo.dirty = false;
      }
      this.dirtyFloppySlots.delete(slotId);
      this.workerClient?.resetDosCowOverlay(slotId, hddInfo?.name);
      this.toast.show("Reset MS-DOS HDD C: CoW OPFS overlay back to clean base image.", "info", 2800);
      await this.refreshStoragePanel();
    });
    this.root.addEventListener("wmul:dos-disc-swap", (ev) => {
      const { file, files } = (ev as CustomEvent<{ file: File; files?: File[] }>).detail;
      const allFiles = files && files.length > 0 ? files : [file];
      const selection = partitionDroppedMediaFiles(allFiles, "dos");
      if (selection?.kind === "dos-cue-bundle") {
        void this.handleDosCueBundle(selection.cueFile, selection.companionFiles, true);
        return;
      }
      if (file.name.toLowerCase().endsWith(".cue")) {
        void this.handleDosCueBundle(file, [], true);
        return;
      }
      this.currentFile = file;
      if (this.serverConnected && this.serverCore) {
        this.syncServerCanvases("dos");
        void this.serverCore
          .mountDragFile(resolveLocalServerDiscSwapSlot("dos"), file, "dos")
          .then((mode) => {
            this.serverSystemLoaded = true;
            this.hasMountedMedia = true;
            this.currentMediaName = file.name;
            this.mountedSlots.set(DOS_MEDIA_SLOT.CDROM, {
              slotId: DOS_MEDIA_SLOT.CDROM,
              name: file.name,
              sizeBytes: file.size,
              writable: false,
              dirty: false,
              opfsKey: `dos-cdrom-${file.name}`,
            });
            this.pacer.resetClock();
            this.forwardServerConfig(buildDosServerConfigPayload(this.dosConfig));
            this.toolbarEl.update({ mediaName: file.name, serverConnected: true });
            void this.refreshStoragePanel();
            this.toast.show(
              mode === "remote-chunks"
                ? `Swapped MS-DOS CD-ROM '${file.name}' on Local Server via 64 KiB on-demand chunks.`
                : `Swapped MS-DOS CD-ROM '${file.name}' on Local Server (${(file.size / 1024).toFixed(1)} KiB inline).`,
              "info",
              3200,
            );
          })
          .catch((err) => {
            this.toast.show(
              `Local Server MS-DOS CD-ROM swap failed: ${err instanceof Error ? err.message : String(err)}`,
              "error",
            );
          });
        return;
      }
      this.workerClient?.swapDosDiscFile(file);
    });
    this.root.addEventListener("wmul:fmtowns-profile-change", (ev) => {
      const { profile, ramMb } = (
        ev as CustomEvent<{ profile: FmTownsMachineProfile; ramMb?: number }>
      ).detail;
      this.fmtownsConfig = resolveFmTownsRuntimeConfig({
        ...this.fmtownsConfig,
        profile,
        ramMb: ramMb ?? this.fmtownsConfig.ramMb,
      });
      void this.opfs.saveJson(FMTOWNS_CONFIG_STORAGE_KEY, this.fmtownsConfig);
      this.workerClient?.setFmTownsProfile(this.fmtownsConfig.profile, this.fmtownsConfig.ramMb);
      this.forwardServerConfig(buildFmTownsServerConfigPayload(this.fmtownsConfig));
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        fmtownsConfig: this.fmtownsConfig,
      });
      void this.refreshStoragePanel();
      const label =
        this.fmtownsConfig.profile === "fmtowns16"
          ? "FM Towns 16 MHz"
          : this.fmtownsConfig.profile === "fmtowns20"
            ? "FM Towns II UX (20 MHz)"
            : "FM Towns II MX (33 MHz)";
      this.toast.show(`${label} · ${this.fmtownsConfig.ramMb} MiB RAM.`, "info", 2400);
    });
    this.root.addEventListener("wmul:fmtowns-video-options-change", (ev) => {
      const { scanlineMode } = (ev as CustomEvent<{ scanlineMode: FmTownsScanlineMode }>).detail;
      this.fmtownsConfig = resolveFmTownsRuntimeConfig({ ...this.fmtownsConfig, scanlineMode });
      void this.opfs.saveJson(FMTOWNS_CONFIG_STORAGE_KEY, this.fmtownsConfig);
      this.workerClient?.setFmTownsVideoOptions(this.fmtownsConfig.scanlineMode);
      this.forwardServerConfig({ fmtownsScanlineMode: this.fmtownsConfig.scanlineMode });
      const targetShader: BuiltInShaderId =
        this.fmtownsConfig.scanlineMode === "off" ? "nearest-integer" : "lightweight-crt";
      const params: [number, number, number, number] =
        this.fmtownsConfig.scanlineMode === "15khz"
          ? [...FMTOWNS_SCANLINE_15KHZ_PARAMS]
          : this.fmtownsConfig.scanlineMode === "31khz"
            ? [...FMTOWNS_SCANLINE_31KHZ_PARAMS]
            : [0, 0, 0, 0];
      this.activeShaderId = targetShader;
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        shaderId: targetShader,
        params,
        fmtownsConfig: this.fmtownsConfig,
      });
      void this.workerClient?.setBuiltInShader(targetShader, params);
      void this.refreshStoragePanel();
    });
    this.root.addEventListener("wmul:fmtowns-wasm-jit-change", (ev) => {
      const { enabled } = (ev as CustomEvent<{ enabled: boolean }>).detail;
      this.fmtownsConfig = resolveFmTownsRuntimeConfig({
        ...this.fmtownsConfig,
        useWasmJit: enabled,
      });
      void this.opfs.saveJson(FMTOWNS_CONFIG_STORAGE_KEY, this.fmtownsConfig);
      this.workerClient?.setFmTownsUseWasmJit(this.fmtownsConfig.useWasmJit);
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        fmtownsConfig: this.fmtownsConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(
        this.fmtownsConfig.useWasmJit
          ? "FM Towns experimental WASM JIT enabled."
          : "FM Towns WASM JIT disabled (interpreter mode).",
        "info",
        2400,
      );
    });
    this.root.addEventListener("wmul:fmtowns-reset-cow-overlay", async (ev) => {
      const { slotId } = (ev as CustomEvent<{ slotId: number }>).detail;
      if (this.fmtownsCow.isReadOnly() || this.readOnlyConflict) {
        this.toast.show("Cannot reset CoW overlay while in Read-Only Lock Conflict mode.", "warn");
        return;
      }
      const hddInfo = this.mountedSlots.get(slotId);
      if (this.fmtownsCow.getActiveOverlayKey()) {
        await this.fmtownsCow.resetPersistedOverlay();
      } else if (hddInfo) {
        await this.opfs.deleteCowOverlay(hddInfo.opfsKey);
      }
      if (hddInfo) {
        hddInfo.dirty = false;
      }
      this.dirtyFloppySlots.delete(slotId);
      this.workerClient?.resetFmTownsCowOverlay(slotId, hddInfo?.name);
      this.toast.show("Reset FM Towns SCSI HDD0 CoW OPFS overlay back to clean base image.", "info", 2800);
      await this.refreshStoragePanel();
    });
    this.root.addEventListener("wmul:fmtowns-disc-swap", (ev) => {
      const { file, files } = (ev as CustomEvent<{ file: File; files?: File[] }>).detail;
      const allFiles = files && files.length > 0 ? files : [file];
      const selection = partitionDroppedMediaFiles(allFiles, "fmtowns");
      if (selection?.kind === "fmtowns-cue-bundle") {
        void this.handleFmTownsCueBundle(selection.cueFile, selection.companionFiles, true);
        return;
      }
      if (file.name.toLowerCase().endsWith(".cue")) {
        void this.handleFmTownsCueBundle(file, [], true);
        return;
      }
      this.currentFile = file;
      if (this.serverConnected && this.serverCore) {
        this.syncServerCanvases("fmtowns");
        void this.serverCore
          .mountDragFile(resolveLocalServerDiscSwapSlot("fmtowns"), file, "fmtowns")
          .then((mode) => {
            this.serverSystemLoaded = true;
            this.hasMountedMedia = true;
            this.currentMediaName = file.name;
            this.mountedSlots.set(FMTOWNS_MEDIA_SLOT.CDROM, {
              slotId: FMTOWNS_MEDIA_SLOT.CDROM,
              name: file.name,
              sizeBytes: file.size,
              writable: false,
              dirty: false,
              opfsKey: `fmtowns-cdrom-${file.name}`,
            });
            this.pacer.resetClock();
            this.forwardServerConfig(buildFmTownsServerConfigPayload(this.fmtownsConfig));
            this.toolbarEl.update({ mediaName: file.name, serverConnected: true });
            void this.refreshStoragePanel();
            this.toast.show(
              mode === "remote-chunks"
                ? `Swapped FM Towns CD-ROM '${file.name}' on Local Server via 64 KiB on-demand chunks.`
                : `Swapped FM Towns CD-ROM '${file.name}' on Local Server (${(file.size / 1024).toFixed(1)} KiB inline).`,
              "info",
              3200,
            );
          })
          .catch((err) => {
            this.toast.show(
              `Local Server FM Towns CD-ROM swap failed: ${err instanceof Error ? err.message : String(err)}`,
              "error",
            );
          });
        return;
      }
      this.workerClient?.swapFmTownsDiscFile(file);
    });
    this.root.addEventListener("wmul:mcd-region-change", (ev) => {
      const { region } = (ev as CustomEvent<{ region: McdRegion }>).detail;
      this.mcdConfig = resolveMcdRuntimeConfig({ ...this.mcdConfig, region });
      void this.opfs.saveJson(MCD_CONFIG_STORAGE_KEY, this.mcdConfig);
      this.workerClient?.setMcdRegion(this.mcdConfig.region);
      this.forwardServerConfig({ mcdRegion: this.mcdConfig.region });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        mcdConfig: this.mcdConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(`Mega-CD region set to ${this.mcdConfig.region.toUpperCase()}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:mcd-pad-mode-change", (ev) => {
      const { mode } = (ev as CustomEvent<{ mode: McdPadMode }>).detail;
      this.mcdConfig = resolveMcdRuntimeConfig({ ...this.mcdConfig, padMode: mode });
      void this.opfs.saveJson(MCD_CONFIG_STORAGE_KEY, this.mcdConfig);
      this.workerClient?.setMcdPadMode(this.mcdConfig.padMode);
      this.forwardServerConfig({ mcdPadMode: this.mcdConfig.padMode });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        mcdConfig: this.mcdConfig,
      });
      this.rebuildVirtualPad();
      this.refreshInputPanel();
      void this.refreshStoragePanel();
      this.toast.show(
        `Mega-CD controller set to ${this.mcdConfig.padMode === "6button" ? "6-Button Pad" : "3-Button Pad"}.`,
        "info",
        2200,
      );
    });
    this.root.addEventListener("wmul:mcd-video-options-change", (ev) => {
      const { options } = (ev as CustomEvent<{ options: McdVideoOptions }>).detail;
      this.mcdConfig = resolveMcdRuntimeConfig({
        ...this.mcdConfig,
        videoOptions: options,
      });
      this.calibration = {
        ...this.calibration,
        deinterlace: this.mcdConfig.videoOptions.deinterlace,
      };
      void this.opfs.saveJson(MCD_CONFIG_STORAGE_KEY, this.mcdConfig);
      void this.opfs.saveJson(`calibration-${this.systemSlug}`, this.calibration);
      this.workerClient?.setMcdVideoOptions(this.mcdConfig.videoOptions);
      this.workerClient?.setCalibration(this.calibration);
      this.forwardServerConfig({
        mcdDeinterlace: this.mcdConfig.videoOptions.deinterlace,
        mcdCompositeBlend: this.mcdConfig.videoOptions.compositeBlend,
      });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        calibration: this.calibration,
        mcdConfig: this.mcdConfig,
      });
    });
    this.root.addEventListener("wmul:mcd-bram-cart-change", async (ev) => {
      const { enabled } = (ev as CustomEvent<{ enabled: boolean }>).detail;
      this.mcdConfig = resolveMcdRuntimeConfig({ ...this.mcdConfig, bramCartEnabled: enabled });
      void this.opfs.saveJson(MCD_CONFIG_STORAGE_KEY, this.mcdConfig);
      this.workerClient?.setMcdBramCartEnabled(this.mcdConfig.bramCartEnabled);
      this.forwardServerConfig({ mcdBramCartEnabled: this.mcdConfig.bramCartEnabled });
      if (this.mcdConfig.bramCartEnabled) {
        const savedCart = await this.opfs.readBytes("saves", mcdCartBramFilename());
        if (savedCart) {
          this.workerClient?.mountMediaBytes(
            MCD_MEDIA_SLOT.BRAM_CART,
            mcdCartBramFilename(),
            savedCart,
            true,
          );
        }
      }
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        mcdConfig: this.mcdConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(
        this.mcdConfig.bramCartEnabled
          ? "Mega-CD 128 KiB BRAM Cartridge enabled."
          : "Mega-CD 128 KiB BRAM Cartridge disabled.",
        "info",
        2400,
      );
    });
    this.root.addEventListener("wmul:mcd-disc-swap", (ev) => {
      const { file, files } = (ev as CustomEvent<{ file: File; files?: File[] }>).detail;
      const allFiles = files && files.length > 0 ? files : [file];
      const selection = partitionDroppedMediaFiles(allFiles, "mcd");
      if (selection?.kind === "mcd-cue-bundle") {
        void this.handleMcdCueBundle(selection.cueFile, selection.companionFiles, true);
        return;
      }
      if (file.name.toLowerCase().endsWith(".cue")) {
        void this.handleMcdCueBundle(file, [], true);
        return;
      }
      this.currentFile = file;
      if (this.serverConnected && this.serverCore) {
        this.syncServerCanvases("mcd");
        void this.serverCore
          .mountDragFile(resolveLocalServerDiscSwapSlot("mcd"), file, "mcd")
          .then((mode) => {
            this.serverSystemLoaded = true;
            this.hasMountedMedia = true;
            this.currentMediaName = file.name;
            this.mountedSlots.set(MCD_MEDIA_SLOT.DISC, {
              slotId: MCD_MEDIA_SLOT.DISC,
              name: file.name,
              sizeBytes: file.size,
              writable: false,
              dirty: false,
              opfsKey: `mcd-disc-${file.name}`,
            });
            this.pacer.resetClock();
            this.forwardServerConfig(buildMcdServerConfigPayload(this.mcdConfig));
            this.toolbarEl.update({ mediaName: file.name, serverConnected: true });
            void this.refreshStoragePanel();
            this.toast.show(
              mode === "remote-chunks"
                ? `Swapped Mega-CD disc '${file.name}' on Local Server via 64 KiB on-demand chunks.`
                : `Swapped Mega-CD disc '${file.name}' on Local Server (${(file.size / 1024).toFixed(1)} KiB inline).`,
              "info",
              3200,
            );
          })
          .catch((err) => {
            this.toast.show(
              `Local Server Mega-CD disc swap failed: ${err instanceof Error ? err.message : String(err)}`,
              "error",
            );
          });
        return;
      }
      this.workerClient?.swapMcdDiscFile(file);
    });
    this.root.addEventListener("wmul:c64-region-change", (ev) => {
      const { region } = (ev as CustomEvent<{ region: C64Region }>).detail;
      this.c64Config = resolveC64RuntimeConfig({ ...this.c64Config, region });
      void this.opfs.saveJson(C64_CONFIG_STORAGE_KEY, this.c64Config);
      this.workerClient?.setC64Region(this.c64Config.region);
      this.forwardServerConfig({ c64Region: this.c64Config.region });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        c64Config: this.c64Config,
      });
      void this.refreshStoragePanel();
      this.toast.show(
        `Commodore 64 region set to ${this.c64Config.region === "ntsc" ? "NTSC (6567R8 · 59.83 Hz)" : "PAL (6569 · 50.12 Hz)"}.`,
        "info",
        2200,
      );
    });
    this.root.addEventListener("wmul:c64-sid-change", (ev) => {
      const { sidModel, digiBoost } = (
        ev as CustomEvent<{ sidModel: C64SidModel; digiBoost: boolean }>
      ).detail;
      this.c64Config = resolveC64RuntimeConfig({ ...this.c64Config, sidModel, digiBoost });
      void this.opfs.saveJson(C64_CONFIG_STORAGE_KEY, this.c64Config);
      this.workerClient?.setC64Sid(this.c64Config.sidModel, this.c64Config.digiBoost);
      this.forwardServerConfig({
        c64SidModel: this.c64Config.sidModel,
        c64DigiBoost: this.c64Config.digiBoost,
      });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        c64Config: this.c64Config,
      });
      void this.refreshStoragePanel();
    });
    this.root.addEventListener("wmul:c64-video-options-change", (ev) => {
      const { showBorders } = (ev as CustomEvent<{ showBorders: boolean }>).detail;
      this.c64Config = resolveC64RuntimeConfig({ ...this.c64Config, showBorders });
      void this.opfs.saveJson(C64_CONFIG_STORAGE_KEY, this.c64Config);
      this.workerClient?.setC64VideoOptions(this.c64Config.showBorders);
      this.forwardServerConfig({ c64ShowBorders: this.c64Config.showBorders });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        c64Config: this.c64Config,
      });
    });
    this.root.addEventListener("wmul:c64-joy-swap-change", (ev) => {
      const { joySwap } = (ev as CustomEvent<{ joySwap: boolean }>).detail;
      this.c64Config = resolveC64RuntimeConfig({ ...this.c64Config, joySwap });
      void this.opfs.saveJson(C64_CONFIG_STORAGE_KEY, this.c64Config);
      this.workerClient?.setC64JoySwap(this.c64Config.joySwap);
      this.forwardServerConfig({ c64JoySwap: this.c64Config.joySwap });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        c64Config: this.c64Config,
      });
      this.refreshInputPanel();
      this.toast.show(
        this.c64Config.joySwap
          ? "C64 Joystick Ports Swapped (Port 1 Primary)."
          : "C64 Joystick Port 2 Primary (Default).",
        "info",
        2000,
      );
    });
    this.root.addEventListener("wmul:c64-mouse-1351-change", (ev) => {
      const { enabled } = (ev as CustomEvent<{ enabled: boolean }>).detail;
      this.c64Config = resolveC64RuntimeConfig({ ...this.c64Config, mouse1351: enabled });
      void this.opfs.saveJson(C64_CONFIG_STORAGE_KEY, this.c64Config);
      this.workerClient?.setC64Mouse1351(this.c64Config.mouse1351);
      this.forwardServerConfig({ c64Mouse1351: this.c64Config.mouse1351 });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        c64Config: this.c64Config,
      });
      this.refreshInputPanel();
    });
    this.root.addEventListener("wmul:c64-true-drive-1541-change", (ev) => {
      const { enabled } = (ev as CustomEvent<{ enabled: boolean }>).detail;
      this.c64Config = resolveC64RuntimeConfig({ ...this.c64Config, trueDrive1541: enabled });
      void this.opfs.saveJson(C64_CONFIG_STORAGE_KEY, this.c64Config);
      this.workerClient?.setC64TrueDrive1541(this.c64Config.trueDrive1541);
      this.forwardServerConfig({ c64TrueDrive1541: this.c64Config.trueDrive1541 });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        c64Config: this.c64Config,
      });
      void this.refreshStoragePanel();
      this.toast.show(
        this.c64Config.trueDrive1541
          ? "C64 True 1541 Drive Emulation enabled (cycle-synced IEC)."
          : "C64 Fast HLE 1541 IEC Drive enabled.",
        "info",
        2400,
      );
    });
    this.root.addEventListener("wmul:amiga-model-change", (ev) => {
      const { model, chipRamKb, slowRamKb, fastRamMb } = (
        ev as CustomEvent<{
          model: AmigaModel;
          chipRamKb?: AmigaChipRamKb;
          slowRamKb?: AmigaSlowRamKb;
          fastRamMb?: AmigaFastRamMb;
        }>
      ).detail;
      this.amigaConfig = resolveAmigaRuntimeConfig({
        ...this.amigaConfig,
        model,
        ...(chipRamKb !== undefined ? { chipRamKb } : {}),
        ...(slowRamKb !== undefined ? { slowRamKb } : {}),
        ...(fastRamMb !== undefined ? { fastRamMb } : {}),
      });
      void this.opfs.saveJson(AMIGA_CONFIG_STORAGE_KEY, this.amigaConfig);
      this.workerClient?.setAmigaModel(
        this.amigaConfig.model,
        this.amigaConfig.chipRamKb,
        this.amigaConfig.slowRamKb,
        this.amigaConfig.fastRamMb,
      );
      this.forwardServerConfig(buildAmigaServerConfigPayload(this.amigaConfig));
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        amigaConfig: this.amigaConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(
        `${this.amigaConfig.model === "a1200" ? "Amiga 1200 (AGA)" : "Amiga 500 (OCS/ECS)"} · ${this.amigaConfig.chipRamKb}K Chip / ${this.amigaConfig.slowRamKb}K Slow / ${this.amigaConfig.fastRamMb}M Fast.`,
        "info",
        2400,
      );
    });
    this.root.addEventListener("wmul:amiga-region-change", (ev) => {
      const { region } = (ev as CustomEvent<{ region: AmigaRegion }>).detail;
      this.amigaConfig = resolveAmigaRuntimeConfig({ ...this.amigaConfig, region });
      void this.opfs.saveJson(AMIGA_CONFIG_STORAGE_KEY, this.amigaConfig);
      this.workerClient?.setAmigaRegion(this.amigaConfig.region);
      this.forwardServerConfig({ amigaRegion: this.amigaConfig.region });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        amigaConfig: this.amigaConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(
        `Amiga region set to ${this.amigaConfig.region === "ntsc" ? "NTSC (59.94 Hz)" : "PAL (50.00 Hz)"}.`,
        "info",
        2200,
      );
    });
    this.root.addEventListener("wmul:amiga-video-options-change", (ev) => {
      const { deinterlace } = (ev as CustomEvent<{ deinterlace: AmigaDeinterlaceMode }>).detail;
      this.amigaConfig = resolveAmigaRuntimeConfig({ ...this.amigaConfig, deinterlace });
      this.calibration = {
        ...this.calibration,
        deinterlace: this.amigaConfig.deinterlace,
      };
      void this.opfs.saveJson(AMIGA_CONFIG_STORAGE_KEY, this.amigaConfig);
      void this.opfs.saveJson(`calibration-${this.systemSlug}`, this.calibration);
      this.workerClient?.setAmigaVideoOptions(this.amigaConfig.deinterlace);
      this.workerClient?.setCalibration(this.calibration);
      this.forwardServerConfig({ amigaDeinterlace: this.amigaConfig.deinterlace });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        calibration: this.calibration,
        amigaConfig: this.amigaConfig,
      });
    });
    this.root.addEventListener("wmul:amiga-audio-options-change", (ev) => {
      const { audioFilter, stereoSeparation } = (
        ev as CustomEvent<{ audioFilter: AmigaAudioFilterMode; stereoSeparation: number }>
      ).detail;
      this.amigaConfig = resolveAmigaRuntimeConfig({
        ...this.amigaConfig,
        audioFilter,
        stereoSeparation,
      });
      void this.opfs.saveJson(AMIGA_CONFIG_STORAGE_KEY, this.amigaConfig);
      this.workerClient?.setAmigaAudioOptions(
        this.amigaConfig.audioFilter,
        this.amigaConfig.stereoSeparation,
      );
      this.forwardServerConfig({
        amigaAudioFilter: this.amigaConfig.audioFilter,
        amigaStereoSep: this.amigaConfig.stereoSeparation,
      });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        amigaConfig: this.amigaConfig,
      });
    });
    this.root.addEventListener("wmul:amiga-floppy-turbo-change", (ev) => {
      const { enabled } = (ev as CustomEvent<{ enabled: boolean }>).detail;
      this.amigaConfig = resolveAmigaRuntimeConfig({ ...this.amigaConfig, floppyTurbo: enabled });
      void this.opfs.saveJson(AMIGA_CONFIG_STORAGE_KEY, this.amigaConfig);
      this.workerClient?.setAmigaFloppyTurbo(this.amigaConfig.floppyTurbo);
      this.forwardServerConfig({ amigaFloppyTurbo: this.amigaConfig.floppyTurbo });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        amigaConfig: this.amigaConfig,
      });
      void this.refreshStoragePanel();
    });
    this.root.addEventListener("wmul:amiga-cd32-pad-change", (ev) => {
      const { enabled } = (ev as CustomEvent<{ enabled: boolean }>).detail;
      this.amigaConfig = resolveAmigaRuntimeConfig({ ...this.amigaConfig, cd32Pad: enabled });
      void this.opfs.saveJson(AMIGA_CONFIG_STORAGE_KEY, this.amigaConfig);
      this.workerClient?.setAmigaCd32Pad(this.amigaConfig.cd32Pad);
      this.forwardServerConfig({ amigaCd32Pad: this.amigaConfig.cd32Pad });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        amigaConfig: this.amigaConfig,
      });
      this.rebuildVirtualPad();
      this.refreshInputPanel();
    });
    this.root.addEventListener("wmul:coleco-region-change", (ev) => {
      const { region } = (ev as CustomEvent<{ region: ColecoRegion }>).detail;
      this.colecoConfig = resolveColecoRuntimeConfig({ ...this.colecoConfig, region });
      void this.opfs.saveJson(COLECO_CONFIG_STORAGE_KEY, this.colecoConfig);
      this.workerClient?.setColecoRegion(this.colecoConfig.region);
      this.forwardServerConfig({ colecoRegion: this.colecoConfig.region });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        colecoConfig: this.colecoConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(
        `ColecoVision region set to ${this.colecoConfig.region === "pal" ? "PAL (TMS9929A · 49.70 Hz)" : "NTSC (TMS9928A · 59.92 Hz)"}.`,
        "info",
        2200,
      );
    });
    this.root.addEventListener("wmul:coleco-sgm-change", (ev) => {
      const { sgm } = (ev as CustomEvent<{ sgm: boolean }>).detail;
      this.colecoConfig = resolveColecoRuntimeConfig({ ...this.colecoConfig, sgm });
      void this.opfs.saveJson(COLECO_CONFIG_STORAGE_KEY, this.colecoConfig);
      this.workerClient?.setColecoSgm(this.colecoConfig.sgm);
      this.forwardServerConfig({ colecoSgm: this.colecoConfig.sgm });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        colecoConfig: this.colecoConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(
        this.colecoConfig.sgm
          ? "ColecoVision Super Game Module enabled (32 KiB RAM + AY-3-8910)."
          : "ColecoVision Super Game Module disabled (Standard 1 KiB RAM).",
        "info",
        2400,
      );
    });
    this.root.addEventListener("wmul:coleco-video-options-change", (ev) => {
      const { spriteLimit, overscanBorder } = (
        ev as CustomEvent<{ spriteLimit: boolean; overscanBorder: boolean }>
      ).detail;
      this.colecoConfig = resolveColecoRuntimeConfig({
        ...this.colecoConfig,
        spriteLimit,
        overscanBorder,
      });
      void this.opfs.saveJson(COLECO_CONFIG_STORAGE_KEY, this.colecoConfig);
      this.workerClient?.setColecoVideoOptions(
        this.colecoConfig.spriteLimit,
        this.colecoConfig.overscanBorder,
      );
      this.forwardServerConfig({
        colecoSpriteLimit: this.colecoConfig.spriteLimit,
        colecoOverscanBorder: this.colecoConfig.overscanBorder,
      });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        colecoConfig: this.colecoConfig,
      });
    });
    this.root.addEventListener("wmul:coleco-bios-mode-change", (ev) => {
      const { biosMode } = (ev as CustomEvent<{ biosMode: ColecoBiosMode }>).detail;
      this.colecoConfig = resolveColecoRuntimeConfig({ ...this.colecoConfig, biosMode });
      void this.opfs.saveJson(COLECO_CONFIG_STORAGE_KEY, this.colecoConfig);
      this.workerClient?.setColecoBiosMode(this.colecoConfig.biosMode);
      this.forwardServerConfig({ colecoBiosMode: this.colecoConfig.biosMode });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        colecoConfig: this.colecoConfig,
      });
    });
    this.root.addEventListener("wmul:coleco-controller-change", (ev) => {
      const { controller } = (ev as CustomEvent<{ controller: ColecoControllerMode }>).detail;
      this.colecoConfig = resolveColecoRuntimeConfig({ ...this.colecoConfig, controller });
      void this.opfs.saveJson(COLECO_CONFIG_STORAGE_KEY, this.colecoConfig);
      this.workerClient?.setColecoController(this.colecoConfig.controller);
      this.forwardServerConfig({ colecoController: this.colecoConfig.controller });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        colecoConfig: this.colecoConfig,
      });
      this.rebuildVirtualPad();
      this.refreshInputPanel();
    });
    this.root.addEventListener("wmul:atari-model-change", (ev) => {
      const { model } = (ev as CustomEvent<{ model: AtariModel }>).detail;
      this.atariConfig = resolveAtariRuntimeConfig({ ...this.atariConfig, model });
      void this.opfs.saveJson(ATARI_CONFIG_STORAGE_KEY, this.atariConfig);
      this.workerClient?.setAtariModel(this.atariConfig.model);
      this.forwardServerConfig({ atariModel: this.atariConfig.model });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        atariConfig: this.atariConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(
        `Atari console model set to ${
          this.atariConfig.model === "atari7800"
            ? "Atari 7800 (ProSystem)"
            : this.atariConfig.model === "atari2600"
              ? "Atari 2600 (VCS)"
              : "Auto (.a26 / .a78)"
        }.`,
        "info",
        2200,
      );
    });
    this.root.addEventListener("wmul:atari-region-change", (ev) => {
      const { region } = (ev as CustomEvent<{ region: AtariRegion }>).detail;
      this.atariConfig = resolveAtariRuntimeConfig({ ...this.atariConfig, region });
      void this.opfs.saveJson(ATARI_CONFIG_STORAGE_KEY, this.atariConfig);
      this.workerClient?.setAtariRegion(this.atariConfig.region);
      this.forwardServerConfig({ atariRegion: this.atariConfig.region });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        atariConfig: this.atariConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(
        `Atari region set to ${this.atariConfig.region === "pal" ? "PAL (50.00 Hz)" : "NTSC (59.94 Hz)"}.`,
        "info",
        2200,
      );
    });
    this.root.addEventListener("wmul:atari-video-options-change", (ev) => {
      const { phosphorBlend, artifactColors } = (
        ev as CustomEvent<{ phosphorBlend: boolean; artifactColors: boolean }>
      ).detail;
      this.atariConfig = resolveAtariRuntimeConfig({
        ...this.atariConfig,
        phosphorBlend,
        artifactColors,
      });
      void this.opfs.saveJson(ATARI_CONFIG_STORAGE_KEY, this.atariConfig);
      this.workerClient?.setAtariVideoOptions(
        this.atariConfig.phosphorBlend,
        this.atariConfig.artifactColors,
      );
      this.forwardServerConfig({
        atariPhosphorBlend: this.atariConfig.phosphorBlend,
        atariArtifactColors: this.atariConfig.artifactColors,
      });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        atariConfig: this.atariConfig,
      });
    });
    this.root.addEventListener("wmul:atari-controller-change", (ev) => {
      const { controller } = (ev as CustomEvent<{ controller: AtariControllerMode }>).detail;
      this.atariConfig = resolveAtariRuntimeConfig({ ...this.atariConfig, controller });
      void this.opfs.saveJson(ATARI_CONFIG_STORAGE_KEY, this.atariConfig);
      this.workerClient?.setAtariController(this.atariConfig.controller);
      this.forwardServerConfig({ atariController: this.atariConfig.controller });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        atariConfig: this.atariConfig,
      });
      this.rebuildVirtualPad();
      this.refreshInputPanel();
    });
    this.root.addEventListener("wmul:atari-pokey-change", (ev) => {
      const { pokey } = (ev as CustomEvent<{ pokey: AtariPokeyMode }>).detail;
      this.atariConfig = resolveAtariRuntimeConfig({ ...this.atariConfig, pokey });
      void this.opfs.saveJson(ATARI_CONFIG_STORAGE_KEY, this.atariConfig);
      this.workerClient?.setAtariPokey(this.atariConfig.pokey);
      this.forwardServerConfig({ atariPokey: this.atariConfig.pokey });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        atariConfig: this.atariConfig,
      });
    });
    this.root.addEventListener("wmul:atari-hsc-change", (ev) => {
      const { enabled } = (ev as CustomEvent<{ enabled: boolean }>).detail;
      this.atariConfig = resolveAtariRuntimeConfig({ ...this.atariConfig, hscEnabled: enabled });
      void this.opfs.saveJson(ATARI_CONFIG_STORAGE_KEY, this.atariConfig);
      this.workerClient?.setAtariHscEnabled(this.atariConfig.hscEnabled);
      this.forwardServerConfig({ atariHsc: this.atariConfig.hscEnabled });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        atariConfig: this.atariConfig,
      });
      void this.refreshStoragePanel();
    });
    this.root.addEventListener("wmul:atari-switches-change", (ev) => {
      const { switches } = (ev as CustomEvent<{ switches: AtariConsoleSwitches }>).detail;
      this.input.setAtariConsoleSwitches(switches);
      this.refreshInputPanel();
    });
    this.root.addEventListener("wmul:atari-momentary-switch", (ev) => {
      const { switchName, pressed } = (
        ev as CustomEvent<{ switchName: "reset" | "select" | "pause7800"; pressed: boolean }>
      ).detail;
      this.input.setAtariMomentarySwitch(switchName, pressed);
    });
    this.root.addEventListener("wmul:lynx-model-change", (ev) => {
      const { model } = (ev as CustomEvent<{ model: LynxModel }>).detail;
      this.lynxConfig = resolveLynxRuntimeConfig({ ...this.lynxConfig, model });
      void this.opfs.saveJson(LYNX_CONFIG_STORAGE_KEY, this.lynxConfig);
      this.workerClient?.setLynxModel(this.lynxConfig.model);
      this.forwardServerConfig({ lynxModel: this.lynxConfig.model });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        lynxConfig: this.lynxConfig,
      });
      void this.refreshStoragePanel();
      this.toast.show(
        `Atari Lynx model set to ${this.lynxConfig.model === "lynx1" ? "Lynx I (Mono)" : "Lynx II (Stereo)"}.`,
        "info",
        2200,
      );
    });
    this.root.addEventListener("wmul:lynx-orientation-change", (ev) => {
      const { orientation, autoRotateControls } = (
        ev as CustomEvent<{ orientation: LynxOrientation; autoRotateControls?: boolean }>
      ).detail;
      this.lynxConfig = resolveLynxRuntimeConfig({
        ...this.lynxConfig,
        orientation,
        ...(autoRotateControls !== undefined ? { autoRotateControls } : {}),
      });
      if (this.lynxConfig.orientation !== "auto") {
        this.lynxActiveOrientation = this.lynxConfig.orientation;
      } else if (this.serverConnected) {
        this.lynxActiveOrientation = resolveLynxEffectiveOrientation(
          "auto",
          this.lynxCartHeaderOrientation,
        );
      }
      void this.opfs.saveJson(LYNX_CONFIG_STORAGE_KEY, this.lynxConfig);
      this.workerClient?.setLynxOrientation(
        this.lynxConfig.orientation,
        this.lynxConfig.autoRotateControls,
      );
      this.forwardServerConfig({
        lynxOrientation: this.lynxConfig.orientation,
        lynxAutoRotateControls: this.lynxConfig.autoRotateControls,
      });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        lynxConfig: this.lynxConfig,
      });
      this.rebuildVirtualPad();
      this.refreshInputPanel();
      void this.refreshStoragePanel();
    });
    this.root.addEventListener("wmul:lynx-rotate-cycle", () => {
      const next = cycleLynxOrientation(
        this.lynxConfig.orientation === "auto"
          ? this.lynxActiveOrientation
          : this.lynxConfig.orientation,
      );
      this.lynxConfig = resolveLynxRuntimeConfig({ ...this.lynxConfig, orientation: next });
      this.lynxActiveOrientation = next;
      void this.opfs.saveJson(LYNX_CONFIG_STORAGE_KEY, this.lynxConfig);
      this.workerClient?.setLynxOrientation(
        this.lynxConfig.orientation,
        this.lynxConfig.autoRotateControls,
      );
      this.forwardServerConfig({
        lynxOrientation: this.lynxConfig.orientation,
        lynxAutoRotateControls: this.lynxConfig.autoRotateControls,
      });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        lynxConfig: this.lynxConfig,
      });
      this.rebuildVirtualPad();
      this.refreshInputPanel();
      void this.refreshStoragePanel();
      this.toast.show(
        `Atari Lynx TATE orientation: ${
          next === "left-90"
            ? "Left 90° Vertical (102×160)"
            : next === "right-90"
              ? "Right 90° Vertical (102×160)"
              : "Normal Landscape (160×102)"
        }.`,
        "info",
        2000,
      );
    });
    this.root.addEventListener("wmul:lynx-video-options-change", (ev) => {
      const { lcdColorCorrection, lcdGrid } = (
        ev as CustomEvent<{ lcdColorCorrection: boolean; lcdGrid: boolean }>
      ).detail;
      this.lynxConfig = resolveLynxRuntimeConfig({
        ...this.lynxConfig,
        lcdColorCorrection,
        lcdGrid,
      });
      void this.opfs.saveJson(LYNX_CONFIG_STORAGE_KEY, this.lynxConfig);
      this.workerClient?.setLynxVideoOptions(
        this.lynxConfig.lcdColorCorrection,
        this.lynxConfig.lcdGrid,
      );
      this.forwardServerConfig({
        lynxLcdColorCorrection: this.lynxConfig.lcdColorCorrection,
        lynxLcdGrid: this.lynxConfig.lcdGrid,
      });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        lynxConfig: this.lynxConfig,
      });
    });
    this.root.addEventListener("wmul:lynx-bios-mode-change", (ev) => {
      const { biosMode } = (ev as CustomEvent<{ biosMode: LynxBiosMode }>).detail;
      this.lynxConfig = resolveLynxRuntimeConfig({ ...this.lynxConfig, biosMode });
      void this.opfs.saveJson(LYNX_CONFIG_STORAGE_KEY, this.lynxConfig);
      this.workerClient?.setLynxBiosMode(this.lynxConfig.biosMode);
      this.forwardServerConfig({ lynxBiosMode: this.lynxConfig.biosMode });
      this.displayPanelEl.update({
        systemSlug: this.systemSlug,
        lynxConfig: this.lynxConfig,
      });
    });
    this.root.addEventListener("wmul:amiga-reset-cow-overlay", async (ev) => {
      const { slotId } = (ev as CustomEvent<{ slotId: number }>).detail;
      if (this.amigaCow.isReadOnly() || this.readOnlyConflict) {
        this.toast.show("Cannot reset CoW overlay while in Read-Only Lock Conflict mode.", "warn");
        return;
      }
      const hddInfo = this.mountedSlots.get(slotId);
      if (this.amigaCow.getActiveOverlayKey()) {
        await this.amigaCow.resetPersistedOverlay();
      } else if (hddInfo) {
        await this.opfs.deleteCowOverlay(hddInfo.opfsKey);
      }
      if (hddInfo) {
        hddInfo.dirty = false;
      }
      this.dirtyFloppySlots.delete(slotId);
      this.workerClient?.resetAmigaCowOverlay(slotId, hddInfo?.name);
      this.toast.show("Reset Amiga HDF0 CoW OPFS overlay back to clean base image.", "info", 2800);
      await this.refreshStoragePanel();
    });
    this.root.addEventListener("wmul:x68k-cow-flush", async () => {
      const flushed = await this.x68kCow.flushNow("manual-save");
      this.toast.show(
        flushed
          ? "Flushed X68000 CoW HDD overlay (WCOV) to OPFS."
          : "CoW HDD overlay is clean or in Read-Only mode.",
        "info",
        2400,
      );
      await this.refreshStoragePanel();
    });
    this.root.addEventListener("wmul:x68k-cow-reset", async () => {
      if (!this.workerClient) return;
      if (this.x68kCow.isReadOnly() || this.readOnlyConflict) {
        this.toast.show("Cannot reset CoW overlay while in Read-Only Lock Conflict mode.", "warn");
        return;
      }
      this.x68kCowStats = await this.workerClient.resetX68kCowOverlay();
      await this.x68kCow.resetPersistedOverlay();
      await this.refreshStoragePanel();
      this.toast.show("Reset X68000 CoW HDD overlay (base image untouched).", "info", 2800);
    });
    this.root.addEventListener("wmul:auto-frameskip-change", (ev) => {
      const enabled = (ev as CustomEvent<{ enabled: boolean }>).detail.enabled;
      this.pacer.updateConfig({ autoFrameskip: enabled });
    });
    this.root.addEventListener("wmul:palette-upload", (ev) => {
      const { filename, bytes } = (ev as CustomEvent<{ filename: string; bytes: Uint8Array }>).detail;
      try {
        const rgb192 = parsePalFile(bytes);
        this.workerClient?.setPalette(rgb192);
        this.displayPanelEl.update({ paletteName: filename });
        this.toast.show(`Loaded palette '${filename}'.`, "info");
      } catch (err) {
        this.toast.show(err instanceof Error ? err.message : String(err), "warn");
      }
    });
    this.root.addEventListener("wmul:palette-reset", () => {
      this.workerClient?.setPalette(null);
      this.displayPanelEl.update({ paletteName: "Built-in NTSC YIQ" });
      this.toast.show("Restored mathematical NTSC YIQ palette.", "info");
    });

    // Input mapper events
    this.root.addEventListener("wmul:rebind-key", (ev) => {
      const { portId, button, code } = (
        ev as CustomEvent<{ portId: number; button: string; code: string }>
      ).detail;
      this.input.rebindKey(portId, button, code);
      void this.opfs.saveJson(`keys-${this.systemSlug}`, this.input.getBindings());
      this.refreshInputPanel();
    });
    this.root.addEventListener("wmul:reset-bindings", () => {
      this.input.resetBindings();
      void this.opfs.saveJson(`keys-${this.systemSlug}`, this.input.getBindings());
      this.refreshInputPanel();
    });
    this.root.addEventListener("wmul:deadzone-change", (ev) => {
      const deadzone = (ev as CustomEvent<{ deadzone: number }>).detail.deadzone;
      this.input.setAnalogDeadzone(deadzone);
      void this.opfs.saveJson(`keys-${this.systemSlug}`, this.input.getBindings());
      if (this.systemSlug === "psp") {
        this.pspConfig = { ...this.pspConfig, analogDeadzone: deadzone };
        void this.opfs.saveJson(PSP_CONFIG_STORAGE_KEY, this.pspConfig);
      }
      this.refreshInputPanel();
    });
    this.root.addEventListener("wmul:circularity-clamp-change", (ev) => {
      const enabled = (ev as CustomEvent<{ enabled: boolean }>).detail.enabled;
      this.input.setAnalogCircularityClamp(enabled);
      void this.opfs.saveJson(`keys-${this.systemSlug}`, this.input.getBindings());
      if (this.systemSlug === "psp") {
        this.pspConfig = { ...this.pspConfig, analogCircularityClamp: enabled };
        void this.opfs.saveJson(PSP_CONFIG_STORAGE_KEY, this.pspConfig);
      }
      this.refreshInputPanel();
    });
    this.root.addEventListener("wmul:rebind-analog-key", (ev) => {
      const { direction, code } = (
        ev as CustomEvent<{ direction: keyof AnalogKeyBindings; code: string }>
      ).detail;
      this.input.rebindAnalogKey(direction, code);
      void this.opfs.saveJson(`keys-${this.systemSlug}`, this.input.getBindings());
      this.refreshInputPanel();
    });
    this.root.addEventListener("wmul:vpad-set", (ev) => {
      this.setVirtualPadVisible((ev as CustomEvent<{ visible: boolean }>).detail.visible);
    });
    this.root.addEventListener("wmul:kbd-layout-change", (ev) => {
      const { layout } = (ev as CustomEvent<{ layout: KeyboardLayoutId }>).detail;
      this.input.setKeyboardLayout(layout);
      void this.opfs.saveJson(`keys-${this.systemSlug}`, this.input.getBindings());
      this.toast.show(`Keyboard layout switched to ${layout}.`, "info", 2000);
    });
    this.root.addEventListener("wmul:kbd-capture-toggle", (ev) => {
      const { enabled } = (ev as CustomEvent<{ enabled: boolean }>).detail;
      this.input.setKeyboardCapture(enabled);
      const targetName =
        this.systemSlug === "pc98"
          ? "PC-98"
          : this.systemSlug === "pc88"
            ? "PC-8801"
            : this.systemSlug === "x68k"
              ? "X68000"
              : this.systemSlug === "dos"
                ? "MS-DOS"
                : this.systemSlug === "fmtowns"
                  ? "FM Towns"
                  : this.systemSlug === "c64"
                    ? "Commodore 64"
                    : this.systemSlug === "amiga"
                      ? "Amiga"
                      : "MSX";
      const releaseHint = getKeyboardCaptureReleaseHint(this.systemSlug);
      this.toast.show(
        enabled
          ? `Keyboard Capture ON — typing routed to ${targetName} matrix (press ${releaseHint} to release).`
          : "Keyboard Capture OFF.",
        "info",
        2600,
      );
    });
    this.root.addEventListener("wmul:mouse-lock-toggle", (ev) => {
      const { lock } = (ev as CustomEvent<{ lock: boolean }>).detail;
      this.toggleMousePointerLock(lock);
    });

    // MSX Machine Profile, Expansion Audio, Multi-Slot Media & Cassette events
    this.root.addEventListener("wmul:msx-profile-change", (ev) => {
      const { profile, region } = (
        ev as CustomEvent<{ profile: MsxMachineProfile; region: MsxRegion }>
      ).detail;
      this.msxProfile = { profile, region };
      void this.opfs.saveJson("msx-profile", this.msxProfile);
      this.workerClient?.setMsxProfile(profile, region);
      this.workerClient?.setMsxExpansionAudio(
        this.msxExpansionAudio.msxAudio,
        this.msxExpansionAudio.moonsound,
      );
      if (profile === "korean-msx2" || profile === "korean-msx2plus") {
        this.input.setKeyboardLayout("korean-2bulsik");
        void this.opfs.saveJson(`keys-${this.systemSlug}`, this.input.getBindings());
      }
      this.toast.show(`MSX profile set to ${profile} (${region.toUpperCase()}).`, "info", 2600);
    });
    this.root.addEventListener("wmul:msx-expansion-audio-change", (ev) => {
      const { msxAudio, moonsound } = (
        ev as CustomEvent<MsxExpansionAudioConfig>
      ).detail;
      const prev = this.msxExpansionAudio;
      this.msxExpansionAudio = {
        msxAudio: Boolean(msxAudio),
        moonsound: Boolean(moonsound),
      };
      this.hasSavedMsxExpansionAudio = true;
      void this.opfs.saveJson(MSX_EXPANSION_AUDIO_STORAGE_KEY, this.msxExpansionAudio);
      this.workerClient?.setMsxExpansionAudio(
        this.msxExpansionAudio.msxAudio,
        this.msxExpansionAudio.moonsound,
      );
      if (prev.msxAudio !== this.msxExpansionAudio.msxAudio) {
        this.toast.show(
          this.msxExpansionAudio.msxAudio
            ? "MSX-AUDIO (Y8950 FM + ADPCM) enabled."
            : "MSX-AUDIO (Y8950) disabled.",
          "info",
          2600,
        );
      } else if (prev.moonsound !== this.msxExpansionAudio.moonsound) {
        this.toast.show(
          this.msxExpansionAudio.moonsound
            ? this.opl4WavebankLoaded
              ? "MoonSound (OPL4 FM + 24ch PCM wavebank) enabled."
              : "MoonSound enabled: OPL4 FM/OPL3 + 512 KiB PCM SRAM active (add opl4_wavebank for ROM wavetable)."
            : "MoonSound (OPL4) disabled.",
          "info",
          3200,
        );
      }
      void this.refreshStoragePanel();
    });
    this.root.addEventListener("wmul:slot-upload", (ev) => {
      const { slotId, file, files } = (
        ev as CustomEvent<{ slotId: number; file: File; files?: File[] }>
      ).detail;
      const allFiles = files && files.length > 0 ? files : [file];
      const selection = partitionDroppedMediaFiles(allFiles, this.systemSlug);
      if (
        this.systemSlug === "dc" &&
        slotId === DC_MEDIA_SLOT.DISC &&
        selection?.kind === "dc-gdi-bundle"
      ) {
        void this.handleDcGdiBundle(
          selection.gdiFile,
          selection.companionFiles,
          this.mountedSlots.has(DC_MEDIA_SLOT.DISC),
        );
        return;
      }
      if (
        this.systemSlug === "saturn" &&
        slotId === SATURN_MEDIA_SLOT.DISC &&
        selection?.kind === "saturn-cue-bundle"
      ) {
        void this.handleSaturnCueBundle(
          selection.cueFile,
          selection.companionFiles,
          this.mountedSlots.has(SATURN_MEDIA_SLOT.DISC),
        );
        return;
      }
      if (
        this.systemSlug === "dos" &&
        slotId === DOS_MEDIA_SLOT.CDROM &&
        selection?.kind === "dos-cue-bundle"
      ) {
        void this.handleDosCueBundle(
          selection.cueFile,
          selection.companionFiles,
          this.mountedSlots.has(DOS_MEDIA_SLOT.CDROM),
        );
        return;
      }
      if (
        this.systemSlug === "fmtowns" &&
        slotId === FMTOWNS_MEDIA_SLOT.CDROM &&
        selection?.kind === "fmtowns-cue-bundle"
      ) {
        void this.handleFmTownsCueBundle(
          selection.cueFile,
          selection.companionFiles,
          this.mountedSlots.has(FMTOWNS_MEDIA_SLOT.CDROM),
        );
        return;
      }
      if (
        this.systemSlug === "mcd" &&
        slotId === MCD_MEDIA_SLOT.DISC &&
        selection?.kind === "mcd-cue-bundle"
      ) {
        void this.handleMcdCueBundle(
          selection.cueFile,
          selection.companionFiles,
          this.mountedSlots.has(MCD_MEDIA_SLOT.DISC),
        );
        return;
      }
      if (
        this.systemSlug === "neogeo" &&
        slotId === NEOGEO_MEDIA_SLOT.CART &&
        selection?.kind === "neogeo-rom-bundle"
      ) {
        void (async () => {
          await this.handleArcadeRomBundle("neogeo", selection.files);
          for (const saveFile of selection.companionSaveFiles ?? []) {
            await this.handleDroppedOrSelectedFile(saveFile);
          }
        })();
        return;
      }
      if (
        this.systemSlug === "cps" &&
        slotId === CPS_MEDIA_SLOT.ROMSET &&
        selection?.kind === "cps-rom-bundle"
      ) {
        void (async () => {
          await this.handleArcadeRomBundle("cps", selection.files);
          for (const saveFile of selection.companionSaveFiles ?? []) {
            await this.handleDroppedOrSelectedFile(saveFile);
          }
        })();
        return;
      }
      const primaryFile = selection?.kind === "single" ? selection.file : file;
      const extraSaves = selection?.kind === "single" ? selection.companionSaveFiles : undefined;
      if (extraSaves && extraSaves.length > 0) {
        void (async () => {
          await this.mountFileIntoSlot(slotId, primaryFile);
          for (const saveFile of extraSaves) {
            await this.handleDroppedOrSelectedFile(saveFile);
          }
        })();
        return;
      }
      void this.mountFileIntoSlot(slotId, primaryFile);
    });
    this.root.addEventListener("wmul:slot-eject", (ev) => {
      const { slotId } = (ev as CustomEvent<{ slotId: number }>).detail;
      void this.ejectMediaSlot(slotId);
    });
    this.root.addEventListener("wmul:slot-export", (ev) => {
      const { slotId } = (ev as CustomEvent<{ slotId: number }>).detail;
      void this.exportMediaSlot(slotId);
    });
    this.root.addEventListener("wmul:cassette-control", (ev) => {
      const { action, blockIndex } = (
        ev as CustomEvent<{ action: "rewind" | "fast-forward" | "seek"; blockIndex?: number }>
      ).detail;
      this.workerClient?.cassetteControl(action, blockIndex);
    });
    this.root.addEventListener("wmul:pc88-select-disk", (ev) => {
      const { slotId, diskIndex } = (
        ev as CustomEvent<{ slotId: number; diskIndex: number }>
      ).detail;
      this.workerClient?.selectPc88Disk(slotId, diskIndex);
      const info = this.pc88DiskInfoBySlot.get(slotId);
      const label = formatPc88SubDiskOptionLabel(diskIndex, info?.diskNames[diskIndex]);
      this.toast.show(`Floppy Drive ${slotId + 1} switched to ${label}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:pc98-select-disk", (ev) => {
      const { slotId, diskIndex } = (
        ev as CustomEvent<{ slotId: number; diskIndex: number }>
      ).detail;
      this.workerClient?.selectPc98Disk(slotId, diskIndex);
      const info = this.pc98DiskInfoBySlot.get(slotId);
      const label = formatPc98SubDiskOptionLabel(diskIndex, info?.diskNames[diskIndex]);
      this.toast.show(`Floppy Drive ${slotId + 1} (FDD${slotId}) switched to ${label}.`, "info", 2200);
    });
    this.root.addEventListener("wmul:pc98-reset-cow-overlay", async (ev) => {
      const { slotId } = (ev as CustomEvent<{ slotId: number }>).detail;
      if (this.pc98Cow.isReadOnly() || this.readOnlyConflict) {
        this.toast.show("Cannot reset CoW overlay while in Read-Only Lock Conflict mode.", "warn");
        return;
      }
      const hddInfo = this.mountedSlots.get(slotId);
      if (this.pc98Cow.getActiveOverlayKey()) {
        await this.pc98Cow.resetPersistedOverlay();
      } else if (hddInfo) {
        await this.opfs.deleteCowOverlay(hddInfo.opfsKey);
      }
      if (hddInfo) {
        hddInfo.dirty = false;
      }
      this.dirtyFloppySlots.delete(slotId);
      this.workerClient?.resetPc98CowOverlay(slotId, hddInfo?.name);
      this.toast.show("Reset PC-98 HDD0 CoW OPFS overlay back to clean base image.", "info", 2800);
      await this.refreshStoragePanel();
    });

    // Storage / SaveState / OPFS events
    this.root.addEventListener("wmul:flush-saves", () => {
      void this.flushCtrl.flushNow("manual-save");
      void this.x68kCow.flushNow("manual-save");
      void this.pc98Cow.flushNow("manual-save");
      void this.dosCow.flushNow("manual-save");
      void this.fmtownsCow.flushNow("manual-save");
      void this.amigaCow.flushNow("manual-save");
    });
    this.root.addEventListener("wmul:pin-media", () => void this.pinCurrentMedia());
    this.root.addEventListener("wmul:eject-media", () => void this.ejectCurrentMedia());
    this.root.addEventListener("wmul:pin-mount", (ev) => {
      const { key, name, sizeBytes } = (
        ev as CustomEvent<{ key: string; name: string; sizeBytes?: number }>
      ).detail;
      void this.mountPinnedMediaEntry(key, name, sizeBytes ?? 0);
    });
    this.root.addEventListener("wmul:pin-evict", async (ev) => {
      const { key } = (ev as CustomEvent<{ key: string }>).detail;
      await this.opfs.deleteEntry("pinned", key);
      this.toast.show("Evicted pinned media from OPFS library.", "info");
      await this.refreshStoragePanel();
    });
    this.root.addEventListener("wmul:state-save", (ev) => {
      const { slot } = (ev as CustomEvent<{ slot: number }>).detail;
      void this.saveStateToSlot(slot);
    });
    this.root.addEventListener("wmul:state-load", (ev) => {
      const { slot } = (ev as CustomEvent<{ slot: number }>).detail;
      void this.loadStateFromSlot(slot);
    });
    this.root.addEventListener("wmul:state-export", async (ev) => {
      const { slot } = (ev as CustomEvent<{ slot: number }>).detail;
      const bytes = await this.opfs.readBytes("states", `${this.currentMediaKey}-slot${slot}.wstate`);
      if (bytes) {
        triggerDownload(`${this.currentMediaKey}-slot${slot}.wstate`, bytes);
      }
    });
    this.root.addEventListener("wmul:state-import", async (ev) => {
      const { bytes, filename } = (ev as CustomEvent<{ bytes: Uint8Array; filename: string }>).detail;
      try {
        if (this.serverConnected && this.serverCore) {
          await this.serverCore.loadState(bytes);
        } else {
          await this.workerClient?.loadState(bytes);
        }
        this.toast.show(`Loaded SaveState '${filename}'.`, "info");
      } catch (err) {
        this.toast.show(`SaveState load failed: ${err instanceof Error ? err.message : String(err)}`, "warn");
      }
    });
    this.root.addEventListener("wmul:bios-upload", async (ev) => {
      const { key, filename, bytes } = (
        ev as CustomEvent<{ key: string; filename: string; bytes: Uint8Array }>
      ).detail;
      if (this.serverConnected && this.serverCore) {
        const res = await mountServerFirmwareWithOpfsCleanup({
          slug: this.systemSlug,
          key,
          bytes,
          mountFirmware: (k, b) => this.serverCore!.mountFirmware(k, b),
          writeFirmware: (s, k, b) => this.opfs.writeFirmware(s, k, b),
          deleteFirmware: (s, k) => this.opfs.deleteFirmware(s, k),
        });
        if (res.ok) {
          if (key === "opl4_wavebank") {
            this.opl4WavebankLoaded = true;
          }
          this.toast.show(`Mounted firmware '${filename}' on Local Native Server.`, "info");
        } else {
          this.toast.show(`Server firmware mount failed: ${res.error}`, "warn");
        }
        await this.refreshStoragePanel();
        return;
      }
      await this.opfs.writeFirmware(this.systemSlug, key, bytes);
      this.pendingFirmwareUploads.set(key, filename);
      this.workerClient?.mountFirmware(key, bytes);
      if (key === "opl4_wavebank") {
        this.opl4WavebankLoaded = true;
      }
      await this.refreshStoragePanel();
    });
    this.root.addEventListener("wmul:bios-delete", async (ev) => {
      const { key } = (ev as CustomEvent<{ key: string }>).detail;
      await this.opfs.deleteFirmware(this.systemSlug, key);
      await this.opfs.deleteEntry("bios", key);
      this.workerClient?.clearFirmware(key);
      if (key === "opl4_wavebank") {
        this.opl4WavebankLoaded = false;
      }
      if (this.serverConnected && this.serverCore) {
        try {
          await this.serverCore.clearFirmware(key);
          this.toast.show(`Cleared firmware slot '${key}' on Local Native Server.`, "info");
        } catch (err) {
          this.toast.show(
            `Server clear firmware '${key}' failed: ${err instanceof Error ? err.message : String(err)}`,
            "warn",
          );
        }
        await this.refreshStoragePanel();
        return;
      }
      if (!this.hasMountedMedia) {
        this.pendingBiosHardReset = false;
        this.workerClient?.reset("hard");
        this.toast.show(`Cleared firmware slot '${key}'.`, "info");
      } else {
        this.pendingBiosHardReset = true;
        this.toast.show(
          `Cleared firmware slot '${key}' — click Reset to reboot.`,
          "info",
          4000,
        );
      }
      await this.refreshStoragePanel();
    });

    // Cheat & RAM search events
    this.root.addEventListener("wmul:cheat-add", (ev) => {
      const { code, name } = (ev as CustomEvent<{ code: string; name: string }>).detail;
      try {
        const entry = parseCheatCode(code, name, this.systemSlug);
        this.cheats = [...this.cheats, entry];
        if (this.serverConnected && this.serverCore) {
          void this.serverCore.syncCheats(this.cheats);
        } else {
          this.workerClient?.syncCheats(this.cheats);
        }
        this.cheatPanelEl.updateCheats(this.cheats);
        this.toast.show(`Added cheat '${entry.name}'.`, "info", 2200);
      } catch (err) {
        this.toast.show(err instanceof Error ? err.message : String(err), "warn");
      }
    });
    this.root.addEventListener("wmul:cheat-toggle", (ev) => {
      const { id, enabled } = (ev as CustomEvent<{ id: string; enabled: boolean }>).detail;
      this.cheats = this.cheats.map((c) => (c.id === id ? { ...c, enabled } : c));
      if (this.serverConnected && this.serverCore) {
        void this.serverCore.syncCheats(this.cheats);
      } else {
        this.workerClient?.syncCheats(this.cheats);
      }
      this.cheatPanelEl.updateCheats(this.cheats);
    });
    this.root.addEventListener("wmul:cheat-delete", (ev) => {
      const { id } = (ev as CustomEvent<{ id: string }>).detail;
      this.cheats = this.cheats.filter((c) => c.id !== id);
      if (this.serverConnected && this.serverCore) {
        void this.serverCore.syncCheats(this.cheats);
      } else {
        this.workerClient?.syncCheats(this.cheats);
      }
      this.cheatPanelEl.updateCheats(this.cheats);
    });
    this.root.addEventListener("wmul:ram-search", async (ev) => {
      const { op, targetValue, reset, regionId } = (
        ev as CustomEvent<{
          op: Parameters<EmulatorWorkerClient["ramSearch"]>[0];
          targetValue: number;
          reset: boolean;
          regionId?: number;
        }>
      ).detail;
      if (this.serverConnected && this.serverCore) {
        try {
          if (reset || regionId !== this.serverRamSearchRegionId) {
            this.serverRamSearcher.reset();
            this.serverRamSearchRegionId = regionId;
          }
          const ram = await this.serverCore.readRamRegion(this.systemSlug, regionId);
          const hits = this.serverRamSearcher.search(ram, op, targetValue, 64);
          this.cheatPanelEl.updateSearchResults(hits, this.serverRamSearcher.candidateCount);
        } catch (err) {
          this.toast.show(
            `Server RAM search failed: ${err instanceof Error ? err.message : String(err)}`,
            "warn",
          );
        }
        return;
      }
      if (!this.workerClient) return;
      const res = await this.workerClient.ramSearch(op, targetValue, reset, regionId);
      this.cheatPanelEl.updateSearchResults(res.hits, res.candidateCount);
    });

    // Movie & Rewind events
    this.root.addEventListener("wmul:rewind-config", (ev) => {
      const { enabled, maxMiB } = (ev as CustomEvent<{ enabled: boolean; maxMiB: number }>).detail;
      this.rewindMaxMiB = maxMiB;
      if (this.serverConnected && this.serverCore) {
        void this.serverCore.setRewindConfig(enabled, maxMiB);
      } else {
        this.workerClient?.setRewindConfig(enabled, maxMiB);
      }
    });

    // Local Native Server pairing & library events
    this.root.addEventListener("wmul:server-connect", (ev) => {
      const { hostPort, token, manualEntry } = (
        ev as CustomEvent<{ hostPort: string; token: string; manualEntry?: boolean }>
      ).detail;
      void this.connectToServer(hostPort, token, Boolean(manualEntry));
    });
    this.root.addEventListener("wmul:server-disconnect", () => {
      this.serverCore?.disconnect("Disconnected by user");
    });
    this.root.addEventListener("wmul:server-video-mode", (ev) => {
      const { mode } = (ev as CustomEvent<{ mode: ServerVideoMode }>).detail;
      this.serverVideoMode = mode;
      if (this.serverConnected && this.serverCore) {
        void this.serverCore
          .setVideoMode(mode)
          .then(() => {
            this.toast.show(
              mode === "force-lossless"
                ? "Local Server video set to Force Lossless Raw (pixel-exact)."
                : "Local Server video set to Auto (Raw/LZ4 ≤640×480, WebCodecs HD).",
              "info",
              2600,
            );
          })
          .catch((err) => {
            this.toast.show(
              `Video mode switch failed: ${err instanceof Error ? err.message : String(err)}`,
              "warn",
            );
          });
      }
    });
    this.root.addEventListener("wmul:server-refresh-library", () => {
      void this.refreshServerLibrary();
    });
    this.root.addEventListener("wmul:server-boot-library", (ev) => {
      const { relPath, systemSlug } = (
        ev as CustomEvent<{ relPath: string; systemSlug?: string }>
      ).detail;
      void this.bootServerLibraryFile(relPath, systemSlug);
    });
    this.root.addEventListener("wmul:rewind-mode", (ev) => {
      const { mode } = (ev as CustomEvent<{ mode: RewindMode }>).detail;
      this.setRewindMode(mode);
    });
    this.root.addEventListener("wmul:movie-record-start", () => {
      this.workerClient?.startMovieRecord(true);
    });
    this.root.addEventListener("wmul:movie-record-stop", async () => {
      if (!this.workerClient) return;
      try {
        const res = await this.workerClient.stopMovieRecord();
        triggerDownload(`${this.currentMediaKey}.wmov`, res.bytes);
        this.toast.show(`Saved .wmov movie (${res.frameCount} frames).`, "info");
      } catch (err) {
        this.toast.show(err instanceof Error ? err.message : String(err), "warn");
      }
    });
    this.root.addEventListener("wmul:movie-play-start", (ev) => {
      const { bytes } = (ev as CustomEvent<{ bytes: Uint8Array }>).detail;
      this.workerClient?.startMoviePlay(bytes);
    });
    this.root.addEventListener("wmul:movie-play-stop", () => {
      this.workerClient?.stopMoviePlay();
      this.toast.show("Stopped movie playback.", "info");
    });
  }

  private async ejectCurrentMedia(): Promise<void> {
    if (this.serverConnected && this.serverCore) {
      try {
        await this.serverCore.ejectMedia(0);
      } catch (err) {
        this.toast.show(
          `Server eject failed: ${err instanceof Error ? err.message : String(err)}`,
          "warn",
        );
      }
      this.mountedSlots.clear();
      this.dirtyFloppySlots.clear();
      this.wsActiveVertical = false;
      this.currentMediaName = null;
      this.hasMountedMedia = false;
      this.toolbarEl.update({ mediaName: null, serverConnected: true });
      await this.refreshStoragePanel();
      this.toast.show("Local Server media ejected.", "info", 2000);
      return;
    }
    await this.flushCtrl.flushNow("eject");
    await this.x68kCow.detach("eject");
    this.x68kCowStats = null;
    await this.pc98Cow.detach("eject");
    await this.dosCow.detach("eject");
    await this.fmtownsCow.detach("eject");
    await this.amigaCow.detach("eject");
    for (const slot of this.mountedSlots.values()) {
      if (slot.writable && slot.opfsKey && slot.opfsKey !== this.currentMediaKey) {
        this.locks.release(slot.opfsKey);
      }
    }
    this.locks.release(this.currentMediaKey);
    for (const slotId of Array.from(this.mountedSlots.keys())) {
      this.workerClient?.ejectMedia(slotId);
    }
    if (this.mountedSlots.size === 0) {
      this.workerClient?.ejectMedia(0);
    }
    this.mountedSlots.clear();
    this.dirtyFloppySlots.clear();
    this.pc88DiskInfoBySlot.clear();
    this.pc98DiskInfoBySlot.clear();
    this.pc98CowStats = null;
    this.pc98JitStats = null;
    this.pc98LastVideoHeight = 0;
    this.dosCowStats = null;
    this.dosJitStats = null;
    this.fmtownsCowStats = null;
    this.fmtownsJitStats = null;
    this.amigaCowStats = null;
    this.wsActiveVertical = false;
    this.atariActiveModel = "atari2600";
    this.lynxActiveOrientation = "normal";
    this.lynxCartHeaderOrientation = "normal";
    this.cassetteStatus = null;
    this.currentFile = null;
    this.currentMediaName = null;
    this.hasMountedMedia = false;
    this.currentMediaBacking = undefined;
    this.currentMediaKey = `${this.systemSlug}-default`;
    await this.acquireSaveLock(this.currentMediaKey);
    this.toolbarEl.update({ mediaName: null });
    this.syncEmptyStateOverlay();
    await this.refreshStoragePanel();
    this.toast.show("Media ejected.", "info", 2000);
  }

  private clearDependentSlotsOnPrimaryEject(slotId: number): void {
    const dependentSlots = getDependentMediaSlotsOnPrimaryEject(
      this.systemSlug,
      slotId,
      this.mountedSlots,
    );
    for (const depSlotId of dependentSlots) {
      this.mountedSlots.delete(depSlotId);
      this.dirtyFloppySlots.delete(depSlotId);
    }
  }

  private async ejectMediaSlot(slotId: number): Promise<void> {
    const slotInfo = this.mountedSlots.get(slotId);
    if (this.serverConnected && this.serverCore) {
      try {
        await this.serverCore.ejectMedia(slotId);
      } catch (err) {
        this.toast.show(
          `Server eject slot ${slotId} failed: ${err instanceof Error ? err.message : String(err)}`,
          "warn",
        );
        return;
      }
      this.mountedSlots.delete(slotId);
      this.dirtyFloppySlots.delete(slotId);
      this.clearDependentSlotsOnPrimaryEject(slotId);
      if (this.systemSlug === "ws" && slotId === WS_MEDIA_SLOT.CART) {
        this.wsActiveVertical = false;
        this.rebuildVirtualPad();
      } else if (this.systemSlug === "atari" && slotId === ATARI_MEDIA_SLOT.CARTRIDGE) {
        this.atariActiveModel =
          this.atariConfig.model === "atari7800" ? "atari7800" : "atari2600";
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          atariConfig: this.atariConfig,
          atariActiveModel: this.atariActiveModel,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
      } else if (this.systemSlug === "lynx" && slotId === LYNX_MEDIA_SLOT.CART) {
        this.lynxCartHeaderOrientation = "normal";
        if (this.lynxConfig.orientation === "auto") {
          this.lynxActiveOrientation = "normal";
        }
        this.rebuildVirtualPad();
      }
      this.hasMountedMedia = hasPrimaryMountedMedia(this.systemSlug, this.mountedSlots);
      const primarySlot = this.mountedSlots.get(0) ?? Array.from(this.mountedSlots.values())[0];
      this.currentMediaName = this.hasMountedMedia ? (primarySlot?.name ?? null) : null;
      this.toolbarEl.update({ mediaName: this.currentMediaName, serverConnected: true });
      await this.refreshStoragePanel();
      this.toast.show(`Ejected ${slotInfo?.name ?? `slot ${slotId}`} on Local Server.`, "info", 2000);
      return;
    }
    const isSnesSram = this.systemSlug === "snes" && slotId === SNES_MEDIA_SLOT.SRAM;
    const isNdsSave = this.systemSlug === "nds" && slotId === NDS_MEDIA_SLOT.SAVE_BACKUP;
    const isPspMs = this.systemSlug === "psp" && slotId === PSP_MEDIA_SLOT.MEMORY_STICK;
    const isGbaSave = this.systemSlug === "gba" && slotId === GBA_MEDIA_SLOT.SAVE;
    const isGbSave = this.systemSlug === "gb" && slotId === GB_MEDIA_SLOT.SAVE_RAM;
    const isPceBram = this.systemSlug === "pce" && slotId === PCE_MEDIA_SLOT.BRAM;
    const isMdSave = this.systemSlug === "md" && slotId === MD_MEDIA_SLOT.SAVE;
    const isSmsSave = this.systemSlug === "sms" && slotId === SMS_MEDIA_SLOT.SAVE;
    const isN64Save = this.systemSlug === "n64" && slotId === N64_MEDIA_SLOT.SAVE;
    const isN64Mempak =
      this.systemSlug === "n64" &&
      slotId >= N64_MEDIA_SLOT.MEMPAK1 &&
      slotId <= N64_MEDIA_SLOT.MEMPAK4;
    const isDcVmu =
      this.systemSlug === "dc" &&
      slotId >= DC_MEDIA_SLOT.VMU_A1 &&
      slotId <= DC_MEDIA_SLOT.VMU_D1;
    const isSaturnBup =
      this.systemSlug === "saturn" &&
      (slotId === SATURN_MEDIA_SLOT.BUP_INTERNAL || slotId === SATURN_MEDIA_SLOT.BUP_CART);
    const is32xSave = this.systemSlug === "32x" && slotId === SEGA32X_MEDIA_SLOT.SAVE;
    const isNeoGeoSave =
      this.systemSlug === "neogeo" &&
      (slotId === NEOGEO_MEDIA_SLOT.MEMCARD || slotId === NEOGEO_MEDIA_SLOT.NVRAM);
    const isCpsEeprom = this.systemSlug === "cps" && slotId === CPS_MEDIA_SLOT.EEPROM;
    const isWsSram = this.systemSlug === "ws" && slotId === WS_MEDIA_SLOT.SRAM;
    const isNgpFlash = this.systemSlug === "ngp" && slotId === NGP_MEDIA_SLOT.FLASH;
    const isVbSram = this.systemSlug === "vb" && slotId === VB_MEDIA_SLOT.SRAM;
    const isColecoSave = this.systemSlug === "coleco" && slotId === COLECO_MEDIA_SLOT.SAVE;
    const isAtariHsc = this.systemSlug === "atari" && slotId === ATARI_MEDIA_SLOT.HSC_NVRAM;
    const isAtariSaveKey =
      this.systemSlug === "atari" && slotId === ATARI_MEDIA_SLOT.SAVEKEY_EEPROM;
    const isLynxEeprom = this.systemSlug === "lynx" && slotId === LYNX_MEDIA_SLOT.EEPROM;
    const isX68kHdd = this.systemSlug === "x68k" && slotId === X68K_MEDIA_SLOT.HDD0;
    const isPc98Hdd = this.systemSlug === "pc98" && slotId === PC98_MEDIA_SLOT.HDD0;
    const isDosHdd = this.systemSlug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C;
    const isFmTownsHdd = this.systemSlug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0;
    const isFmTownsCmos = this.systemSlug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.CMOS;
    const isC64EasyFlash = this.systemSlug === "c64" && slotId === C64_MEDIA_SLOT.EASYFLASH;
    const isAmigaHdd = this.systemSlug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0;
    const isMcdBram =
      this.systemSlug === "mcd" &&
      (slotId === MCD_MEDIA_SLOT.BRAM_INTERNAL || slotId === MCD_MEDIA_SLOT.BRAM_CART);
    if (isX68kHdd) {
      await this.x68kCow.detach("eject");
      this.x68kCowStats = null;
      this.syncReadOnlyConflictBanner();
    } else if (isPc98Hdd) {
      await this.pc98Cow.detach("eject");
      this.pc98CowStats = null;
      this.syncReadOnlyConflictBanner();
    } else if (isDosHdd) {
      await this.dosCow.detach("eject");
      this.dosCowStats = null;
      this.syncReadOnlyConflictBanner();
    } else if (isFmTownsHdd) {
      await this.fmtownsCow.detach("eject");
      this.fmtownsCowStats = null;
      this.syncReadOnlyConflictBanner();
    } else if (isAmigaHdd) {
      await this.amigaCow.detach("eject");
      this.amigaCowStats = null;
      this.syncReadOnlyConflictBanner();
    } else if (
      isSnesSram ||
      isNdsSave ||
      isPspMs ||
      isGbaSave ||
      isGbSave ||
      isPceBram ||
      isMdSave ||
      is32xSave ||
      isSmsSave ||
      isN64Save ||
      isCpsEeprom ||
      isWsSram ||
      isNgpFlash ||
      isVbSram ||
      isC64EasyFlash ||
      isColecoSave ||
      isLynxEeprom ||
      (this.systemSlug === "snes" && slotId === SNES_MEDIA_SLOT.CARTRIDGE) ||
      (this.systemSlug === "nds" && slotId === NDS_MEDIA_SLOT.GAME_CARD) ||
      (this.systemSlug === "psp" && slotId === PSP_MEDIA_SLOT.UMD_DISC) ||
      (this.systemSlug === "gba" && slotId === GBA_MEDIA_SLOT.CARTRIDGE) ||
      (this.systemSlug === "gb" && slotId === GB_MEDIA_SLOT.CARTRIDGE) ||
      (this.systemSlug === "md" && slotId === MD_MEDIA_SLOT.CARTRIDGE) ||
      (this.systemSlug === "32x" && slotId === SEGA32X_MEDIA_SLOT.CARTRIDGE) ||
      (this.systemSlug === "sms" && slotId === SMS_MEDIA_SLOT.CARTRIDGE) ||
      (this.systemSlug === "n64" && slotId === N64_MEDIA_SLOT.CARTRIDGE) ||
      (this.systemSlug === "neogeo" && slotId === NEOGEO_MEDIA_SLOT.CART) ||
      (this.systemSlug === "cps" && slotId === CPS_MEDIA_SLOT.ROMSET) ||
      (this.systemSlug === "ws" && slotId === WS_MEDIA_SLOT.CART) ||
      (this.systemSlug === "ngp" && slotId === NGP_MEDIA_SLOT.CART) ||
      (this.systemSlug === "vb" && slotId === VB_MEDIA_SLOT.CART) ||
      (this.systemSlug === "coleco" && slotId === COLECO_MEDIA_SLOT.CARTRIDGE) ||
      (this.systemSlug === "atari" && slotId === ATARI_MEDIA_SLOT.CARTRIDGE) ||
      (this.systemSlug === "lynx" && slotId === LYNX_MEDIA_SLOT.CART) ||
      (this.systemSlug === "pce" &&
        (slotId === PCE_MEDIA_SLOT.HUCARD || slotId === PCE_MEDIA_SLOT.CDROM_DISC))
    ) {
      await this.flushCtrl.flushNow("eject");
    } else if (
      isN64Mempak ||
      isDcVmu ||
      isSaturnBup ||
      isNeoGeoSave ||
      isFmTownsCmos ||
      isMcdBram ||
      isAtariHsc ||
      isAtariSaveKey ||
      (slotInfo?.writable && slotInfo.dirty)
    ) {
      await this.flushSingleFloppySlot(slotId, "eject");
    }
    this.workerClient?.ejectMedia(slotId);
    if (isC64EasyFlash) {
      this.locks.release(this.currentMediaKey);
      this.syncReadOnlyConflictBanner();
    } else if (
      slotInfo?.writable &&
      slotInfo.opfsKey &&
      shouldAcquireSeparateSlotLock(this.systemSlug, slotId, slotInfo.opfsKey, this.currentMediaKey)
    ) {
      this.locks.release(slotInfo.opfsKey);
      this.syncReadOnlyConflictBanner();
    }
    this.mountedSlots.delete(slotId);
    this.dirtyFloppySlots.delete(slotId);
    this.pc88DiskInfoBySlot.delete(slotId);
    this.pc98DiskInfoBySlot.delete(slotId);
    if (this.systemSlug === "pc98" && slotId === PC98_MEDIA_SLOT.HDD0) {
      this.pc98CowStats = null;
    } else if (this.systemSlug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C) {
      this.dosCowStats = null;
    } else if (this.systemSlug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0) {
      this.fmtownsCowStats = null;
    } else if (this.systemSlug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0) {
      this.amigaCowStats = null;
    }
    this.clearDependentSlotsOnPrimaryEject(slotId);
    if (this.systemSlug === "ws" && slotId === WS_MEDIA_SLOT.CART) {
      this.wsActiveVertical = false;
      this.rebuildVirtualPad();
    } else if (this.systemSlug === "lynx" && slotId === LYNX_MEDIA_SLOT.CART) {
      this.lynxCartHeaderOrientation = "normal";
      if (this.lynxConfig.orientation === "auto") {
        this.lynxActiveOrientation = "normal";
      }
      this.rebuildVirtualPad();
    }
    if (
      (this.systemSlug === "msx" && slotId === MSX_MEDIA_SLOT.CASSETTE) ||
      (this.systemSlug === "pc88" && slotId === PC88_MEDIA_SLOT.CASSETTE) ||
      (this.systemSlug === "c64" && slotId === C64_MEDIA_SLOT.TAPE)
    ) {
      this.cassetteStatus = null;
    }
    this.hasMountedMedia = hasPrimaryMountedMedia(this.systemSlug, this.mountedSlots);
    const primarySlot = this.mountedSlots.get(0) ?? Array.from(this.mountedSlots.values())[0];
    this.currentMediaName = this.hasMountedMedia ? (primarySlot?.name ?? null) : null;
    if (!this.hasMountedMedia) {
      this.currentMediaBacking = undefined;
    }
    this.toolbarEl.update({ mediaName: this.currentMediaName });
    this.syncEmptyStateOverlay();
    await this.refreshStoragePanel();
    this.toast.show(`Ejected ${slotInfo?.name ?? `slot ${slotId}`}.`, "info", 2000);
  }

  private async exportMediaSlot(slotId: number): Promise<void> {
    if (!this.workerClient) return;
    const slotInfo = this.mountedSlots.get(slotId);
    const isSnesSram = this.systemSlug === "snes" && slotId === SNES_MEDIA_SLOT.SRAM;
    const isNdsSave = this.systemSlug === "nds" && slotId === NDS_MEDIA_SLOT.SAVE_BACKUP;
    const isPspMs = this.systemSlug === "psp" && slotId === PSP_MEDIA_SLOT.MEMORY_STICK;
    const isGbaSave = this.systemSlug === "gba" && slotId === GBA_MEDIA_SLOT.SAVE;
    const isGbSave = this.systemSlug === "gb" && slotId === GB_MEDIA_SLOT.SAVE_RAM;
    const isPceBram = this.systemSlug === "pce" && slotId === PCE_MEDIA_SLOT.BRAM;
    const isMdSave = this.systemSlug === "md" && slotId === MD_MEDIA_SLOT.SAVE;
    const isSmsSave = this.systemSlug === "sms" && slotId === SMS_MEDIA_SLOT.SAVE;
    const isN64Save = this.systemSlug === "n64" && slotId === N64_MEDIA_SLOT.SAVE;
    const isN64Mempak =
      this.systemSlug === "n64" &&
      slotId >= N64_MEDIA_SLOT.MEMPAK1 &&
      slotId <= N64_MEDIA_SLOT.MEMPAK4;
    const isDcVmu =
      this.systemSlug === "dc" &&
      slotId >= DC_MEDIA_SLOT.VMU_A1 &&
      slotId <= DC_MEDIA_SLOT.VMU_D1;
    const isSaturnBup =
      this.systemSlug === "saturn" &&
      (slotId === SATURN_MEDIA_SLOT.BUP_INTERNAL || slotId === SATURN_MEDIA_SLOT.BUP_CART);
    const is32xSave = this.systemSlug === "32x" && slotId === SEGA32X_MEDIA_SLOT.SAVE;
    const isNeoGeoMemcard = this.systemSlug === "neogeo" && slotId === NEOGEO_MEDIA_SLOT.MEMCARD;
    const isNeoGeoNvram = this.systemSlug === "neogeo" && slotId === NEOGEO_MEDIA_SLOT.NVRAM;
    const isCpsEeprom = this.systemSlug === "cps" && slotId === CPS_MEDIA_SLOT.EEPROM;
    const isWsSram = this.systemSlug === "ws" && slotId === WS_MEDIA_SLOT.SRAM;
    const isNgpFlash = this.systemSlug === "ngp" && slotId === NGP_MEDIA_SLOT.FLASH;
    const isVbSram = this.systemSlug === "vb" && slotId === VB_MEDIA_SLOT.SRAM;
    const isPsxMc =
      this.systemSlug === "psx" &&
      (slotId === PSX_MEDIA_SLOT.MC0 || slotId === PSX_MEDIA_SLOT.MC1);
    const isPc98Hdd = this.systemSlug === "pc98" && slotId === PC98_MEDIA_SLOT.HDD0;
    const isDosHdd = this.systemSlug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C;
    const isFmTownsHdd = this.systemSlug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0;
    const isFmTownsCmos = this.systemSlug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.CMOS;
    const isMcdBram =
      this.systemSlug === "mcd" &&
      (slotId === MCD_MEDIA_SLOT.BRAM_INTERNAL || slotId === MCD_MEDIA_SLOT.BRAM_CART);
    const isC64EasyFlash = this.systemSlug === "c64" && slotId === C64_MEDIA_SLOT.EASYFLASH;
    const isAmigaHdd = this.systemSlug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0;
    const isColecoSave = this.systemSlug === "coleco" && slotId === COLECO_MEDIA_SLOT.SAVE;
    const isAtariHsc = this.systemSlug === "atari" && slotId === ATARI_MEDIA_SLOT.HSC_NVRAM;
    const isAtariSaveKey =
      this.systemSlug === "atari" && slotId === ATARI_MEDIA_SLOT.SAVEKEY_EEPROM;
    const isLynxEeprom = this.systemSlug === "lynx" && slotId === LYNX_MEDIA_SLOT.EEPROM;
    let bytes = await this.workerClient.flushMediaSlot(slotId, "manual-save");
    if (
      (!bytes || bytes.byteLength === 0) &&
      (isSnesSram ||
        isNdsSave ||
        isPspMs ||
        isGbaSave ||
        isGbSave ||
        isPceBram ||
        isMdSave ||
        is32xSave ||
        isSmsSave ||
        isN64Save ||
        isNeoGeoMemcard ||
        isCpsEeprom ||
        isWsSram ||
        isNgpFlash ||
        isVbSram ||
        isC64EasyFlash ||
        isColecoSave ||
        isAtariHsc ||
        isLynxEeprom)
    ) {
      bytes = await this.workerClient.flushBattery("manual-save");
    }
    if (!bytes || bytes.byteLength === 0) {
      this.toast.show(
        isSnesSram
          ? "No battery SRAM data available to export."
          : isNdsSave
            ? "No NDS Save Backup data available to export."
            : isPspMs
              ? "No PSP Memory Stick data available to export."
              : isGbaSave
                ? "No GBA save backup data available to export."
                : isGbSave
                  ? "No GB/GBC Battery RAM / RTC save data available to export."
                  : isPsxMc
                    ? `No PSX Memory Card (${slotId === PSX_MEDIA_SLOT.MC0 ? "mc0" : "mc1"}) data available to export.`
                    : isPceBram
                      ? "No PCE 2 KiB BRAM backup data available to export."
                      : isMdSave
                        ? "No Mega Drive SRAM / EEPROM save data available to export."
                        : is32xSave
                          ? "No Sega 32X SRAM / EEPROM save data available to export."
                          : isSmsSave
                            ? "No SMS / Game Gear SRAM / EEPROM save data available to export."
                            : isN64Save
                              ? "No N64 cartridge save (EEPROM / SRAM / FlashRAM) data available to export."
                              : isN64Mempak
                                ? `No N64 Controller Pak P${slotId - N64_MEDIA_SLOT.MEMPAK1 + 1} data available to export.`
                                : isDcVmu
                                  ? `No Dreamcast VMU ${["A1", "B1", "C1", "D1"][slotId - DC_MEDIA_SLOT.VMU_A1]} data available to export.`
                                  : isSaturnBup
                                    ? `No Sega Saturn ${slotId === SATURN_MEDIA_SLOT.BUP_INTERNAL ? "Internal" : "Cartridge"} Backup RAM data available to export.`
                                    : isNeoGeoMemcard
                                      ? "No Neo Geo Memory Card data available to export."
                                      : isNeoGeoNvram
                                        ? "No Neo Geo MVS NVRAM data available to export."
                                        : isCpsEeprom
                                          ? "No CPS 93C46 EEPROM / NVRAM data available to export."
                                          : isWsSram
                                            ? "No WonderSwan SRAM / EEPROM save data available to export."
                                            : isNgpFlash
                                              ? "No Neo Geo Pocket Flash save data available to export."
                                              : isVbSram
                                                ? "No Virtual Boy SRAM save data available to export."
                                                : isPc98Hdd
                                                  ? "No PC-98 CoW HDD overlay data available to export."
                                                  : isDosHdd
                                                    ? "No MS-DOS CoW IDE HDD overlay data available to export."
                                                    : isFmTownsHdd
                                                      ? "No FM Towns CoW SCSI HDD overlay data available to export."
                                                      : isFmTownsCmos
                                                        ? "No FM Towns 8 KiB CMOS RAM data available to export."
                                                        : isMcdBram
                                                          ? `No Mega-CD ${slotId === MCD_MEDIA_SLOT.BRAM_INTERNAL ? "Internal 8 KiB" : "128 KiB Cart"} BRAM data available to export.`
                                                          : isC64EasyFlash
                                                            ? "No C64 EasyFlash flash save data available to export."
                                                            : isAmigaHdd
                                                              ? "No Amiga CoW HDF0 overlay data available to export."
                                                              : isColecoSave
                                                                ? "No ColecoVision EEPROM / MegaCart save data available to export."
                                                                : isAtariHsc
                                                                  ? "No Atari 7800 High Score Cart 4 KiB NVRAM data available to export."
                                                                  : isAtariSaveKey
                                                                    ? "No Atari SaveKey / AtariVox 32 KiB EEPROM data available to export."
                                                                    : isLynxEeprom
                                                                      ? "No Atari Lynx 93Cxx EEPROM save data available to export."
                                                                      : "No disk image data available to export.",
        "warn",
      );
      return;
    }
    const baseStem = (
      (isPc98Hdd || isDosHdd || isFmTownsHdd || isAmigaHdd ? slotInfo?.name : undefined) ??
      this.currentMediaName ??
      (isNdsSave
        ? "nds-save"
        : isPspMs
          ? "psp-ms0"
          : isGbaSave
            ? "gba-save"
            : isGbSave
              ? "gb-save"
              : isPceBram
                ? "pce-bram"
                : isMdSave
                  ? "md-save"
                  : is32xSave
                    ? "32x-save"
                    : isSmsSave
                      ? "sms-save"
                      : isN64Save
                        ? "n64-save"
                        : isCpsEeprom
                          ? "cps-eeprom"
                          : isWsSram
                            ? "ws-save"
                            : isNgpFlash
                              ? "ngp-flash"
                              : isVbSram
                                ? "vb-save"
                                : isPc98Hdd
                                  ? "pc98-hdd0"
                                  : isDosHdd
                                    ? "dos-hdd-c"
                                    : isFmTownsHdd
                                      ? "fmtowns-hdd0"
                                      : isC64EasyFlash
                                        ? "c64-easyflash"
                                        : isAmigaHdd
                                          ? "amiga-hdf0"
                                          : isColecoSave
                                            ? "coleco-save"
                                            : isAtariSaveKey
                                              ? "atari-savekey"
                                              : isLynxEeprom
                                                ? "lynx-eeprom"
                                                : "snes-save")
    ).replace(/\.(sfc|smc|fig|swc|nds|srl|ids|iso|cso|pbp|elf|prx|gba|gb|gbc|pce|sgx|cue|bin|chd|md|gen|smd|32x|sms|gg|sg|hdi|nhd|thd|z64|n64|v64|neo|cps|cps1|cps2|zip|rom|ws|wsc|ngp|ngc|npc|vb|vboy|img|ima|vhd|hd0|exe|com|cmos|brm|prg|crt|d64|g64|t64|tap|ef|adf|hdf|col|a26|a78|hsc|lnx|lyx|o)$/i, "");
    const name =
      isPc98Hdd || isDosHdd || isFmTownsHdd || isAmigaHdd
        ? `${baseStem}.wcov`
        : (slotInfo?.name ??
          (isSnesSram || isMdSave || is32xSave
            ? `${baseStem}.srm`
            : isPceBram
              ? `${baseStem}.brm`
              : isCpsEeprom || isColecoSave || isAtariSaveKey || isLynxEeprom
                ? `${baseStem}.eep`
                : isAtariHsc
                  ? atariHscNvramFilename()
                  : isNgpFlash
                  ? `${baseStem}.ngf`
                  : isC64EasyFlash
                    ? `${baseStem}.ef`
                    : isNeoGeoMemcard
                      ? neogeoMemcardFilename()
                      : isNeoGeoNvram
                        ? neogeoNvramFilename()
                        : isFmTownsCmos
                          ? fmtownsCmosFilename()
                          : isMcdBram
                            ? slotId === MCD_MEDIA_SLOT.BRAM_INTERNAL
                              ? mcdInternalBramFilename()
                              : mcdCartBramFilename()
                            : isNdsSave || isPspMs || isGbaSave || isGbSave || isSmsSave || isN64Save || isWsSram || isVbSram
                              ? `${baseStem}.sav`
                            : isN64Mempak
                              ? n64MempakFilename(slotId - N64_MEDIA_SLOT.MEMPAK1)
                              : isDcVmu
                                ? dcVmuFilename(slotId - DC_MEDIA_SLOT.VMU_A1)
                                : isSaturnBup
                                  ? slotId === SATURN_MEDIA_SLOT.BUP_INTERNAL
                                    ? saturnInternalBupFilename()
                                    : saturnCartBupFilename()
                                  : isPsxMc
                                    ? psxMemoryCardFilename(slotId === PSX_MEDIA_SLOT.MC0 ? "mc0" : "mc1")
                                    : this.systemSlug === "pc88"
                                      ? `pc88-drive${slotId + 1}.d88`
                                      : this.systemSlug === "pc98"
                                        ? `pc98-fdd${slotId}.fdi`
                                        : this.systemSlug === "x68k"
                                          ? `x68k-fdd${slotId}.xdf`
                                          : this.systemSlug === "dos"
                                            ? `dos-fdd${slotId}.img`
                                            : this.systemSlug === "fmtowns"
                                              ? `fmtowns-fdd${Math.max(0, slotId - 1)}.fdi`
                                              : this.systemSlug === "c64"
                                                ? `c64-disk8.d64`
                                                : this.systemSlug === "amiga"
                                                  ? `amiga-df${slotId}.adf`
                                                  : `msx-slot${slotId}.dsk`));
    triggerDownload(name, bytes);
    this.toast.show(`Exported '${name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`, "info");
  }

  private async switchSystem(slug: SystemSlug): Promise<void> {
    await this.flushCtrl.flushNow("eject");
    await this.ms0.flushNow("eject");
    this.ms0.releaseLock();
    await this.x68kCow.detach("eject");
    this.x68kCowStats = null;
    await this.pc98Cow.detach("eject");
    await this.dosCow.detach("eject");
    await this.fmtownsCow.detach("eject");
    await this.amigaCow.detach("eject");
    for (const slot of this.mountedSlots.values()) {
      if (slot.writable && slot.opfsKey && slot.opfsKey !== this.currentMediaKey) {
        this.locks.release(slot.opfsKey);
      }
    }
    this.utilityModalEl.clear();
    if (this.activeGlobalSaveLockKey) {
      this.locks.release(this.activeGlobalSaveLockKey);
      this.activeGlobalSaveLockKey = null;
    }
    this.locks.release(this.currentMediaKey);
    this.serverRamSearcher.reset();
    this.serverRamSearchRegionId = undefined;
    this.input.stopAllRumble();
    this.input.setKeyboardCapture(false);
    if (document.pointerLockElement === this.canvasEl) {
      document.exitPointerLock?.();
    }
    this.workerReady = false;
    this.systemSlug = slug;
    this.descriptor = createSystemDescriptor(slug);
    this.mountedSlots.clear();
    this.dirtyFloppySlots.clear();
    this.pc88DiskInfoBySlot.clear();
    this.pc98DiskInfoBySlot.clear();
    this.pc98CowStats = null;
    this.pc98JitStats = null;
    this.pc98LastVideoHeight = 0;
    this.dosCowStats = null;
    this.dosJitStats = null;
    this.fmtownsCowStats = null;
    this.fmtownsJitStats = null;
    this.amigaCowStats = null;
    this.wsActiveVertical = false;
    this.atariActiveModel = "atari2600";
    this.lynxActiveOrientation = "normal";
    this.lynxCartHeaderOrientation = "normal";
    this.cassetteStatus = null;
    this.opl4WavebankLoaded = false;
    this.currentFile = null;
    this.currentMediaName = null;
    this.hasMountedMedia = false;
    this.currentMediaBacking = undefined;
    this.currentMediaKey = `${slug}-default`;
    await this.acquireSaveLock(this.currentMediaKey);
    if (this.serverConnected && this.serverCore) {
      this.serverSystemLoaded = false;
      this.systemSlug = slug;
      this.descriptor = createSystemDescriptor(slug);
      await this.loadCalibrationForSystem(slug);
      this.syncServerCanvases();
      this.currentMediaName = null;
      this.hasMountedMedia = false;
      this.pacer.updateConfig({
        nativeFpsNum: this.descriptor.nativeFpsNum,
        nativeFpsDen: this.descriptor.nativeFpsDen,
      });
      this.pacer.resetClock();
      await this.applyDescriptorToUi(this.descriptor);
      try {
        await this.serverCore.loadSystem(slug);
        this.serverSystemLoaded = true;
        if (slug === "n64") {
          this.forwardServerConfig(buildN64ServerConfigPayload(this.n64Config));
        } else if (slug === "dc") {
          this.forwardServerConfig(buildDcServerConfigPayload(this.dcConfig));
        } else if (slug === "saturn") {
          this.forwardServerConfig(buildSaturnServerConfigPayload(this.saturnConfig));
        } else if (slug === "32x") {
          this.forwardServerConfig(buildSega32xServerConfigPayload(this.sega32xConfig));
        } else if (slug === "neogeo") {
          await this.syncServerOpfsFirmware("neogeo");
          this.forwardServerConfig(buildNeoGeoServerConfigPayload(this.neogeoConfig));
        } else if (slug === "cps") {
          this.forwardServerConfig(buildCpsServerConfigPayload(this.cpsConfig));
        } else if (slug === "ws") {
          await this.syncServerOpfsFirmware("ws");
          this.forwardServerConfig(buildWsServerConfigPayload(this.wsConfig));
        } else if (slug === "ngp") {
          await this.syncServerOpfsFirmware("ngp");
          this.forwardServerConfig(buildNgpServerConfigPayload(this.ngpConfig));
        } else if (slug === "vb") {
          this.forwardServerConfig(buildVbServerConfigPayload(this.vbConfig));
        } else if (slug === "dos") {
          await this.syncServerOpfsFirmware("dos");
          this.forwardServerConfig(buildDosServerConfigPayload(this.dosConfig));
        } else if (slug === "fmtowns") {
          await this.syncServerOpfsFirmware("fmtowns");
          this.forwardServerConfig(buildFmTownsServerConfigPayload(this.fmtownsConfig));
        } else if (slug === "mcd") {
          await this.syncServerOpfsFirmware("mcd");
          this.forwardServerConfig(buildMcdServerConfigPayload(this.mcdConfig));
        } else if (slug === "c64") {
          await this.syncServerOpfsFirmware("c64");
          this.forwardServerConfig(buildC64ServerConfigPayload(this.c64Config));
        } else if (slug === "amiga") {
          await this.syncServerOpfsFirmware("amiga");
          this.forwardServerConfig(buildAmigaServerConfigPayload(this.amigaConfig));
        } else if (slug === "coleco") {
          await this.syncServerOpfsFirmware("coleco");
          this.forwardServerConfig(buildColecoServerConfigPayload(this.colecoConfig));
        } else if (slug === "atari") {
          await this.syncServerOpfsFirmware("atari");
          this.forwardServerConfig(buildAtariServerConfigPayload(this.atariConfig));
        } else if (slug === "lynx") {
          await this.syncServerOpfsFirmware("lynx");
          this.forwardServerConfig(buildLynxServerConfigPayload(this.lynxConfig));
        }
        this.syncServerDisplayCalibration();
        this.pacer.resetClock();
        this.toolbarEl.update({ systemSlug: slug, mediaName: null, serverConnected: true });
        await this.refreshStoragePanel();
      } catch (err) {
        this.toast.show(
          `Server load_system('${slug}') failed: ${err instanceof Error ? err.message : String(err)}`,
          "warn",
        );
      }
      return;
    }

    if (this.workerClient) {
      this.systemInitBarrier.begin();
      this.workerClient.loadSystem(slug);
      this.syncEmptyStateOverlay();
      await this.systemInitBarrier.promise;
    } else {
      this.syncEmptyStateOverlay();
    }
  }

  private async mountPinnedMediaEntry(
    key: string,
    name: string,
    sizeBytes = 0,
  ): Promise<void> {
    const headerPrefix =
      (await this.opfs.readBytesPrefix("pinned", key, 16 * 1024)) ?? undefined;
    const detected = detectSystemFromMedia(name, headerPrefix);
    if (
      detected &&
      detected !== this.systemSlug &&
      !shouldKeepActiveSystemForSharedOpticalMedia(this.systemSlug, detected, name)
    ) {
      await this.switchSystem(detected);
      if (this.systemSlug !== detected) {
        return;
      }
    } else {
      await this.systemInitBarrier.promise;
    }

    const occupiedBefore = new Set(this.mountedSlots.keys());
    const targetSlot = detectMediaSlotForFilename(
      this.systemSlug,
      name,
      occupiedBefore,
      sizeBytes > 0 ? sizeBytes : undefined,
      headerPrefix,
    );
    const slotDesc = this.descriptor.mediaSlots.find((s) => s.slotId === targetSlot);
    const isWritable = Boolean(slotDesc?.writable);
    const isHotSwappable = Boolean(slotDesc?.hotSwappable);
    const updatesPrimarySession = shouldUpdatePrimaryMediaSession(targetSlot, isHotSwappable);
    const autoBootReset = shouldHardResetOnMediaMount(
      this.systemSlug,
      targetSlot,
      occupiedBefore,
    );

    if (updatesPrimarySession) {
      await this.flushCtrl.flushNow("eject");
      this.locks.release(this.currentMediaKey);
      this.currentMediaKey = `${this.systemSlug}-${key}`;
      await this.acquireSaveLock(this.currentMediaKey);
    }

    const isPc98Hdd = this.systemSlug === "pc98" && targetSlot === PC98_MEDIA_SLOT.HDD0;
    const isX68kHdd = this.systemSlug === "x68k" && targetSlot === X68K_MEDIA_SLOT.HDD0;
    const isDosHdd = this.systemSlug === "dos" && targetSlot === DOS_MEDIA_SLOT.HDD_C;
    const isFmTownsHdd = this.systemSlug === "fmtowns" && targetSlot === FMTOWNS_MEDIA_SLOT.HDD0;
    const isAmigaHdd = this.systemSlug === "amiga" && targetSlot === AMIGA_MEDIA_SLOT.HDF0;
    const isC64EasyFlash = this.systemSlug === "c64" && targetSlot === C64_MEDIA_SLOT.EASYFLASH;
    const opfsKey = isPc98Hdd
      ? pc98CowOverlayKey(name)
      : isX68kHdd
        ? x68kCowOverlayKey(name)
        : isDosHdd
          ? dosCowOverlayKey(name)
          : isFmTownsHdd
            ? fmtownsCowOverlayKey(name)
            : isAmigaHdd
              ? amigaCowOverlayKey(name)
              : isC64EasyFlash
                ? resolveBatteryFlushFilename("c64", this.currentMediaKey)
                : `${this.systemSlug}-dsk-${name}`;
    const persistedFloppy = isC64EasyFlash
      ? await this.opfs.readBytes("saves", opfsKey)
      : await readPersistedPinnedFloppyOverride(
          this.opfs,
          opfsKey,
          isWritable,
          isPc98Hdd || isX68kHdd || isDosHdd || isFmTownsHdd || isAmigaHdd,
        );
    if (
      isWritable &&
      shouldAcquireSeparateSlotLock(this.systemSlug, targetSlot, opfsKey, this.currentMediaKey)
    ) {
      await this.acquireSaveLock(opfsKey);
    }
    this.mountedSlots.set(targetSlot, {
      slotId: targetSlot,
      name,
      sizeBytes: persistedFloppy ? persistedFloppy.byteLength : sizeBytes,
      writable: isX68kHdd || isPc98Hdd || isDosHdd || isFmTownsHdd || isAmigaHdd ? true : isWritable,
      dirty: false,
      opfsKey,
    });
    this.hasMountedMedia = true;
    const primarySlot = this.mountedSlots.get(0) ?? this.mountedSlots.get(targetSlot);
    this.currentMediaName = primarySlot?.name ?? name;
    if (isPc98Hdd) {
      const { lockState } = await this.pc98Cow.attach(opfsKey);
      if (lockState.status === "read-only-conflict") {
        this.setReadOnlyConflict(
          true,
          lockState.reason ?? "PC-98 CoW HDD overlay locked by another tab.",
        );
      }
      this.workerClient?.mountPinnedMedia(targetSlot, name, key, true);
    } else if (isDosHdd) {
      const { lockState } = await this.dosCow.attach(opfsKey);
      if (lockState.status === "read-only-conflict") {
        this.setReadOnlyConflict(
          true,
          lockState.reason ?? "MS-DOS CoW HDD overlay locked by another tab.",
        );
      }
      this.workerClient?.mountPinnedMedia(targetSlot, name, key, true);
    } else if (isFmTownsHdd) {
      const { lockState } = await this.fmtownsCow.attach(opfsKey);
      if (lockState.status === "read-only-conflict") {
        this.setReadOnlyConflict(
          true,
          lockState.reason ?? "FM Towns CoW HDD overlay locked by another tab.",
        );
      }
      this.workerClient?.mountPinnedMedia(targetSlot, name, key, true);
    } else if (isAmigaHdd) {
      const { lockState } = await this.amigaCow.attach(opfsKey);
      if (lockState.status === "read-only-conflict") {
        this.setReadOnlyConflict(
          true,
          lockState.reason ?? "Amiga CoW HDF0 overlay locked by another tab.",
        );
      }
      this.workerClient?.mountPinnedMedia(targetSlot, name, key, true);
    } else if (persistedFloppy) {
      this.workerClient?.mountMediaBytes(targetSlot, name, persistedFloppy, true);
      this.toast.show(`Restored persisted writable disk '${name}' from OPFS.`, "info", 3200);
    } else {
      this.workerClient?.mountPinnedMedia(targetSlot, name, key, isX68kHdd ? true : isWritable);
    }
    if (isX68kHdd) {
      const { lockState, savedOverlay } = await this.x68kCow.attach(opfsKey);
      if (lockState.status === "read-only-conflict") {
        this.setReadOnlyConflict(
          true,
          lockState.reason ?? "X68000 CoW HDD overlay locked by another tab.",
        );
      }
      if (savedOverlay && this.workerClient) {
        const res = await this.workerClient.importX68kCowOverlay(savedOverlay);
        this.x68kCowStats = res.stats;
      }
      this.mountedSlots.set(targetSlot, {
        slotId: targetSlot,
        name,
        sizeBytes: this.x68kCowStats?.baseByteLength || sizeBytes,
        writable: true,
        dirty: false,
        opfsKey,
      });
    }
    if (autoBootReset) {
      this.pendingBiosHardReset = false;
      this.workerClient?.reset("hard");
    }
    this.pacer.resetClock();
    this.syncEmptyStateOverlay();
    if (this.running) {
      void this.audio.resume();
    }
    this.toolbarEl.update({ mediaName: this.currentMediaName });
    await this.refreshStoragePanel();
  }

  private async mountServerFileIntoSlot(targetSlot: number, file: File): Promise<void> {
    if (!this.serverConnected || !this.serverCore) return;
    const slotDesc = this.descriptor.mediaSlots.find((s) => s.slotId === targetSlot);
    const isWritable = Boolean(slotDesc?.writable);
    try {
      this.syncServerCanvases();
      const mode = await this.serverCore.mountDragFile(targetSlot, file, this.systemSlug);
      this.serverSystemLoaded = true;
      this.mountedSlots.set(targetSlot, {
        slotId: targetSlot,
        name: file.name,
        sizeBytes: file.size,
        writable: isWritable,
        dirty: false,
        opfsKey: `${this.systemSlug}-server-slot${targetSlot}-${file.name}`,
      });
      if (this.systemSlug === "ws" && targetSlot === WS_MEDIA_SLOT.CART) {
        this.wsActiveVertical = false;
      } else if (this.systemSlug === "atari" && targetSlot === ATARI_MEDIA_SLOT.CARTRIDGE) {
        let hdr: Uint8Array | undefined;
        try {
          hdr = new Uint8Array(await file.slice(0, Math.min(file.size, 256)).arrayBuffer());
        } catch {
          hdr = undefined;
        }
        this.atariActiveModel = resolveAtariActiveModelFromMedia(
          this.atariConfig.model,
          file.name,
          hdr,
        );
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          atariConfig: this.atariConfig,
          atariActiveModel: this.atariActiveModel,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
      } else if (this.systemSlug === "lynx" && targetSlot === LYNX_MEDIA_SLOT.CART) {
        let hdr: Uint8Array | undefined;
        try {
          hdr = new Uint8Array(await file.slice(0, Math.min(file.size, 128)).arrayBuffer());
        } catch {
          hdr = undefined;
        }
        this.lynxCartHeaderOrientation = hdr
          ? inspectLynxMediaHeader(file.name, hdr).headerOrientation
          : "normal";
        this.lynxActiveOrientation = resolveLynxEffectiveOrientation(
          this.lynxConfig.orientation,
          this.lynxCartHeaderOrientation,
        );
        this.rebuildVirtualPad();
      }
      this.hasMountedMedia = hasPrimaryMountedMedia(this.systemSlug, this.mountedSlots);
      const primarySlot = this.mountedSlots.get(0) ?? Array.from(this.mountedSlots.values())[0];
      this.currentMediaName = this.hasMountedMedia ? (primarySlot?.name ?? file.name) : null;
      this.pacer.resetClock();
      if (this.systemSlug === "n64") {
        this.forwardServerConfig(buildN64ServerConfigPayload(this.n64Config));
      } else if (this.systemSlug === "dc") {
        this.forwardServerConfig(buildDcServerConfigPayload(this.dcConfig));
        this.syncVmuBezelVisibility();
      } else if (this.systemSlug === "saturn") {
        this.forwardServerConfig(buildSaturnServerConfigPayload(this.saturnConfig));
      } else if (this.systemSlug === "32x") {
        this.forwardServerConfig(buildSega32xServerConfigPayload(this.sega32xConfig));
      } else if (this.systemSlug === "neogeo") {
        if (targetSlot === NEOGEO_MEDIA_SLOT.CART) {
          await this.syncServerOpfsFirmware("neogeo");
        }
        this.forwardServerConfig(buildNeoGeoServerConfigPayload(this.neogeoConfig));
      } else if (this.systemSlug === "cps") {
        this.forwardServerConfig(buildCpsServerConfigPayload(this.cpsConfig));
      } else if (this.systemSlug === "ws") {
        if (targetSlot === WS_MEDIA_SLOT.CART) {
          await this.syncServerOpfsFirmware("ws");
        }
        this.forwardServerConfig(buildWsServerConfigPayload(this.wsConfig));
      } else if (this.systemSlug === "ngp") {
        if (targetSlot === NGP_MEDIA_SLOT.CART) {
          await this.syncServerOpfsFirmware("ngp");
        }
        this.forwardServerConfig(buildNgpServerConfigPayload(this.ngpConfig));
      } else if (this.systemSlug === "vb") {
        this.forwardServerConfig(buildVbServerConfigPayload(this.vbConfig));
      } else if (this.systemSlug === "dos") {
        await this.syncServerOpfsFirmware("dos");
        this.forwardServerConfig(buildDosServerConfigPayload(this.dosConfig));
      } else if (this.systemSlug === "fmtowns") {
        await this.syncServerOpfsFirmware("fmtowns");
        this.forwardServerConfig(buildFmTownsServerConfigPayload(this.fmtownsConfig));
      } else if (this.systemSlug === "mcd") {
        await this.syncServerOpfsFirmware("mcd");
        this.forwardServerConfig(buildMcdServerConfigPayload(this.mcdConfig));
      } else if (this.systemSlug === "c64") {
        await this.syncServerOpfsFirmware("c64");
        this.forwardServerConfig(buildC64ServerConfigPayload(this.c64Config));
      } else if (this.systemSlug === "amiga") {
        await this.syncServerOpfsFirmware("amiga");
        this.forwardServerConfig(buildAmigaServerConfigPayload(this.amigaConfig));
      } else if (this.systemSlug === "coleco") {
        await this.syncServerOpfsFirmware("coleco");
        this.forwardServerConfig(buildColecoServerConfigPayload(this.colecoConfig));
      } else if (this.systemSlug === "atari") {
        await this.syncServerOpfsFirmware("atari");
        this.forwardServerConfig(buildAtariServerConfigPayload(this.atariConfig));
      } else if (this.systemSlug === "lynx") {
        await this.syncServerOpfsFirmware("lynx");
        this.forwardServerConfig(buildLynxServerConfigPayload(this.lynxConfig));
      }
      this.syncServerDisplayCalibration();
      this.toolbarEl.update({ mediaName: this.currentMediaName, serverConnected: true });
      await this.refreshStoragePanel();
      this.toast.show(
        mode === "remote-chunks"
          ? `Streaming '${file.name}' (${(file.size / (1024 * 1024)).toFixed(1)} MiB) to Local Server via 64 KiB on-demand chunks.`
          : `Mounted '${file.name}' on Local Server (${(file.size / 1024).toFixed(1)} KiB inline).`,
        "info",
        3600,
      );
    } catch (err) {
      this.toast.show(
        `Server media mount failed: ${err instanceof Error ? err.message : String(err)}`,
        "error",
      );
    }
  }

  private async mountFileIntoSlot(slotId: number, file: File): Promise<void> {
    if (this.serverConnected && this.serverCore) {
      await this.mountServerFileIntoSlot(slotId, file);
      return;
    }
    const slotDesc = this.descriptor.mediaSlots.find((s) => s.slotId === slotId);
    const isWritable = Boolean(slotDesc?.writable);
    const isHotSwappable = Boolean(slotDesc?.hotSwappable);
    const updatesPrimarySession = shouldUpdatePrimaryMediaSession(slotId, isHotSwappable);
    const isSnesSram = this.systemSlug === "snes" && slotId === SNES_MEDIA_SLOT.SRAM;
    const isNdsSave = this.systemSlug === "nds" && slotId === NDS_MEDIA_SLOT.SAVE_BACKUP;
    const isPspMs = this.systemSlug === "psp" && slotId === PSP_MEDIA_SLOT.MEMORY_STICK;
    const isGbaSave = this.systemSlug === "gba" && slotId === GBA_MEDIA_SLOT.SAVE;
    const isGbSave = this.systemSlug === "gb" && slotId === GB_MEDIA_SLOT.SAVE_RAM;
    const isPceBram = this.systemSlug === "pce" && slotId === PCE_MEDIA_SLOT.BRAM;
    const isPceDisc = this.systemSlug === "pce" && slotId === PCE_MEDIA_SLOT.CDROM_DISC;
    const isMdSave = this.systemSlug === "md" && slotId === MD_MEDIA_SLOT.SAVE;
    const isSmsSave = this.systemSlug === "sms" && slotId === SMS_MEDIA_SLOT.SAVE;
    const isN64Save = this.systemSlug === "n64" && slotId === N64_MEDIA_SLOT.SAVE;
    const isN64Mempak =
      this.systemSlug === "n64" &&
      slotId >= N64_MEDIA_SLOT.MEMPAK1 &&
      slotId <= N64_MEDIA_SLOT.MEMPAK4;
    const isDcVmu =
      this.systemSlug === "dc" &&
      slotId >= DC_MEDIA_SLOT.VMU_A1 &&
      slotId <= DC_MEDIA_SLOT.VMU_D1;
    const isSaturnBup =
      this.systemSlug === "saturn" &&
      (slotId === SATURN_MEDIA_SLOT.BUP_INTERNAL || slotId === SATURN_MEDIA_SLOT.BUP_CART);
    const isSaturnDiscHotSwap =
      this.systemSlug === "saturn" &&
      slotId === SATURN_MEDIA_SLOT.DISC &&
      this.mountedSlots.has(SATURN_MEDIA_SLOT.DISC);
    const is32xSave = this.systemSlug === "32x" && slotId === SEGA32X_MEDIA_SLOT.SAVE;
    const isNeoGeoSave =
      this.systemSlug === "neogeo" &&
      (slotId === NEOGEO_MEDIA_SLOT.MEMCARD || slotId === NEOGEO_MEDIA_SLOT.NVRAM);
    const isCpsEeprom = this.systemSlug === "cps" && slotId === CPS_MEDIA_SLOT.EEPROM;
    const isWsSram = this.systemSlug === "ws" && slotId === WS_MEDIA_SLOT.SRAM;
    const isNgpFlash = this.systemSlug === "ngp" && slotId === NGP_MEDIA_SLOT.FLASH;
    const isVbSram = this.systemSlug === "vb" && slotId === VB_MEDIA_SLOT.SRAM;
    const isColecoSave = this.systemSlug === "coleco" && slotId === COLECO_MEDIA_SLOT.SAVE;
    const isAtariHsc = this.systemSlug === "atari" && slotId === ATARI_MEDIA_SLOT.HSC_NVRAM;
    const isAtariSaveKey =
      this.systemSlug === "atari" && slotId === ATARI_MEDIA_SLOT.SAVEKEY_EEPROM;
    const isLynxEeprom = this.systemSlug === "lynx" && slotId === LYNX_MEDIA_SLOT.EEPROM;
    const isX68kHdd = this.systemSlug === "x68k" && slotId === X68K_MEDIA_SLOT.HDD0;
    const isPsxMc =
      this.systemSlug === "psx" &&
      (slotId === PSX_MEDIA_SLOT.MC0 || slotId === PSX_MEDIA_SLOT.MC1);
    const isPsxDiscHotSwap =
      this.systemSlug === "psx" &&
      slotId === PSX_MEDIA_SLOT.DISC &&
      this.mountedSlots.has(PSX_MEDIA_SLOT.DISC);
    const isDosCdHotSwap =
      this.systemSlug === "dos" &&
      slotId === DOS_MEDIA_SLOT.CDROM &&
      this.mountedSlots.has(DOS_MEDIA_SLOT.CDROM);
    const isFmTownsCdHotSwap =
      this.systemSlug === "fmtowns" &&
      slotId === FMTOWNS_MEDIA_SLOT.CDROM &&
      this.mountedSlots.has(FMTOWNS_MEDIA_SLOT.CDROM);
    const isFmTownsCmos =
      this.systemSlug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.CMOS;
    const isMcdDiscHotSwap =
      this.systemSlug === "mcd" &&
      slotId === MCD_MEDIA_SLOT.DISC &&
      this.mountedSlots.has(MCD_MEDIA_SLOT.DISC);
    const isMcdBram =
      this.systemSlug === "mcd" &&
      (slotId === MCD_MEDIA_SLOT.BRAM_INTERNAL || slotId === MCD_MEDIA_SLOT.BRAM_CART);
    const occupiedBefore = new Set(this.mountedSlots.keys());
    const autoBootReset = shouldHardResetOnMediaMount(this.systemSlug, slotId, occupiedBefore);

    if (isPsxDiscHotSwap) {
      this.currentFile = file;
      this.workerClient?.swapPsxDiscFile(file);
      return;
    }

    if (
      this.systemSlug === "saturn" &&
      slotId === SATURN_MEDIA_SLOT.DISC &&
      file.name.toLowerCase().endsWith(".cue")
    ) {
      await this.handleSaturnCueBundle(file, [], isSaturnDiscHotSwap);
      return;
    }

    if (isSaturnDiscHotSwap) {
      this.currentFile = file;
      this.workerClient?.swapSaturnDiscFile(file);
      return;
    }

    if (
      this.systemSlug === "dos" &&
      slotId === DOS_MEDIA_SLOT.CDROM &&
      file.name.toLowerCase().endsWith(".cue")
    ) {
      await this.handleDosCueBundle(file, [], isDosCdHotSwap);
      return;
    }

    if (isDosCdHotSwap) {
      this.currentFile = file;
      this.workerClient?.swapDosDiscFile(file);
      return;
    }

    if (
      this.systemSlug === "fmtowns" &&
      slotId === FMTOWNS_MEDIA_SLOT.CDROM &&
      file.name.toLowerCase().endsWith(".cue")
    ) {
      await this.handleFmTownsCueBundle(file, [], isFmTownsCdHotSwap);
      return;
    }

    if (isFmTownsCdHotSwap) {
      this.currentFile = file;
      this.workerClient?.swapFmTownsDiscFile(file);
      return;
    }

    if (
      this.systemSlug === "mcd" &&
      slotId === MCD_MEDIA_SLOT.DISC &&
      file.name.toLowerCase().endsWith(".cue")
    ) {
      await this.handleMcdCueBundle(file, [], isMcdDiscHotSwap);
      return;
    }

    if (isMcdDiscHotSwap) {
      this.currentFile = file;
      this.workerClient?.swapMcdDiscFile(file);
      return;
    }

    if (isX68kHdd) {
      await this.flushCtrl.flushNow("eject");
      this.currentFile = file;
      const overlayKey = x68kCowOverlayKey(file.name);
      this.workerClient?.mountMediaFile(slotId, file, true);
      const { lockState, savedOverlay } = await this.x68kCow.attach(overlayKey);
      if (lockState.status === "read-only-conflict") {
        this.setReadOnlyConflict(
          true,
          lockState.reason ?? "X68000 CoW HDD overlay locked by another tab.",
        );
      }
      if (savedOverlay && this.workerClient) {
        const res = await this.workerClient.importX68kCowOverlay(savedOverlay);
        this.x68kCowStats = res.stats;
        if (res.ok) {
          this.toast.show(
            `Restored X68000 CoW HDD overlay (${res.stats.dirtyBlockCount} blocks · ${(savedOverlay.byteLength / 1024).toFixed(1)} KiB).`,
            "info",
            3200,
          );
        } else {
          this.toast.show(
            `Ignored mismatched CoW HDD overlay: ${res.error ?? "incompatible image"}.`,
            "warn",
            5000,
          );
        }
      } else {
        this.x68kCowStats = {
          mounted: true,
          hddName: file.name,
          blockSizeBytes: 4096,
          baseByteLength: file.size,
          dirtyBlockCount: 0,
          overlayBytes: 0,
          dirty: false,
          readOnlyLockConflict: lockState.status === "read-only-conflict",
        };
      }
      if (autoBootReset) {
        this.pendingBiosHardReset = false;
        this.workerClient?.reset("hard");
      }
      this.mountedSlots.set(slotId, {
        slotId,
        name: file.name,
        sizeBytes: file.size,
        writable: true,
        dirty: false,
        opfsKey: overlayKey,
      });
      this.hasMountedMedia = true;
      const primarySlot = this.mountedSlots.get(0) ?? this.mountedSlots.get(slotId);
      this.currentMediaName = primarySlot?.name ?? file.name;
      this.pacer.resetClock();
      this.syncEmptyStateOverlay();
      if (this.running) {
        void this.audio.resume();
      }
      this.toolbarEl.update({ mediaName: this.currentMediaName });
      await this.refreshStoragePanel();
      return;
    }

    if (isPsxMc) {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const mcTag = slotId === PSX_MEDIA_SLOT.MC0 ? "mc0" : "mc1";
      const opfsKey = psxMemoryCardFilename(mcTag);
      this.workerClient?.mountMediaBytes(slotId, file.name, bytes, true);
      if (!this.readOnlyConflict) {
        await this.opfs.writeBytes("saves", opfsKey, bytes);
      }
      this.mountedSlots.set(slotId, {
        slotId,
        name: file.name,
        sizeBytes: bytes.byteLength,
        writable: true,
        dirty: false,
        opfsKey,
      });
      this.toast.show(
        `Loaded PSX Memory Card (${mcTag}) '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`,
        "info",
      );
      await this.refreshStoragePanel();
      return;
    }

    if (isN64Mempak) {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const portIdx = slotId - N64_MEDIA_SLOT.MEMPAK1;
      const opfsKey = n64MempakFilename(portIdx);
      this.workerClient?.mountMediaBytes(slotId, file.name, bytes, true);
      if (!this.readOnlyConflict) {
        await this.opfs.writeBytes("saves", opfsKey, bytes);
      }
      this.mountedSlots.set(slotId, {
        slotId,
        name: file.name,
        sizeBytes: bytes.byteLength,
        writable: true,
        dirty: false,
        opfsKey,
      });
      this.toast.show(
        `Loaded N64 Controller Pak P${portIdx + 1} '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`,
        "info",
      );
      await this.refreshStoragePanel();
      return;
    }

    if (isDcVmu) {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const portIdx = slotId - DC_MEDIA_SLOT.VMU_A1;
      const opfsKey = dcVmuFilename(portIdx);
      const portLetter = ["A1", "B1", "C1", "D1"][portIdx] ?? "A1";
      this.workerClient?.mountMediaBytes(slotId, file.name, bytes, true);
      if (!this.readOnlyConflict) {
        await this.opfs.writeBytes("saves", opfsKey, bytes);
      }
      this.mountedSlots.set(slotId, {
        slotId,
        name: file.name,
        sizeBytes: bytes.byteLength,
        writable: true,
        dirty: false,
        opfsKey,
      });
      this.toast.show(
        `Loaded Dreamcast VMU ${portLetter} '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`,
        "info",
      );
      await this.refreshStoragePanel();
      return;
    }

    if (isSaturnBup) {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const isInternal = slotId === SATURN_MEDIA_SLOT.BUP_INTERNAL;
      const opfsKey = isInternal ? saturnInternalBupFilename() : saturnCartBupFilename();
      this.workerClient?.mountMediaBytes(slotId, file.name, bytes, true);
      if (!this.readOnlyConflict) {
        await this.opfs.writeBytes("saves", opfsKey, bytes);
      }
      this.mountedSlots.set(slotId, {
        slotId,
        name: file.name,
        sizeBytes: bytes.byteLength,
        writable: true,
        dirty: false,
        opfsKey,
      });
      this.toast.show(
        `Loaded Sega Saturn ${isInternal ? "Internal" : "Cartridge"} Backup RAM '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`,
        "info",
      );
      await this.refreshStoragePanel();
      return;
    }

    if (isFmTownsCmos) {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const opfsKey = fmtownsCmosFilename();
      this.workerClient?.mountMediaBytes(slotId, file.name, bytes, true);
      if (!this.readOnlyConflict) {
        await this.opfs.writeBytes("saves", opfsKey, bytes);
      }
      this.mountedSlots.set(slotId, {
        slotId,
        name: file.name,
        sizeBytes: bytes.byteLength,
        writable: true,
        dirty: false,
        opfsKey,
      });
      this.toast.show(
        `Loaded FM Towns 8 KiB CMOS RAM '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`,
        "info",
      );
      await this.refreshStoragePanel();
      return;
    }

    if (isMcdBram) {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const isInternal = slotId === MCD_MEDIA_SLOT.BRAM_INTERNAL;
      const opfsKey = isInternal ? mcdInternalBramFilename() : mcdCartBramFilename();
      this.workerClient?.mountMediaBytes(slotId, file.name, bytes, true);
      if (!this.readOnlyConflict) {
        await this.opfs.writeBytes("saves", opfsKey, bytes);
      }
      this.mountedSlots.set(slotId, {
        slotId,
        name: file.name,
        sizeBytes: bytes.byteLength,
        writable: true,
        dirty: false,
        opfsKey,
      });
      this.toast.show(
        `Loaded Sega Mega-CD ${isInternal ? "Internal 8 KiB" : "128 KiB Cart"} BRAM '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`,
        "info",
      );
      await this.refreshStoragePanel();
      return;
    }

    if (isNeoGeoSave) {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const isMemcard = slotId === NEOGEO_MEDIA_SLOT.MEMCARD;
      const opfsKey = isMemcard ? neogeoMemcardFilename() : neogeoNvramFilename();
      this.workerClient?.mountMediaBytes(slotId, file.name, bytes, true);
      if (!this.readOnlyConflict) {
        await this.opfs.writeBytes("saves", opfsKey, bytes);
      }
      this.mountedSlots.set(slotId, {
        slotId,
        name: file.name,
        sizeBytes: bytes.byteLength,
        writable: true,
        dirty: false,
        opfsKey,
      });
      this.toast.show(
        `Loaded Neo Geo ${isMemcard ? "Memory Card" : "MVS NVRAM"} '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`,
        "info",
      );
      await this.refreshStoragePanel();
      return;
    }

    if (isAtariHsc) {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const opfsKey = atariHscNvramFilename();
      this.workerClient?.mountMediaBytes(slotId, file.name, bytes, true);
      if (!this.readOnlyConflict) {
        await this.opfs.writeBytes("saves", opfsKey, bytes);
      }
      this.mountedSlots.set(slotId, {
        slotId,
        name: file.name,
        sizeBytes: bytes.byteLength,
        writable: true,
        dirty: false,
        opfsKey,
      });
      this.toast.show(
        `Loaded Atari 7800 High Score Cart NVRAM '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`,
        "info",
      );
      await this.refreshStoragePanel();
      return;
    }

    if (
      isSnesSram ||
      isNdsSave ||
      isPspMs ||
      isGbaSave ||
      isGbSave ||
      isPceBram ||
      isMdSave ||
      is32xSave ||
      isSmsSave ||
      isN64Save ||
      isCpsEeprom ||
      isWsSram ||
      isNgpFlash ||
      isVbSram ||
      isColecoSave ||
      isAtariSaveKey ||
      isLynxEeprom
    ) {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const isGbRtcFile = isGbSave && file.name.toLowerCase().endsWith(".rtc");
      const saveKey = isSnesSram
        ? snesBatterySaveFilename(this.currentMediaKey)
        : isNdsSave
          ? ndsBatterySaveFilename(this.currentMediaKey)
          : isPspMs
            ? pspBatterySaveFilename(this.currentMediaKey)
            : isGbaSave
              ? gbaBatterySaveFilename(this.currentMediaKey)
              : isPceBram
                ? pceBramSaveFilename(this.currentMediaKey)
                : isMdSave
                  ? mdBatterySaveFilename(this.currentMediaKey)
                  : is32xSave
                    ? sega32xBatterySaveFilename(this.currentMediaKey)
                    : isSmsSave
                      ? smsBatterySaveFilename(this.currentMediaKey)
                      : isN64Save
                        ? n64SaveFilename(this.currentMediaKey)
                        : isCpsEeprom
                          ? cpsEepromFilename(this.currentMediaKey)
                          : isWsSram
                            ? wsSramFilename(this.currentMediaKey)
                            : isNgpFlash
                              ? ngpFlashFilename(this.currentMediaKey)
                              : isVbSram
                                ? vbSramFilename(this.currentMediaKey)
                                : isColecoSave
                                  ? colecoSaveFilename(this.currentMediaKey)
                                  : isAtariSaveKey
                                    ? atariSaveKeyEepromFilename(this.currentMediaKey)
                                    : isLynxEeprom
                                      ? lynxEepromFilename(this.currentMediaKey)
                                      : isGbRtcFile
                                        ? gbRtcSaveFilename(this.currentMediaKey)
                                        : gbBatterySaveFilename(this.currentMediaKey);
      this.workerClient?.mountMediaBytes(slotId, file.name, bytes, true);
      if (!this.readOnlyConflict) {
        await this.opfs.writeBytes("saves", saveKey, bytes);
        if (isGbRtcFile) {
          this.flushCtrl.markDirty();
        }
      }
      this.mountedSlots.set(slotId, {
        slotId,
        name: file.name,
        sizeBytes: bytes.byteLength,
        writable: true,
        dirty: false,
        opfsKey: saveKey,
      });
      this.toast.show(
        isSnesSram
          ? `Loaded SNES Battery SRAM '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`
          : isNdsSave
            ? `Loaded NDS Save Backup '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`
            : isPspMs
              ? `Loaded PSP Memory Stick image '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`
              : isGbaSave
                ? `Loaded GBA Save Backup '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`
                : isPceBram
                  ? `Loaded PCE 2 KiB BRAM '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`
                  : isMdSave
                    ? `Loaded Mega Drive Save '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`
                    : is32xSave
                      ? `Loaded Sega 32X Save '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`
                      : isSmsSave
                        ? `Loaded SMS / Game Gear Save '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`
                        : isN64Save
                          ? `Loaded N64 Cartridge Save '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`
                          : isCpsEeprom
                            ? `Loaded CPS 93C46 EEPROM / NVRAM '${file.name}' (${bytes.byteLength} B).`
                            : isWsSram
                              ? `Loaded WonderSwan SRAM / EEPROM '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`
                              : isNgpFlash
                                ? `Loaded Neo Geo Pocket Flash Save '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`
                                : isVbSram
                                  ? `Loaded Virtual Boy Battery SRAM '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`
                                  : isColecoSave
                                    ? `Loaded ColecoVision EEPROM / Save '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`
                                    : isAtariSaveKey
                                      ? `Loaded Atari SaveKey EEPROM '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`
                                      : isLynxEeprom
                                        ? `Loaded Atari Lynx 93Cxx EEPROM '${file.name}' (${bytes.byteLength} B).`
                                        : `Loaded GB/GBC Battery RAM / RTC '${file.name}' (${(bytes.byteLength / 1024).toFixed(1)} KiB).`,
        "info",
      );
      await this.refreshStoragePanel();
      return;
    }

    const isPc98Hdd = this.systemSlug === "pc98" && slotId === PC98_MEDIA_SLOT.HDD0;
    const isDosHdd = this.systemSlug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C;
    const isFmTownsHdd = this.systemSlug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0;
    const isAmigaHdd = this.systemSlug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0;
    const isC64EasyFlash = this.systemSlug === "c64" && slotId === C64_MEDIA_SLOT.EASYFLASH;
    const isCowHddSlot = isPc98Hdd || isDosHdd || isFmTownsHdd || isAmigaHdd;
    // Flush existing dirty floppy in this slot before hot-swapping (CoW HDD slots are flushed via *.attach;
    // C64 EasyFlash is flushed via flushCtrl below under the unified primary session lock)
    const prevSlot = this.mountedSlots.get(slotId);
    if (!isCowHddSlot && !isC64EasyFlash && prevSlot?.writable && prevSlot.dirty) {
      await this.flushSingleFloppySlot(slotId, "eject");
    }
    if (
      !isCowHddSlot &&
      prevSlot?.writable &&
      prevSlot.opfsKey &&
      shouldAcquireSeparateSlotLock(this.systemSlug, slotId, prevSlot.opfsKey, this.currentMediaKey)
    ) {
      this.locks.release(prevSlot.opfsKey);
    }

    if (updatesPrimarySession || (isPceDisc && !this.mountedSlots.has(PCE_MEDIA_SLOT.HUCARD))) {
      await this.flushCtrl.flushNow("eject");
      this.locks.release(this.currentMediaKey);
      this.currentFile = file;
      this.currentMediaKey = `${this.systemSlug}-${file.name}`;
      await this.acquireSaveLock(this.currentMediaKey);
    } else if (shouldAllowPinningMediaFile(this.systemSlug, slotId, isHotSwappable)) {
      // Always allow pinning hot-swappable optical discs (PCE CD-ROM² / PC-9821 / DOS / FM Towns / MCD CD-ROM) to OPFS Library
      this.currentFile = file;
    }

    const opfsKey = isPc98Hdd
      ? pc98CowOverlayKey(file.name)
      : isDosHdd
        ? dosCowOverlayKey(file.name)
        : isFmTownsHdd
          ? fmtownsCowOverlayKey(file.name)
          : isAmigaHdd
            ? amigaCowOverlayKey(file.name)
            : isC64EasyFlash
              ? resolveBatteryFlushFilename("c64", this.currentMediaKey)
              : `${this.systemSlug}-dsk-${file.name}`;
    if (isPc98Hdd || isDosHdd || isFmTownsHdd || isAmigaHdd) {
      const cowStore = isPc98Hdd
        ? this.pc98Cow
        : isDosHdd
          ? this.dosCow
          : isFmTownsHdd
            ? this.fmtownsCow
            : this.amigaCow;
      const conflictLabel = isPc98Hdd
        ? "PC-98 CoW HDD overlay locked by another tab."
        : isDosHdd
          ? "MS-DOS CoW IDE HDD overlay locked by another tab."
          : isFmTownsHdd
            ? "FM Towns CoW SCSI HDD overlay locked by another tab."
            : "Amiga CoW HDF0 overlay locked by another tab.";
      // Acquire dedicated CoW lock and flush any previous HDD overlay
      const { lockState } = await cowStore.attach(opfsKey);
      if (lockState.status === "read-only-conflict") {
        this.setReadOnlyConflict(true, lockState.reason ?? conflictLabel);
      }
      // Stream base HDD (>64 MiB FileReaderSync or <=64 MiB RAM) directly in Worker without
      // duplicating the immutable base HDD into OPFS; worker auto-restores sparse WCOV overlay.
      this.workerClient?.mountMediaFile(slotId, file, true);
      if (autoBootReset) {
        this.pendingBiosHardReset = false;
        this.workerClient?.reset("hard");
      }
      this.mountedSlots.set(slotId, {
        slotId,
        name: file.name,
        sizeBytes: file.size,
        writable: true,
        dirty: false,
        opfsKey,
      });
    } else if (isWritable) {
      if (shouldAcquireSeparateSlotLock(this.systemSlug, slotId, opfsKey, this.currentMediaKey)) {
        await this.acquireSaveLock(opfsKey);
      }
      // Restore previously persisted writable disk/EasyFlash image from OPFS if present
      const persisted = isC64EasyFlash
        ? await this.opfs.readBytes("saves", opfsKey)
        : await this.opfs.readFloppyImage(opfsKey);
      const bytes = persisted ?? new Uint8Array(await file.arrayBuffer());
      this.workerClient?.mountMediaBytes(slotId, file.name, bytes, true);
      if (autoBootReset) {
        this.pendingBiosHardReset = false;
        this.workerClient?.reset("hard");
      }
      if (persisted) {
        this.toast.show(
          isC64EasyFlash
            ? `Restored persisted C64 EasyFlash save '${file.name}' from OPFS.`
            : `Restored persisted writable disk '${file.name}' from OPFS.`,
          "info",
          3200,
        );
      }
      this.mountedSlots.set(slotId, {
        slotId,
        name: file.name,
        sizeBytes: bytes.byteLength,
        writable: true,
        dirty: false,
        opfsKey,
      });
    } else {
      this.workerClient?.mountMediaFile(slotId, file, false);
      this.mountedSlots.set(slotId, {
        slotId,
        name: file.name,
        sizeBytes: file.size,
        writable: false,
        dirty: false,
        opfsKey,
      });
    }

    this.hasMountedMedia = true;
    const primarySlot = this.mountedSlots.get(0) ?? this.mountedSlots.get(slotId);
    this.currentMediaName = primarySlot?.name ?? file.name;
    this.pacer.resetClock();
    this.syncEmptyStateOverlay();
    if (this.running) {
      void this.audio.resume();
    }
    this.toolbarEl.update({ mediaName: this.currentMediaName });

    if (
      shouldLoadPerGameBatteryFileOnMediaMount(this.systemSlug) &&
      (updatesPrimarySession || (isPceDisc && !this.mountedSlots.has(PCE_MEDIA_SLOT.HUCARD)))
    ) {
      const savedBattery =
        this.systemSlug === "snes"
          ? ((await this.opfs.readBytes("saves", snesBatterySaveFilename(this.currentMediaKey))) ??
            (await this.opfs.readBytes("saves", `${this.currentMediaKey}.sav`)))
          : this.systemSlug === "pce"
            ? ((await this.opfs.readBytes("saves", pceBramSaveFilename(this.currentMediaKey))) ??
              (await this.opfs.readBytes("saves", `${this.currentMediaKey}.sav`)))
            : this.systemSlug === "md"
              ? ((await this.opfs.readBytes("saves", mdBatterySaveFilename(this.currentMediaKey))) ??
                (await this.opfs.readBytes("saves", `${this.currentMediaKey}.sav`)))
              : this.systemSlug === "32x"
                ? ((await this.opfs.readBytes(
                    "saves",
                    sega32xBatterySaveFilename(this.currentMediaKey),
                  )) ?? (await this.opfs.readBytes("saves", `${this.currentMediaKey}.sav`)))
                : this.systemSlug === "cps"
                  ? ((await this.opfs.readBytes(
                      "saves",
                      cpsEepromFilename(this.currentMediaKey),
                    )) ?? (await this.opfs.readBytes("saves", `${this.currentMediaKey}.sav`)))
                  : this.systemSlug === "ws"
                    ? ((await this.opfs.readBytes(
                        "saves",
                        wsSramFilename(this.currentMediaKey),
                      )) ?? (await this.opfs.readBytes("saves", `${this.currentMediaKey}.sav`)))
                    : this.systemSlug === "ngp"
                      ? ((await this.opfs.readBytes(
                          "saves",
                          ngpFlashFilename(this.currentMediaKey),
                        )) ?? (await this.opfs.readBytes("saves", `${this.currentMediaKey}.sav`)))
                      : this.systemSlug === "vb"
                        ? ((await this.opfs.readBytes(
                            "saves",
                            vbSramFilename(this.currentMediaKey),
                          )) ?? (await this.opfs.readBytes("saves", `${this.currentMediaKey}.sav`)))
                        : this.systemSlug === "coleco"
                          ? ((await this.opfs.readBytes(
                              "saves",
                              colecoSaveFilename(this.currentMediaKey),
                            )) ??
                            (await this.opfs.readBytes("saves", `${this.currentMediaKey}.sav`)))
                          : this.systemSlug === "lynx"
                            ? ((await this.opfs.readBytes(
                                "saves",
                                lynxEepromFilename(this.currentMediaKey),
                              )) ??
                              (await this.opfs.readBytes("saves", `${this.currentMediaKey}.sav`)))
                            : await this.opfs.readBytes("saves", `${this.currentMediaKey}.sav`);
      if (savedBattery) {
        this.workerClient?.loadBattery(savedBattery);
        if (this.systemSlug === "snes") {
          const sramName = `${file.name.replace(/\.(sfc|smc|fig|swc)$/i, "")}.srm`;
          this.mountedSlots.set(SNES_MEDIA_SLOT.SRAM, {
            slotId: SNES_MEDIA_SLOT.SRAM,
            name: sramName,
            sizeBytes: savedBattery.byteLength,
            writable: true,
            dirty: false,
            opfsKey: snesBatterySaveFilename(this.currentMediaKey),
          });
        } else if (this.systemSlug === "nds") {
          const savName = `${file.name.replace(/\.(nds|srl|ids)$/i, "")}.sav`;
          this.mountedSlots.set(NDS_MEDIA_SLOT.SAVE_BACKUP, {
            slotId: NDS_MEDIA_SLOT.SAVE_BACKUP,
            name: savName,
            sizeBytes: savedBattery.byteLength,
            writable: true,
            dirty: false,
            opfsKey: ndsBatterySaveFilename(this.currentMediaKey),
          });
        } else if (this.systemSlug === "psp") {
          const savName = `${file.name.replace(/\.(iso|cso|pbp|elf|prx)$/i, "")}.sav`;
          this.mountedSlots.set(PSP_MEDIA_SLOT.MEMORY_STICK, {
            slotId: PSP_MEDIA_SLOT.MEMORY_STICK,
            name: savName,
            sizeBytes: savedBattery.byteLength,
            writable: true,
            dirty: false,
            opfsKey: pspBatterySaveFilename(this.currentMediaKey),
          });
        } else if (this.systemSlug === "gba") {
          const savName = `${file.name.replace(/\.gba$/i, "")}.sav`;
          this.mountedSlots.set(GBA_MEDIA_SLOT.SAVE, {
            slotId: GBA_MEDIA_SLOT.SAVE,
            name: savName,
            sizeBytes: savedBattery.byteLength,
            writable: true,
            dirty: false,
            opfsKey: gbaBatterySaveFilename(this.currentMediaKey),
          });
        } else if (this.systemSlug === "gb") {
          const savName = `${file.name.replace(/\.(gb|gbc)$/i, "")}.sav`;
          this.mountedSlots.set(GB_MEDIA_SLOT.SAVE_RAM, {
            slotId: GB_MEDIA_SLOT.SAVE_RAM,
            name: savName,
            sizeBytes: savedBattery.byteLength,
            writable: true,
            dirty: false,
            opfsKey: gbBatterySaveFilename(this.currentMediaKey),
          });
        } else if (this.systemSlug === "pce") {
          const brmName = `${file.name.replace(/\.(pce|sgx|cue|bin|chd)$/i, "")}.brm`;
          this.mountedSlots.set(PCE_MEDIA_SLOT.BRAM, {
            slotId: PCE_MEDIA_SLOT.BRAM,
            name: brmName,
            sizeBytes: savedBattery.byteLength,
            writable: true,
            dirty: false,
            opfsKey: pceBramSaveFilename(this.currentMediaKey),
          });
        } else if (this.systemSlug === "md") {
          const srmName = `${file.name.replace(/\.(md|gen|smd|bin)$/i, "")}.srm`;
          this.mountedSlots.set(MD_MEDIA_SLOT.SAVE, {
            slotId: MD_MEDIA_SLOT.SAVE,
            name: srmName,
            sizeBytes: savedBattery.byteLength,
            writable: true,
            dirty: false,
            opfsKey: mdBatterySaveFilename(this.currentMediaKey),
          });
        } else if (this.systemSlug === "32x") {
          const srmName = `${file.name.replace(/\.(32x|md|gen|bin)$/i, "")}.srm`;
          this.mountedSlots.set(SEGA32X_MEDIA_SLOT.SAVE, {
            slotId: SEGA32X_MEDIA_SLOT.SAVE,
            name: srmName,
            sizeBytes: savedBattery.byteLength,
            writable: true,
            dirty: false,
            opfsKey: sega32xBatterySaveFilename(this.currentMediaKey),
          });
        } else if (this.systemSlug === "sms") {
          const savName = `${file.name.replace(/\.(sms|gg|sg)$/i, "")}.sav`;
          this.mountedSlots.set(SMS_MEDIA_SLOT.SAVE, {
            slotId: SMS_MEDIA_SLOT.SAVE,
            name: savName,
            sizeBytes: savedBattery.byteLength,
            writable: true,
            dirty: false,
            opfsKey: smsBatterySaveFilename(this.currentMediaKey),
          });
        } else if (this.systemSlug === "n64") {
          const savName = `${file.name.replace(/\.(z64|n64|v64)$/i, "")}.sav`;
          this.mountedSlots.set(N64_MEDIA_SLOT.SAVE, {
            slotId: N64_MEDIA_SLOT.SAVE,
            name: savName,
            sizeBytes: savedBattery.byteLength,
            writable: true,
            dirty: false,
            opfsKey: n64SaveFilename(this.currentMediaKey),
          });
        } else if (this.systemSlug === "cps") {
          const eepEntry = createInitialCpsEepromSlotEntry(
            this.currentMediaKey,
            savedBattery.byteLength,
          );
          this.mountedSlots.set(CPS_MEDIA_SLOT.EEPROM, {
            slotId: eepEntry.slotId,
            name: `${file.name.replace(/\.(cps|cps1|cps2|zip|bin|rom)$/i, "")}.eep`,
            sizeBytes: eepEntry.sizeBytes,
            writable: true,
            dirty: false,
            opfsKey: eepEntry.opfsKey,
          });
        } else if (this.systemSlug === "ws") {
          const savName = `${file.name.replace(/\.(ws|wsc)$/i, "")}.sav`;
          this.mountedSlots.set(WS_MEDIA_SLOT.SRAM, {
            slotId: WS_MEDIA_SLOT.SRAM,
            name: savName,
            sizeBytes: savedBattery.byteLength,
            writable: true,
            dirty: false,
            opfsKey: wsSramFilename(this.currentMediaKey),
          });
        } else if (this.systemSlug === "ngp") {
          const ngfName = `${file.name.replace(/\.(ngp|ngc|npc)$/i, "")}.ngf`;
          this.mountedSlots.set(NGP_MEDIA_SLOT.FLASH, {
            slotId: NGP_MEDIA_SLOT.FLASH,
            name: ngfName,
            sizeBytes: savedBattery.byteLength,
            writable: true,
            dirty: false,
            opfsKey: ngpFlashFilename(this.currentMediaKey),
          });
        } else if (this.systemSlug === "vb") {
          const savName = `${file.name.replace(/\.(vb|vboy|bin)$/i, "")}.sav`;
          this.mountedSlots.set(VB_MEDIA_SLOT.SRAM, {
            slotId: VB_MEDIA_SLOT.SRAM,
            name: savName,
            sizeBytes: savedBattery.byteLength,
            writable: true,
            dirty: false,
            opfsKey: vbSramFilename(this.currentMediaKey),
          });
        } else if (this.systemSlug === "coleco") {
          const eepName = `${file.name.replace(/\.(col|rom|bin)$/i, "")}.eep`;
          this.mountedSlots.set(COLECO_MEDIA_SLOT.SAVE, {
            slotId: COLECO_MEDIA_SLOT.SAVE,
            name: eepName,
            sizeBytes: savedBattery.byteLength,
            writable: true,
            dirty: false,
            opfsKey: colecoSaveFilename(this.currentMediaKey),
          });
        } else if (this.systemSlug === "lynx") {
          const eepName = `${file.name.replace(/\.(lnx|lyx|o|bin|rom)$/i, "")}.eep`;
          this.mountedSlots.set(LYNX_MEDIA_SLOT.EEPROM, {
            slotId: LYNX_MEDIA_SLOT.EEPROM,
            name: eepName,
            sizeBytes: savedBattery.byteLength,
            writable: true,
            dirty: false,
            opfsKey: lynxEepromFilename(this.currentMediaKey),
          });
        }
      } else if (this.systemSlug === "cps") {
        const eepEntry = createInitialCpsEepromSlotEntry(this.currentMediaKey);
        this.mountedSlots.set(CPS_MEDIA_SLOT.EEPROM, {
          slotId: eepEntry.slotId,
          name: `${file.name.replace(/\.(cps|cps1|cps2|zip|bin|rom)$/i, "")}.eep`,
          sizeBytes: eepEntry.sizeBytes,
          writable: true,
          dirty: false,
          opfsKey: eepEntry.opfsKey,
        });
      }
    }
    if (this.systemSlug === "atari" && slotId === ATARI_MEDIA_SLOT.CARTRIDGE) {
      const saveKeyName = atariSaveKeyEepromFilename(this.currentMediaKey);
      const savedSaveKey = await this.opfs.readBytes("saves", saveKeyName);
      if (savedSaveKey) {
        this.workerClient?.mountMediaBytes(
          ATARI_MEDIA_SLOT.SAVEKEY_EEPROM,
          saveKeyName,
          savedSaveKey,
          true,
        );
      }
      const saveKeyEntry = createInitialAtariSaveKeySlotEntry(
        this.currentMediaKey,
        savedSaveKey?.byteLength,
      );
      this.mountedSlots.set(saveKeyEntry.slotId, {
        slotId: saveKeyEntry.slotId,
        name: `${file.name.replace(/\.(a26|a78|bin)$/i, "")}.eep`,
        sizeBytes: saveKeyEntry.sizeBytes,
        writable: true,
        dirty: false,
        opfsKey: saveKeyEntry.opfsKey,
      });
    }
    await this.refreshStoragePanel();
  }

  private async handleDroppedOrSelectedFiles(files: readonly File[]): Promise<void> {
    const selection = partitionDroppedMediaFiles(files, this.systemSlug);
    if (!selection) return;
    if (selection.kind === "dc-gdi-bundle") {
      await this.handleDcGdiBundle(selection.gdiFile, selection.companionFiles, false);
      return;
    }
    if (selection.kind === "saturn-cue-bundle") {
      await this.handleSaturnCueBundle(selection.cueFile, selection.companionFiles, false);
      return;
    }
    if (selection.kind === "dos-cue-bundle") {
      await this.handleDosCueBundle(selection.cueFile, selection.companionFiles, false);
      return;
    }
    if (selection.kind === "fmtowns-cue-bundle") {
      await this.handleFmTownsCueBundle(selection.cueFile, selection.companionFiles, false);
      return;
    }
    if (selection.kind === "mcd-cue-bundle") {
      await this.handleMcdCueBundle(selection.cueFile, selection.companionFiles, false);
      return;
    }
    if (selection.kind === "neogeo-rom-bundle") {
      await this.handleArcadeRomBundle("neogeo", selection.files);
      for (const saveFile of selection.companionSaveFiles ?? []) {
        await this.handleDroppedOrSelectedFile(saveFile);
      }
      return;
    }
    if (selection.kind === "cps-rom-bundle") {
      await this.handleArcadeRomBundle("cps", selection.files);
      for (const saveFile of selection.companionSaveFiles ?? []) {
        await this.handleDroppedOrSelectedFile(saveFile);
      }
      return;
    }
    // Also detect multi-file Saturn / Mega-CD / FM Towns .cue + companion .bin/.iso drops when another system is active.
    if (files.length > 1) {
      const cueFile = files.find((f) => f.name.toLowerCase().endsWith(".cue"));
      if (cueFile) {
        const companions = files.filter((f) => f !== cueFile);
        for (const comp of companions) {
          const compLower = comp.name.toLowerCase();
          if (
            compLower.endsWith(".bin") ||
            compLower.endsWith(".iso") ||
            compLower.endsWith(".raw") ||
            compLower.endsWith(".img")
          ) {
            try {
              const sliceLen = Math.min(comp.size, 40960);
              const sample = new Uint8Array(await comp.slice(0, sliceLen).arrayBuffer());
              const detectedCue = detectSystemFromMedia(comp.name, sample);
              if (detectedCue === "saturn") {
                await this.handleSaturnCueBundle(cueFile, companions, false);
                return;
              }
              if (detectedCue === "mcd") {
                await this.handleMcdCueBundle(cueFile, companions, false);
                return;
              }
              if (detectedCue === "fmtowns") {
                await this.handleFmTownsCueBundle(cueFile, companions, false);
                return;
              }
            } catch {
              // Ignore header sniff errors and continue normal routing
            }
          }
        }
      }
    }
    await this.handleDroppedOrSelectedFile(selection.file);
    for (const saveFile of selection.companionSaveFiles ?? []) {
      await this.handleDroppedOrSelectedFile(saveFile);
    }
  }

  private async handleSaturnCueBundle(
    cueFile: File,
    companionFiles: readonly File[],
    swap: boolean,
  ): Promise<void> {
    if (this.systemSlug !== "saturn") {
      await this.switchSystem("saturn");
      if ((this.systemSlug as SystemSlug) !== "saturn") {
        return;
      }
    } else {
      await this.systemInitBarrier.promise;
    }

    const cueText = await cueFile.text();
    const matchRes = matchCueTrackFiles(cueText, companionFiles);
    if (matchRes.referencedTracks.length === 0) {
      this.toast.show(
        `'${cueFile.name}' does not contain valid Saturn .cue FILE entries.`,
        "error",
        5500,
      );
      return;
    }
    if (matchRes.missingRequired.length > 0 || matchRes.matched.length === 0) {
      const missingList =
        matchRes.missingRequired.length > 0 ? matchRes.missingRequired : matchRes.missing;
      this.toast.show(
        `Saturn .cue '${cueFile.name}' is missing companion track file(s): ${missingList.join(", ")}. Select or drop the .cue together with its companion .bin/.iso/.wav/.raw track files.`,
        "error",
        6500,
      );
      return;
    }
    if (matchRes.missingOptionalAudio.length > 0) {
      this.toast.show(
        `Saturn .cue '${cueFile.name}' is missing optional CD-DA audio track(s): ${matchRes.missingOptionalAudio.join(", ")}. Continuing with available tracks.`,
        "warn",
        5500,
      );
    }

    if (this.serverConnected && this.serverCore) {
      this.toast.show(
        `Multi-track Saturn .cue '${cueFile.name}' requires companion track files on disk in Local Server mode — boot it from the Local Server Library (--roms-dir) or drop a single-file .chd/.iso.`,
        "warn",
        6500,
      );
      return;
    }

    const totalSize =
      cueFile.size + matchRes.matched.reduce((acc, m) => acc + m.file.size, 0);
    if (!swap) {
      await this.flushCtrl.flushNow("eject");
      this.locks.release(this.currentMediaKey);
      this.currentMediaKey = `saturn-${cueFile.name}`;
      await this.acquireSaveLock(this.currentMediaKey);
    }
    this.currentFile = cueFile;
    this.mountedSlots.set(SATURN_MEDIA_SLOT.DISC, {
      slotId: SATURN_MEDIA_SLOT.DISC,
      name: cueFile.name,
      sizeBytes: totalSize,
      writable: false,
      dirty: false,
      opfsKey: `saturn-dsk-${cueFile.name}`,
    });
    this.hasMountedMedia = true;
    this.currentMediaName = cueFile.name;
    this.pacer.resetClock();
    this.syncEmptyStateOverlay();
    if (this.running) {
      void this.audio.resume();
    }
    this.toolbarEl.update({ mediaName: cueFile.name });
    this.workerClient?.mountSaturnCueBundle(
      cueFile.name,
      cueText,
      matchRes.matched.map((m) => ({ name: m.trackName, file: m.file })),
      swap,
    );
    await this.refreshStoragePanel();
  }

  private async handleDosCueBundle(
    cueFile: File,
    companionFiles: readonly File[],
    swap: boolean,
  ): Promise<void> {
    if (this.systemSlug !== "dos") {
      await this.switchSystem("dos");
      if ((this.systemSlug as SystemSlug) !== "dos") {
        return;
      }
    } else {
      await this.systemInitBarrier.promise;
    }

    const cueText = await cueFile.text();
    const matchRes = matchCueTrackFiles(cueText, companionFiles);
    if (matchRes.referencedTracks.length === 0) {
      this.toast.show(
        `'${cueFile.name}' does not contain valid MS-DOS .cue FILE entries.`,
        "error",
        5500,
      );
      return;
    }
    if (matchRes.missingRequired.length > 0 || matchRes.matched.length === 0) {
      const missingList =
        matchRes.missingRequired.length > 0 ? matchRes.missingRequired : matchRes.missing;
      this.toast.show(
        `MS-DOS .cue '${cueFile.name}' is missing companion track file(s): ${missingList.join(", ")}. Select or drop the .cue together with its companion .bin/.iso/.wav/.raw track files.`,
        "error",
        6500,
      );
      return;
    }
    if (matchRes.missingOptionalAudio.length > 0) {
      this.toast.show(
        `MS-DOS .cue '${cueFile.name}' is missing optional CD-DA audio track(s): ${matchRes.missingOptionalAudio.join(", ")}. Continuing with available tracks.`,
        "warn",
        5500,
      );
    }

    const totalSize =
      cueFile.size + matchRes.matched.reduce((acc, m) => acc + m.file.size, 0);
    if (this.serverConnected && this.serverCore) {
      try {
        this.syncServerCanvases("dos");
        const res = await this.serverCore.mountCueBundle(
          cueText,
          matchRes.matched.map((m) => ({ name: m.trackName, file: m.file })),
          { systemSlug: "dos", slotId: DOS_MEDIA_SLOT.CDROM, swap },
        );
        this.serverSystemLoaded = true;
        this.currentFile = cueFile;
        this.mountedSlots.set(DOS_MEDIA_SLOT.CDROM, {
          slotId: DOS_MEDIA_SLOT.CDROM,
          name: cueFile.name,
          sizeBytes: totalSize,
          writable: false,
          dirty: false,
          opfsKey: `dos-cdrom-${cueFile.name}`,
        });
        this.hasMountedMedia = true;
        const primarySlot = this.mountedSlots.get(0) ?? this.mountedSlots.get(DOS_MEDIA_SLOT.CDROM);
        this.currentMediaName = primarySlot?.name ?? cueFile.name;
        this.pacer.resetClock();
        this.syncEmptyStateOverlay();
        if (!swap) {
          await this.syncServerOpfsFirmware("dos");
        }
        this.forwardServerConfig(buildDosServerConfigPayload(this.dosConfig));
        this.syncServerDisplayCalibration();
        if (this.running) {
          void this.audio.resume();
        }
        this.toolbarEl.update({ mediaName: this.currentMediaName, serverConnected: true });
        this.toast.show(
          `${swap ? "Swapped" : "Mounted"} MS-DOS CD-ROM '${cueFile.name}' on Local Server (${res.tracksMounted} track${res.tracksMounted === 1 ? "" : "s"} · ${(res.totalBytes / (1024 * 1024)).toFixed(1)} MiB).`,
          "info",
          3600,
        );
        await this.refreshStoragePanel();
      } catch (err) {
        this.toast.show(
          `Local Server MS-DOS .cue mount failed: ${err instanceof Error ? err.message : String(err)}`,
          "error",
          6500,
        );
      }
      return;
    }

    this.currentFile = cueFile;
    this.mountedSlots.set(DOS_MEDIA_SLOT.CDROM, {
      slotId: DOS_MEDIA_SLOT.CDROM,
      name: cueFile.name,
      sizeBytes: totalSize,
      writable: false,
      dirty: false,
      opfsKey: `dos-cdrom-${cueFile.name}`,
    });
    this.hasMountedMedia = true;
    const primarySlot = this.mountedSlots.get(0) ?? this.mountedSlots.get(DOS_MEDIA_SLOT.CDROM);
    this.currentMediaName = primarySlot?.name ?? cueFile.name;
    this.pacer.resetClock();
    this.syncEmptyStateOverlay();
    if (this.running) {
      void this.audio.resume();
    }
    this.toolbarEl.update({ mediaName: this.currentMediaName });
    this.workerClient?.mountDosCueBundle(
      cueFile.name,
      cueText,
      matchRes.matched.map((m) => ({ name: m.trackName, file: m.file })),
      swap,
    );
    await this.refreshStoragePanel();
  }

  private async handleFmTownsCueBundle(
    cueFile: File,
    companionFiles: readonly File[],
    swap: boolean,
  ): Promise<void> {
    if (this.systemSlug !== "fmtowns") {
      await this.switchSystem("fmtowns");
      if ((this.systemSlug as SystemSlug) !== "fmtowns") {
        return;
      }
    } else {
      await this.systemInitBarrier.promise;
    }

    const cueText = await cueFile.text();
    const matchRes = matchCueTrackFiles(cueText, companionFiles);
    if (matchRes.referencedTracks.length === 0) {
      this.toast.show(
        `'${cueFile.name}' does not contain valid FM Towns .cue FILE entries.`,
        "error",
        5500,
      );
      return;
    }
    if (matchRes.missingRequired.length > 0 || matchRes.matched.length === 0) {
      const missingList =
        matchRes.missingRequired.length > 0 ? matchRes.missingRequired : matchRes.missing;
      this.toast.show(
        `FM Towns .cue '${cueFile.name}' is missing companion track file(s): ${missingList.join(", ")}. Select or drop the .cue together with its companion .bin/.iso/.wav/.raw track files.`,
        "error",
        6500,
      );
      return;
    }
    if (matchRes.missingOptionalAudio.length > 0) {
      this.toast.show(
        `FM Towns .cue '${cueFile.name}' is missing optional CD-DA audio track(s): ${matchRes.missingOptionalAudio.join(", ")}. Continuing with available tracks.`,
        "warn",
        5500,
      );
    }

    const totalSize =
      cueFile.size + matchRes.matched.reduce((acc, m) => acc + m.file.size, 0);
    if (this.serverConnected && this.serverCore) {
      try {
        this.syncServerCanvases("fmtowns");
        const res = await this.serverCore.mountCueBundle(
          cueText,
          matchRes.matched.map((m) => ({ name: m.trackName, file: m.file })),
          { systemSlug: "fmtowns", slotId: FMTOWNS_MEDIA_SLOT.CDROM, swap },
        );
        this.serverSystemLoaded = true;
        this.currentFile = cueFile;
        this.mountedSlots.set(FMTOWNS_MEDIA_SLOT.CDROM, {
          slotId: FMTOWNS_MEDIA_SLOT.CDROM,
          name: cueFile.name,
          sizeBytes: totalSize,
          writable: false,
          dirty: false,
          opfsKey: `fmtowns-cdrom-${cueFile.name}`,
        });
        this.hasMountedMedia = true;
        this.currentMediaName = cueFile.name;
        this.pacer.resetClock();
        this.syncEmptyStateOverlay();
        if (!swap) {
          await this.syncServerOpfsFirmware("fmtowns");
        }
        this.forwardServerConfig(buildFmTownsServerConfigPayload(this.fmtownsConfig));
        this.syncServerDisplayCalibration();
        if (this.running) {
          void this.audio.resume();
        }
        this.toolbarEl.update({ mediaName: cueFile.name, serverConnected: true });
        this.toast.show(
          `${swap ? "Swapped" : "Mounted"} FM Towns CD-ROM '${cueFile.name}' on Local Server (${res.tracksMounted} track${res.tracksMounted === 1 ? "" : "s"} · ${(res.totalBytes / (1024 * 1024)).toFixed(1)} MiB).`,
          "info",
          3600,
        );
        await this.refreshStoragePanel();
      } catch (err) {
        this.toast.show(
          `Local Server FM Towns .cue mount failed: ${err instanceof Error ? err.message : String(err)}`,
          "error",
          6500,
        );
      }
      return;
    }

    if (!swap) {
      await this.flushCtrl.flushNow("eject");
      this.locks.release(this.currentMediaKey);
      this.currentMediaKey = `fmtowns-${cueFile.name}`;
      await this.acquireSaveLock(this.currentMediaKey);
    }
    this.currentFile = cueFile;
    this.mountedSlots.set(FMTOWNS_MEDIA_SLOT.CDROM, {
      slotId: FMTOWNS_MEDIA_SLOT.CDROM,
      name: cueFile.name,
      sizeBytes: totalSize,
      writable: false,
      dirty: false,
      opfsKey: `fmtowns-cdrom-${cueFile.name}`,
    });
    this.hasMountedMedia = true;
    this.currentMediaName = cueFile.name;
    this.pacer.resetClock();
    this.syncEmptyStateOverlay();
    if (this.running) {
      void this.audio.resume();
    }
    this.toolbarEl.update({ mediaName: cueFile.name });
    this.workerClient?.mountFmTownsCueBundle(
      cueFile.name,
      cueText,
      matchRes.matched.map((m) => ({ name: m.trackName, file: m.file })),
      swap,
    );
    await this.refreshStoragePanel();
  }

  private async handleMcdCueBundle(
    cueFile: File,
    companionFiles: readonly File[],
    swap: boolean,
  ): Promise<void> {
    if (this.systemSlug !== "mcd") {
      await this.switchSystem("mcd");
      if ((this.systemSlug as SystemSlug) !== "mcd") {
        return;
      }
    } else {
      await this.systemInitBarrier.promise;
    }

    const cueText = await cueFile.text();
    const matchRes = matchCueTrackFiles(cueText, companionFiles);
    if (matchRes.referencedTracks.length === 0) {
      this.toast.show(
        `'${cueFile.name}' does not contain valid Mega-CD .cue FILE entries.`,
        "error",
        5500,
      );
      return;
    }
    if (matchRes.missingRequired.length > 0 || matchRes.matched.length === 0) {
      const missingList =
        matchRes.missingRequired.length > 0 ? matchRes.missingRequired : matchRes.missing;
      this.toast.show(
        `Mega-CD .cue '${cueFile.name}' is missing companion track file(s): ${missingList.join(", ")}. Select or drop the .cue together with its companion .bin/.iso/.wav/.raw track files.`,
        "error",
        6500,
      );
      return;
    }
    if (matchRes.missingOptionalAudio.length > 0) {
      this.toast.show(
        `Mega-CD .cue '${cueFile.name}' is missing optional CD-DA audio track(s): ${matchRes.missingOptionalAudio.join(", ")}. Continuing with available tracks.`,
        "warn",
        5500,
      );
    }

    const totalSize =
      cueFile.size + matchRes.matched.reduce((acc, m) => acc + m.file.size, 0);
    if (this.serverConnected && this.serverCore) {
      try {
        this.syncServerCanvases("mcd");
        const res = await this.serverCore.mountCueBundle(
          cueText,
          matchRes.matched.map((m) => ({ name: m.trackName, file: m.file })),
          { systemSlug: "mcd", slotId: MCD_MEDIA_SLOT.DISC, swap },
        );
        this.serverSystemLoaded = true;
        this.currentFile = cueFile;
        this.mountedSlots.set(MCD_MEDIA_SLOT.DISC, {
          slotId: MCD_MEDIA_SLOT.DISC,
          name: cueFile.name,
          sizeBytes: totalSize,
          writable: false,
          dirty: false,
          opfsKey: `mcd-disc-${cueFile.name}`,
        });
        this.hasMountedMedia = true;
        this.currentMediaName = cueFile.name;
        this.pacer.resetClock();
        this.syncEmptyStateOverlay();
        if (!swap) {
          await this.syncServerOpfsFirmware("mcd");
        }
        this.forwardServerConfig(buildMcdServerConfigPayload(this.mcdConfig));
        this.syncServerDisplayCalibration();
        if (this.running) {
          void this.audio.resume();
        }
        this.toolbarEl.update({ mediaName: cueFile.name, serverConnected: true });
        this.toast.show(
          `${swap ? "Swapped" : "Mounted"} Mega-CD disc '${cueFile.name}' on Local Server (${res.tracksMounted} track${res.tracksMounted === 1 ? "" : "s"} · ${(res.totalBytes / (1024 * 1024)).toFixed(1)} MiB).`,
          "info",
          3600,
        );
        await this.refreshStoragePanel();
      } catch (err) {
        this.toast.show(
          `Local Server Mega-CD .cue mount failed: ${err instanceof Error ? err.message : String(err)}`,
          "error",
          6500,
        );
      }
      return;
    }

    if (!swap) {
      await this.flushCtrl.flushNow("eject");
      this.locks.release(this.currentMediaKey);
      this.currentMediaKey = `mcd-${cueFile.name}`;
      await this.acquireSaveLock(this.currentMediaKey);
    }
    this.currentFile = cueFile;
    this.mountedSlots.set(MCD_MEDIA_SLOT.DISC, {
      slotId: MCD_MEDIA_SLOT.DISC,
      name: cueFile.name,
      sizeBytes: totalSize,
      writable: false,
      dirty: false,
      opfsKey: `mcd-disc-${cueFile.name}`,
    });
    this.hasMountedMedia = true;
    this.currentMediaName = cueFile.name;
    this.pacer.resetClock();
    this.syncEmptyStateOverlay();
    if (this.running) {
      void this.audio.resume();
    }
    this.toolbarEl.update({ mediaName: cueFile.name });
    this.workerClient?.mountMcdCueBundle(
      cueFile.name,
      cueText,
      matchRes.matched.map((m) => ({ name: m.trackName, file: m.file })),
      swap,
    );
    await this.refreshStoragePanel();
  }

  private async handleDcGdiBundle(
    gdiFile: File,
    companionFiles: readonly File[],
    swap: boolean,
  ): Promise<void> {
    if (this.systemSlug !== "dc") {
      await this.switchSystem("dc");
      if ((this.systemSlug as SystemSlug) !== "dc") {
        return;
      }
    } else {
      await this.systemInitBarrier.promise;
    }

    const gdiText = await gdiFile.text();
    const matchRes = matchGdiTrackFiles(gdiText, companionFiles);
    if (matchRes.referencedTracks.length === 0) {
      this.toast.show(
        `'${gdiFile.name}' does not contain valid Dreamcast .gdi track entries.`,
        "warn",
        5000,
      );
      return;
    }
    if (matchRes.missing.length > 0) {
      this.toast.show(
        `Multi-track .gdi '${gdiFile.name}' is missing companion track file(s): ${matchRes.missing.join(", ")}. Select or drop the .gdi together with all companion .bin/.raw tracks.`,
        "warn",
        6500,
      );
      return;
    }

    if (this.serverConnected && this.serverCore) {
      this.toast.show(
        `Multi-track .gdi '${gdiFile.name}' requires companion track files on disk in Local Server mode — boot it from the Local Server Library (--roms-dir) or drop a single-file .chd/.cdi.`,
        "warn",
        6500,
      );
      return;
    }

    const totalSize =
      gdiFile.size + matchRes.matched.reduce((acc, m) => acc + m.file.size, 0);
    if (!swap) {
      await this.flushCtrl.flushNow("eject");
      this.locks.release(this.currentMediaKey);
      this.currentMediaKey = `dc-${gdiFile.name}`;
      await this.acquireSaveLock(this.currentMediaKey);
    }
    this.currentFile = gdiFile;
    this.mountedSlots.set(DC_MEDIA_SLOT.DISC, {
      slotId: DC_MEDIA_SLOT.DISC,
      name: gdiFile.name,
      sizeBytes: totalSize,
      writable: false,
      dirty: false,
      opfsKey: `dc-dsk-${gdiFile.name}`,
    });
    this.hasMountedMedia = true;
    this.currentMediaName = gdiFile.name;
    this.pacer.resetClock();
    this.syncEmptyStateOverlay();
    this.syncVmuBezelVisibility();
    if (this.running) {
      void this.audio.resume();
    }
    this.toolbarEl.update({ mediaName: gdiFile.name });
    this.workerClient?.mountDcGdiBundle(
      gdiFile.name,
      gdiText,
      matchRes.matched.map((m) => ({ name: m.trackName, file: m.file })),
      swap,
    );
    await this.refreshStoragePanel();
  }

  private async handleArcadeRomBundle(
    targetSlug: "neogeo" | "cps",
    files: readonly File[],
  ): Promise<void> {
    if (files.length === 0) return;
    if (this.systemSlug !== targetSlug) {
      await this.switchSystem(targetSlug);
      if ((this.systemSlug as SystemSlug) !== targetSlug) {
        return;
      }
    } else {
      await this.systemInitBarrier.promise;
    }

    const firstStem = (files[0]?.name ?? `${targetSlug}-bundle`)
      .replace(/\.[^.]+$/, "")
      .replace(/[^a-zA-Z0-9._-]+/g, "_");
    const bundleName = `${firstStem || `${targetSlug}-bundle`}.zip`;
    const bundledFile = await createStreamingRomBundleZipFile(files, bundleName);

    if (this.serverConnected && this.serverCore) {
      try {
        this.syncServerCanvases(targetSlug);
        const mode = await this.serverCore.mountDragFile(0, bundledFile, targetSlug);
        this.serverSystemLoaded = true;
        this.hasMountedMedia = true;
        this.currentMediaName = bundleName;
        this.pacer.resetClock();
        if (targetSlug === "neogeo") {
          await this.syncServerOpfsFirmware("neogeo");
        }
        this.forwardServerConfig(
          targetSlug === "neogeo"
            ? buildNeoGeoServerConfigPayload(this.neogeoConfig)
            : buildCpsServerConfigPayload(this.cpsConfig),
        );
        this.syncServerDisplayCalibration();
        this.toolbarEl.update({ mediaName: bundleName, serverConnected: true });
        this.toast.show(
          `Packed ${files.length} unencrypted ${targetSlug === "neogeo" ? "Neo Geo" : "CPS"} ROM file(s) into '${bundleName}' (${mode}).`,
          "info",
          3600,
        );
      } catch (err) {
        this.toast.show(
          `Server bundle mount failed: ${err instanceof Error ? err.message : String(err)}`,
          "error",
        );
      }
      return;
    }

    this.toast.show(
      `Packed ${files.length} unencrypted ${targetSlug === "neogeo" ? "Neo Geo" : "CPS"} ROM file(s) into '${bundleName}' (streaming STORE ZIP).`,
      "info",
      3200,
    );
    await this.mountFileIntoSlot(0, bundledFile);
  }

  private async handleDroppedOrSelectedFile(file: File): Promise<void> {
    const lower = file.name.toLowerCase();
    if (lower.endsWith(".gdi")) {
      await this.handleDcGdiBundle(file, [], false);
      return;
    }
    if (lower.endsWith(".cue") && this.systemSlug === "saturn") {
      await this.handleSaturnCueBundle(file, [], false);
      return;
    }
    if (lower.endsWith(".cue") && this.systemSlug === "dos") {
      await this.handleDosCueBundle(file, [], false);
      return;
    }
    if (lower.endsWith(".cue") && this.systemSlug === "fmtowns") {
      await this.handleFmTownsCueBundle(file, [], false);
      return;
    }
    if (lower.endsWith(".cue") && this.systemSlug === "mcd") {
      await this.handleMcdCueBundle(file, [], false);
      return;
    }
    if (lower.endsWith(".wshader.json")) {
      this.applyCustomShaderJson(file.name, await file.text());
      return;
    }
    if (lower.endsWith(".pal")) {
      try {
        const rgb = parsePalFile(new Uint8Array(await file.arrayBuffer()));
        this.workerClient?.setPalette(rgb);
        this.displayPanelEl.update({ paletteName: file.name });
        this.toast.show(`Loaded palette '${file.name}'.`, "info");
      } catch (err) {
        this.toast.show(err instanceof Error ? err.message : String(err), "warn");
      }
      return;
    }
    if (lower.endsWith(".wstate")) {
      try {
        const stateBytes = new Uint8Array(await file.arrayBuffer());
        if (this.serverConnected && this.serverCore) {
          await this.serverCore.loadState(stateBytes);
        } else {
          await this.workerClient?.loadState(stateBytes);
        }
        this.toast.show(`Loaded SaveState '${file.name}'.`, "info");
      } catch (err) {
        this.toast.show(err instanceof Error ? err.message : String(err), "warn");
      }
      return;
    }
    if (lower.endsWith(".wmov")) {
      this.workerClient?.startMoviePlay(new Uint8Array(await file.arrayBuffer()));
      return;
    }

    let headerSample: Uint8Array | undefined;
    if (
      lower.endsWith(".iso") ||
      lower.endsWith(".bin") ||
      lower.endsWith(".img") ||
      lower.endsWith(".vhd") ||
      lower.endsWith(".hd0") ||
      lower.endsWith(".exe") ||
      lower.endsWith(".psexe") ||
      lower.endsWith(".psx") ||
      lower.endsWith(".chd") ||
      lower.endsWith(".neo") ||
      lower.endsWith(".cps") ||
      lower.endsWith(".cps1") ||
      lower.endsWith(".cps2") ||
      lower.endsWith(".rom") ||
      lower.endsWith(".hdf") ||
      lower.endsWith(".crt") ||
      lower.endsWith(".t64") ||
      lower.endsWith(".tap")
    ) {
      try {
        const sliceLen = Math.min(file.size, 40960);
        headerSample = new Uint8Array(await file.slice(0, sliceLen).arrayBuffer());
      } catch {
        headerSample = undefined;
      }
    }
    const detected = detectSystemFromMedia(file.name, headerSample, file.size);
    if (
      detected &&
      detected !== this.systemSlug &&
      !shouldKeepActiveSystemForSharedOpticalMedia(
        this.systemSlug,
        detected,
        file.name,
        headerSample,
      )
    ) {
      await this.switchSystem(detected);
      if (this.systemSlug !== detected) {
        return;
      }
    } else {
      await this.systemInitBarrier.promise;
    }

    const targetSlot = detectMediaSlotForFilename(
      this.systemSlug,
      file.name,
      new Set(this.mountedSlots.keys()),
      file.size,
      headerSample,
    );
    if (this.serverConnected && this.serverCore) {
      await this.mountServerFileIntoSlot(targetSlot, file);
      return;
    }
    await this.mountFileIntoSlot(targetSlot, file);
  }

  private applyCustomShaderJson(filename: string, jsonText: string): void {
    const parsed = parseCustomShaderPreset(jsonText);
    if (!parsed.ok || !parsed.preset) {
      // Automatically fall back to Nearest Integer with clean warning toast
      void this.workerClient?.setBuiltInShader("nearest-integer");
      this.activeShaderId = "nearest-integer";
      this.activeShaderName = "Nearest Integer";
      this.displayPanelEl.update({
        shaderId: "nearest-integer",
        activeShaderName: "Nearest Integer",
      });
      this.toast.show(
        `${filename}: ${parsed.error ?? "Invalid shader preset"} — fell back to Nearest Integer.`,
        "warn",
        6500,
      );
      return;
    }
    void this.workerClient?.setCustomShader(parsed.preset);
  }

  private async saveStateToSlot(slot: number): Promise<void> {
    const core = this.serverConnected ? this.serverCore : this.workerClient;
    if (!core) return;
    if (this.readOnlyConflict) {
      this.toast.show("Cannot overwrite OPFS SaveState while in Read-Only Lock Conflict mode.", "warn");
      return;
    }
    try {
      const bytes = await core.saveState();
      await this.opfs.writeBytes("states", `${this.currentMediaKey}-slot${slot}.wstate`, bytes);
      this.toast.show(`Saved Slot ${slot} (${(bytes.byteLength / 1024).toFixed(1)} KiB).`, "info", 2200);
      await this.refreshStoragePanel();
    } catch (err) {
      if (isOpfsLockError(err)) {
        this.locks.markSyncHandleConflict(this.currentMediaKey);
      }
      this.toast.show(`SaveState failed: ${err instanceof Error ? err.message : String(err)}`, "warn");
    }
  }

  private async loadStateFromSlot(slot: number): Promise<void> {
    const core = this.serverConnected ? this.serverCore : this.workerClient;
    if (!core) return;
    const bytes = await this.opfs.readBytes("states", `${this.currentMediaKey}-slot${slot}.wstate`);
    if (!bytes) {
      this.toast.show(`Slot ${slot} is empty.`, "warn", 2000);
      return;
    }
    try {
      await core.loadState(bytes);
      this.toast.show(`Loaded Slot ${slot}.`, "info", 2000);
    } catch (err) {
      this.toast.show(`LoadState failed: ${err instanceof Error ? err.message : String(err)}`, "warn");
    }
  }

  private async pinCurrentMedia(): Promise<void> {
    if (!this.currentFile) return;
    try {
      this.toast.show(`Pinning '${this.currentFile.name}' to OPFS Library...`, "info", 3000);
      await this.opfs.pinMediaFile(this.currentFile.name, this.currentFile);
      this.toast.show(`Pinned '${this.currentFile.name}' to OPFS Library.`, "info");
      await this.refreshStoragePanel();
    } catch (err) {
      this.toast.show(`Pin failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    }
  }

  private async acquireSaveLock(resourceKey: string): Promise<void> {
    const state = await this.locks.acquire(resourceKey);
    if (state.status === "read-only-conflict") {
      this.setReadOnlyConflict(true, state.reason ?? "Held by another browser tab.");
    } else {
      this.syncReadOnlyConflictBanner();
    }
  }

  private syncReadOnlyConflictBanner(): void {
    const remaining = this.locks.getFirstConflict();
    if (remaining) {
      this.setReadOnlyConflict(true, remaining.reason ?? "Held by another browser tab.");
    } else {
      this.setReadOnlyConflict(false, "");
    }
  }

  private setReadOnlyConflict(conflict: boolean, reason: string): void {
    this.readOnlyConflict = conflict;
    this.readOnlyReason = reason;
    this.conflictBannerEl.hidden = !conflict;
    if (conflict) {
      this.conflictMsgEl.textContent = `OPFS Lock Conflict (Read-Only Mode): ${reason}`;
    }
    void this.refreshStoragePanel();
  }

  private async performBatteryFlush(reason: FlushReason): Promise<void> {
    if (!this.workerClient || this.readOnlyConflict) return;
    const bytes = await this.workerClient.flushBattery(reason);
    let flushedDcVmuA1 = false;
    let flushedSaturnBupInt = false;
    let flushedNeoGeoMemcard = false;
    let flushedFmTownsCmos = false;
    let flushedMcdBramInt = false;
    let flushedC64EasyFlash = false;
    let flushedAtariHsc = false;
    if (bytes) {
      const saveKey =
        (this.systemSlug === "c64"
          ? this.mountedSlots.get(C64_MEDIA_SLOT.EASYFLASH)?.opfsKey
          : undefined) ?? resolveBatteryFlushFilename(this.systemSlug, this.currentMediaKey);
      try {
        await this.opfs.writeBytes("saves", saveKey, bytes);
        if (this.systemSlug === "dc") {
          flushedDcVmuA1 = true;
          const vmuA1 = this.mountedSlots.get(DC_MEDIA_SLOT.VMU_A1);
          if (vmuA1) {
            vmuA1.dirty = false;
            vmuA1.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(DC_MEDIA_SLOT.VMU_A1);
        } else if (this.systemSlug === "saturn") {
          flushedSaturnBupInt = true;
          const bupInt = this.mountedSlots.get(SATURN_MEDIA_SLOT.BUP_INTERNAL);
          if (bupInt) {
            bupInt.dirty = false;
            bupInt.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(SATURN_MEDIA_SLOT.BUP_INTERNAL);
        } else if (this.systemSlug === "fmtowns") {
          flushedFmTownsCmos = true;
          const cmos = this.mountedSlots.get(FMTOWNS_MEDIA_SLOT.CMOS);
          if (cmos) {
            cmos.dirty = false;
            cmos.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(FMTOWNS_MEDIA_SLOT.CMOS);
        } else if (this.systemSlug === "mcd") {
          flushedMcdBramInt = true;
          const bramInt = this.mountedSlots.get(MCD_MEDIA_SLOT.BRAM_INTERNAL);
          if (bramInt) {
            bramInt.dirty = false;
            bramInt.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(MCD_MEDIA_SLOT.BRAM_INTERNAL);
        } else if (this.systemSlug === "neogeo") {
          flushedNeoGeoMemcard = true;
          const memcard = this.mountedSlots.get(NEOGEO_MEDIA_SLOT.MEMCARD);
          if (memcard) {
            memcard.dirty = false;
            memcard.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(NEOGEO_MEDIA_SLOT.MEMCARD);
        } else if (this.systemSlug === "cps") {
          const eep = this.mountedSlots.get(CPS_MEDIA_SLOT.EEPROM);
          if (eep) {
            eep.dirty = false;
            eep.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(CPS_MEDIA_SLOT.EEPROM);
        } else if (this.systemSlug === "32x") {
          const saveInfo = this.mountedSlots.get(SEGA32X_MEDIA_SLOT.SAVE);
          if (saveInfo) {
            saveInfo.dirty = false;
            saveInfo.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(SEGA32X_MEDIA_SLOT.SAVE);
        } else if (this.systemSlug === "snes") {
          const sramInfo = this.mountedSlots.get(SNES_MEDIA_SLOT.SRAM);
          if (sramInfo) {
            sramInfo.dirty = false;
            sramInfo.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(SNES_MEDIA_SLOT.SRAM);
        } else if (this.systemSlug === "nds") {
          const savInfo = this.mountedSlots.get(NDS_MEDIA_SLOT.SAVE_BACKUP);
          if (savInfo) {
            savInfo.dirty = false;
            savInfo.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(NDS_MEDIA_SLOT.SAVE_BACKUP);
        } else if (this.systemSlug === "psp") {
          const savInfo = this.mountedSlots.get(PSP_MEDIA_SLOT.MEMORY_STICK);
          if (savInfo) {
            savInfo.dirty = false;
            savInfo.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(PSP_MEDIA_SLOT.MEMORY_STICK);
        } else if (this.systemSlug === "gba") {
          const savInfo = this.mountedSlots.get(GBA_MEDIA_SLOT.SAVE);
          if (savInfo) {
            savInfo.dirty = false;
            savInfo.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(GBA_MEDIA_SLOT.SAVE);
        } else if (this.systemSlug === "gb") {
          const savInfo = this.mountedSlots.get(GB_MEDIA_SLOT.SAVE_RAM);
          if (savInfo) {
            savInfo.dirty = false;
            savInfo.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(GB_MEDIA_SLOT.SAVE_RAM);
        } else if (this.systemSlug === "pce") {
          const bramInfo = this.mountedSlots.get(PCE_MEDIA_SLOT.BRAM);
          if (bramInfo) {
            bramInfo.dirty = false;
            bramInfo.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(PCE_MEDIA_SLOT.BRAM);
        } else if (this.systemSlug === "md") {
          const saveInfo = this.mountedSlots.get(MD_MEDIA_SLOT.SAVE);
          if (saveInfo) {
            saveInfo.dirty = false;
            saveInfo.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(MD_MEDIA_SLOT.SAVE);
        } else if (this.systemSlug === "sms") {
          const saveInfo = this.mountedSlots.get(SMS_MEDIA_SLOT.SAVE);
          if (saveInfo) {
            saveInfo.dirty = false;
            saveInfo.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(SMS_MEDIA_SLOT.SAVE);
        } else if (this.systemSlug === "n64") {
          const saveInfo = this.mountedSlots.get(N64_MEDIA_SLOT.SAVE);
          if (saveInfo) {
            saveInfo.dirty = false;
            saveInfo.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(N64_MEDIA_SLOT.SAVE);
        } else if (this.systemSlug === "ws") {
          const saveInfo = this.mountedSlots.get(WS_MEDIA_SLOT.SRAM);
          if (saveInfo) {
            saveInfo.dirty = false;
            saveInfo.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(WS_MEDIA_SLOT.SRAM);
        } else if (this.systemSlug === "ngp") {
          const saveInfo = this.mountedSlots.get(NGP_MEDIA_SLOT.FLASH);
          if (saveInfo) {
            saveInfo.dirty = false;
            saveInfo.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(NGP_MEDIA_SLOT.FLASH);
        } else if (this.systemSlug === "vb") {
          const saveInfo = this.mountedSlots.get(VB_MEDIA_SLOT.SRAM);
          if (saveInfo) {
            saveInfo.dirty = false;
            saveInfo.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(VB_MEDIA_SLOT.SRAM);
        } else if (this.systemSlug === "c64") {
          flushedC64EasyFlash = true;
          const saveInfo = this.mountedSlots.get(C64_MEDIA_SLOT.EASYFLASH);
          if (saveInfo) {
            saveInfo.dirty = false;
            saveInfo.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(C64_MEDIA_SLOT.EASYFLASH);
        } else if (this.systemSlug === "coleco") {
          const saveInfo = this.mountedSlots.get(COLECO_MEDIA_SLOT.SAVE);
          if (saveInfo) {
            saveInfo.dirty = false;
            saveInfo.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(COLECO_MEDIA_SLOT.SAVE);
        } else if (this.systemSlug === "atari") {
          flushedAtariHsc = true;
          const hscInfo = this.mountedSlots.get(ATARI_MEDIA_SLOT.HSC_NVRAM);
          if (hscInfo) {
            hscInfo.dirty = false;
            hscInfo.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(ATARI_MEDIA_SLOT.HSC_NVRAM);
        } else if (this.systemSlug === "lynx") {
          const saveInfo = this.mountedSlots.get(LYNX_MEDIA_SLOT.EEPROM);
          if (saveInfo) {
            saveInfo.dirty = false;
            saveInfo.sizeBytes = bytes.byteLength;
          }
          this.dirtyFloppySlots.delete(LYNX_MEDIA_SLOT.EEPROM);
        }
      } catch (err) {
        if (isOpfsLockError(err)) {
          this.locks.markSyncHandleConflict(this.currentMediaKey);
          return;
        }
        throw err;
      }
    }

    // Flush dirty writable floppy slots (.dsk) via 2s debounced / immediate OPFS persistence
    const slotsToFlush = (
      reason === "manual-save"
        ? Array.from(this.mountedSlots.values())
            .filter((s) => s.writable)
            .map((s) => s.slotId)
        : Array.from(this.dirtyFloppySlots)
    ).filter((slotId) =>
      shouldFlushMediaSlotInBatteryPass(this.systemSlug, slotId, {
        flushedNeoGeoMemcard,
        flushedDcVmuA1,
        flushedSaturnBupInt,
        flushedFmTownsCmos,
        flushedMcdBramInt,
        flushedC64EasyFlash,
        flushedAtariHsc,
      }),
    );
    for (const slotId of slotsToFlush) {
      await this.flushSingleFloppySlot(slotId, reason);
    }
  }

  private async flushSingleFloppySlot(slotId: number, reason: FlushReason): Promise<void> {
    if (!this.workerClient || this.readOnlyConflict) return;
    const info = this.mountedSlots.get(slotId);
    if (!info || !info.writable) return;
    if (this.locks.isReadOnly(info.opfsKey)) return;
    const bytes = await this.workerClient.flushMediaSlot(slotId, reason);
    if (!bytes || bytes.byteLength === 0) return;
    try {
      if (
        (this.systemSlug === "pc98" && slotId === PC98_MEDIA_SLOT.HDD0) ||
        (this.systemSlug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C) ||
        (this.systemSlug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0) ||
        (this.systemSlug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0)
      ) {
        await this.opfs.writeCowOverlay(info.opfsKey, bytes);
        info.dirty = false;
        this.dirtyFloppySlots.delete(slotId);
        return;
      }
      if (isDedicatedSaveNamespaceMediaSlot(this.systemSlug, slotId)) {
        if (
          this.systemSlug === "saturn" &&
          slotId === SATURN_MEDIA_SLOT.BUP_CART &&
          !shouldPersistSaturnCartBackupRam(this.saturnConfig.cartSlot, bytes)
        ) {
          info.dirty = false;
          this.dirtyFloppySlots.delete(slotId);
          return;
        }
        if (
          this.systemSlug === "mcd" &&
          slotId === MCD_MEDIA_SLOT.BRAM_CART &&
          !this.mcdConfig.bramCartEnabled
        ) {
          info.dirty = false;
          this.dirtyFloppySlots.delete(slotId);
          return;
        }
        await this.opfs.writeBytes("saves", info.opfsKey, bytes);
      } else {
        await this.opfs.writeFloppyImage(info.opfsKey, bytes);
      }
      info.dirty = false;
      info.sizeBytes = bytes.byteLength;
      this.dirtyFloppySlots.delete(slotId);
    } catch (err) {
      if (isOpfsLockError(err)) {
        this.locks.markSyncHandleConflict(info.opfsKey);
      } else {
        throw err;
      }
    }
  }

  private async loadCalibrationForSystem(slug: SystemSlug): Promise<void> {
    // Load per-system calibration (shared across Pure WASM and Local Native Server modes)
    const savedSysCal = await this.opfs.loadJson<CalibrationConfig>(`calibration-${slug}`);
    this.calibration = resolveSystemCalibrationConfig(slug, savedSysCal, {
      snesConfig: this.snesConfig,
      ndsConfig: this.ndsConfig,
      pspConfig: this.pspConfig,
      gbConfig: this.gbConfig,
      psxConfig: this.psxConfig,
      mdConfig: this.mdConfig,
      n64Config: this.n64Config,
      dcConfig: this.dcConfig,
      saturnConfig: this.saturnConfig,
      cpsConfig: this.cpsConfig,
      mcdConfig: this.mcdConfig,
      amigaConfig: this.amigaConfig,
    });
    if (slug === "nds") {
      this.input.setLidClosed(this.ndsConfig.lidClosed);
    } else if (slug === "psp") {
      this.input.setAnalogDeadzone(this.pspConfig.analogDeadzone);
      this.input.setAnalogCircularityClamp(this.pspConfig.analogCircularityClamp);
    }
  }

  private async initializeSystemRuntimeState(descriptor: SystemDescriptor): Promise<void> {
    await this.loadCalibrationForSystem(descriptor.slug);
    if (descriptor.slug === "psp") {
      await this.ms0.acquireLock();
    }
    const nextGlobalLockKey = getGlobalSystemSaveLockKey(descriptor.slug);
    if (this.activeGlobalSaveLockKey && this.activeGlobalSaveLockKey !== nextGlobalLockKey) {
      this.locks.release(this.activeGlobalSaveLockKey);
      this.activeGlobalSaveLockKey = null;
    }
    if (nextGlobalLockKey) {
      this.activeGlobalSaveLockKey = nextGlobalLockKey;
      await this.acquireSaveLock(nextGlobalLockKey);
    }
    this.syncVmuBezelVisibility();
    this.workerClient?.setCalibration(this.calibration);
    this.syncServerDisplayCalibration();
    this.displayPanelEl.update({
      systemSlug: descriptor.slug,
      displays: descriptor.displays,
      shaderId: this.activeShaderId,
      activeShaderName: this.activeShaderName,
      calibration: this.calibration,
      snesRegion: this.snesConfig.region,
      snesVideoOptions: this.snesConfig.videoOptions,
      gbaVideoOptions: this.gbaConfig.videoOptions,
      gbConfig: this.gbConfig,
      psxRegion: this.psxConfig.region,
      psxVideoOptions: this.psxConfig.videoOptions,
      pceConfig: this.pceConfig,
      pc88Config: this.pc88Config,
      pc98Config: this.pc98Config,
      mdConfig: this.mdConfig,
      smsConfig: this.smsConfig,
      x68kConfig: this.x68kConfig,
      n64Config: this.n64Config,
      dcConfig: this.dcConfig,
      saturnConfig: this.saturnConfig,
      sega32xConfig: this.sega32xConfig,
      neogeoConfig: this.neogeoConfig,
      cpsConfig: this.cpsConfig,
      wsConfig: this.wsConfig,
      ngpConfig: this.ngpConfig,
      vbConfig: this.vbConfig,
      dosConfig: this.dosConfig,
      fmtownsConfig: this.fmtownsConfig,
      mcdConfig: this.mcdConfig,
      c64Config: this.c64Config,
      amigaConfig: this.amigaConfig,
      colecoConfig: this.colecoConfig,
      atariConfig: this.atariConfig,
      atariActiveModel: this.atariActiveModel,
      lynxConfig: this.lynxConfig,
      autoFrameskip: this.pacer.getConfig().autoFrameskip,
    });

    // Auto-mount any locally stored OPFS firmware slots into the worker/WASM core.
    // Mount open C-BIOS fallbacks before BYO Main/Sub BIOS so real BYO BIOS always takes priority.
    const orderedFw = [...descriptor.firmwareSlots].sort((a, b) => {
      const aCbios = a.key.startsWith("cbios_") ? 0 : 1;
      const bCbios = b.key.startsWith("cbios_") ? 0 : 1;
      return aCbios - bCbios;
    });
    let hasOpl4 = false;
    let mountedByoCount = 0;
    for (const fw of orderedFw) {
      const bytes =
        (await this.opfs.readFirmware(descriptor.slug, fw.key)) ??
        (await this.opfs.readBytes("bios", fw.key));
      if (bytes) {
        this.workerClient?.mountFirmware(fw.key, bytes);
        if (fw.key === "opl4_wavebank") hasOpl4 = true;
        if (!fw.key.startsWith("cbios_")) mountedByoCount++;
      }
    }
    this.opl4WavebankLoaded = hasOpl4;

    if (descriptor.slug === "msx") {
      if (!this.hasSavedMsxExpansionAudio) {
        this.msxExpansionAudio = resolveMsxExpansionAudioConfig(null, hasOpl4);
      }
      this.workerClient?.setMsxProfile(this.msxProfile.profile, this.msxProfile.region);
      this.workerClient?.setMsxExpansionAudio(
        this.msxExpansionAudio.msxAudio,
        this.msxExpansionAudio.moonsound,
      );
      if (
        (this.msxProfile.profile === "korean-msx2" ||
          this.msxProfile.profile === "korean-msx2plus") &&
        this.input.getKeyboardLayout() === "intl"
      ) {
        this.input.setKeyboardLayout("korean-2bulsik");
      }
      if (!hasOpl4) {
        this.toast.show(
          this.msxExpansionAudio.moonsound
            ? "MSX MoonSound ON (no wavebank): FM/OPL3 + 512 KiB PCM SRAM active; ROM wavetable stays silent until opl4_wavebank is added in Storage."
            : "MSX OPL4 wavebank not loaded: toggle MoonSound ON in Storage for FM/OPL3 + 512 KiB PCM SRAM, or load opl4_wavebank for ROM wavetable.",
          "info",
          5000,
        );
      }
    } else if (descriptor.slug === "snes") {
      this.workerClient?.setSnesRegion(this.snesConfig.region);
      this.workerClient?.setSnesVideoOptions(this.snesConfig.videoOptions);
      this.workerClient?.setSnesMousePort(this.snesConfig.mousePort);
    } else if (descriptor.slug === "nds") {
      this.workerClient?.setNds3dScale(this.ndsConfig.internal3dScale);
    } else if (descriptor.slug === "psp") {
      this.workerClient?.setPsp3dScale(this.pspConfig.internal3dScale);
    } else if (descriptor.slug === "gba") {
      this.workerClient?.setGbaVideoOptions(this.gbaConfig.videoOptions);
    } else if (descriptor.slug === "gb") {
      this.workerClient?.setGbProfile(this.gbConfig.hardwareProfile);
      this.workerClient?.setGbDmgPalette(
        this.gbConfig.dmgPalettePreset,
        this.gbConfig.customDmgPalette,
      );
      this.workerClient?.setGbColorCorrection(this.gbConfig.cgbLcdColorCorrection);
      const targetShader: BuiltInShaderId = this.gbConfig.lcdDotGridShader
        ? "lcd-dot-grid"
        : "nearest-integer";
      if (this.activeShaderId !== targetShader) {
        const params: [number, number, number, number] = this.gbConfig.lcdDotGridShader
          ? [...GB_LCD_DOT_GRID_PARAMS]
          : [0, 0, 0, 0];
        this.activeShaderId = targetShader;
        this.displayPanelEl.update({
          systemSlug: descriptor.slug,
          shaderId: targetShader,
          params,
          gbConfig: this.gbConfig,
        });
        void this.workerClient?.setBuiltInShader(targetShader, params);
      }
    } else if (descriptor.slug === "psx") {
      this.workerClient?.setPsxRegion(this.psxConfig.region);
      this.workerClient?.setPsxVideoOptions(this.psxConfig.videoOptions);
      this.workerClient?.setPsxControllerMode(this.psxConfig.controllerMode);
      // Auto-restore dual 128 KiB Memory Cards (mc0 & mc1) from OPFS
      for (const [slotId, mcTag] of [
        [PSX_MEDIA_SLOT.MC0, "mc0"],
        [PSX_MEDIA_SLOT.MC1, "mc1"],
      ] as const) {
        const opfsKey = psxMemoryCardFilename(mcTag);
        const savedCard = await this.opfs.readBytes("saves", opfsKey);
        if (savedCard) {
          this.workerClient?.mountMediaBytes(slotId, opfsKey, savedCard, true);
          this.mountedSlots.set(slotId, {
            slotId,
            name: opfsKey,
            sizeBytes: savedCard.byteLength,
            writable: true,
            dirty: false,
            opfsKey,
          });
        }
      }
    } else if (descriptor.slug === "pce") {
      this.workerClient?.setPceProfile(this.pceConfig.hardwareProfile);
      this.workerClient?.setPceVideoOptions(this.pceConfig.videoOptions);
      this.workerClient?.setPcePadConfig(this.pceConfig.padConfig);
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "pc88") {
      this.workerClient?.setPc88Profile(
        this.pc88Config.profile,
        this.pc88Config.mode,
        this.pc88Config.scanlines200,
      );
      if (shouldResetAfterOpfsFirmwareAutoMount(descriptor.slug, mountedByoCount)) {
        this.pendingBiosHardReset = false;
        this.workerClient?.reset("hard");
      }
    } else if (descriptor.slug === "pc98") {
      this.toolbarEl.update({ pc98Config: this.pc98Config });
      this.workerClient?.setPc98Profile(
        this.pc98Config.profile,
        this.pc98Config.soundBoard,
        this.pc98Config.scanlines24k,
      );
      if (shouldResetAfterOpfsFirmwareAutoMount(descriptor.slug, mountedByoCount)) {
        this.pendingBiosHardReset = false;
        this.workerClient?.reset("hard");
      }
    } else if (descriptor.slug === "md") {
      this.workerClient?.setMdRegion(this.mdConfig.region);
      this.workerClient?.setMdPadMode(this.mdConfig.padMode);
      this.workerClient?.setMdVideoOptions(this.mdConfig.videoOptions);
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "sms") {
      this.workerClient?.setSmsProfile(this.smsConfig.profile);
      this.workerClient?.setSmsVideoOptions(this.smsConfig.videoOptions);
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "x68k") {
      this.workerClient?.setX68kProfile(this.x68kConfig.profile, this.x68kConfig.ramMb);
      this.workerClient?.setX68kVideoOptions(this.x68kConfig.videoOptions);
      const targetShader: BuiltInShaderId = this.x68kConfig.scanlines
        ? "lightweight-crt"
        : "nearest-integer";
      if (this.activeShaderId !== targetShader) {
        const params: [number, number, number, number] = this.x68kConfig.scanlines
          ? [...X68K_CRT_SCANLINE_PARAMS]
          : [0, 0, 0, 0];
        this.activeShaderId = targetShader;
        this.displayPanelEl.update({
          systemSlug: descriptor.slug,
          shaderId: targetShader,
          params,
          x68kConfig: this.x68kConfig,
        });
        void this.workerClient?.setBuiltInShader(targetShader, params);
      }
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "n64") {
      this.workerClient?.setN64Config(this.n64Config);
      for (let p = 0; p < 4; p++) {
        const slotId = N64_MEDIA_SLOT.MEMPAK1 + p;
        const opfsKey = n64MempakFilename(p);
        const savedPak = await this.opfs.readBytes("saves", opfsKey);
        if (savedPak) {
          this.workerClient?.mountMediaBytes(slotId, opfsKey, savedPak, true);
          this.mountedSlots.set(slotId, {
            slotId,
            name: opfsKey,
            sizeBytes: savedPak.byteLength,
            writable: true,
            dirty: false,
            opfsKey,
          });
        }
      }
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "dc") {
      this.workerClient?.setDcConfig(this.dcConfig);
      const persistedSizes = new Map<number, number>();
      for (let p = 0; p < 4; p++) {
        const slotId = DC_MEDIA_SLOT.VMU_A1 + p;
        const opfsKey = dcVmuFilename(p);
        const savedVmu = await this.opfs.readBytes("saves", opfsKey);
        if (savedVmu) {
          this.workerClient?.mountMediaBytes(slotId, opfsKey, savedVmu, true);
          persistedSizes.set(slotId, savedVmu.byteLength);
        }
      }
      // Register ALL 4 VMU slots (A1..D1) at boot so first-boot writes to ports B-D flush to OPFS.
      for (const entry of createInitialDcVmuSlotEntries(persistedSizes)) {
        this.mountedSlots.set(entry.slotId, {
          slotId: entry.slotId,
          name: entry.name,
          sizeBytes: entry.sizeBytes,
          writable: true,
          dirty: false,
          opfsKey: entry.opfsKey,
        });
      }
      this.syncVmuBezelVisibility();
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "saturn") {
      this.workerClient?.setSaturnConfig(this.saturnConfig);
      const persistedSizes = new Map<number, number>();
      const savedInt = await this.opfs.readBytes("saves", saturnInternalBupFilename());
      if (savedInt) {
        this.workerClient?.mountMediaBytes(
          SATURN_MEDIA_SLOT.BUP_INTERNAL,
          saturnInternalBupFilename(),
          savedInt,
          true,
        );
        persistedSizes.set(SATURN_MEDIA_SLOT.BUP_INTERNAL, savedInt.byteLength);
      }
      const savedCart = await this.opfs.readBytes("saves", saturnCartBupFilename());
      if (savedCart) {
        persistedSizes.set(SATURN_MEDIA_SLOT.BUP_CART, savedCart.byteLength);
        if (shouldAutoMountSaturnCartBackupRam(this.saturnConfig.cartSlot, savedCart)) {
          this.workerClient?.mountMediaBytes(
            SATURN_MEDIA_SLOT.BUP_CART,
            saturnCartBupFilename(),
            savedCart,
            true,
          );
        }
      }
      for (const entry of createInitialSaturnBupSlotEntries(persistedSizes)) {
        this.mountedSlots.set(entry.slotId, {
          slotId: entry.slotId,
          name: entry.name,
          sizeBytes: entry.sizeBytes,
          writable: true,
          dirty: false,
          opfsKey: entry.opfsKey,
        });
      }
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "32x") {
      this.workerClient?.setSega32xConfig(this.sega32xConfig);
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "neogeo") {
      this.workerClient?.setNeoGeoConfig(this.neogeoConfig);
      const persistedSizes = new Map<number, number>();
      const savedMemcard = await this.opfs.readBytes("saves", neogeoMemcardFilename());
      if (savedMemcard) {
        this.workerClient?.mountMediaBytes(
          NEOGEO_MEDIA_SLOT.MEMCARD,
          neogeoMemcardFilename(),
          savedMemcard,
          true,
        );
        persistedSizes.set(NEOGEO_MEDIA_SLOT.MEMCARD, savedMemcard.byteLength);
      }
      const savedNvram = await readPersistedNeoGeoNvram(this.opfs);
      if (savedNvram) {
        this.workerClient?.mountMediaBytes(
          NEOGEO_MEDIA_SLOT.NVRAM,
          neogeoNvramFilename(),
          savedNvram,
          true,
        );
        persistedSizes.set(NEOGEO_MEDIA_SLOT.NVRAM, savedNvram.byteLength);
      }
      for (const entry of createInitialNeoGeoSaveSlotEntries(persistedSizes)) {
        this.mountedSlots.set(entry.slotId, {
          slotId: entry.slotId,
          name: entry.name,
          sizeBytes: entry.sizeBytes,
          writable: true,
          dirty: false,
          opfsKey: entry.opfsKey,
        });
      }
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "cps") {
      this.workerClient?.setCpsConfig(this.cpsConfig);
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "ws") {
      if (this.wsConfig.orientation === "vertical") {
        this.wsActiveVertical = true;
      } else if (this.wsConfig.orientation === "horizontal") {
        this.wsActiveVertical = false;
      }
      this.workerClient?.setWsConfig(this.wsConfig);
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "ngp") {
      this.workerClient?.setNgpConfig(this.ngpConfig);
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "vb") {
      this.workerClient?.setVbConfig(this.vbConfig);
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "dos") {
      this.workerClient?.setDosConfig(this.dosConfig);
      if (shouldResetAfterOpfsFirmwareAutoMount(descriptor.slug, mountedByoCount)) {
        this.pendingBiosHardReset = false;
        this.workerClient?.reset("hard");
      }
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "fmtowns") {
      this.workerClient?.setFmTownsConfig(this.fmtownsConfig);
      const targetShader: BuiltInShaderId =
        this.fmtownsConfig.scanlineMode === "off" ? "nearest-integer" : "lightweight-crt";
      if (this.activeShaderId !== targetShader) {
        const params: [number, number, number, number] =
          this.fmtownsConfig.scanlineMode === "15khz"
            ? [...FMTOWNS_SCANLINE_15KHZ_PARAMS]
            : this.fmtownsConfig.scanlineMode === "31khz"
              ? [...FMTOWNS_SCANLINE_31KHZ_PARAMS]
              : [0, 0, 0, 0];
        this.activeShaderId = targetShader;
        this.displayPanelEl.update({
          systemSlug: descriptor.slug,
          shaderId: targetShader,
          params,
          fmtownsConfig: this.fmtownsConfig,
        });
        void this.workerClient?.setBuiltInShader(targetShader, params);
      }
      const savedCmos = await this.opfs.readBytes("saves", fmtownsCmosFilename());
      if (savedCmos) {
        this.workerClient?.mountMediaBytes(
          FMTOWNS_MEDIA_SLOT.CMOS,
          fmtownsCmosFilename(),
          savedCmos,
          true,
        );
      }
      const cmosEntry = createInitialFmTownsCmosSlotEntry(savedCmos?.byteLength);
      this.mountedSlots.set(cmosEntry.slotId, {
        slotId: cmosEntry.slotId,
        name: cmosEntry.name,
        sizeBytes: cmosEntry.sizeBytes,
        writable: true,
        dirty: false,
        opfsKey: cmosEntry.opfsKey,
      });
      if (shouldResetAfterOpfsFirmwareAutoMount(descriptor.slug, mountedByoCount)) {
        this.pendingBiosHardReset = false;
        this.workerClient?.reset("hard");
      }
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "mcd") {
      this.workerClient?.setMcdConfig(this.mcdConfig);
      const persistedSizes = new Map<number, number>();
      const savedInt = await this.opfs.readBytes("saves", mcdInternalBramFilename());
      if (savedInt) {
        this.workerClient?.mountMediaBytes(
          MCD_MEDIA_SLOT.BRAM_INTERNAL,
          mcdInternalBramFilename(),
          savedInt,
          true,
        );
        persistedSizes.set(MCD_MEDIA_SLOT.BRAM_INTERNAL, savedInt.byteLength);
      }
      const savedCart = await this.opfs.readBytes("saves", mcdCartBramFilename());
      if (savedCart) {
        persistedSizes.set(MCD_MEDIA_SLOT.BRAM_CART, savedCart.byteLength);
        if (this.mcdConfig.bramCartEnabled) {
          this.workerClient?.mountMediaBytes(
            MCD_MEDIA_SLOT.BRAM_CART,
            mcdCartBramFilename(),
            savedCart,
            true,
          );
        }
      }
      for (const entry of createInitialMcdBramSlotEntries(persistedSizes)) {
        this.mountedSlots.set(entry.slotId, {
          slotId: entry.slotId,
          name: entry.name,
          sizeBytes: entry.sizeBytes,
          writable: true,
          dirty: false,
          opfsKey: entry.opfsKey,
        });
      }
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "c64") {
      this.workerClient?.setC64Config(this.c64Config);
      if (shouldResetAfterOpfsFirmwareAutoMount(descriptor.slug, mountedByoCount)) {
        this.pendingBiosHardReset = false;
        this.workerClient?.reset("hard");
      }
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "amiga") {
      this.workerClient?.setAmigaConfig(this.amigaConfig);
      if (shouldResetAfterOpfsFirmwareAutoMount(descriptor.slug, mountedByoCount)) {
        this.pendingBiosHardReset = false;
        this.workerClient?.reset("hard");
      }
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "coleco") {
      this.workerClient?.setColecoConfig(this.colecoConfig);
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "atari") {
      this.workerClient?.setAtariConfig(this.atariConfig);
      const savedHsc = await this.opfs.readBytes("saves", atariHscNvramFilename());
      if (savedHsc) {
        this.workerClient?.mountMediaBytes(
          ATARI_MEDIA_SLOT.HSC_NVRAM,
          atariHscNvramFilename(),
          savedHsc,
          true,
        );
      }
      const hscEntry = createInitialAtariHscSlotEntry(savedHsc?.byteLength);
      this.mountedSlots.set(hscEntry.slotId, {
        slotId: hscEntry.slotId,
        name: hscEntry.name,
        sizeBytes: hscEntry.sizeBytes,
        writable: true,
        dirty: false,
        opfsKey: hscEntry.opfsKey,
      });
      this.rebuildVirtualPad();
    } else if (descriptor.slug === "lynx") {
      this.workerClient?.setLynxConfig(this.lynxConfig);
      if (this.lynxConfig.orientation !== "auto") {
        this.lynxActiveOrientation = this.lynxConfig.orientation;
      } else if (this.serverConnected) {
        this.lynxActiveOrientation = resolveLynxEffectiveOrientation(
          "auto",
          this.lynxCartHeaderOrientation,
        );
      }
      this.rebuildVirtualPad();
    }

    await this.refreshStoragePanel();
  }

  private toggleMousePointerLock(lock: boolean): void {
    if (!this.input.hasRelativePointer()) return;
    if (lock) {
      if (typeof this.canvasEl.requestPointerLock === "function") {
        if (shouldAutoEnableC64Mouse1351OnPointerLock(this.systemSlug, lock, this.c64Config)) {
          this.c64Config = resolveC64RuntimeConfig({ ...this.c64Config, mouse1351: true });
          void this.opfs.saveJson(C64_CONFIG_STORAGE_KEY, this.c64Config);
          this.workerClient?.setC64Mouse1351(true);
          this.forwardServerConfig({ c64Mouse1351: true });
          this.displayPanelEl.update({
            systemSlug: this.systemSlug,
            c64Config: this.c64Config,
          });
          this.refreshInputPanel();
          this.toast.show(
            "Enabled Commodore 1351 Mouse (Port 1) for Pointer Lock.",
            "info",
            2600,
          );
        }
        this.canvasEl.requestPointerLock();
      } else {
        this.toast.show("Pointer Lock API is unavailable in this browser.", "warn");
      }
    } else if (document.pointerLockElement === this.canvasEl) {
      document.exitPointerLock?.();
    } else {
      this.input.setPointerLockActive(false);
    }
  }

  private syncInputBadges(): void {
    this.toolbarEl.update({
      hasKeyboardMatrix: this.input.hasKeyboardMatrix(),
      keyboardCaptured: this.input.isKeyboardCaptured(),
      hasRelativePointer: this.input.hasRelativePointer(),
      pointerLocked: this.input.isPointerLockActive(),
      hasMicrophone: this.input.hasMicrophone(),
      liveMicActive: this.micCapture.isLiveMicEnabled,
      syntheticBlowActive: this.micCapture.isSyntheticBlowActive,
      lidClosed: this.input.isLidClosed(),
    });
  }

  private togglePause(): void {
    this.running = !this.running;
    this.toolbarEl.update({ running: this.running });
    if (this.running) {
      this.pacer.resetClock();
      void this.audio.resume();
    } else {
      this.input.stopAllRumble();
      void this.audio.suspend();
      void this.flushCtrl.flushNow("pause");
      void this.ms0.flushNow("pause");
      void this.x68kCow.flushNow("pause");
      void this.pc98Cow.flushNow("pause");
      void this.dosCow.flushNow("pause");
      void this.fmtownsCow.flushNow("pause");
      void this.amigaCow.flushNow("pause");
    }
  }

  private setRewindMode(mode: RewindMode): void {
    this.pacer.updateConfig({ rewind: mode, fastForward: "off" });
    if (mode === "off") {
      this.audio.clearBuffer();
    }
    this.audio.setModeMuted(mode !== "off");
    this.toolbarEl.update({ rewind: mode, fastForward: "off" });
  }

  private setVirtualPadVisible(visible: boolean): void {
    this.vpadVisible = visible;
    this.vpadEl.hidden = !visible;
    this.toolbarEl.update({ vpadVisible: visible });
    this.refreshInputPanel();
  }

  private updatePanelVisibility(): void {
    this.drawerEl.hidden = this.activePanel === "none";
    this.drawerEl.querySelectorAll<HTMLElement>("[data-tab]").forEach((el) => {
      el.hidden = el.dataset.tab !== this.activePanel;
    });
    this.toolbarEl.update({ activePanel: this.activePanel });
    if (this.systemSlug === "pc98") {
      this.workerClient?.setPc98TelemetryActive(this.activePanel === "storage");
    } else if (this.systemSlug === "dos") {
      this.workerClient?.setDosTelemetryActive(this.activePanel === "storage");
    } else if (this.systemSlug === "fmtowns") {
      this.workerClient?.setFmTownsTelemetryActive(this.activePanel === "storage");
    } else if (this.systemSlug === "amiga") {
      this.workerClient?.setAmigaTelemetryActive(this.activePanel === "storage");
    }
    if (this.activePanel === "storage") {
      void this.refreshStoragePanel();
    } else if (this.activePanel === "input") {
      this.refreshInputPanel();
    }
  }

  private rebuildVirtualPad(): void {
    this.unbindVpad?.();
    this.vpadEl.innerHTML = renderVirtualPadSvgMarkup(this.descriptor, {
      pcePadMode: this.pceConfig.padConfig.mode,
      mdPadMode: this.mdConfig.padMode,
      sega32xPadMode: this.sega32xConfig.padMode,
      saturnPadMode: this.saturnConfig.padMode,
      smsProfile: this.smsConfig.profile,
      x68kJoypadMode: this.x68kConfig.joypadMode,
      neogeoMachineMode: this.neogeoConfig.machineMode,
      mcdPadMode: this.mcdConfig.padMode,
      amigaCd32Pad: this.amigaConfig.cd32Pad,
      colecoController: this.colecoConfig.controller,
      atariController: this.atariConfig.controller,
      atariActiveModel: this.atariActiveModel,
      lynxOrientation:
        this.lynxConfig.orientation === "auto"
          ? this.lynxActiveOrientation
          : this.lynxConfig.orientation,
      wsVertical:
        this.wsConfig.orientation === "vertical" ||
        (this.wsConfig.orientation === "auto" && this.wsActiveVertical),
    });
    this.unbindVpad = bindVirtualPadPointerEvents(
      this.vpadEl,
      (btn, pressed) => {
        this.input.setVirtualButton(btn, pressed);
      },
      (nx, ny) => {
        this.input.setVirtualAnalog(nx, ny);
      },
      (rx, ry) => {
        this.input.setVirtualRightAnalog(rx, ry);
      },
    );
  }

  private async applyDescriptorToUi(descriptor: SystemDescriptor): Promise<void> {
    const savedKeys = await this.opfs.loadJson<InputBindingsSnapshot>(`keys-${descriptor.slug}`);
    this.input.setDescriptor(descriptor, savedKeys);

    // Rebuild neutral MIT SVG virtual touch pad for active SystemDescriptor
    this.rebuildVirtualPad();

    this.displayPanelEl.update({
      systemSlug: descriptor.slug,
      displays: descriptor.displays,
      shaderId: this.activeShaderId,
      activeShaderName: this.activeShaderName,
      calibration: this.calibration,
      snesRegion: this.snesConfig.region,
      snesVideoOptions: this.snesConfig.videoOptions,
      gbaVideoOptions: this.gbaConfig.videoOptions,
      gbConfig: this.gbConfig,
      psxRegion: this.psxConfig.region,
      psxVideoOptions: this.psxConfig.videoOptions,
      pceConfig: this.pceConfig,
      pc88Config: this.pc88Config,
      pc98Config: this.pc98Config,
      mdConfig: this.mdConfig,
      smsConfig: this.smsConfig,
      x68kConfig: this.x68kConfig,
      n64Config: this.n64Config,
      dcConfig: this.dcConfig,
      saturnConfig: this.saturnConfig,
      sega32xConfig: this.sega32xConfig,
      neogeoConfig: this.neogeoConfig,
      cpsConfig: this.cpsConfig,
      wsConfig: this.wsConfig,
      ngpConfig: this.ngpConfig,
      vbConfig: this.vbConfig,
      dosConfig: this.dosConfig,
      fmtownsConfig: this.fmtownsConfig,
      mcdConfig: this.mcdConfig,
      c64Config: this.c64Config,
      amigaConfig: this.amigaConfig,
      colecoConfig: this.colecoConfig,
      atariConfig: this.atariConfig,
      atariActiveModel: this.atariActiveModel,
      lynxConfig: this.lynxConfig,
      autoFrameskip: this.pacer.getConfig().autoFrameskip,
    });
    this.syncServerCanvases();
    this.syncVmuBezelVisibility();
    this.cheatPanelEl.setSystemSlug(descriptor.slug);
    this.refreshInputPanel();
  }

  private refreshInputPanel(): void {
    this.inputPanelEl.update(
      this.input.getBindings(),
      this.input.getConnectedGamepadNames(),
      this.vpadVisible,
      {
        descriptor: this.descriptor,
        keyboardLayout: this.input.getKeyboardLayout(),
        keyboardCaptured: this.input.isKeyboardCaptured(),
        pointerLocked: this.input.isPointerLockActive(),
        snesMousePort: this.snesConfig.mousePort,
        psxControllerMode: this.psxConfig.controllerMode,
        liveMicActive: this.micCapture.isLiveMicEnabled,
        syntheticBlowActive: this.micCapture.isSyntheticBlowActive,
        lidClosed: this.input.isLidClosed(),
        pcePadConfig: this.pceConfig.padConfig,
        mdPadMode: this.mdConfig.padMode,
        x68kJoypadMode: this.x68kConfig.joypadMode,
        n64ControllerPaks: this.n64Config.controllerPaks,
        dcMaplePorts: this.dcConfig.maplePorts,
        saturnPadMode: this.saturnConfig.padMode,
        sega32xPadMode: this.sega32xConfig.padMode,
        neogeoMachineMode: this.neogeoConfig.machineMode,
        cpsPlayers: this.cpsConfig.players,
        cpsRotation: this.cpsConfig.rotation,
        cpsTateRotateControls: this.cpsConfig.tateRotateControls,
        wsOrientation: this.wsConfig.orientation,
        wsAutoRotateControls: this.wsConfig.autoRotateControls,
        mcdPadMode: this.mcdConfig.padMode,
        c64JoySwap: this.c64Config.joySwap,
        c64Mouse1351: this.c64Config.mouse1351,
        amigaCd32Pad: this.amigaConfig.cd32Pad,
        colecoController: this.colecoConfig.controller,
        atariController: this.atariConfig.controller,
        atariConsoleSwitches: this.input.getAtariConsoleSwitches(),
        atariActiveModel: this.atariActiveModel,
        lynxOrientation: this.lynxConfig.orientation,
        lynxAutoRotateControls: this.lynxConfig.autoRotateControls,
      },
    );
  }

  private async refreshStoragePanel(): Promise<void> {
    const [quota, pinnedFiles, stateEntries, fwEntries, legacyBiosEntries, ms0Snapshot] =
      await Promise.all([
        this.opfs.getQuotaInfo(),
        this.opfs.listEntries("pinned"),
        this.opfs.listEntries("states"),
        this.opfs.listFirmware(this.systemSlug),
        this.opfs.listEntries("bios"),
        this.systemSlug === "psp" ? this.ms0.getSnapshot() : Promise.resolve(null),
      ]);

    const stateMap = new Map(stateEntries.map((e) => [e.key, e]));
    const stateSlots = [1, 2, 3, 4].map((slot) => {
      const meta = stateMap.get(`${this.currentMediaKey}-slot${slot}.wstate`);
      return {
        slot,
        present: Boolean(meta),
        updatedAt: meta?.updatedAt,
        sizeBytes: meta?.sizeBytes,
      };
    });

    const installedKeys = new Set<string>();
    const installedSizes = new Map<string, number>();
    for (const entry of legacyBiosEntries) {
      installedKeys.add(entry.key);
      installedSizes.set(entry.key, entry.sizeBytes);
    }
    for (const entry of fwEntries) {
      installedKeys.add(entry.key);
      installedSizes.set(entry.key, entry.sizeBytes);
    }
    if (this.systemSlug === "msx") {
      this.opl4WavebankLoaded = installedKeys.has("opl4_wavebank");
    }

    const mountedView = new Map<number, MountedMediaSlotInfo>();
    for (const [slotId, info] of this.mountedSlots.entries()) {
      const diskInfo =
        this.systemSlug === "pc98"
          ? this.pc98DiskInfoBySlot.get(slotId)
          : this.pc88DiskInfoBySlot.get(slotId);
      mountedView.set(slotId, {
        slotId,
        name: info.name,
        sizeBytes: info.sizeBytes,
        writable: info.writable,
        dirty: info.dirty,
        ...(diskInfo && diskInfo.diskCount > 0
          ? {
              diskCount: diskInfo.diskCount,
              currentDisk: diskInfo.currentDisk,
              diskNames: diskInfo.diskNames,
            }
          : {}),
      });
    }

    this.storagePanelEl.update({
      systemSlug: this.systemSlug,
      quota,
      flushStatus: this.flushCtrl.getStatus(),
      readOnlyConflict: this.readOnlyConflict,
      mediaName: this.currentMediaName,
      mediaBacking: this.currentMediaBacking,
      canPinCurrentMedia: Boolean(this.currentFile),
      mediaSlots: this.descriptor.mediaSlots,
      mountedMediaBySlot: mountedView,
      cassetteStatus: this.cassetteStatus,
      msxProfile: this.systemSlug === "msx" ? this.msxProfile : null,
      msxExpansionAudio: this.msxExpansionAudio,
      snesRegion: this.systemSlug === "snes" ? this.snesConfig.region : null,
      gbProfile: this.systemSlug === "gb" ? this.gbConfig.hardwareProfile : null,
      psxRegion: this.systemSlug === "psx" ? this.psxConfig.region : null,
      psxControllerMode: this.systemSlug === "psx" ? this.psxConfig.controllerMode : null,
      pceProfile: this.systemSlug === "pce" ? this.pceConfig.hardwareProfile : null,
      pc88Config: this.systemSlug === "pc88" ? this.pc88Config : null,
      pc98Config: this.systemSlug === "pc98" ? this.pc98Config : null,
      pc98CowStats: this.systemSlug === "pc98" ? this.pc98CowStats : null,
      pc98CowReadOnly: this.systemSlug === "pc98" ? this.pc98Cow.isReadOnly() : false,
      pc98JitStats: this.systemSlug === "pc98" ? this.pc98JitStats : null,
      mdRegion: this.systemSlug === "md" ? this.mdConfig.region : null,
      smsProfile: this.systemSlug === "sms" ? this.smsConfig.profile : null,
      x68kConfig: this.systemSlug === "x68k" ? this.x68kConfig : null,
      x68kCowStats: this.systemSlug === "x68k" ? this.x68kCowStats : null,
      x68kCowReadOnly: this.systemSlug === "x68k" ? this.x68kCow.isReadOnly() : false,
      n64Config: this.systemSlug === "n64" ? this.n64Config : null,
      dcConfig: this.systemSlug === "dc" ? this.dcConfig : null,
      saturnConfig: this.systemSlug === "saturn" ? this.saturnConfig : null,
      sega32xConfig: this.systemSlug === "32x" ? this.sega32xConfig : null,
      neogeoConfig: this.systemSlug === "neogeo" ? this.neogeoConfig : null,
      cpsConfig: this.systemSlug === "cps" ? this.cpsConfig : null,
      wsConfig: this.systemSlug === "ws" ? this.wsConfig : null,
      ngpConfig: this.systemSlug === "ngp" ? this.ngpConfig : null,
      vbConfig: this.systemSlug === "vb" ? this.vbConfig : null,
      dosConfig: this.systemSlug === "dos" ? this.dosConfig : null,
      dosCowStats: this.systemSlug === "dos" ? this.dosCowStats : null,
      dosCowReadOnly: this.systemSlug === "dos" ? this.dosCow.isReadOnly() : false,
      dosJitStats: this.systemSlug === "dos" ? this.dosJitStats : null,
      fmtownsConfig: this.systemSlug === "fmtowns" ? this.fmtownsConfig : null,
      fmtownsCowStats: this.systemSlug === "fmtowns" ? this.fmtownsCowStats : null,
      fmtownsCowReadOnly: this.systemSlug === "fmtowns" ? this.fmtownsCow.isReadOnly() : false,
      fmtownsJitStats: this.systemSlug === "fmtowns" ? this.fmtownsJitStats : null,
      mcdConfig: this.systemSlug === "mcd" ? this.mcdConfig : null,
      c64Config: this.systemSlug === "c64" ? this.c64Config : null,
      amigaConfig: this.systemSlug === "amiga" ? this.amigaConfig : null,
      amigaCowStats: this.systemSlug === "amiga" ? this.amigaCowStats : null,
      amigaCowReadOnly: this.systemSlug === "amiga" ? this.amigaCow.isReadOnly() : false,
      colecoConfig: this.systemSlug === "coleco" ? this.colecoConfig : null,
      atariConfig: this.systemSlug === "atari" ? this.atariConfig : null,
      lynxConfig: this.systemSlug === "lynx" ? this.lynxConfig : null,
      stateSlots,
      pinnedFiles,
      firmwareSlots: this.descriptor.firmwareSlots,
      installedFirmwareKeys: installedKeys,
      installedFirmwareSizes: installedSizes,
      opl4WavebankLoaded: this.opl4WavebankLoaded,
      ms0Snapshot,
    });
  }

  private syncServerCanvases(slug: SystemSlug = this.systemSlug): void {
    this.serverCore?.attachCanvases(
      this.serverCanvasEl,
      shouldRouteServerDisplay1ToVmuCanvas(slug) ? this.vmuCanvasEl : null,
    );
    this.syncServerDisplayCalibration();
  }

  private syncServerDisplayCalibration(): void {
    if (!this.serverCore) return;
    this.serverCore.setDisplayCalibration(
      this.calibration,
      this.viewportCssWidth,
      this.viewportCssHeight,
      this.viewportDpr,
    );
  }

  private async syncServerOpfsFirmware(slug: SystemSlug): Promise<void> {
    if (!this.serverConnected || !this.serverCore) return;
    const slotKeys: readonly string[] =
      slug === "neogeo"
        ? ["neogeo-bios"]
        : slug === "ws"
          ? ["ws-boot"]
          : slug === "ngp"
            ? ["ngp-bios"]
            : slug === "dos"
              ? ["dos-bios", "dos-vgabios"]
              : slug === "fmtowns"
                ? ["fmtowns-sys", "fmtowns-dos", "fmtowns-f20", "fmtowns-fnt"]
                : slug === "mcd"
                  ? ["mcd-bios-jp", "mcd-bios-us", "mcd-bios-eu"]
                  : slug === "c64"
                    ? ["c64-kernal", "c64-basic", "c64-chargen", "c64-1541"]
                    : slug === "amiga"
                      ? ["amiga-kickstart"]
                      : slug === "coleco"
                        ? ["coleco-bios"]
                        : slug === "atari"
                          ? ["a7800-bios"]
                          : slug === "lynx"
                            ? ["lynx-boot"]
                            : [];
    if (slotKeys.length === 0) return;
    for (const slotKey of slotKeys) {
      const bytes =
        (await this.opfs.readFirmware(slug, slotKey)) ??
        (await this.opfs.readBytes("bios", slotKey));
      if (!bytes) continue;
      try {
        await this.serverCore.mountFirmware(slotKey, bytes);
      } catch (err) {
        this.toast.show(
          `Server firmware '${slotKey}' auto-mount failed: ${err instanceof Error ? err.message : String(err)}`,
          "warn",
        );
      }
    }
  }

  private syncVmuBezelVisibility(): void {
    if (!this.vmuBezelEl) return;
    const show = this.systemSlug === "dc" && this.dcConfig.videoOptions.showVmuLcd;
    this.vmuBezelEl.hidden = !show;
  }

  private renderVmuLcdFrame(pixels: Uint8Array, width: number, height: number): void {
    if (!this.vmuCanvasEl || !this.vmuCtx || this.vmuBezelEl.hidden) return;
    if (width <= 0 || height <= 0 || pixels.byteLength < width * height * 4) return;
    if (this.vmuCanvasEl.width !== width || this.vmuCanvasEl.height !== height) {
      this.vmuCanvasEl.width = width;
      this.vmuCanvasEl.height = height;
    }
    const img = this.vmuCtx.createImageData(width, height);
    img.data.set(pixels.subarray(0, width * height * 4));
    this.vmuCtx.putImageData(img, 0, 0);
  }

  private handleFrameTelemetry(ev: TelemetryFrameEvent): void {
    const now = performance.now();
    this.input.applyRumble(ev.rumble, undefined, now);
    if (
      this.systemSlug === "dc" &&
      ev.frame1Pixels &&
      ev.frame1Width &&
      ev.frame1Height &&
      ev.frame1TouchCapable === false
    ) {
      this.renderVmuLcdFrame(ev.frame1Pixels, ev.frame1Width, ev.frame1Height);
    }
    this.pacer.recordWorkerMs(ev.stats.workerMs);
    const fps = this.pacer.recordPresentedFrames(1, now);
    if (ev.mediaBacking) {
      this.currentMediaBacking = ev.mediaBacking;
    }
    if (ev.cassetteStatus) {
      this.cassetteStatus = ev.cassetteStatus;
    }
    if (
      this.systemSlug === "ws" &&
      typeof ev.videoWidth === "number" &&
      typeof ev.videoHeight === "number" &&
      ev.videoWidth > 0 &&
      ev.videoHeight > 0
    ) {
      const isVert = ev.videoHeight > ev.videoWidth;
      if (isVert !== this.wsActiveVertical) {
        this.wsActiveVertical = isVert;
        this.rebuildVirtualPad();
      }
    } else if (
      this.systemSlug === "lynx" &&
      typeof ev.videoWidth === "number" &&
      typeof ev.videoHeight === "number" &&
      ev.videoWidth > 0 &&
      ev.videoHeight > 0
    ) {
      const nextOri = resolveLynxOrientationFromFrameDimensions(
        ev.videoWidth,
        ev.videoHeight,
        this.lynxConfig.orientation,
        this.lynxActiveOrientation,
      );
      if (nextOri !== this.lynxActiveOrientation) {
        this.lynxActiveOrientation = nextOri;
        this.rebuildVirtualPad();
      }
    }
    if (this.systemSlug === "pc98") {
      const prevCow = this.pc98CowStats;
      const prevJit = this.pc98JitStats;
      if (ev.pc98CowStats !== undefined) {
        this.pc98CowStats = ev.pc98CowStats;
      }
      if (ev.pc98JitStats !== undefined) {
        this.pc98JitStats = ev.pc98JitStats;
      }
      if (
        this.activePanel === "storage" &&
        hasPc98TelemetryChanged(prevCow, this.pc98CowStats, prevJit, this.pc98JitStats)
      ) {
        void this.refreshStoragePanel();
      }
      if (
        typeof ev.videoHeight === "number" &&
        ev.videoHeight > 0 &&
        ev.videoHeight !== this.pc98LastVideoHeight
      ) {
        this.pc98LastVideoHeight = ev.videoHeight;
        const fps = ev.videoHeight >= PC98_DISPLAY_HEIGHT_31K ? PC98_FPS_31KHZ : PC98_FPS_24KHZ;
        if (
          this.descriptor.nativeFpsNum !== fps.num ||
          this.descriptor.nativeFpsDen !== fps.den
        ) {
          this.descriptor = {
            ...this.descriptor,
            nativeFpsNum: fps.num,
            nativeFpsDen: fps.den,
          };
          this.pacer.updateConfig({
            nativeFpsNum: fps.num,
            nativeFpsDen: fps.den,
          });
          this.pacer.resetClock();
        }
      }
    }
    if (this.systemSlug === "dos") {
      const prevCow = this.dosCowStats;
      const prevJit = this.dosJitStats;
      if (ev.dosCowStats !== undefined) {
        this.dosCowStats = ev.dosCowStats;
      }
      if (ev.dosJitStats !== undefined) {
        this.dosJitStats = ev.dosJitStats;
      }
      if (
        this.activePanel === "storage" &&
        hasDosTelemetryChanged(prevCow, this.dosCowStats, prevJit, this.dosJitStats)
      ) {
        void this.refreshStoragePanel();
      }
    } else if (this.systemSlug === "fmtowns") {
      const prevCow = this.fmtownsCowStats;
      const prevJit = this.fmtownsJitStats;
      if (ev.fmtownsCowStats !== undefined) {
        this.fmtownsCowStats = ev.fmtownsCowStats;
      }
      if (ev.fmtownsJitStats !== undefined) {
        this.fmtownsJitStats = ev.fmtownsJitStats;
      }
      if (
        this.activePanel === "storage" &&
        hasFmTownsTelemetryChanged(prevCow, this.fmtownsCowStats, prevJit, this.fmtownsJitStats)
      ) {
        void this.refreshStoragePanel();
      }
    } else if (this.systemSlug === "amiga") {
      const prevCow = this.amigaCowStats;
      if (ev.amigaCowStats !== undefined) {
        this.amigaCowStats = ev.amigaCowStats;
      }
      if (
        this.activePanel === "storage" &&
        hasAmigaTelemetryChanged(prevCow, this.amigaCowStats)
      ) {
        void this.refreshStoragePanel();
      }
    }
    if (ev.x68kCowStats) {
      const prevBlocks = this.x68kCowStats?.dirtyBlockCount ?? -1;
      const prevBytes = this.x68kCowStats?.overlayBytes ?? -1;
      this.x68kCowStats = ev.x68kCowStats;
      if (ev.x68kCowStats.dirty && !this.x68kCow.isReadOnly() && !this.readOnlyConflict) {
        this.x68kCow.markDirty();
      }
      if (
        this.activePanel === "storage" &&
        this.systemSlug === "x68k" &&
        (prevBlocks !== ev.x68kCowStats.dirtyBlockCount ||
          prevBytes !== ev.x68kCowStats.overlayBytes)
      ) {
        void this.refreshStoragePanel();
      }
    }
    let needsFlush = false;
    if (ev.batteryDirty && !this.readOnlyConflict) {
      needsFlush = true;
    }
    if (ev.dirtyMediaSlots && ev.dirtyMediaSlots.length > 0) {
      for (const slotId of ev.dirtyMediaSlots) {
        if (this.systemSlug === "pc98" && slotId === PC98_MEDIA_SLOT.HDD0) {
          if (!this.pc98Cow.isReadOnly() && !this.readOnlyConflict) {
            const info = this.mountedSlots.get(slotId);
            if (info) info.dirty = true;
            this.pc98Cow.markDirty();
          }
          continue;
        }
        if (this.systemSlug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C) {
          if (!this.dosCow.isReadOnly() && !this.readOnlyConflict) {
            const info = this.mountedSlots.get(slotId);
            if (info) info.dirty = true;
            this.dosCow.markDirty();
          }
          continue;
        }
        if (this.systemSlug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0) {
          if (!this.fmtownsCow.isReadOnly() && !this.readOnlyConflict) {
            const info = this.mountedSlots.get(slotId);
            if (info) info.dirty = true;
            this.fmtownsCow.markDirty();
          }
          continue;
        }
        if (this.systemSlug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0) {
          if (!this.amigaCow.isReadOnly() && !this.readOnlyConflict) {
            const info = this.mountedSlots.get(slotId);
            if (info) info.dirty = true;
            this.amigaCow.markDirty();
          }
          continue;
        }
        if (!this.readOnlyConflict) {
          this.dirtyFloppySlots.add(slotId);
          const info = this.mountedSlots.get(slotId);
          if (info) info.dirty = true;
          needsFlush = true;
        }
      }
    }
    if (needsFlush) {
      this.flushCtrl.markDirty();
    }

    // Throttle DOM HUD updates to ~6 Hz to avoid main-thread layout churn
    if (now - this.lastHudUpdate >= 160) {
      this.lastHudUpdate = now;
      this.hudEl.update({
        fps,
        workerMs: ev.stats.workerMs,
        gpuMs: ev.gpuMs,
        audioFillPct: ev.audioFillPct,
        drcRatio: ev.drcRatio,
        rendererBackend: ev.rendererBackend,
        rewindUsedMiB: ev.rewindStats.usedBytes / (1024 * 1024),
        rewindMaxMiB: Math.round(ev.rewindStats.maxBytes / (1024 * 1024)),
      });
      if (this.activePanel === "movie") {
        this.moviePanelEl.update({
          rewind: ev.rewindStats,
          movie: ev.movieStats,
          rewindMode: this.pacer.getConfig().rewind,
        });
      }
    }
  }

  private isIdleWaitingForMedia(): boolean {
    return isIdleWaitingForMedia(this.coreIsMock, this.hasMountedMedia, this.descriptor);
  }

  private syncEmptyStateOverlay(): void {
    const showEmpty = !this.serverConnected && this.workerReady && this.isIdleWaitingForMedia();
    this.emptyOverlayEl.hidden = !showEmpty;
    if (showEmpty) {
      this.audio.clearBuffer();
      const coreBadge = this.emptyOverlayEl.querySelector('[data-el="empty-core-badge"]');
      const transportBadge = this.emptyOverlayEl.querySelector('[data-el="empty-transport-badge"]');
      const rendererBadge = this.emptyOverlayEl.querySelector('[data-el="empty-renderer-badge"]');
      const promptEl = this.emptyOverlayEl.querySelector('[data-el="empty-prompt"]');

      if (coreBadge) {
        coreBadge.textContent = `${this.descriptor.displayName} · WASM simd128`;
      }
      if (transportBadge) {
        transportBadge.textContent =
          this.transportMode === "sab" ? "SAB (COOP/COEP)" : "Transferable";
      }
      if (rendererBadge) {
        rendererBadge.textContent = this.rendererBackend === "webgpu" ? "WebGPU" : "WebGL2";
      }
      if (promptEl) {
        if (this.systemSlug === "msx") {
          promptEl.textContent = "Drop a .rom / .dsk / .cas file here or click Open ROM";
        } else if (this.systemSlug === "snes") {
          promptEl.textContent = "Drop a .sfc / .smc / .fig / .swc ROM here or click Open ROM";
        } else if (this.systemSlug === "nds") {
          promptEl.textContent = "Drop a .nds / .srl / .ids ROM here or click Open ROM";
        } else if (this.systemSlug === "psp") {
          promptEl.textContent =
            "Drop an .iso / .cso / .pbp / .elf / .prx image here or click Open ROM";
        } else if (this.systemSlug === "gba") {
          promptEl.textContent = "Drop a .gba ROM here or click Open ROM";
        } else if (this.systemSlug === "gb") {
          promptEl.textContent = "Drop a .gb / .gbc ROM here or click Open ROM";
        } else if (this.systemSlug === "psx") {
          promptEl.textContent =
            "Drop a .cue / .chd / .iso / .bin / .psexe disc image here or click Open ROM";
        } else if (this.systemSlug === "pce") {
          promptEl.textContent =
            "Drop a .pce / .sgx HuCard or .cue / .bin / .chd CD-ROM² image here or click Open ROM";
        } else if (this.systemSlug === "pc88") {
          promptEl.textContent =
            "Drop a .d88 / .d77 / .t88 / .cmt file here or click Open ROM";
        } else if (this.systemSlug === "pc98") {
          promptEl.textContent =
            "Drop a .fdi / .d88 / .d98 / .hdi / .nhd / .iso image here or click Open ROM";
        } else if (this.systemSlug === "md") {
          promptEl.textContent =
            "Drop a .md / .gen / .smd Mega Drive ROM here or click Open ROM";
        } else if (this.systemSlug === "sms") {
          promptEl.textContent =
            "Drop a .sms / .gg / .sg ROM here or click Open ROM";
        } else if (this.systemSlug === "x68k") {
          promptEl.textContent =
            "Drop an .xdf / .dim floppy or .hdf / .hds HDD image here or click Open ROM";
        } else if (this.systemSlug === "dc") {
          promptEl.textContent =
            "Drop a .gdi / .chd / .cdi GD-ROM image or .elf / .bin homebrew here or click Open ROM";
        } else if (this.systemSlug === "saturn") {
          promptEl.textContent =
            "Drop a .cue / .chd / .iso / .bin Saturn CD-ROM disc image here or click Open ROM";
        } else if (this.systemSlug === "32x") {
          promptEl.textContent = "Drop a .32x Sega 32X cartridge ROM here or click Open ROM";
        } else if (this.systemSlug === "neogeo") {
          promptEl.textContent =
            "Drop a .neo / .zip cartridge or unencrypted P/C/S/M/V ROM bundle here or click Open ROM";
        } else if (this.systemSlug === "cps") {
          promptEl.textContent =
            "Drop a .cps / .cps1 / .cps2 / .zip unencrypted arcade ROM set here or click Open ROM";
        } else if (this.systemSlug === "dos") {
          promptEl.textContent =
            "Drop an .exe / .com program, .img / .ima floppy, .vhd / .img HDD, or .cue / .iso / .chd CD-ROM here or click Open ROM";
        } else if (this.systemSlug === "fmtowns") {
          promptEl.textContent =
            "Drop a .cue / .bin / .chd / .iso CD-ROM, .d88 / .fdi floppy, or .hdi / .hd0 SCSI HDD image here or click Open ROM";
        } else if (this.systemSlug === "mcd") {
          promptEl.textContent =
            "Drop a .cue / .bin / .chd / .iso / .m3u Mega-CD disc image here or click Open ROM";
        } else if (this.systemSlug === "c64") {
          promptEl.textContent =
            "Drop a .prg / .crt / .d64 / .g64 / .t64 / .tap C64 image here or click Open ROM";
        } else if (this.systemSlug === "amiga") {
          promptEl.textContent =
            "Drop an .adf floppy or .hdf hard disk image here or click Open ROM";
        } else if (this.systemSlug === "coleco") {
          promptEl.textContent =
            "Drop a .col ColecoVision cartridge ROM here or click Open ROM";
        } else if (this.systemSlug === "atari") {
          promptEl.textContent =
            "Drop an .a26 Atari 2600 or .a78 Atari 7800 cartridge ROM here or click Open ROM";
        } else if (this.systemSlug === "lynx") {
          promptEl.textContent =
            "Drop a .lnx / .lyx / .o Atari Lynx cartridge ROM here or click Open ROM";
        } else {
          const rawExt = this.descriptor.mediaSlots[0]?.extensions[0] ?? ".nes";
          const ext = rawExt.startsWith(".") ? rawExt : `.${rawExt}`;
          promptEl.textContent = `Drop a ${ext} ROM here or click Open ROM`;
        }
      }
      this.hudEl.update({
        fps: 0,
        workerMs: 0,
        gpuMs: 0,
        audioFillPct: 0,
      });
    }
  }

  private startLoop(): void {
    const loop = (nowMs: number): void => {
      this.rafId = requestAnimationFrame(loop);
      if (this.serverConnected && this.serverCore) {
        if (!this.running || !this.serverSystemLoaded || this.serverCore.isBusy) {
          return;
        }
      } else {
        if (!this.running || !this.workerReady || !this.workerClient || this.isIdleWaitingForMedia()) {
          return;
        }
        if (this.workerClient.isBusy) {
          return;
        }
      }

      const plan = this.pacer.tick(nowMs);
      if (plan.action === "idle" || plan.steps <= 0) return;

      const core = this.activeCore;
      if (!core) return;
      if (plan.action === "rewind") {
        core.rewindStep(plan.steps);
      } else {
        if (this.input.hasMicrophone()) {
          const mic = this.micCapture.sample();
          this.input.setMicState(mic.level, mic.flags);
        }
        const packed = this.input.samplePacked();
        core.step(plan.steps, plan.skipVideoSteps, plan.muteAudio, packed);
      }
    };
    this.rafId = requestAnimationFrame(loop);
  }

  private async connectToServer(
    hostPort: string,
    token: string,
    allowNonLoopback: boolean,
  ): Promise<void> {
    if (!this.serverCore || this.serverConnecting) return;
    this.serverConnecting = true;
    this.toolbarEl.update({ serverConnecting: true, serverConnected: false });
    this.serverPanelEl.update({
      connecting: true,
      connected: false,
      hostPort,
      lastError: null,
    });
    try {
      await this.serverCore.connect({
        hostPort,
        token,
        allowNonLoopback,
      });
      if (this.serverVideoMode !== "auto") {
        await this.serverCore.setVideoMode(this.serverVideoMode);
      }
      if (this.running) {
        void this.audio.resume();
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.serverConnecting = false;
      this.serverConnected = false;
      this.activeCore = this.wasmCore;
      this.toolbarEl.update({ serverConnecting: false, serverConnected: false });
      this.serverPanelEl.update({
        connecting: false,
        connected: false,
        lastError: msg,
      });
      this.toast.show(`Local Native Server connect failed: ${msg}`, "error", 5500);
    }
  }

  private handleServerDisconnected(reason: string): void {
    this.serverConnected = false;
    this.serverConnecting = false;
    this.serverSystemLoaded = false;
    this.serverRamSearcher.reset();
    this.serverRamSearchRegionId = undefined;
    this.activeCore = this.wasmCore;
    this.serverCanvasEl.hidden = true;
    this.canvasEl.hidden = false;
    this.input.stopAllRumble();
    this.audio.clearBuffer();
    this.pacer.resetClock();
    this.toolbarEl.update({
      serverConnected: false,
      serverConnecting: false,
      mediaName: this.hasMountedMedia ? this.currentMediaName : null,
    });
    this.hudEl.update({
      runtimeModeLabel: null,
      gpuLabel: null,
      cpuJitLabel: null,
      encodeMs: undefined,
      transportMode: this.transportMode,
      rendererBackend: this.rendererBackend,
      rewindMaxMiB: this.rewindMaxMiB,
    });
    this.serverPanelEl.update({
      connected: false,
      connecting: false,
      auth: null,
      library: [],
      libraryLoading: false,
      libraryError: null,
      lastError: null,
    });
    this.syncEmptyStateOverlay();
    this.toast.show(`Returned to Pure WASM (${reason}).`, "info", 3500);
  }

  private forwardServerConfig(
    rawPatch: Record<string, unknown> &
      N64ServerConfigPatch &
      DcServerConfigPatch &
      SaturnServerConfigPatch &
      Sega32xServerConfigPatch &
      NeoGeoServerConfigPatch &
      CpsServerConfigPatch &
      DosServerConfigPatch &
      FmTownsServerConfigPatch &
      McdServerConfigPatch &
      C64ServerConfigPatch &
      AmigaServerConfigPatch &
      ColecoServerConfigPatch &
      AtariServerConfigPatch &
      LynxServerConfigPatch,
  ): void {
    if (!this.serverConnected || !this.serverCore) return;
    const patch = sanitizeLocalServerConfigPatch(rawPatch);
    if (Object.keys(patch).length === 0) return;
    void this.serverCore.setConfig(patch)
      .then((res) => {
        if (this.systemSlug === "lynx") {
          const effOri = parseLynxEffectiveOrientationFromObject(res);
          if (effOri && effOri !== this.lynxActiveOrientation) {
            this.lynxActiveOrientation = effOri;
            this.rebuildVirtualPad();
          }
        } else if (this.systemSlug === "atari" && res && typeof res === "object") {
          const rec = res as Record<string, unknown>;
          const rawModel =
            rec.atariActiveModel ?? rec.atari_active_model ?? rec.activeModel;
          if (
            (rawModel === "atari7800" || rawModel === "atari2600") &&
            rawModel !== this.atariActiveModel
          ) {
            this.atariActiveModel = rawModel;
            this.displayPanelEl.update({
              systemSlug: this.systemSlug,
              atariConfig: this.atariConfig,
              atariActiveModel: this.atariActiveModel,
            });
            this.rebuildVirtualPad();
            this.refreshInputPanel();
          }
        }
      })
      .catch((err) => {
        this.toast.show(
          `Local Server config update failed: ${err instanceof Error ? err.message : String(err)}`,
          "warn",
        );
      });
  }

  private async refreshServerLibrary(): Promise<void> {
    if (!this.serverConnected || !this.serverCore) return;
    this.serverPanelEl.update({ libraryLoading: true, libraryError: null });
    try {
      const entries = await this.serverCore.listLibrary();
      this.serverPanelEl.update({
        library: entries,
        libraryLoading: false,
        libraryError: null,
      });
    } catch (err) {
      this.serverPanelEl.update({
        libraryLoading: false,
        libraryError: err instanceof Error ? err.message : String(err),
      });
    }
  }

  private syncPhase21ServerBootState(
    desc: { readonly slug: SystemSlug; readonly displayName: string; readonly atariActiveModel?: "atari2600" | "atari7800"; readonly lynxEffectiveOrientation?: "normal" | "left-90" | "right-90" },
    relPath: string,
  ): void {
    if (desc.slug === "atari") {
      this.atariActiveModel = resolveAtariActiveModelFromMedia(
        this.atariConfig.model,
        relPath,
        undefined,
        desc.atariActiveModel ?? null,
        desc.displayName,
      );
    } else if (desc.slug === "lynx") {
      this.lynxCartHeaderOrientation = desc.lynxEffectiveOrientation ?? "normal";
      this.lynxActiveOrientation = resolveLynxEffectiveOrientation(
        this.lynxConfig.orientation,
        this.lynxCartHeaderOrientation,
      );
    }
  }

  private async bootServerLibraryFile(relPath: string, systemHint?: string): Promise<void> {
    if (!this.serverConnected || !this.serverCore) return;
    const detected =
      (systemHint && systemHint.length > 0 ? (systemHint as SystemSlug) : null) ??
      this.systemSlug;
    try {
      this.syncServerCanvases(detected);
      const desc = await this.serverCore.loadLocalServerFile(detected, relPath);
      this.serverSystemLoaded = true;
      this.systemSlug = desc.slug;
      this.descriptor = desc;
      this.wsActiveVertical = false;
      this.syncPhase21ServerBootState(desc, relPath);
      this.mountedSlots.clear();
      this.dirtyFloppySlots.clear();
      await this.loadCalibrationForSystem(desc.slug);
      this.syncServerCanvases(desc.slug);
      this.hasMountedMedia = true;
      this.currentMediaName = relPath.split("/").pop() || relPath;
      this.pacer.updateConfig({
        nativeFpsNum: desc.nativeFpsNum,
        nativeFpsDen: desc.nativeFpsDen,
      });
      this.pacer.resetClock();
      await this.applyDescriptorToUi(desc);
      const slotId = resolveServerLibraryMountedSlotId(
        desc.slug,
        this.currentMediaName,
        desc.mountedSlotId,
      );
      this.mountedSlots.set(slotId, {
        slotId,
        name: this.currentMediaName,
        sizeBytes: 0,
        writable: Boolean(desc.mediaSlots.find((s) => s.slotId === slotId)?.writable),
        dirty: false,
        opfsKey: `${desc.slug}-server-slot${slotId}-${this.currentMediaName}`,
      });
      this.serverRamSearcher.reset();
      this.serverRamSearchRegionId = undefined;
      if (desc.slug === "n64") {
        this.forwardServerConfig(buildN64ServerConfigPayload(this.n64Config));
      } else if (desc.slug === "dc") {
        this.forwardServerConfig(buildDcServerConfigPayload(this.dcConfig));
      } else if (desc.slug === "saturn") {
        this.forwardServerConfig(buildSaturnServerConfigPayload(this.saturnConfig));
      } else if (desc.slug === "32x") {
        this.forwardServerConfig(buildSega32xServerConfigPayload(this.sega32xConfig));
      } else if (desc.slug === "neogeo") {
        await this.syncServerOpfsFirmware("neogeo");
        this.forwardServerConfig(buildNeoGeoServerConfigPayload(this.neogeoConfig));
      } else if (desc.slug === "cps") {
        this.forwardServerConfig(buildCpsServerConfigPayload(this.cpsConfig));
      } else if (desc.slug === "ws") {
        await this.syncServerOpfsFirmware("ws");
        this.forwardServerConfig(buildWsServerConfigPayload(this.wsConfig));
      } else if (desc.slug === "ngp") {
        await this.syncServerOpfsFirmware("ngp");
        this.forwardServerConfig(buildNgpServerConfigPayload(this.ngpConfig));
      } else if (desc.slug === "vb") {
        this.forwardServerConfig(buildVbServerConfigPayload(this.vbConfig));
      } else if (desc.slug === "dos") {
        await this.syncServerOpfsFirmware("dos");
        this.forwardServerConfig(buildDosServerConfigPayload(this.dosConfig));
      } else if (desc.slug === "fmtowns") {
        await this.syncServerOpfsFirmware("fmtowns");
        this.forwardServerConfig(buildFmTownsServerConfigPayload(this.fmtownsConfig));
      } else if (desc.slug === "mcd") {
        await this.syncServerOpfsFirmware("mcd");
        this.forwardServerConfig(buildMcdServerConfigPayload(this.mcdConfig));
      } else if (desc.slug === "c64") {
        await this.syncServerOpfsFirmware("c64");
        this.forwardServerConfig(buildC64ServerConfigPayload(this.c64Config));
      } else if (desc.slug === "amiga") {
        await this.syncServerOpfsFirmware("amiga");
        this.forwardServerConfig(buildAmigaServerConfigPayload(this.amigaConfig));
      } else if (desc.slug === "coleco") {
        await this.syncServerOpfsFirmware("coleco");
        this.forwardServerConfig(buildColecoServerConfigPayload(this.colecoConfig));
      } else if (desc.slug === "atari") {
        await this.syncServerOpfsFirmware("atari");
        this.forwardServerConfig(buildAtariServerConfigPayload(this.atariConfig));
      } else if (desc.slug === "lynx") {
        await this.syncServerOpfsFirmware("lynx");
        this.forwardServerConfig(buildLynxServerConfigPayload(this.lynxConfig));
      }
      this.syncServerDisplayCalibration();
      this.toolbarEl.update({
        systemSlug: desc.slug,
        mediaName: this.currentMediaName,
        serverConnected: true,
      });
      await this.refreshStoragePanel();
      if (this.running) {
        void this.audio.resume();
      }
      this.toast.show(`Booted '${this.currentMediaName}' (0-copy native).`, "info", 3000);
    } catch (err) {
      this.toast.show(
        `Failed to boot '${relPath}': ${err instanceof Error ? err.message : String(err)}`,
        "error",
      );
    }
  }

  private handleServerFrameMeta(meta: ServerFrameTelemetry): void {
    const now = performance.now();
    this.input.applyRumble(meta.rumble, undefined, now);
    this.pacer.recordWorkerMs(meta.coreMs);
    const fps = this.pacer.recordPresentedFrames(1, now);

    if (now - this.lastHudUpdate >= 160) {
      this.lastHudUpdate = now;
      this.hudEl.update({
        fps,
        workerMs: meta.coreMs,
        gpuMs: meta.gpuMs,
        encodeMs: meta.encodeMs,
        audioFillPct: meta.audioFillPct,
        runtimeModeLabel: meta.videoModeLabel,
        gpuLabel: meta.gpuLabel,
        cpuJitLabel: meta.jitLabel,
        rewindUsedMiB: meta.rewindUsedKiB / 1024,
        rewindMaxMiB: Math.max(1, Math.round(meta.rewindCapKiB / 1024)),
      });
    }
  }

  private attachGlobalShortcuts(): void {
    window.addEventListener("keydown", (ev) => {
      const t = ev.target as HTMLElement | null;
      if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT")) {
        return;
      }
      const action = resolveGlobalShortcut(
        ev.code,
        this.input.hasKeyboardMatrix(),
        this.input.isKeyboardCaptured(),
        this.systemSlug,
        ev.altKey,
      );
      if (!action) return;

      if (action === "c64-joy-swap" && !ev.repeat) {
        ev.preventDefault();
        const joySwap = !this.c64Config.joySwap;
        this.c64Config = resolveC64RuntimeConfig({ ...this.c64Config, joySwap });
        void this.opfs.saveJson(C64_CONFIG_STORAGE_KEY, this.c64Config);
        this.workerClient?.setC64JoySwap(this.c64Config.joySwap);
        this.forwardServerConfig({ c64JoySwap: this.c64Config.joySwap });
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          c64Config: this.c64Config,
        });
        this.refreshInputPanel();
        this.toast.show(
          this.c64Config.joySwap
            ? "C64 Joystick Ports Swapped (Port 1 Primary · Alt+J)."
            : "C64 Joystick Port 2 Primary (Default · Alt+J).",
          "info",
          2000,
        );
      } else if (action === "lynx-rotate-tate" && !ev.repeat) {
        ev.preventDefault();
        const next = cycleLynxOrientation(
          this.lynxConfig.orientation === "auto"
            ? this.lynxActiveOrientation
            : this.lynxConfig.orientation,
        );
        this.lynxConfig = resolveLynxRuntimeConfig({ ...this.lynxConfig, orientation: next });
        this.lynxActiveOrientation = next;
        void this.opfs.saveJson(LYNX_CONFIG_STORAGE_KEY, this.lynxConfig);
        this.workerClient?.setLynxOrientation(
          this.lynxConfig.orientation,
          this.lynxConfig.autoRotateControls,
        );
        this.forwardServerConfig({
          lynxOrientation: this.lynxConfig.orientation,
          lynxAutoRotateControls: this.lynxConfig.autoRotateControls,
        });
        this.displayPanelEl.update({
          systemSlug: this.systemSlug,
          lynxConfig: this.lynxConfig,
        });
        this.rebuildVirtualPad();
        this.refreshInputPanel();
        void this.refreshStoragePanel();
        this.toast.show(
          `Atari Lynx TATE orientation: ${
            next === "left-90"
              ? "Left 90° Vertical (102×160 · Alt+R)"
              : next === "right-90"
                ? "Right 90° Vertical (102×160 · Alt+R)"
                : "Normal Landscape (160×102 · Alt+R)"
          }.`,
          "info",
          2000,
        );
      } else if (action === "toggle-pause" && !ev.repeat) {
        ev.preventDefault();
        this.togglePause();
      } else if (action === "quick-save") {
        ev.preventDefault();
        void this.saveStateToSlot(1);
      } else if (action === "quick-load") {
        ev.preventDefault();
        void this.loadStateFromSlot(1);
      } else if (action === "rewind" && !ev.repeat) {
        ev.preventDefault();
        this.setRewindMode("1x");
      } else if (action === "fast-forward" && !ev.repeat) {
        ev.preventDefault();
        this.pacer.updateConfig({ fastForward: "2x" });
        this.audio.setModeMuted(true);
        this.toolbarEl.update({ fastForward: "2x" });
      }
    });

    window.addEventListener("keyup", (ev) => {
      const action = resolveGlobalShortcut(
        ev.code,
        this.input.hasKeyboardMatrix(),
        this.input.isKeyboardCaptured(),
        this.systemSlug,
      );
      if (action === "rewind") {
        this.setRewindMode("off");
      } else if (action === "fast-forward") {
        this.pacer.updateConfig({ fastForward: "off" });
        this.audio.clearBuffer();
        this.audio.setModeMuted(false);
        this.toolbarEl.update({ fastForward: "off" });
      }
    });
  }

  private attachDragAndDrop(): void {
    let dragDepth = 0;
    const onEnter = (ev: DragEvent): void => {
      ev.preventDefault();
      dragDepth++;
      this.dropOverlayEl.hidden = false;
    };
    const onOver = (ev: DragEvent): void => {
      ev.preventDefault();
    };
    const onLeave = (): void => {
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) this.dropOverlayEl.hidden = true;
    };
    const onDrop = (ev: DragEvent): void => {
      ev.preventDefault();
      dragDepth = 0;
      this.dropOverlayEl.hidden = true;
      const files = Array.from(ev.dataTransfer?.files ?? []);
      if (files.length > 0) {
        void this.handleDroppedOrSelectedFiles(files);
      }
    };
    this.root.addEventListener("dragenter", onEnter);
    this.root.addEventListener("dragover", onOver);
    this.root.addEventListener("dragleave", onLeave);
    this.root.addEventListener("drop", onDrop);
  }

  private attachCanvasResizeObserver(): void {
    const syncSize = (): void => {
      const rect = this.viewportEl.getBoundingClientRect();
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      this.viewportCssWidth = Math.max(256, Math.floor(rect.width));
      this.viewportCssHeight = Math.max(240, Math.floor(rect.height));
      this.viewportDpr = dpr;
      const w = Math.max(256, Math.floor(rect.width * dpr));
      const h = Math.max(240, Math.floor(rect.height * dpr));
      this.canvasPixelWidth = w;
      this.canvasPixelHeight = h;
      this.workerClient?.resize(w, h);
      this.syncServerDisplayCalibration();
    };
    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(() => syncSize());
      ro.observe(this.viewportEl);
    } else {
      window.addEventListener("resize", syncSize);
    }
    syncSize();
  }

  dispose(): void {
    cancelAnimationFrame(this.rafId);
    this.systemInitBarrier.cancelAll();
    this.unbindVpad?.();
    this.unbindLifecycle?.();
    this.unbindPointerLock?.();
    this.unbindAbsoluteTouch?.();
    this.input.stopAllRumble();
    this.micCapture.dispose();
    this.ms0.dispose();
    this.x68kCow.dispose();
    this.pc98Cow.dispose();
    this.dosCow.dispose();
    this.fmtownsCow.dispose();
    this.amigaCow.dispose();
    if (this.activeGlobalSaveLockKey) {
      this.locks.release(this.activeGlobalSaveLockKey);
      this.activeGlobalSaveLockKey = null;
    }
    this.flushCtrl.dispose();
    this.locks.dispose();
    this.audio.dispose();
    this.serverCore?.dispose();
    this.wasmCore?.dispose();
    this.activeCore = null;
    void this.rewindMaxMiB;
    void this.readOnlyReason;
  }
}
